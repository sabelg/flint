#!/usr/bin/env python3
"""Tests of `flint web build`. The full build runs when Mojo and the WASM tools are installed."""

import contextlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import flint_web  # noqa: E402
import sketch_wasm  # noqa: E402

STARTER = ROOT / "examples/flint_web_starter"
SHADER = {
    "wgsl": "", "entries": {}, "bindings": {"view": [0, 0]},
    "uniforms": {"view": {"group": 0, "binding": 0, "size": 32, "fields": {
        "time": ["f32", 0], "count": ["u32", 4], "eye": ["vec3<f32>", 16], "m": ["mat4x4<f32>", 32]}}},
}

CHECK_PACK = """
const m = await import(process.argv[1]);
const s = m.shaders.a, fail = (v) => { try { m.packUniforms(s, "view", v); return ""; } catch (e) { return e.message; } };
const b = m.packUniforms(s, "view", { time: 1.5, count: 7, eye: [1, 2, 3] });
console.log(JSON.stringify([b.byteLength, [...new Float32Array(b)], new Uint32Array(b)[1],
  fail({ nope: 1 }), fail({ eye: [1, 2] }), fail({ m: [] })]));
"""

CHECK_STARTER = """
import { readFileSync } from "node:fs";
globalThis.fetch = async () => new Response(readFileSync(process.argv[2]));
const m = await import(process.argv[1]);
const app = await m.load("app.wasm"), at = app.alloc(160);
app.points_init(at, 10);
app.points_step(at, 10, 0.5);
const p = app.f32(at, 40);
let worst = 0;
for (let i = 0; i < 10; i++) {
  const r = Math.sqrt(i / 10), turn = i * 2.399963 + (0.25 + 0.6 * (1 - r)) * 0.5;
  worst = Math.max(worst, Math.abs(p[i * 4] - r * Math.cos(turn)), Math.abs(p[i * 4 + 1] - r * Math.sin(turn)));
}
app.free(at);
console.log(JSON.stringify([worst, m.shaders.points]));
"""


def _wasm_tools() -> bool:
    try:
        return bool(shutil.which("mojo") and sketch_wasm.resolve_wasm_linker(shutil.which("mojo")))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
        return False


def _node(script: str, *args) -> list:
    run = subprocess.run(["node", "--input-type=module", "-e", script, *map(str, args)],
                         capture_output=True, text=True, check=False)
    if run.returncode:
        raise AssertionError(run.stderr)
    return json.loads(run.stdout)


class FlintWebTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def test_finds_exports(self):
        source = ('@export("a")\ndef a(p: Pointer[Float32, MutAnyOrigin],\n      n: Int32) abi("C") -> Int32:\n    return n\n\n'
                  '@export("b")\ndef b() abi("C"):\n    pass\n\ndef hidden(n: Int32) -> Int32:\n    return n\n')
        self.assertEqual(flint_web.find_exports(source),
                         [("a", "p: Pointer[Float32, MutAnyOrigin], n: Int32", "Int32"), ("b", "", "")])

    def test_rejects_unusable_folders(self):
        (self.dir / "app.mojo").write_text("def main():\n    pass\n")
        for out in (self.dir, self.dir.parent):
            with self.assertRaisesRegex(flint_web.BuildError, "another folder"):
                flint_web.build(self.dir, out, mojo="mojo")
        with self.assertRaisesRegex(flint_web.BuildError, "no function"):
            flint_web.build(self.dir, self.dir / "dist", mojo="mojo")
        (self.dir / "app.mojo").unlink()
        with self.assertRaisesRegex(flint_web.BuildError, "neither"):
            flint_web.build(self.dir, self.dir / "dist", mojo="mojo")

    def test_finds_unknown_calls(self):
        wgsl = ("enable f16;\n// note(1)\nstruct S { @align(16) a: f32 }\n@compute @workgroup_size(8, 8)\n"
                "fn cs(@builtin(global_invocation_id) id: vec3<u32>) {\n  let s = S(1.0);\n  if (s.a > 0.0) { helper(vec2<f32>(1.0)); }\n"
                "  let x = saturatee(mat3x3f() * array<f32, 3>(1, 2, 3)) + textureLoad(t, id.xy, 0) + subgroupAdd(1u);\n}\nfn helper(v: vec2<f32>) {}\n")
        self.assertEqual(flint_web.unknown_calls(wgsl), ["saturatee"])

    def test_finds_reserved_names(self):
        wgsl = ("struct S { pass: f32, size: f32 }\n@group(0) @binding(0) var smooth: sampler;\nvar<private> ok: f32;\n"
                "fn f(target: f32) -> f32 {\n  let move = 1.0; // let new\n  switch (1) { default: { } }\n  return move;\n}\n")
        self.assertEqual(flint_web.reserved_names(wgsl), ["pass", "smooth", "target", "move"])

    def test_copies_the_page_only(self):
        for name in ("index.html", "img/a.svg", "app.mojo", "shaders/x.mojo", ".git/config", "dist/old.js"):
            path = self.dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")
        out = self.dir / "site"
        flint_web._copy_page(self.dir, out)
        flint_web._copy_page(self.dir, out)
        self.assertEqual(sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()), ["img/a.svg", "index.html"])
        (self.dir / "app.wasm").write_text("x")
        with self.assertRaisesRegex(flint_web.BuildError, "rename"):
            flint_web._copy_page(self.dir, out)

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_packs_uniforms(self):
        module = self.dir / "flint_app.mjs"
        module.write_text(flint_web.connecting_code([], {"a": SHADER}, False))
        self.assertNotIn("WebAssembly", module.read_text())
        size, floats, count, unknown, short, matrix = _node(CHECK_PACK, module)
        self.assertEqual((size, floats[0], floats[4:7], count), (32, 1.5, [1, 2, 3], 7))
        self.assertIn("no field nope", unknown)
        self.assertIn("needs 3 numbers", short)
        self.assertIn("your own buffer", matrix)

    @unittest.skipUnless(shutil.which("node") and _wasm_tools(), "needs node, Mojo and the WASM tools")
    def test_builds_the_starter(self):
        out = self.dir / "dist"
        with contextlib.redirect_stdout(io.StringIO()):
            flint_web.build(STARTER, out, mojo=shutil.which("mojo"))
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["app.wasm", "flint_app.js", "index.html"])
        module = shutil.copy(out / "flint_app.js", self.dir / "flint_app.mjs")
        worst, shader = _node(CHECK_STARTER, module, out / "app.wasm")
        self.assertLess(worst, 1e-5)
        self.assertEqual(shader["bindings"], {"view": [0, 0], "points": [0, 1]})
        self.assertEqual(shader["entries"], {"vertex": "vs_main", "fragment": "fs_main"})
        bad = self.dir / "bad.mojo"
        bad.write_text("@fragment\ndef fs_main() -> Vec4 @location(0):\n    var a = List[Int]()\n    return Vec4(1.0)\n")
        tool = flint_web._report_tool(shutil.which("mojo"), None)
        with self.assertRaisesRegex(flint_web.BuildError, "bad.mojo.*Line 3"):
            flint_web.compile_shader(tool, bad, 3)
        bad.write_text("@fragment\ndef fs_main() -> Vec4 @location(0):\n    return Vec4(saturatee(1.0))\n")
        with self.assertRaisesRegex(flint_web.BuildError, "Line 3: no function is named saturatee"):
            flint_web.compile_shader(tool, bad, 3)
        bad.write_text("@sampler(0, 0)\nvar smooth: Sampler\n@texture(0, 1)\nvar t: Texture2D\n@fragment\n"
                       "def fs_main() -> Vec4 @location(0):\n    return textureSample(t, smooth, Vec2(0.5))\n")
        with self.assertRaisesRegex(flint_web.BuildError, "Line 2: browsers keep the name smooth"):
            flint_web.compile_shader(tool, bad, 3)

    def test_reads_steps(self):
        self.assertEqual(flint_web.parse_steps(["p = f32(40)", "move(p, 10, 0.5) * 100", "show(p, 8)", "d = file(a b.bin)"]), [
            ["alloc", "p", "160"], ["call", "100", "move", "p", "10", "0.5"], ["show", "p", "f32", "8"], ["file", "d", "a b.bin"]])
        for bad in ("p = move(1)", "show(q, 8)", "move(1", "p = f32(4) * 2", "move() * 0", "p = f32(x)"):
            with self.subTest(bad), self.assertRaises(flint_web.BuildError):
                flint_web.parse_steps([bad])

    @unittest.skipUnless(_wasm_tools(), "needs Mojo and the WASM tools")
    def test_runs_the_starter_without_a_browser(self):
        mojo = shutil.which("mojo")
        with contextlib.redirect_stdout(io.StringIO()):
            loaded, first, _, shown = flint_web.run(STARTER, ["p = f32(40)", "points_init(p, 10)",
                                                              "points_step(p, 10, 0.5) * 4", "show(p, 6)"], mojo=mojo)
            with self.assertRaisesRegex(flint_web.BuildError, "nothing"):
                flint_web.run(STARTER, ["nothing(1)"], mojo=mojo)
        self.assertEqual(loaded["interpreted"], 0)
        self.assertTrue(first["native"])
        # The second point: radius sqrt(1 / 10), turned by the golden angle and by its speed for two seconds
        speed = 0.25 + 0.6 * (1 - 0.1 ** 0.5)
        angle = 2.399963 + 2 * speed
        for got, want in zip(shown["values"][4:6], (0.1 ** 0.5 * math.cos(angle), 0.1 ** 0.5 * math.sin(angle))):
            self.assertAlmostEqual(got, want, places=5)

    @unittest.skipUnless(_wasm_tools(), "needs Mojo")
    def test_texture_arrays_and_buffer_lengths(self):
        shader = self.dir / "layers.mojo"
        shader.write_text("""@texture(0, 0)
var pictures: Texture2DArray
@sampler(0, 1)
var soft: Sampler
@storage(0, 2, read)
var weights: Array[Vec4]

@fragment
def fs_main(@location(0) uv: Vec2) -> Vec4 @location(0):
    var last = array_length(weights) - 1u
    return textureSampleLevel(pictures, soft, uv, 2, 0.0) * weights[last]
""")
        wgsl = flint_web.compile_shader(flint_web._report_tool(shutil.which("mojo"), None), shader, 3)["wgsl"]
        self.assertIn("texture_2d_array<f32>", wgsl)
        self.assertIn("arrayLength(&weights)", wgsl)

    @unittest.skipUnless(_wasm_tools(), "needs Mojo")
    def test_depth_pictures_counters_and_lists_in_expressions(self):
        shader = self.dir / "count.mojo"
        shader.write_text("""@texture(0, 0)
var shadows: TextureDepth2DArray
@texture(0, 1)
var depth: TextureDepthMultisampled2D
@sampler(0, 2)
var near: ComparisonSampler
@storage(0, 3, read_write)
var counts: Array[AtomicU32]

@compute(64)
def main(id: UVec3 @builtin(global_invocation_id)):
    var step = Array[UInt32, 3](1u, 2u, 4u)[id.x % 3u]
    var lit = textureSampleCompareLevel(shadows, near, Vec2(0.5), 1, 0.5) + textureLoad(depth, IVec2(id.xy), 0)
    if lit > 0.5:
        var _ = atomic_add(counts[step], 1u)
""")
        wgsl = flint_web.compile_shader(flint_web._report_tool(shutil.which("mojo"), None), shader, 3)["wgsl"]
        for text in ("texture_depth_2d_array", "texture_depth_multisampled_2d", "sampler_comparison",
                     "array<u32, 3>(1u, 2u, 4u)[", "atomicAdd(&counts["):
            self.assertIn(text, wgsl)

    @unittest.skipUnless(_wasm_tools(), "needs Mojo")
    def test_multiply_add_stays_in_the_module(self):
        project = self.dir / "power"
        project.mkdir()
        (project / "app.mojo").write_text("""from std.math import exp


@export("grow")
def grow(x: Float64) abi("C") -> Float64:
    return exp(x).fma(2.0, x)
""")
        flint_web.build(project, self.dir / "out", mojo=shutil.which("mojo"))
        self.assertNotIn(b"\x03fma", (self.dir / "out/app.wasm").read_bytes())

    def test_scaffolds_starter_and_compute_templates(self):
        starter_dir = self.dir / "my_starter"
        with contextlib.redirect_stdout(io.StringIO()):
            flint_web.scaffold(starter_dir, "starter")
        self.assertTrue((starter_dir / "app.mojo").is_file())
        self.assertTrue((starter_dir / "shaders/points.mojo").is_file())
        self.assertTrue((starter_dir / "index.html").is_file())
        with self.assertRaisesRegex(flint_web.BuildError, "not empty"):
            flint_web.scaffold(starter_dir, "starter")
        compute_dir = self.dir / "my_compute"
        with contextlib.redirect_stdout(io.StringIO()):
            flint_web.scaffold(compute_dir, "compute")
        self.assertEqual([e[0] for e in flint_web.find_exports((compute_dir / "app.mojo").read_text())],
                         ["field_init", "field_energy"])
        with self.assertRaisesRegex(flint_web.BuildError, "unknown template"):
            flint_web.scaffold(self.dir / "bad_tpl", "nonexistent")

    @unittest.skipUnless(_wasm_tools(), "needs Mojo and the WASM tools")
    def test_check_manifest_and_compute_template_end_to_end(self):
        mojo = shutil.which("mojo")
        compute_dir = self.dir / "wave_app"
        with contextlib.redirect_stdout(io.StringIO()):
            flint_web.scaffold(compute_dir, "compute")
            rep = flint_web.check(compute_dir, mojo=mojo, level=3)
        self.assertTrue(rep["ok"])
        self.assertEqual([e["name"] for e in rep["exports"]], ["field_init", "field_energy"])
        self.assertIn("field", rep["shaders"])
        self.assertEqual(rep["shaders"]["field"]["entries"], {"compute": "step_field"})
        self.assertGreater(rep["shaders"]["field"]["wgsl_bytes"], 100)

        out = self.dir / "wave_dist"
        with contextlib.redirect_stdout(io.StringIO()):
            cmd = flint_web.deploy(compute_dir, out, mojo=mojo, site="flint-test-site", prod=True,
                                   dry_run=True, manifest=True)
        self.assertEqual(cmd, ["netlify", "deploy", f"--dir={out.resolve()}", "--prod", "--site=flint-test-site"])
        manifest = json.loads((out / "flint_manifest.json").read_text(encoding="utf-8"))
        self.assertIn("app.wasm", manifest["files"])
        self.assertEqual(len(manifest["files"]["app.wasm"]["sha256"]), 64)
        self.assertIn("field", manifest["shaders"])

        with contextlib.redirect_stdout(io.StringIO()):
            _, _, energy_call = flint_web.run(compute_dir, ["c = f32(256)", "field_init(c, 64)", "field_energy(c, 64)"], mojo=mojo)
        self.assertAlmostEqual(energy_call["result"], 3.92, places=2)


if __name__ == "__main__":
    unittest.main()
