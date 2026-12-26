#!/usr/bin/env python3
"""Tests of `flint web build`. The full build runs when Mojo and the WASM tools are installed."""

import contextlib
import io
import json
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


if __name__ == "__main__":
    unittest.main()
