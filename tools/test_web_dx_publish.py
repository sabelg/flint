"""Unit & integration tests for Flint v5 Bet B (Part 2):
- `<flint-stage>` cross-origin Web Component & MessageChannel RPC
- `#remix=` / `#ghost=` (`.flrp`) URL-hash codecs, OpenGraph tags, custom GLSL ES 3.00 injection
- Zero-clone global CLI (`flint new --template`, `flint publish`, `flint doctor --fix`)
- GitHub Actions CI workflows (`gallery-pages.yml`, `release.yml`)
- JS syntax checks via `node --check` (when Node.js is available)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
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
import sketch_web


def _make_minimal_scene_v6() -> bytes:
    """Builds a minimal valid Flint web scene v6 binary (0 meshes, 0 textures, 0 probes, 1 empty frame)."""
    out = bytearray()
    # version=6, fps=24, frame_count=1
    out.extend(struct.pack("<III", 6, 24, 1))
    # eye(3), target(3), fov, ortho
    out.extend(struct.pack("<8f", 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 55.0, 0.0))
    # mesh_count=0, texture_count=0, probe_count=0
    out.extend(struct.pack("<III", 0, 0, 0))
    # frame 0 env: sun(3), sunlight(3), environment(2), sky(2 uint), probe(1 uint), light_count(0)
    out.extend(struct.pack("<8f4I", -0.5, 0.9, 0.7, 3.0, 3.0, 3.0, 1.0, 1.0, 0x102030, 0x081018, 0, 0))
    # draw_count=0
    out.extend(struct.pack("<I", 0))
    # v3+ hierarchy: name_count=0, node_count=0
    out.extend(struct.pack("<II", 0, 0))
    return bytes(out)


class TestFlintCliTemplatesAndDoctor(unittest.TestCase):
    def test_all_five_templates_and_ide_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for tmpl in flint_cli.PROJECT_TEMPLATES:
                proj = base / f"demo-{tmpl}"
                rc = flint_cli.main(["new", str(proj), "--template", tmpl, "--json"])
                self.assertEqual(rc, 0, f"flint new failed for template {tmpl}")
                self.assertTrue((proj / "flint.toml").is_file())
                # Verify all 5 auto-generated IDE & MCP workspace configs
                for rel in (
                    ".vscode/settings.json",
                    ".vscode/tasks.json",
                    ".zed/settings.json",
                    ".turbomojo.toml",
                    ".mcp.json",
                ):
                    cfg_path = proj / rel
                    self.assertTrue(cfg_path.is_file(), f"Missing {rel} for template {tmpl}")

                mcp_cfg = json.loads((proj / ".mcp.json").read_text(encoding="utf-8"))
                self.assertEqual(mcp_cfg["mcpServers"]["flint"]["command"], "flint")
                self.assertEqual(mcp_cfg["mcpServers"]["flint"]["args"], ["mcp"])

                vscode_cfg = json.loads((proj / ".vscode/settings.json").read_text(encoding="utf-8"))
                self.assertIn("mojo.lsp.includePaths", vscode_cfg)
                zed_cfg = json.loads((proj / ".zed/settings.json").read_text(encoding="utf-8"))
                self.assertEqual(zed_cfg["context_servers"]["flint"]["command"]["path"], "flint")

            # plugin-kit specific manifest
            self.assertTrue((base / "demo-plugin-kit" / "flint-pkg.toml").is_file())
            self.assertTrue((base / "demo-studio-game" / "assets" / "main.flscn").is_file())
            self.assertTrue((base / "demo-web-interactive" / "behavior.mojo").is_file())

    def test_new_refuses_non_empty_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "occupied"
            proj.mkdir()
            (proj / "existing.txt").write_text("hi", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                flint_cli.scaffold_project(proj, template="sketch", force=False)
            report = flint_cli.scaffold_project(proj, template="sketch", force=True)
            self.assertTrue(report["ok"])

    def test_doctor_fix_output(self):
        report = flint_cli.run_doctor(ROOT, include_fixes=True)
        for key in ("mojo", "vulkan_icd", "inotify", "chrpath", "acp_agents"):
            self.assertIn(key, report["checks"])
        for fix_key in ("vulkan_icd", "inotify", "chrpath", "acp_agents"):
            self.assertIn(fix_key, report["fixes"])
            self.assertTrue(len(report["fixes"][fix_key]) >= 1)
        acp_blob = "\n".join(report["fixes"]["acp_agents"])
        self.assertIn("claude-agent-acp", acp_blob)
        self.assertIn("gemini --experimental-acp", acp_blob)
        self.assertIn("codex-acp", acp_blob)

    def test_legacy_e2e_flags_preserved(self):
        proc = subprocess.run(
            [sys.executable, str(TOOLS / "flint_cli.py"), "--list", "--tier", "1", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["mode"], "list")
        self.assertIn("suites", payload)


class TestFlintPublishMultiTarget(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.proj = self.base / "harbor-demo"
        flint_cli.scaffold_project(self.proj, template="studio-game")

    def tearDown(self):
        self._tmp.cleanup()

    def test_publish_web_artifacts_and_og_png(self):
        out = self.base / "out-web"
        scene = self.base / "scene.bin"
        scene.write_bytes(_make_minimal_scene_v6())
        report = flint_cli.publish_project(
            "web",
            project_dir=self.proj,
            out_dir=out,
            scene_bin=scene,
            entry_file=self.proj / "src" / "gameplay.mojo",
            deploy="gh-pages",
            dry_run=False,
        )
        self.assertTrue(report["ok"])
        og_png = out / "og-preview.png"
        self.assertTrue(og_png.is_file())
        png_data = og_png.read_bytes()
        self.assertEqual(png_data[:8], b"\x89PNG\r\n\x1a\n")
        w, h = struct.unpack(">II", png_data[16:24])
        self.assertEqual((w, h), (1200, 630))

        snippet = (out / "embed-snippet.html").read_text(encoding="utf-8")
        self.assertIn("<flint-stage", snippet)
        self.assertIn('poster="og-preview.png"', snippet)
        self.assertIn("pause-offscreen", snippet)
        self.assertTrue((out / "flint-viewer.mjs").is_file())
        self.assertTrue((out / "index.html").is_file())
        self.assertTrue((out / "publish-manifest.json").is_file())
        html_txt = (out / "index.html").read_text(encoding="utf-8")
        self.assertIn('property="og:image" content="og-preview.png"', html_txt)
        self.assertIn('name="twitter:card" content="summary_large_image"', html_txt)

    def test_publish_steamdeck_dry_run_and_vdf(self):
        out = self.base / "out-deck"
        report = flint_cli.publish_project(
            "steamdeck",
            project_dir=self.proj,
            out_dir=out,
            ssh_target="deck@steamdeck.local",
            dry_run=True,
        )
        self.assertTrue(report["ok"])
        launch = out / "launch-steamdeck.sh"
        self.assertTrue(launch.is_file())
        self.assertTrue(bool(launch.stat().st_mode & stat.S_IXUSR))
        launch_txt = launch.read_text(encoding="utf-8")
        self.assertIn("gamescope -w 1280 -h 800", launch_txt)
        self.assertIn("FLINT_STEAMDECK=1", launch_txt)

        vdf = out / "steam_input_harbor_demo.vdf"
        self.assertTrue(vdf.is_file())
        vdf_txt = vdf.read_text(encoding="utf-8")
        self.assertIn('"Action Manifest"', vdf_txt)
        self.assertIn('"GameControls"', vdf_txt)
        self.assertEqual(len(report["executed"]), 0)
        self.assertTrue(any(cmd[0] == "rsync" for cmd in report["commands"]))

    def test_publish_appimage_flatpak_itch(self):
        # AppImage
        out_ai = self.base / "out-appimage"
        rep_ai = flint_cli.publish_project("appimage", project_dir=self.proj, out_dir=out_ai, dry_run=True)
        self.assertTrue(rep_ai["ok"])
        appdir = out_ai / "harbor_demo.AppDir"
        self.assertTrue((appdir / "AppRun").is_file())
        self.assertTrue(bool((appdir / "AppRun").stat().st_mode & stat.S_IXUSR))
        self.assertTrue((appdir / "harbor_demo.desktop").is_file())
        self.assertEqual((appdir / "harbor_demo.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

        # Flatpak
        out_fp = self.base / "out-flatpak"
        rep_fp = flint_cli.publish_project("flatpak", project_dir=self.proj, out_dir=out_fp, dry_run=True)
        self.assertTrue(rep_fp["ok"])
        yml = out_fp / "org.flintengine.harbor_demo.yml"
        self.assertTrue(yml.is_file())
        yml_txt = yml.read_text(encoding="utf-8")
        self.assertIn("app-id: org.flintengine.harbor_demo", yml_txt)
        self.assertIn("org.freedesktop.Platform", yml_txt)
        self.assertIn("--socket=wayland", yml_txt)
        self.assertIn("--device=dri", yml_txt)

        # itch.io
        out_itch = self.base / "out-itch"
        rep_itch = flint_cli.publish_project(
            "itch",
            project_dir=self.proj,
            out_dir=out_itch,
            itch_user="creator",
            itch_game="harbor",
            dry_run=True,
        )
        self.assertTrue(rep_itch["ok"])
        itch_toml = (out_itch / ".itch.toml").read_text(encoding="utf-8")
        self.assertIn("[[actions]]", itch_toml)
        self.assertTrue(any("creator/harbor:html5" in " ".join(c) for c in rep_itch["commands"]))
        self.assertTrue(any("creator/harbor:linux" in " ".join(c) for c in rep_itch["commands"]))


class TestWebPublishingRemixGhostCustomShader(unittest.TestCase):
    def test_remix_and_flrp_ghost_hash_roundtrip(self):
        remix_in = {"v": 1, "c": [0.5, 0.25, 4.0, 0.0, 1.0, 0.0], "t": {"lighting.exposure": 1.35}}
        token = sketch_hosted.encode_remix_hash(remix_in)
        self.assertEqual(sketch_hosted.decode_remix_hash(f"#remix={token}&ghost=abc"), remix_in)

        samples = [
            (0.0, 0.0, 1.0, 0.0, 0.0),
            (0.2, 1.25, 1.1, -0.5, 0.4),
            (0.5, 2.5, 1.25, -1.0, 0.8),
        ]
        for quantized in (True, False):
            raw = sketch_hosted.encode_flrp_ghost(samples, fps=10, seed=42, quantized=quantized)
            self.assertTrue(raw.startswith(b"FLRP"))
            ghost_hash = sketch_hosted.encode_ghost_hash(raw)
            decoded_raw = sketch_hosted.decode_ghost_hash(f"#ghost={ghost_hash}")
            self.assertEqual(decoded_raw, raw)
            parsed = sketch_hosted.decode_flrp_ghost(decoded_raw)
            self.assertEqual(parsed["fps"], 10)
            self.assertEqual(parsed["seed"], 42)
            self.assertEqual(len(parsed["samples"]), len(samples))
            self.assertAlmostEqual(parsed["samples"][1][1], 1.25, places=2)

        # Enforce 16 KB cap
        with self.assertRaises(ValueError):
            sketch_hosted.encode_ghost_hash(b"X" * (sketch_hosted.MAX_GHOST_BYTES + 1))

    def test_sketch_web_clears_custom_shader_downgrade_and_emits_og(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            scene = base / "demo.bin"
            scene.write_bytes(_make_minimal_scene_v6())
            meta_path = Path(str(scene) + ".meta.json")
            meta_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "handedness": "right",
                        "downgrades": [
                            {
                                "code": "DOWNGRADE_CUSTOM_SHADER",
                                "feature": "custom-shader",
                                "tier": "fallback",
                                "reason": "No GLSL ES 3.00 snippet",
                            },
                            {
                                "code": "DOWNGRADE_PARTICLES",
                                "feature": "particles",
                                "tier": "omitted",
                                "reason": "GPU compute particles",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            shader_file = base / "iridescent.glsl"
            shader_file.write_text(
                "FlintSurfaceOut flint_eval_surface(FlintSurfaceIn s) {\n"
                "  float f = pow(1.0 - max(dot(s.normal, s.view_dir), 0.0), 3.0);\n"
                "  return FlintSurfaceOut(mix(s.color, vec3(0.2, 0.8, 1.0), f), 0.25, 0.7, vec3(0.05 * f), 1.0);\n"
                "}\n",
                encoding="utf-8",
            )
            og_img = base / "hero.png"
            flint_cli._generate_card_png(og_img, 120, 63)
            out_html = base / "out" / "demo.html"
            sketch_web.main(
                [
                    str(scene),
                    str(out_html),
                    str(base / "demo.mojo"),
                    "--og-image",
                    str(og_img),
                    "--og-description",
                    "Custom shader demo card",
                    "--custom-shader",
                    str(shader_file),
                    "--embed-origins",
                    "https://flint.dev,https://itch.io",
                    "--write-manifest",
                ]
            )
            html_out = out_html.read_text(encoding="utf-8")
            self.assertNotIn("@FLINT_OG_META@", html_out)
            self.assertNotIn("@FLINT_EMBED_ORIGINS@", html_out)
            self.assertIn('property="og:title" content="Demo"', html_out)
            self.assertIn('property="og:description" content="Custom shader demo card"', html_out)
            self.assertIn('property="og:image" content="hero.png"', html_out)
            self.assertIn('name="flint-embed-origins" content="https://flint.dev,https://itch.io"', html_out)
            self.assertIn("flint_eval_surface", html_out)
            self.assertIn("Copy Remix Link", html_out)
            self.assertIn("flint-ghost-hud", html_out)

            # Confirm DOWNGRADE_CUSTOM_SHADER was cleared while unrelated downgrades remain
            manifest = json.loads((out_html.with_name("demo.publish.json")).read_text(encoding="utf-8"))
            self.assertTrue(manifest["custom_shader_native_webgl2"])
            remaining_codes = [d.get("code") for d in manifest["downgrades"]]
            self.assertNotIn("DOWNGRADE_CUSTOM_SHADER", remaining_codes)
            self.assertIn("DOWNGRADE_PARTICLES", remaining_codes)

    def test_js_syntax_and_flint_stage_module_with_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")

        for js_path in (TOOLS / "flint-viewer.mjs", TOOLS / "sketch_embed_bridge.js"):
            proc = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"node --check failed for {js_path}: {proc.stderr}")

        # Syntax check inline script inside tools/sketch_web.html
        html_text = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html_text, re.S)
        main_js = scripts[-1].replace("@FLINT_STREAMED_ASSETS@", "[]")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmpf:
            tmpf.write(main_js)
            tmp_js = Path(tmpf.name)
        try:
            proc = subprocess.run([node, "--check", str(tmp_js)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"sketch_web.html inline JS error: {proc.stderr}")
        finally:
            tmp_js.unlink(missing_ok=True)

        # Functional ESM import check of tools/flint-viewer.mjs
        viewer_url = (TOOLS / "flint-viewer.mjs").resolve().as_uri()
        probe = (
            f'import {{ mountFlint, FlintStageElement, registerFlintStage }} from "{viewer_url}";\n'
            'const attrs = FlintStageElement.observedAttributes;\n'
            'for (const req of ["src", "poster", "aspect", "remix", "ghost", "pause-offscreen", "loading"]) {\n'
            '  if (!attrs.includes(req)) throw Error("Missing observedAttribute: " + req);\n'
            '}\n'
            'if (typeof mountFlint !== "function" || typeof registerFlintStage !== "function") throw Error("Missing exports");\n'
            'console.log("ESM_OK");\n'
        )
        proc = subprocess.run([node, "--input-type=module", "-e", probe], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ESM_OK", proc.stdout)


class TestCiWorkflows(unittest.TestCase):
    def test_gallery_pages_and_release_workflows(self):
        gallery_yml = (ROOT / ".github" / "workflows" / "gallery-pages.yml").read_text(encoding="utf-8")
        self.assertIn("examples/art_gallery/build.sh --hosted", gallery_yml)
        self.assertIn("upload-pages-artifact", gallery_yml)
        self.assertIn("deploy-pages", gallery_yml)
        self.assertIn("pages: write", gallery_yml)

        release_yml = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertIn("v[0-9]+.[0-9]+.[0-9]+*", release_yml)
        self.assertIn("x86_64", release_yml)
        self.assertIn("aarch64", release_yml)
        self.assertIn("SHA256SUMS.txt", release_yml)
        self.assertIn("gh release create", release_yml)


if __name__ == "__main__":
    unittest.main()
