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
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import flint_cli
import sketch_hosted
import sketch_wasm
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


class TestCallbackFallback(unittest.TestCase):
    def test_failed_direct_build_retries_pinned_only_in_auto_mode(self):
        with mock.patch.dict(os.environ, {"FLINT_MOJO_WASM_TARGET": "auto"}), \
             mock.patch.object(sketch_wasm, "direct_sdk_compiler", return_value="sdk-mojo"), \
             mock.patch.object(sketch_wasm, "_compile_callback") as compile_one:
            failure = subprocess.CalledProcessError(1, ["sdk-mojo", "build"])
            compile_one.side_effect = [failure, None]
            sketch_wasm.compile_callback("pinned-mojo", "input", "output")
            self.assertEqual(compile_one.call_args_list, [
                mock.call("sdk-mojo", "input", "output", False, "direct", atomics=False),
                mock.call("pinned-mojo", "input", "output", False, "pinned", atomics=False),
            ])
            compile_one.reset_mock()
            compile_one.side_effect = failure
            with self.assertRaises(subprocess.CalledProcessError):
                sketch_wasm.compile_callback("sdk-mojo", "input", "output", target="direct")
            compile_one.assert_called_once_with("sdk-mojo", "input", "output", False, "direct", atomics=False)


class TestFlintCliTemplatesAndDoctor(unittest.TestCase):
    def test_all_templates_and_ide_configs(self):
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

            # plugin-kit specific manifest & studio-game valid v2 .flscn + src/main.mojo
            self.assertTrue((base / "demo-plugin-kit" / "flint-pkg.toml").is_file())
            studio_flscn = json.loads((base / "demo-studio-game" / "assets" / "main.flscn").read_text(encoding="utf-8"))
            self.assertEqual(studio_flscn["format"], "flscn")
            self.assertEqual(studio_flscn["version"], 2)
            self.assertTrue((base / "demo-studio-game" / "src" / "main.mojo").is_file())
            self.assertTrue((base / "demo-web-interactive" / "behavior.mojo").is_file())

    def test_mod_wasm_template(self):
        """The mod starter ships a Wasm guest with no native Mojo entry point."""
        self.assertIn("mod-wasm", flint_cli.PROJECT_TEMPLATES)
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "demo-mod"
            flint_cli.scaffold_project(proj, template="mod-wasm", sdk_root=ROOT)
            module = proj / "build" / "mod.wasm"
            info = flint_cli.inspect_wasm_binary(module.read_bytes())
            self.assertTrue(info["valid_wasm"])
            self.assertEqual(info["required_capabilities"], ["ecs_read"])
            self.assertEqual(info["memories"], [{"min_pages": 1, "max_pages": 4}])
            self.assertEqual({e["name"] for e in info["exports"]}, {"memory", "on_init", "on_tick"})
            if node := shutil.which("node"):
                subprocess.run([node, "-e", """
                    const assert = require("node:assert/strict");
                    const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
                    const {exports: guest} = new WebAssembly.Instance(mod, {
                        env: {flint_ecs_entity_count: () => 23},
                    });
                    assert.equal(guest.on_init(), 23);
                    assert.equal(guest.on_tick(41), 42);
                """, str(module)], check=True)

    def test_all_five_templates_compile_with_mojo_werror(self):
        """Compile every native starter under `-I src -I tests -O1 --fp-mode contract=off --Werror`."""
        mojo_bin, mojo_env = flint_cli._resolve_mojo_env(ROOT)
        # v17-B: zero build_stamp.mojo required (post-link ELF/Mach-O/PE notes only)

        with tempfile.TemporaryDirectory(prefix="flint-tmpl-build-") as tmp:
            base = Path(tmp)
            for tmpl in flint_cli.PROJECT_TEMPLATES:
                if tmpl == "mod-wasm":
                    continue  # Executed by test_mod_wasm_template.
                proj = base / f"compile-{tmpl}"
                flint_cli.scaffold_project(proj, template=tmpl, sdk_root=ROOT)
                if tmpl == "sketch":
                    entry = proj / "main.mojo"
                    extra_inc = [str(proj)]
                elif tmpl == "web-interactive":
                    entry = proj / "main.mojo"
                    extra_inc = [str(proj)]
                elif tmpl == "studio-game":
                    entry = proj / "src" / "main.mojo"
                    extra_inc = [str(proj / "src"), str(proj / ".flint" / "packages")]
                elif tmpl == "multiplayer-sandbox":
                    entry = proj / "src" / "main.mojo"
                    extra_inc = [str(proj / "src")]
                else:  # plugin-kit
                    entry = proj / "tests" / "test_plugin.mojo"
                    extra_inc = [str(proj / "src")]

                out_bin = base / f"bin-{tmpl}"
                cmd = [
                    mojo_bin,
                    "build",
                    str(entry),
                    "-o",
                    str(out_bin),
                    "-I",
                    str(ROOT / "src"),
                    "-I",
                    str(ROOT / "tests"),
                    *[tok for inc in extra_inc for tok in ("-I", inc)],
                    "-O1",
                    "--fp-mode",
                    "contract=off",
                    "--Werror",
                ]
                res = subprocess.run(cmd, env=mojo_env, capture_output=True, text=True, check=False)
                self.assertEqual(
                    res.returncode,
                    0,
                    f"Template '{tmpl}' failed mojo build --Werror:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
                )
                self.assertTrue(out_bin.is_file(), f"Expected compiled binary for template '{tmpl}'")

                if tmpl == "studio-game":
                    gp_so = base / "gameplay.so"
                    gp_cmd = [
                        mojo_bin,
                        "build",
                        str(proj / "src" / "gameplay.mojo"),
                        "--emit",
                        "shared-lib",
                        "-o",
                        str(gp_so),
                        "-I",
                        str(ROOT / "src"),
                        "-I",
                        str(ROOT / "tests"),
                        "-O1",
                        "--fp-mode",
                        "contract=off",
                        "--Werror",
                    ]
                    gp_res = subprocess.run(gp_cmd, env=mojo_env, capture_output=True, text=True, check=False)
                    self.assertEqual(gp_res.returncode, 0, f"studio-game gameplay.mojo failed:\n{gp_res.stderr}")
                elif tmpl == "web-interactive":
                    beh_wasm = base / "behavior.wasm"
                    sketch_wasm.compile_callback(mojo_bin, proj / "behavior.mojo", beh_wasm)
                    self.assertTrue(beh_wasm.is_file() and beh_wasm.stat().st_size > 100)
                elif tmpl in ("multiplayer-sandbox", "plugin-kit"):
                    run_res = subprocess.run([str(out_bin)], env=mojo_env, capture_output=True, text=True, check=False)
                    self.assertEqual(run_res.returncode, 0, f"Template '{tmpl}' binary run failed:\n{run_res.stderr}")

    def test_cli_dispatch_and_install_sh(self):
        # Verify delegated engine subcommands are recognized and routed cleanly
        for sub in ("sketch", "studio", "mcp", "lab", "gate"):
            self.assertIn(sub, flint_cli.DELEGATED_FLINT_SH_COMMANDS)
        rc_help = flint_cli.main(["help"])
        self.assertEqual(rc_help, 0)
        rc_ver = flint_cli.main(["version"])
        self.assertEqual(rc_ver, 0)

        install_sh = TOOLS / "install.sh"
        self.assertTrue(install_sh.is_file())
        self.assertTrue(bool(install_sh.stat().st_mode & stat.S_IXUSR))
        chk = subprocess.run(["bash", "-n", str(install_sh)], capture_output=True, text=True, check=False)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "local"
            res = subprocess.run(
                ["bash", str(install_sh), "--from-checkout", str(ROOT), "--prefix", str(prefix)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            installed_bin = prefix / "bin" / "flint"
            self.assertTrue(installed_bin.is_file())
            ver_out = subprocess.run([str(installed_bin), "version"], capture_output=True, text=True, check=False)
            self.assertEqual(ver_out.returncode, 0, ver_out.stderr)
            self.assertIn("flint 5.", ver_out.stdout)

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

        # itch.io live HTML5 bundle + zip build (non-dry-run)
        import zipfile
        out_itch_live = self.base / "out-itch-live"
        rep_live = flint_cli.publish_project(
            "itch",
            project_dir=self.proj,
            out_dir=out_itch_live,
            itch_channel="html5",
            dry_run=False,
        )
        self.assertTrue(rep_live["ok"])
        self.assertTrue((out_itch_live / "web" / "index.html").is_file())
        zip_name = rep_live["manifest"]["html5_zip"]
        self.assertTrue(zip_name.endswith("-html5.zip"))
        zip_path = out_itch_live / zip_name
        self.assertTrue(zip_path.is_file())
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            self.assertIn("index.html", names)

        # Verify `flint relay --ws-bridge --dry-run` CLI subcommand
        rc_relay = flint_cli.main(["relay", "--ws-bridge", "--udp-port", "7777", "--ws-port", "7778", "--dry-run", "--json"])
        self.assertEqual(rc_relay, 0)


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

        # Unified .flrp V4 multi-track binary + JSON envelope + shortest-arc yaw + split delta
        tracks = [
            {"name": "peer_0", "samples": samples},
            {"name": "peer_1", "samples": [(0.0, 0.0, 1.0, 2.0, 3.04), (1.0, 10.0, 1.0, 2.0, -3.04)]},
        ]
        v4_bin = sketch_hosted.encode_flrp_v4(tracks, fps=10, seed=77, quantized=True)
        v4_dec = sketch_hosted.decode_flrp_ghost(v4_bin)
        self.assertEqual(v4_dec["version"], 4)
        self.assertEqual(len(v4_dec["tracks"]), 2)
        self.assertEqual(v4_dec["tracks"][1]["name"], "peer_1")

        v4_json = sketch_hosted.encode_flrp_json_envelope(tracks, fps=10, seed=77)
        v4_json_dec = sketch_hosted.decode_flrp_ghost(v4_json)
        self.assertEqual(v4_json_dec["version"], 4)
        self.assertEqual(len(v4_json_dec["tracks"]), 2)

        # Shortest-arc yaw across +/-pi & split delta = ghostElapsed - playerElapsed
        split_ahead = sketch_hosted.sample_ghost_split(tracks[1]["samples"], 0.5, player_pos=(5.0, 1.0, 2.0), player_elapsed=0.35)
        self.assertIsNotNone(split_ahead)
        self.assertGreater(abs(split_ahead["yaw"]), 2.8)
        self.assertAlmostEqual(split_ahead["deltaSec"], 0.15, places=2)
        split_behind = sketch_hosted.sample_ghost_split(tracks[1]["samples"], 0.7, player_pos=(5.0, 1.0, 2.0), player_elapsed=0.70)
        self.assertAlmostEqual(split_behind["deltaSec"], -0.20, places=2)

    def test_wasm32_audio_worklet_compile_and_bundle(self):
        """Compiles `src/flint/audio/wasm_worklet.mojo` to real `wasm32`, runs it in Node, and bundles in `sketch_web.py`."""
        mojo_bin, _mojo_env = flint_cli._resolve_mojo_env(ROOT)
        with tempfile.TemporaryDirectory(prefix="flint-audio-wasm-test-") as tmp:
            base = Path(tmp)
            wasm_out = base / "audio_worklet.wasm"
            sketch_wasm.compile_audio_worklet(
                mojo_bin,
                ROOT / "src" / "flint" / "audio" / "wasm_worklet.mojo",
                wasm_out,
            )
            self.assertTrue(wasm_out.is_file())
            self.assertGreater(wasm_out.stat().st_size, 4096)

            # Verify sketch_web.py bundles sketch_audio_worklet.js, embeds --audio-wasm, and copies flint-viewer.mjs
            scene = base / "audio_demo.bin"
            scene.write_bytes(_make_minimal_scene_v6())
            out_html = base / "web" / "index.html"
            sketch_web.main(
                [
                    str(scene),
                    str(out_html),
                    str(base / "audio_demo.mojo"),
                    "--hosted",
                    "--write-manifest",
                    "--audio-wasm",
                    str(wasm_out),
                ]
            )
            html_out = out_html.read_text(encoding="utf-8")
            self.assertIn('id="flint-audio-wasm"', html_out)
            self.assertIn("createFlintAudioWorklet", html_out)
            self.assertIn("__heap_base", html_out)
            self.assertTrue((out_html.parent / "flint-viewer.mjs").is_file())

            node = shutil.which("node")
            if node:
                probe = (
                    'const fs = require("fs");\n'
                    f'const bytes = fs.readFileSync({json.dumps(str(wasm_out))});\n'
                    'const m = Math;\n'
                    'const ops = {\n'
                    '  sin: m.sin, cos: m.cos, tan: m.tan, asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,\n'
                    '  pow: m.pow, exp: m.exp, exp2: x => m.pow(2, x), expm1: m.expm1, log: m.log, log2: m.log2,\n'
                    '  log10: m.log10, log1p: m.log1p, sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,\n'
                    '  fmod: (a, b) => a % b, hypot: m.hypot, fmin: m.min, fmax: m.max,\n'
                    '  copysign: (x, y) => (y < 0 || (y === 0 && 1/y < 0) ? -m.abs(x) : m.abs(x)),\n'
                    '  fma: (a, b, c) => a * b + c, trunc: m.trunc, round: m.round, rint: m.round,\n'
                    '};\n'
                    'const env = {};\n'
                    'for (const [k, fn] of Object.entries(ops)) env[k] = env[k + "f"] = fn;\n'
                    'WebAssembly.instantiate(bytes, { env }).then(({ instance }) => {\n'
                    '  const ex = instance.exports;\n'
                    '  const engBytes = ex.flint_audio_engine_size();\n'
                    '  const heapBase = Number(ex.__heap_base.value);\n'
                    '  const baseOffset = ((Math.max(65536, heapBase) + 63) & ~63);\n'
                    '  const alignedEng = (engBytes + 63) & ~63;\n'
                    '  const needed = baseOffset + alignedEng + 128*4*2 + 16*4 + 4096;\n'
                    '  if (needed > ex.memory.buffer.byteLength) ex.memory.grow(Math.ceil((needed - ex.memory.buffer.byteLength)/65536));\n'
                    '  if (ex.flint_audio_init(baseOffset, 48000.0) !== 0) process.exit(2);\n'
                    '  ex.flint_audio_note_on(baseOffset, 10, 60.0, 0.9, 0.0, 0.4);\n'
                    '  const outL = baseOffset + alignedEng, outR = outL + 512;\n'
                    '  if (ex.flint_audio_render_128(baseOffset, outL, outR) !== 128) process.exit(3);\n'
                    '  const pcmL = new Float32Array(ex.memory.buffer, outL, 128);\n'
                    '  let peak = 0;\n'
                    '  for (let i = 0; i < 128; i++) {\n'
                    '    if (!Number.isFinite(pcmL[i])) process.exit(4);\n'
                    '    peak = Math.max(peak, Math.abs(pcmL[i]));\n'
                    '  }\n'
                    '  if (peak <= 0.001) process.exit(5);\n'
                    '  console.log("WASM_AUDIO_OK", peak.toFixed(4));\n'
                    '});\n'
                )
                proc = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
                self.assertIn("WASM_AUDIO_OK", proc.stdout)

    def test_publish_web_without_scene_builds_real_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            proj = base / "auto-web-proj"
            flint_cli.scaffold_project(proj, template="studio-game", sdk_root=ROOT)
            out = base / "dist-web"
            rep = flint_cli.publish_project("web", project_dir=proj, out_dir=out, dry_run=False)
            self.assertTrue(rep["ok"])
            self.assertTrue((out / "index.html").is_file())
            self.assertIn("<canvas", (out / "index.html").read_text(encoding="utf-8"))
            self.assertTrue((out / "og-preview.png").is_file())
            self.assertTrue((out / "embed-snippet.html").is_file())
            self.assertTrue((out / "flint-viewer.mjs").is_file())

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

    def test_sketch_web_v2_transpiler_glsl_es300_abi_splice(self):
        """Verifies `shader_transpile.mojo`'s 22-field FlintSurfaceIn / 9-field FlintSurfaceOut splices without collision."""
        v2_snippet = (
            "// Flint Engine v5 ShaderDsl v2 -> GLSL ES 3.00 (shader: v2_irid)\n"
            "uniform vec4 u_flint_params[4];\n"
            "struct FlintSurfaceIn {\n"
            "    vec3 world_pos; vec3 local_pos; vec3 normal; vec2 uv; vec2 ddx_uv; vec2 ddy_uv;\n"
            "    vec3 view_dir; float time; vec3 color; vec3 values;\n"
            "    bool has_texture; bool has_normal_tex; bool has_orm_tex; bool has_detail_tex;\n"
            "    uint albedo_tex; uint normal_tex; uint orm_tex; uint detail_tex;\n"
            "    float vertex_ao; uint instance_id; uint material_id; vec3 camera_pos;\n"
            "};\n"
            "struct FlintSurfaceOut {\n"
            "    vec3 base_color; vec3 normal_ts; float roughness; float metallic;\n"
            "    vec3 emissive; float opacity; float clearcoat; float clearcoat_roughness; vec3 world_pos_offset;\n"
            "};\n"
            "FlintSurfaceOut flint_default_surface_out() {\n"
            "    FlintSurfaceOut o; o.base_color = vec3(0.8); o.normal_ts = vec3(0.0,0.0,1.0);\n"
            "    o.roughness = 0.5; o.metallic = 0.0; o.emissive = vec3(0.0); o.opacity = 1.0;\n"
            "    o.clearcoat = 0.0; o.clearcoat_roughness = 0.1; o.world_pos_offset = vec3(0.0); return o;\n"
            "}\n"
            "FlintSurfaceOut flint_eval_surface(FlintSurfaceIn inp) {\n"
            "    FlintSurfaceOut o = flint_default_surface_out();\n"
            "    o.base_color = inp.color;\n"
            "    o.emissive = vec3(u_flint_params[0].x);\n"
            "    return o;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            scene = base / "v2.bin"
            scene.write_bytes(_make_minimal_scene_v6())
            Path(str(scene) + ".meta.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "downgrades": [{"code": "DOWNGRADE_CUSTOM_SHADER", "feature": "custom-shader"}],
                        "custom_shaders": [{"id": 0, "name": "v2_irid", "glsl_es300": v2_snippet, "params": [0.25] + [0.0] * 15}],
                    }
                ),
                encoding="utf-8",
            )
            out_html = base / "v2.html"
            sketch_web.main([str(scene), str(out_html), str(base / "v2.mojo"), "--write-manifest"])
            html_out = out_html.read_text(encoding="utf-8")
            self.assertIn("u_flint_params[4]", html_out)
            self.assertIn("csOut.emissive", html_out)
            self.assertIn("csOut.opacity", html_out)
            manifest = json.loads((base / "v2.publish.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["custom_shader_native_webgl2"])
            self.assertEqual(manifest["downgrades"], [])

    def test_js_syntax_and_flint_stage_module_with_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")

        for js_path in (
            TOOLS / "flint-viewer.mjs",
            TOOLS / "sketch_embed_bridge.js",
            TOOLS / "sketch_audio_worklet.js",
            TOOLS / "sketch_runtime.js",
        ):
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
        self.assertIn("bash tools/flint.sh build studio", release_yml)
        self.assertIn("examples/sketch_host", release_yml)
        self.assertIn("examples/studio", release_yml)


if __name__ == "__main__":
    unittest.main()
