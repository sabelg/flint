#!/usr/bin/env python3
"""Unit & integration tests for Flint v6 Initiative #1 (Build, DX, CLI, Bridge Parity & Honest CI).

Covers:
  1. `tools/flint_import_graph.py`: exact transitive import-graph freshness cache (unrelated edits do
     NOT invalidate cached binaries; transitive edits DO invalidate) & `flint ci-plan` impact selection.
  2. `tools/gen_sketch_bridge.py --check`: zero drift between `stage.mojo`, `_bridge.mojo`, `guest.mojo`,
     `host.mojo`, and non-noop native `BehaviorScene`.
  3. `tools/flint_cli.py`:
     - `publish_project` fails loudly (raises RuntimeError / non-zero CLI exit) on unbuilt Windows/macOS
       stubs instead of returning `ok=True` with `binary_staged=False`.
     - Native Linux publish targets route through `tools/flint.sh package` (preserving `--symbols`,
       `chrpath $ORIGIN`, `.flpk` cooking, `gameplay.so` bundling, and `--strip-all` + `--gc-sections`).
     - Consolidated `new`, `doctor`, and `toml-get` single source of truth across `flint_cli.py` and `flint.sh`.
     - All 5 templates emit `pixi.toml`, `.gitignore`, template-appropriate `.vscode/tasks.json`, and
       `studio-game` ships the full interactive `GameFlow`/`HotReloadHost`/`TweakPanel` runtime + `tools/run.sh`.
     - `flint fuzz --dry-run --json` and `flint ci-plan --json` work cleanly.
  4. `tools/qualify_graphics.sh --verify-pair`: real Pure-Mojo FLIP pass on identical PNGs & failure on
     divergent PNGs with heatmap output.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import flint_cli
import flint_import_graph
import gen_sketch_bridge


class TestFlintV6ImportGraphAndCiPlan(unittest.TestCase):
    def test_package_cache_tracks_native_wasm_worklet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "src" / "flint" / "audio"
            audio.mkdir(parents=True)
            worklet = audio / "wasm_worklet.mojo"
            worklet.write_text("comptime FRAMES = 128\n")
            before = flint_import_graph.compute_layer_closures_batch(root, ["audio"])["audio"]
            worklet.write_text("comptime FRAMES = 256\n")
            after = flint_import_graph.compute_layer_closures_batch(root, ["audio"])["audio"]
            self.assertNotEqual(before["exact_source_sha256"], after["exact_source_sha256"])
            self.assertNotEqual(before["source_sha256"], after["source_sha256"])

    def test_package_import_root_matches_shell(self):
        with tempfile.TemporaryDirectory(prefix="flint-pkg-root-") as tmp:
            root = Path(tmp)
            pkgs = root / "build" / "pkgs"
            (pkgs / "flint").mkdir(parents=True)

            def check(expected, enabled="1"):
                env = dict(os.environ, FLINT_USE_MOJOPKG=enabled, FLINT_LIB_ONLY="1")
                shell = subprocess.check_output(
                    ["bash", "-c", 'source "$1"; ROOT="$2"; _flint_effective_use_mojopkg',
                     "pkg-test", str(TOOLS / "flint.sh"), str(root)],
                    text=True, env=env,
                )
                self.assertEqual(shell, expected)
                self.assertIn(f"mojopkg={expected}", flint_cli._compute_opt_tag("-O3", env, root))

            (pkgs / "unrelated.mojoc").write_bytes(b"other")
            for layer in ("core", "assets", "physics", "audio", "render", "studio"):
                (pkgs / "flint" / f"{layer}.mojoc").write_bytes(b"layer")
            check("0")
            (pkgs / "flint.mojoc").touch()
            check("0")
            (pkgs / "flint.mojoc").write_bytes(b"root")
            check("1")
            check("0", enabled="0")
            (pkgs / "flint.mojoc").rename(pkgs / "flint.mojopkg")
            check("1")
            (pkgs / "flint" / "__init__.mojo").touch()
            check("0")

    def test_transitive_freshness_ignores_unrelated_src_edits(self):
        with tempfile.TemporaryDirectory(prefix="flint-ig-test-") as tmp:
            base = Path(tmp)
            src = base / "src"
            (src / "pkg").mkdir(parents=True)
            (src / "pkg" / "__init__.mojo").write_text('"""pkg init"""\n', encoding="utf-8")
            dep_a = src / "pkg" / "dep_a.mojo"
            dep_b = src / "pkg" / "dep_b.mojo"
            unrelated = src / "pkg" / "unrelated.mojo"
            dep_b.write_text("comptime VAL: Int = 7\n", encoding="utf-8")
            dep_a.write_text("from pkg.dep_b import VAL\n", encoding="utf-8")
            unrelated.write_text("comptime OTHER: Int = 99\n", encoding="utf-8")

            entry = base / "main.mojo"
            entry.write_text("from pkg.dep_a import VAL\ndef main():\n    _ = VAL\n", encoding="utf-8")
            out_bin = base / "app"
            out_bin.write_bytes(b"ELF")

            # Set out_bin newer than all source files
            now = time.time()
            for p in (src / "pkg" / "__init__.mojo", dep_a, dep_b, unrelated, entry):
                os.utime(p, (now - 10, now - 10))
            os.utime(out_bin, (now - 5, now - 5))

            fresh, deps, trigger = flint_import_graph.check_binary_fresh(entry, out_bin, [src])
            self.assertTrue(fresh, f"Expected fresh, trigger={trigger}")
            self.assertIn(dep_b.resolve(), deps)
            self.assertNotIn(unrelated.resolve(), deps)

            # Touching an UNRELATED .mojo file must NOT invalidate out_bin!
            os.utime(unrelated, (now + 5, now + 5))
            fresh2, _, trigger2 = flint_import_graph.check_binary_fresh(entry, out_bin, [src])
            self.assertTrue(fresh2, f"Unrelated file edit should NOT invalidate binary (trigger={trigger2})")

            # Touching a TRANSITIVE dependency MUST invalidate out_bin!
            os.utime(dep_b, (now + 10, now + 10))
            fresh3, _, trigger3 = flint_import_graph.check_binary_fresh(entry, out_bin, [src])
            self.assertFalse(fresh3, "Transitive dep edit MUST invalidate binary")
            self.assertEqual(trigger3, dep_b.resolve())

            # Content SHA-256 manifest survives checkout mtime resets (fresh even if dep mtime > bin mtime)
            manifest = flint_import_graph.write_hash_manifest(entry, out_bin, [src], root=base)
            self.assertTrue(manifest.is_file())
            os.utime(dep_b, (now + 100, now + 100))
            os.utime(entry, (now + 100, now + 100))
            fresh4, _, trigger4 = flint_import_graph.check_binary_fresh(entry, out_bin, [src], root=base)
            self.assertTrue(fresh4, f"SHA-256 manifest must survive mtime bump without content change (trigger={trigger4})")

            # Modifying content invalidates binary even if mtime is moved into the past
            dep_b.write_text("comptime VAL: Int = 8\n", encoding="utf-8")
            os.utime(dep_b, (now - 100, now - 100))
            fresh5, _, trigger5 = flint_import_graph.check_binary_fresh(entry, out_bin, [src], root=base)
            self.assertFalse(fresh5, "SHA-256 manifest MUST detect content change even with older mtime")
            self.assertEqual(trigger5, dep_b.resolve())

    def test_studio_cache_requires_matching_linked_revision(self):
        with tempfile.TemporaryDirectory(prefix="flint-studio-pin-") as tmp:
            root = Path(tmp)
            entry = root / "examples" / "studio" / "main.mojo"
            entry.parent.mkdir(parents=True)
            entry.write_text("def main(): pass\n", encoding="utf-8")
            binary = root / "flint-studio"
            binary.write_bytes(b"fixture")
            includes = [entry.parent]

            def fresh():
                return flint_import_graph.check_binary_fresh(entry, binary, includes, root=root)[0]

            with mock.patch.object(flint_import_graph, "_studio_revision", return_value="abc12345"):
                self.assertFalse(fresh(), "a recent mtime does not verify a Studio pin")
                flint_import_graph.write_hash_manifest(entry, binary, includes, root=root)
                self.assertFalse(fresh(), "rewriting a manifest cannot establish the linked revision")
                flint_import_graph.write_hash_manifest(
                    entry, binary, includes, root=root, linked_commit="f00f00f0"
                )
                self.assertFalse(fresh(), "unchanged sources from a different revision")
                manifest = flint_import_graph.write_hash_manifest(
                    entry, binary, includes, root=root, linked_commit="abc12345"
                )
                self.assertTrue(fresh())
                saved = json.loads(manifest.read_text(encoding="utf-8"))
                del saved["studio_commit"]
                manifest.write_text(json.dumps(saved), encoding="utf-8")
                self.assertFalse(fresh(), "legacy manifest without a Studio pin")

    def test_ci_plan_narrow_impact_and_budget(self):
        plan = flint_import_graph.compute_ci_plan(
            root=ROOT, changed_files=["src/flint/core/perf_history.mojo"], base_ref="HEAD"
        )
        self.assertTrue(plan["ok"])
        self.assertFalse(plan["full_rebuild"])
        self.assertTrue(plan["run_perf_gate"])
        self.assertFalse(plan["run_bridge_check"])
        self.assertEqual(plan["impacted_studio_suites"], [])
        self.assertLessEqual(plan["estimated_minutes"], 15.0)
        self.assertTrue(plan["within_15m_budget"])

        # CLI JSON output works cleanly
        proc = subprocess.run(
            [sys.executable, str(TOOLS / "flint_cli.py"), "ci-plan", "--changed", "src/flint/sketch/guest.mojo", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["run_bridge_check"])
        self.assertIn("test_flint_v6_build_dx_ci", data["impacted_core_suites"])


class TestSketchWatch(unittest.TestCase):
    def test_signature_polls_imports_and_returns_when_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "art.mojo"
            helper = entry.with_name("palette.mojo")
            entry.write_text("from palette import color\n")
            helper.write_text("comptime color = 1\n")

            def signature(*args):
                return subprocess.check_output(
                    [sys.executable, "-B", TOOLS / "sketch_sources.py", "signature", entry, *args],
                    text=True, timeout=5,
                ).strip()

            before = signature()
            self.assertTrue(before.startswith(f"{entry.stat().st_size}:"))
            self.assertEqual(signature(before), before)
            helper.write_text("comptime color = 2\n")
            after = signature(before)
            self.assertNotEqual(after, before)
            self.assertEqual(after, signature())
            entry.unlink()
            self.assertEqual(signature(after), "missing")


class TestFlintV6BridgeParity(unittest.TestCase):
    def test_gen_sketch_bridge_check_passes(self):
        report = gen_sketch_bridge.run_check(ROOT)
        self.assertTrue(report["ok"], f"Bridge parity failed: {json.dumps(report, indent=2)}")
        self.assertEqual(report["uncategorized_missing"], [])
        self.assertEqual(report["missing_v6_bridged"], [])
        self.assertEqual(report["drift_files"], [])
        self.assertEqual(report["default_arg_issues"], [])
        self.assertEqual(report["behavior_issues"], [])
        self.assertGreaterEqual(report["v6_bridged_methods"], 20)

        # Negative test: default-argument drift on a shared method MUST be caught
        with tempfile.TemporaryDirectory(prefix="flint-def-parity-") as tmp:
            stage_f = Path(tmp) / "stage.mojo"
            guest_f = Path(tmp) / "guest.mojo"
            stage_f.write_text(
                "struct Stage3D:\n"
                "    def set_hdri(mut self, path: String, intensity: Float32 = 1.0) -> Bool:\n"
                "        return True\n",
                encoding="utf-8",
            )
            guest_f.write_text(
                "struct Stage3D:\n"
                "    def set_hdri(mut self, path: String, intensity: Float32 = 2.5) -> Bool:\n"
                "        return True\n",
                encoding="utf-8",
            )
            errs, _ = gen_sketch_bridge.check_default_arg_parity(stage_f, guest_f)
            self.assertEqual(len(errs), 1)
            self.assertIn("set_hdri.intensity", errs[0])

        # Verify tools/flint.sh gate invokes gen_sketch_bridge.py --check
        flint_sh_text = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        self.assertIn("gen_sketch_bridge.py", flint_sh_text)

        proc = subprocess.run(
            [sys.executable, str(TOOLS / "gen_sketch_bridge.py"), "--check", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


class TestFlintV6PublishAndTemplates(unittest.TestCase):
    def test_publish_fails_loudly_on_unbuilt_windows_and_macos(self):
        with tempfile.TemporaryDirectory(prefix="flint-pub-fail-") as tmp:
            base = Path(tmp)
            proj = base / "demo-game"
            flint_cli.scaffold_project(proj, template="studio-game", sdk_root=ROOT)

            # Non-dry-run windows & macos MUST raise RuntimeError instead of returning ok=True with binary_staged=False!
            for target in ("windows", "macos"):
                with self.assertRaises(RuntimeError, msg=f"Expected RuntimeError for unbuilt {target}"):
                    flint_cli.publish_project(target, project_dir=proj, out_dir=base / f"out-{target}", dry_run=False)

                rc = flint_cli.main(["publish", target, "--project", str(proj), "--out", str(base / f"cli-{target}")])
                self.assertNotEqual(rc, 0, f"CLI `flint publish {target}` must exit non-zero when binary is unbuilt")

                # Dry-run still succeeds and plans manifests cleanly
                rep = flint_cli.publish_project(target, project_dir=proj, out_dir=base / f"dry-{target}", dry_run=True)
                self.assertTrue(rep["ok"])
                self.assertFalse(rep["manifest"]["binary_staged"])

    def test_macos_publish_compiles_game_and_gameplay_for_metal(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            proj = base / "demo-game"
            flint_cli.scaffold_project(proj, template="studio-game", sdk_root=ROOT)
            with mock.patch.object(sys, "platform", "darwin"), mock.patch.object(
                flint_cli.platform, "machine", return_value="arm64"
            ):
                result = flint_cli.publish_project(
                    "macos", project_dir=proj, out_dir=base / "out", dry_run=True, root=ROOT
                )
            builds = [cmd for cmd in result["commands"] if cmd[1:2] == ["build"]]
            self.assertEqual(len(builds), 2)
            for cmd in builds:
                self.assertEqual(cmd[cmd.index("--target-accelerator") + 1], "apple-m1")

    def test_publish_native_linux_routes_through_flint_sh_package(self):
        with tempfile.TemporaryDirectory(prefix="flint-pub-route-") as tmp:
            base = Path(tmp)
            proj = base / "route-game"
            flint_cli.scaffold_project(proj, template="studio-game", sdk_root=ROOT)
            syms = base / "private-symbols"

            rep = flint_cli.publish_project(
                "steamdeck",
                project_dir=proj,
                out_dir=base / "out-deck",
                symbols_dir=syms,
                dry_run=True,
                root=ROOT,
            )
            self.assertTrue(rep["ok"])
            pkg_cmds = [c for c in rep["commands"] if len(c) >= 3 and c[1].endswith("flint.sh") and c[2] == "package"]
            self.assertEqual(len(pkg_cmds), 1, f"Expected routing through tools/flint.sh package, got {rep['commands']}")
            self.assertIn("--symbols", pkg_cmds[0])
            self.assertIn(str(syms.resolve()), pkg_cmds[0])

    def test_consolidated_templates_have_pixi_gitignore_tasks_and_interactive_studio_game(self):
        with tempfile.TemporaryDirectory(prefix="flint-tmpl-v6-") as tmp:
            base = Path(tmp)
            for tmpl in flint_cli.PROJECT_TEMPLATES:
                proj = base / f"proj-{tmpl}"
                rep = flint_cli.scaffold_project(proj, template=tmpl, sdk_root=ROOT)
                self.assertTrue(rep["ok"])
                self.assertTrue((proj / "pixi.toml").is_file(), f"Missing pixi.toml for {tmpl}")
                self.assertTrue((proj / ".gitignore").is_file(), f"Missing .gitignore for {tmpl}")

                tasks = json.loads((proj / ".vscode" / "tasks.json").read_text(encoding="utf-8"))
                default_cmd = tasks["tasks"][0]["command"]
                if tmpl in ("sketch", "web-interactive"):
                    self.assertIn("flint sketch", default_cmd)
                elif tmpl in ("studio-game", "multiplayer-sandbox"):
                    self.assertEqual(default_cmd, "flint run")
                elif tmpl == "plugin-kit":
                    self.assertIn("flint pkg verify", default_cmd)
                    pixi_text = (proj / "pixi.toml").read_text(encoding="utf-8")
                    self.assertIn('test = "flint test"', pixi_text)
                    self.assertNotIn('play = "flint run"', pixi_text)
                    # Verify project-aware `flint test --dry-run --json` discovers tests/test_plugin.mojo
                    tproc = subprocess.run(
                        [sys.executable, str(TOOLS / "flint_cli.py"), "test", "--project", str(proj), "--dry-run", "--json"],
                        cwd=str(ROOT),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(tproc.returncode, 0, tproc.stdout + tproc.stderr)
                    tdata = json.loads(tproc.stdout)
                    self.assertTrue(tdata["ok"])
                    self.assertEqual(tdata["opt"], "-O1")
                    self.assertTrue(any(it["name"] == "test_plugin" for it in tdata["tests"]))

            # Verify studio-game ships the real interactive loop, NOT the old 1-frame headless stub!
            studio_proj = base / "proj-studio-game"
            rproc = subprocess.run(
                [sys.executable, str(TOOLS / "flint_cli.py"), "run", "--fast", "--project", str(studio_proj), "--dry-run", "--json"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rproc.returncode, 0, rproc.stdout + rproc.stderr)
            rdata = json.loads(rproc.stdout)
            self.assertTrue(rdata["ok"])
            self.assertEqual(rdata["opt"], "-O1")
            self.assertTrue(rdata["fast"])
            main_mojo = (studio_proj / "src" / "main.mojo").read_text(encoding="utf-8")
            self.assertIn("HotReloadHost", main_mojo)
            self.assertIn("TweakPanel", main_mojo)
            self.assertIn("GameFlow", main_mojo)
            self.assertIn("AssetServer", main_mojo)
            self.assertIn("--headless-smoke", main_mojo)
            run_sh = studio_proj / "tools" / "run.sh"
            self.assertTrue(run_sh.is_file())
            self.assertTrue(bool(run_sh.stat().st_mode & stat.S_IXUSR))

    def test_flint_sh_new_and_doctor_consolidation(self):
        # Missing arg must exit 1 with Usage: tools/flint.sh new
        miss = subprocess.run(["bash", str(TOOLS / "flint.sh"), "new"], cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(miss.returncode, 1)
        self.assertIn("Usage: tools/flint.sh new", miss.stderr)

        with tempfile.TemporaryDirectory(prefix="flint-sh-new-") as tmp:
            proj = Path(tmp) / "UnifiedGame"
            res = subprocess.run(["bash", str(TOOLS / "flint.sh"), "new", str(proj)], cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertTrue((proj / "flint.toml").is_file())
            self.assertTrue((proj / "pixi.toml").is_file())
            self.assertTrue((proj / "tools" / "run.sh").is_file())
            self.assertTrue((proj / ".vscode" / "tasks.json").is_file())
            # Preserves raw name and commit pin
            toml_text = (proj / "flint.toml").read_text(encoding="utf-8")
            self.assertIn('name = "UnifiedGame"', toml_text)
            self.assertIn("5.0.0+", toml_text)
            self.assertIn(f'template = "{flint_cli.DEFAULT_PROJECT_TEMPLATE}"', toml_text)

            # --force allows re-scaffolding into existing directory; --help exits 0
            res_force = subprocess.run(
                ["bash", str(TOOLS / "flint.sh"), "new", str(proj), "--force"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_force.returncode, 0, res_force.stderr + res_force.stdout)
            res_help = subprocess.run(
                ["bash", str(TOOLS / "flint.sh"), "new", "--help"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_help.returncode, 0, res_help.stderr + res_help.stdout)
            self.assertIn("--template", res_help.stdout)

            # Aligned default template between `flint new` and `flint.sh new`
            cli_proj = Path(tmp) / "CliDefaultGame"
            rc_cli = flint_cli.main(["new", str(cli_proj), "--json"])
            self.assertEqual(rc_cli, 0)
            self.assertIn(
                f'template = "{flint_cli.DEFAULT_PROJECT_TEMPLATE}"',
                (cli_proj / "flint.toml").read_text(encoding="utf-8"),
            )

            # Refuses symlinked src directory
            bad = Path(tmp) / "BadSymlink"
            bad.mkdir()
            (bad / "src").symlink_to(tmp)
            res_bad = subprocess.run(["bash", str(TOOLS / "flint.sh"), "new", str(bad)], cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertNotEqual(res_bad.returncode, 0)

        # Doctor output preserves legacy assertions via unified flint_cli.py
        doc = subprocess.run(["bash", str(TOOLS / "flint.sh"), "doctor"], cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(doc.returncode, 0, doc.stderr)
        self.assertIn("FLINT ENGINE ENVIRONMENT DOCTOR", doc.stdout)
        self.assertIn("[OK]   Mojo 1.3 toolchain", doc.stdout)

    def test_flint_fuzz_cli_dry_run_and_qualify_flip_pair(self):
        proc = subprocess.run(
            [sys.executable, str(TOOLS / "flint_cli.py"), "fuzz", "--iters", "32", "--target", "all", "--dry-run", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertTrue(any("fuzz_tool.mojo" in tok for tok in payload["build_cmd"]))

        # Verify Pure-Mojo FLIP passes on identical golden PNG and fails on mismatched golden PNGs
        spark = ROOT / "tests" / "golden" / "shots" / "flint_spark.png"
        studio = ROOT / "tests" / "golden" / "shots" / "flint_studio.png"
        if spark.is_file() and studio.is_file():
            ok_res = subprocess.run(
                ["bash", str(TOOLS / "qualify_graphics.sh"), "--verify-pair", str(spark), str(spark), "--flip-limit", "0.02"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_res.returncode, 0, ok_res.stdout + ok_res.stderr)
            self.assertIn("mean_flip=0.0", ok_res.stdout)

            with tempfile.TemporaryDirectory(prefix="flint-flip-diff-") as td:
                heatmap = Path(td) / "diff.png"
                bad_res = subprocess.run(
                    [
                        "bash",
                        str(TOOLS / "qualify_graphics.sh"),
                        "--verify-pair",
                        str(spark),
                        str(studio),
                        "--flip-limit",
                        "0.01",
                        "--heatmap",
                        str(heatmap),
                    ],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(bad_res.returncode, 0, "Divergent golden PNGs must fail FLIP check")
                self.assertTrue(heatmap.is_file(), "FLIP failure must write Magma heatmap PNG")

    def test_mojo_cache_lru_prune_stale_tmp_and_doctor_disk(self) -> None:
        import time

        with tempfile.TemporaryDirectory(prefix="flint-cache-hygiene-") as td:
            base = Path(td)
            cache_dir = base / ".mojo_cache"
            crash_dir = base / "crashdb"
            (cache_dir / "old_sub").mkdir(parents=True)
            (crash_dir / "completed").mkdir(parents=True)

            # Create 4 files of 1 MiB each with distinct mtimes (oldest -> newest)
            f0 = cache_dir / "old_sub" / "a.o"
            f1 = cache_dir / "b.o"
            f2 = cache_dir / "c.o"
            f3 = cache_dir / "d.o"
            now = time.time()
            for idx, fp in enumerate((f0, f1, f2, f3)):
                fp.write_bytes(b"X" * (1024 * 1024))
                os.utime(fp, (now - 1000 + idx * 100, now - 1000 + idx * 100))
            dmp = crash_dir / "completed" / "crash.dmp"
            dmp.write_bytes(b"D" * 8192)

            # Dry run with ~2.5 MiB cap must NOT delete anything
            cap_gb = (2.5 * 1024 * 1024) / (1024 ** 3)
            dry = flint_cli.prune_mojo_cache(
                root=base,
                max_gb=cap_gb,
                target_ratio=0.75,
                dry_run=True,
                cache_dir_override=cache_dir,
                crashdb_dir_override=crash_dir,
            )
            self.assertTrue(dry["pruned"])
            self.assertEqual(dry["removed_files"], 3)
            self.assertEqual(dry["crashdb_removed_files"], 1)
            self.assertTrue(f0.is_file() and dmp.is_file())

            # Real LRU prune must remove oldest (f0, f1, f2), keep newest (f3), and clear crashdb
            real = flint_cli.prune_mojo_cache(
                root=base,
                max_gb=cap_gb,
                target_ratio=0.75,
                dry_run=False,
                cache_dir_override=cache_dir,
                crashdb_dir_override=crash_dir,
            )
            self.assertTrue(real["pruned"])
            self.assertEqual(real["removed_files"], 3)
            self.assertFalse(f0.exists() or f1.exists() or f2.exists())
            self.assertTrue(f3.is_file(), "Newest cached object must survive LRU prune")
            self.assertFalse(dmp.exists(), "Crash dump must be removed")

            # Stale /tmp cleanup only removes old flint-* entries, leaving fresh and non-flint untouched
            mock_tmp = base / "mock_tmp"
            mock_tmp.mkdir()
            old_flint = mock_tmp / "flint-old-job"
            old_flint.mkdir()
            (old_flint / "x.bin").write_bytes(b"1234")
            os.utime(old_flint, (now - 48 * 3600, now - 48 * 3600))
            fresh_flint = mock_tmp / "flint-fresh-job"
            fresh_flint.mkdir()
            other_dir = mock_tmp / "other-old-job"
            other_dir.mkdir()
            os.utime(other_dir, (now - 48 * 3600, now - 48 * 3600))

            tmp_res = flint_cli.clean_stale_tmp(max_age_hours=24.0, dry_run=False, tmp_root=mock_tmp)
            self.assertEqual(tmp_res["removed_count"], 1)
            self.assertFalse(old_flint.exists())
            self.assertTrue(fresh_flint.is_dir())
            self.assertTrue(other_dir.is_dir())

        # Doctor disk_and_cache check & flint.sh clean --cache/--prune-cache/--tmp --dry-run
        doc = flint_cli.run_doctor(ROOT, include_fixes=True)
        self.assertIn("disk_and_cache", doc["checks"])
        self.assertIn("disk_and_cache", doc["fixes"])
        for flags in (["--cache", "--dry-run"], ["--prune-cache", "16", "--dry-run"], ["--tmp", "--dry-run"]):
            res = subprocess.run(
                ["bash", str(TOOLS / "flint.sh"), "clean", *flags],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_honest_ci_no_self_flip_and_opt_tag_excludes_build_stamp(self):
        # 1. No self-referential FLIP fallback in ci.sh or qualify_graphics.sh
        ci_text = (TOOLS / "ci.sh").read_text(encoding="utf-8")
        self.assertNotIn("flint_spark.png tests/golden/shots/flint_spark.png", ci_text)
        qual_text = (TOOLS / "qualify_graphics.sh").read_text(encoding="utf-8")
        self.assertNotIn('ref_img="$cand"', qual_text)

        # 2. compute_opt_tag excludes build_stamp.mojo by default and defaults mojopkg + gc-sections to 1
        flint_sh_text = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        self.assertIn('FLINT_STAMP_IN_OPT_TAG:-0', flint_sh_text)
        self.assertIn('build/pkgs/flint/', flint_sh_text)
        self.assertIn('FLINT_USE_MOJOPKG:-1', flint_sh_text)
        self.assertIn('FLINT_GC_SECTIONS:-1', flint_sh_text)
        self.assertIn('linux|windows-wsl2|windows|macos', flint_sh_text)

        # 3. Cross-platform CI smoke jobs install Pixi/Mojo and refuse silent skip; pixi.toml has osx-arm64
        pixi_toml = (ROOT / "pixi.toml").read_text(encoding="utf-8")
        self.assertIn("osx-arm64", pixi_toml)
        ci_yml = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("runs-on: macos-15", ci_yml)
        self.assertIn("runs-on: windows-latest", ci_yml)
        self.assertNotIn("skipped Mojo compile step", ci_yml)
        self.assertIn("refusing silent skip", ci_yml)

        # 4. ci.sh --pr-fast wires impacted_core_suites, gate_verify.mojo, real Lavapipe FLIP candidate rendering,
        #    validates pr_fast_spark.png, and removes the stale build/flint-studio `|| true` bypass
        self.assertIn("impacted_core_suites", ci_text)
        self.assertIn("impacted_studio_suites", ci_text)
        self.assertIn("gate_verify.mojo", ci_text)
        self.assertIn("pr_fast_spark.png", ci_text)
        self.assertNotIn("build studio > \"$LOG_DIR/build_flint_studio.log\" 2>&1 || true", ci_text)

        # 5. flint.sh exits non-zero on unknown subcommands and gates formframe + direct3d_v3 cutover suites
        self.assertIn("test_flint_v5_formframe_pipeline", flint_sh_text)
        self.assertIn("test_flint_v5_direct3d_v3", flint_sh_text)
        unk = subprocess.run(
            ["bash", str(TOOLS / "flint.sh"), "definitely-not-a-real-subcommand"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(unk.returncode, 0, "Unknown flint.sh subcommand MUST exit non-zero")

        # 6. macos-smoke & windows-smoke compile real engine modules (minimal_spark + JobPool + AudioServer)
        self.assertIn("examples/minimal_spark/main.mojo", ci_yml)
        self.assertIn("JobPool", ci_yml)
        self.assertIn("AudioServer", ci_yml)

        # 7. flint_cli._is_binary_fresh uses content-SHA256 `.deps.sha256` manifests instead of naive mtime
        with tempfile.TemporaryDirectory(prefix="flint-cli-sha-fresh-") as td:
            base = Path(td)
            (base / "src" / "flint").mkdir(parents=True)
            (base / "tests").mkdir(parents=True)
            dep = base / "src" / "flint" / "dep_mod.mojo"
            dep.write_text("comptime X: Int = 1\n", encoding="utf-8")
            entry = base / "tests" / "entry.mojo"
            entry.write_text("from flint.dep_mod import X\ndef main():\n    _ = X\n", encoding="utf-8")
            out_bin = base / "entry_bin"
            out_bin.write_bytes(b"ELF")
            os.chmod(out_bin, 0o755)
            env = os.environ.copy()
            Path(f"{out_bin}.opt").write_text(flint_cli._compute_opt_tag("-O1", env, base) + "\n", encoding="utf-8")
            flint_import_graph.write_hash_manifest(entry, out_bin, [base / "src", base / "tests"], root=base)
            now = time.time()
            # Bump source mtimes far ahead of binary without changing content -> SHA-256 manifest keeps it fresh!
            os.utime(out_bin, (now - 50, now - 50))
            os.utime(dep, (now + 50, now + 50))
            os.utime(entry, (now + 50, now + 50))
            self.assertTrue(
                flint_cli._is_binary_fresh(entry, out_bin, "-O1", env, now + 50, now + 50, False, base),
                "flint_cli._is_binary_fresh must trust .deps.sha256 over newer mtime with identical content",
            )
            # Mutate content with an OLD mtime -> SHA-256 manifest MUST invalidate!
            dep.write_text("comptime X: Int = 2\n", encoding="utf-8")
            os.utime(dep, (now - 500, now - 500))
            self.assertFalse(
                flint_cli._is_binary_fresh(entry, out_bin, "-O1", env, now - 500, now - 500, False, base),
                "flint_cli._is_binary_fresh must invalidate on content change even with older mtime",
            )

    def test_unified_command_registry_and_transitive_flint_pkg(self):
        import flint_pkg

        # Single-source-of-truth COMMAND_REGISTRY drives both CLI_SUBCOMMANDS and DELEGATED_FLINT_SH_COMMANDS
        reg_names = {entry["name"] for entry in flint_cli.COMMAND_REGISTRY}
        self.assertEqual(set(flint_cli.CLI_SUBCOMMANDS) | set(flint_cli.DELEGATED_FLINT_SH_COMMANDS), reg_names)
        for required_cmd in ("play-cinderfall", "render-sequence", "art-review-worker", "new", "publish", "ci-plan"):
            self.assertIn(required_cmd, reg_names)

        help_json = json.loads(flint_cli.render_unified_help("json"))
        self.assertEqual(len(help_json["commands"]), len(flint_cli.COMMAND_REGISTRY))
        sh_help = subprocess.run(
            ["bash", str(TOOLS / "flint.sh"), "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sh_help.returncode, 0, sh_help.stderr)
        self.assertIn("Unified COMMAND_REGISTRY", sh_help.stdout)
        self.assertIn("play-cinderfall", sh_help.stdout)

        # Transitive [dependencies] resolution & cycle detection in tools/flint_pkg.py
        with tempfile.TemporaryDirectory(prefix="flint-pkg-trans-") as td:
            base = Path(td)
            leaf_dir = base / "leaf_kit"
            mid_dir = base / "mid_kit"
            proj_dir = base / "game_proj"
            leaf_dir.mkdir()
            mid_dir.mkdir()
            proj_dir.mkdir()

            (leaf_dir / "flint-pkg.toml").write_text(
                '[package]\nname = "leaf_kit"\nversion = "1.2.0"\nzero_c_deps = true\n[dependencies]\n',
                encoding="utf-8",
            )
            (leaf_dir / "__init__.mojo").write_text("comptime LEAF_VAL: Int = 42\n", encoding="utf-8")

            (mid_dir / "flint-pkg.toml").write_text(
                '[package]\nname = "mid_kit"\nversion = "0.5.0"\nzero_c_deps = true\n'
                f'[dependencies]\nleaf_kit = "path:{leaf_dir}"\n',
                encoding="utf-8",
            )
            (mid_dir / "__init__.mojo").write_text("comptime MID_VAL: Int = 7\n", encoding="utf-8")

            res = flint_pkg.pkg_add(proj_dir, f"path:{mid_dir}")
            self.assertTrue(res["ok"])
            self.assertIn("leaf_kit", res["transitive_dependencies"])
            lock = flint_pkg.parse_lockfile(proj_dir / flint_pkg.LOCKFILE_NAME)
            locked_names = {p["name"] for p in lock["packages"]}
            self.assertEqual(locked_names, {"mid_kit", "leaf_kit"})
            self.assertTrue(flint_pkg.semver_satisfies("1.2.3", ">=1.2.0"))
            self.assertFalse(flint_pkg.semver_satisfies("1.1.9", "^1.2.0"))

            # pkg_update() refreshes transitive dependencies & register_installed_kit_plugins() emits Mojo hook
            (leaf_dir / "__init__.mojo").write_text("comptime LEAF_VAL: Int = 99\n", encoding="utf-8")
            up = flint_pkg.pkg_update(proj_dir, "mid_kit")
            self.assertTrue(up["ok"])
            self.assertIn("mid_kit", up["updated"])
            reg = flint_pkg.register_installed_kit_plugins(proj_dir)
            self.assertTrue(reg["ok"])
            self.assertGreaterEqual(reg["plugin_count"], 2)
            reg_src = Path(reg["registry_mojo"]).read_text(encoding="utf-8")
            self.assertIn("def register_installed_kit_plugins(", reg_src)
            self.assertIn("mid_kit", reg_src)
            self.assertIn("leaf_kit", reg_src)

    def test_scaffolded_templates_compile_and_smoke_run(self):
        mojo_bin, mojo_env = flint_cli._resolve_mojo_env(ROOT)
        if not mojo_bin:
            self.skipTest("Mojo toolchain not installed in this environment")

        with tempfile.TemporaryDirectory(prefix="flint-tmpl-compile-") as td:
            base = Path(td)
            # 1. Scaffold, compile (-O1 --Werror), and execute `plugin-kit` via `flint test`
            kit_proj = base / "smoke_plugin_kit"
            flint_cli.scaffold_project(kit_proj, template="plugin-kit", sdk_root=ROOT)
            kit_res = subprocess.run(
                [sys.executable, str(TOOLS / "flint_cli.py"), "test", "--project", str(kit_proj), "--json"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(kit_res.returncode, 0, f"plugin-kit `flint test` failed:\n{kit_res.stdout}\n{kit_res.stderr}")
            kit_data = json.loads(kit_res.stdout)
            self.assertTrue(kit_data["ok"])
            self.assertGreaterEqual(len(kit_data["results"]), 1)
            self.assertEqual(kit_data["results"][0]["status"], "passed")

            # 2. Scaffold, compile (-O1 --Werror), and run `multiplayer-sandbox` smoke
            mp_proj = base / "smoke_mp"
            flint_cli.scaffold_project(mp_proj, template="multiplayer-sandbox", sdk_root=ROOT)
            mp_env = os.environ.copy()
            mp_env["FLINT_HEADLESS"] = "1"
            mp_res = subprocess.run(
                [sys.executable, str(TOOLS / "flint_cli.py"), "run", "--fast", "--project", str(mp_proj), "--", "--headless-smoke"],
                cwd=str(ROOT),
                env=mp_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(mp_res.returncode, 0, f"multiplayer-sandbox compile+smoke failed:\n{mp_res.stdout}\n{mp_res.stderr}")

            # 3 & 4. Scaffold and compile-smoke (-O1 --Werror) `sketch` and `web-interactive` templates
            for tmpl in ("sketch", "web-interactive"):
                tproj = base / f"smoke_{tmpl.replace('-', '_')}"
                flint_cli.scaffold_project(tproj, template=tmpl, sdk_root=ROOT)
                entry = tproj / "main.mojo"
                self.assertTrue(entry.is_file(), f"Missing main.mojo in {tmpl}")
                out_bin = tproj / "build" / f"smoke_{tmpl}"
                out_bin.parent.mkdir(parents=True, exist_ok=True)
                cres = subprocess.run(
                    [
                        mojo_bin, "build", str(entry),
                        "-I", str(ROOT / "src"),
                        "-I", str(tproj),
                        "-O1", "--fp-mode", "contract=off", "--Werror",
                        "-o", str(out_bin),
                    ],
                    cwd=str(ROOT),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(cres.returncode, 0, f"{tmpl} compile-smoke failed:\n{cres.stdout}\n{cres.stderr}")
                self.assertTrue(out_bin.is_file())

            # 5. Scaffold, compile (-O1 --Werror), and run `studio-game` headless smoke
            studio_proj = base / "smoke_studio_game"
            flint_cli.scaffold_project(studio_proj, template="studio-game", sdk_root=ROOT)
            sg_res = subprocess.run(
                [sys.executable, str(TOOLS / "flint_cli.py"), "run", "--fast", "--project", str(studio_proj), "--", "--headless-smoke"],
                cwd=str(ROOT),
                env=dict(mp_env, XDG_STATE_HOME=str(base / "studio-state")),
                capture_output=True,
                text=True,
                check=False,
            )
            if sg_res.returncode:
                diagnostics = sg_res.stdout + "\n" + sg_res.stderr
                for report in (base / "studio-state").glob("*/crashes/*/crash.txt"):
                    trace = subprocess.run(
                        [sys.executable, str(TOOLS / "flint_cli.py"), "crash", "symbolize",
                         str(report), "--binary", str(studio_proj / "build/smoke-studio-game")],
                        capture_output=True, text=True, check=False,
                    )
                    diagnostics += "\n" + trace.stdout + trace.stderr
                self.fail(f"studio-game compile+smoke failed ({sg_res.returncode}):\n{diagnostics}")

    def test_v10_unified_multi_os_shipping_incremental_engine_so_and_ci_parity(self):
        # 1. `engine-so` registered in COMMAND_REGISTRY & delegated to tools/flint.sh
        self.assertIn("engine-so", flint_cli.DELEGATED_FLINT_SH_COMMANDS)
        flint_sh_src = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        self.assertIn("cmd_engine_so()", flint_sh_src)
        self.assertIn("engine-so) cmd_engine_so", flint_sh_src)
        self.assertIn(".note.flint.stamp", flint_sh_src)

        # 2. Windows & macOS publish_project reuse `_stage_native_release_payload` & stage assets + flint.toml
        with tempfile.TemporaryDirectory(prefix="flint_v10_pub_") as tmp:
            proj = Path(tmp) / "multi_os_game"
            (proj / "src").mkdir(parents=True)
            (proj / "assets").mkdir(parents=True)
            (proj / "build" / "macos").mkdir(parents=True)
            (proj / "src" / "main.mojo").write_text("def main():\n    pass\n", encoding="utf-8")
            (proj / "flint.toml").write_text('[project]\nname = "MultiOS"\nentry = "src/main.mojo"\n', encoding="utf-8")
            (proj / "assets" / "level.txt").write_text("hello", encoding="utf-8")
            (proj / "build" / "multios.exe").write_bytes(b"MZ" + b"\x00" * 126)
            (proj / "build" / "macos" / "multios").write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 124)

            win_res = flint_cli.publish_project(
                "windows", project_dir=proj, out_dir=Path(tmp) / "out_win", dry_run=False
            )
            self.assertTrue(win_res["manifest"]["binary_staged"])
            self.assertTrue(win_res["manifest"]["assets_staged"])
            self.assertTrue((Path(tmp) / "out_win" / "assets" / "level.txt").is_file())
            self.assertTrue((Path(tmp) / "out_win" / "flint.toml").is_file())

            mac_res = flint_cli.publish_project(
                "macos", project_dir=proj, out_dir=Path(tmp) / "out_mac", dry_run=False
            )
            self.assertTrue(mac_res["manifest"]["binary_staged"])
            self.assertTrue(mac_res["manifest"]["assets_staged"])
            app_bundle = Path(mac_res["manifest"]["app_bundle"])
            self.assertTrue((app_bundle / "Contents" / "Resources" / "assets" / "level.txt").is_file())
            self.assertTrue((app_bundle / "Contents" / "Resources" / "flint.toml").is_file())

        # 3. `tools/ci.sh` --pr-fast bootstraps pkg-cache and passes explicit impacted-labs CSV
        ci_sh_src = (TOOLS / "ci.sh").read_text(encoding="utf-8")
        self.assertIn("flint.sh\" pkg-cache", ci_sh_src)
        self.assertIn("FLINT_IMPACTED_LABS=\"$_plan_labs_csv\"", ci_sh_src)

        # 4. `.github/workflows/ci.yml` Windows WASAPI/winmm/Studio + macOS hard !vk_ok & Studio + artifact uploads
        ci_yml_src = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("Win32WasapiSink", ci_yml_src)
        self.assertIn("build/flint-studio-win.exe", ci_yml_src)
        self.assertIn("windows-smoke-artifacts", ci_yml_src)
        self.assertIn("build/flint-studio-macos", ci_yml_src)
        self.assertIn("macos-smoke-artifacts", ci_yml_src)
        self.assertIn("raise Error(\"[macOS Live Smoke] ERROR: MoltenVK Vulkan device unavailable:", ci_yml_src)

        # 5. `tools/sketch_runtime.js` exposes `flint_speech_speak` & `flint_speech_cancel`
        js_src = (TOOLS / "sketch_runtime.js").read_text(encoding="utf-8")
        self.assertIn("flint_speech_speak", js_src)
        self.assertIn("flint_speech_cancel", js_src)
        self.assertIn("window.speechSynthesis", js_src)

    def test_cpu_shards_partition_all_suites(self):
        def suites(index="", count=""):
            result = subprocess.run(
                ["bash", "tools/ci.sh", "--no-studio", "--list"],
                cwd=ROOT, text=True, capture_output=True, check=True,
                env={**os.environ, "FLINT_CPU_SHARD": index, "FLINT_CPU_SHARDS": count},
            )
            cpu = result.stdout.split("Studio suites (headless, -O1):")[0]
            return [line.strip() for line in cpu.splitlines() if line.startswith("  ")]

        full = suites()
        groups = [suites(str(i), "7") for i in range(7)]
        self.assertTrue(all(groups))
        self.assertCountEqual(full, [name for group in groups for name in group])
        self.assertIn("tests/test_flint_v6_wasm_jit.mojo", groups[0])
        self.assertTrue(any(name.startswith("unit_vulkan ") for name in groups[0]))
        self.assertTrue(any(name.startswith("e2e ") for name in groups[0]))
        v5 = [str(path.relative_to(ROOT)) for path in (ROOT / "tests").glob("test_flint_v5_*.mojo")]
        self.assertCountEqual(v5, [name for group in groups[1:] for name in group])
        for index, count in [("7", "7"), ("-1", "7"), ("0", "1"), ("x", "2"), ("0", ""), ("", "7")]:
            with self.subTest(index=index, count=count), self.assertRaises(subprocess.CalledProcessError):
                suites(index, count)

    def test_studio_shards_partition_the_full_suite(self):
        def suites(**env):
            result = subprocess.run(
                ["bash", "tools/ci.sh", "--list"], cwd=ROOT, text=True,
                env={**os.environ, "FLINT_STUDIO_SHARD": "", "FLINT_STUDIO_SHARDS": "", **env},
                capture_output=True, check=True,
            )
            return result.stdout.split("Studio suites (headless, -O1):\n")[1].splitlines()

        full = suites()
        for count in (3, 5):
            with self.subTest(count=count):
                groups = [
                    suites(FLINT_STUDIO_SHARD=str(i), FLINT_STUDIO_SHARDS=str(count))
                    for i in range(count)
                ]
                self.assertTrue(all(groups))
                self.assertCountEqual(full, [line for group in groups for line in group])
                self.assertEqual(sum("studio_profile_compare" in line for line in groups[0]), 1)
        for shard, count in [("3", "3"), ("-1", "3"), ("0", "0"), ("x", "2"), ("0", ""), ("", "3")]:
            with self.subTest(shard=shard, count=count), self.assertRaises(subprocess.CalledProcessError):
                suites(FLINT_STUDIO_SHARD=shard, FLINT_STUDIO_SHARDS=count)

    def test_v11b_fail_closed_impacted_labs_engine_so_crash_dxf_macos_release(self):
        # 1. Fail-closed PR CI `--impacted-labs` in gate_verify.mojo & Lavapipe render lab in ci.sh
        gv_src = (TOOLS / "gate_verify.mojo").read_text(encoding="utf-8")
        self.assertIn("FLINT_IMPACTED_LABS", gv_src)
        self.assertIn("_parse_impacted_lab_tokens", gv_src)
        self.assertIn("checked == 0 perf metrics", gv_src)
        ci_sh_src = (TOOLS / "ci.sh").read_text(encoding="utf-8")
        self.assertIn('if [[ "$_lname" == "render" ]]', ci_sh_src)
        self.assertIn('bash tools/flint.sh lab "$_lname"', ci_sh_src)
        self.assertIn("VK_ICD_FILENAMES", ci_sh_src)

        # 2. Real C-ABI `libflint_engine.so` exports & strict `pkg-cache --verify` in tools/flint.sh
        flint_sh_src = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        for sym in (
            "flint_engine_abi_version",
            "flint_engine_build_stamp",
            "flint_engine_ecs_world_new",
            "flint_engine_ecs_world_free",
            "flint_engine_math_quat_mul",
            "flint_engine_log_info",
        ):
            self.assertIn(sym, flint_sh_src, f"Missing C-ABI export {sym} in tools/flint.sh")
        self.assertIn("refusing silent source-mode fallback", flint_sh_src)

        # 3. `flint crash symbolize` registered & functional against an ELF binary + crash log
        self.assertIn("crash", flint_cli.CLI_SUBCOMMANDS)
        with tempfile.TemporaryDirectory(prefix="flint_v11b_crash_") as tmp:
            crash_log = Path(tmp) / "crash.txt"
            target_bin = Path(sys.executable).resolve()
            crash_log.write_text(
                f"executable: {target_bin}\n"
                "  pc 0x401000\n"
                "  #0 0x401020\n",
                encoding="utf-8",
            )
            cres = subprocess.run(
                [sys.executable, str(TOOLS / "flint_cli.py"), "crash", "symbolize", str(crash_log), "--binary", str(target_bin), "--json"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cres.returncode, 0, f"flint crash symbolize failed:\n{cres.stdout}\n{cres.stderr}")
            data = json.loads(cres.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(len(data["frames"]), 2)

        # 4. DXF HLR dep registration includes cad_kit.mojo, dxf.mojo, dxf_html.mojo
        cli_src = (TOOLS / "flint_cli.py").read_text(encoding="utf-8")
        dxf_idx = cli_src.index("def _cmd_dxf(")
        dxf_block = cli_src[dxf_idx : dxf_idx + 900]
        self.assertIn("cad_kit.mojo", dxf_block)
        self.assertIn("dxf.mojo", dxf_block)
        self.assertIn("dxf_html.mojo", dxf_block)

        # 5. Recursive macOS `@rpath` / `@loader_path` dylib resolver unit test
        with tempfile.TemporaryDirectory(prefix="flint_v11b_rpath_") as tmp:
            root_d = Path(tmp)
            exe_dir = root_d / "MacOS"
            lib_dir = root_d / "Frameworks"
            sub_dir = lib_dir / "nested"
            exe_dir.mkdir(parents=True)
            sub_dir.mkdir(parents=True)
            lib_a = lib_dir / "libA.dylib"
            lib_b = sub_dir / "libB.dylib"
            lib_a.write_bytes(b"A")
            lib_b.write_bytes(b"B")
            otool_l_sample = (
                "Load command 12\n"
                "          cmd LC_RPATH\n"
                "      cmdsize 40\n"
                "         path @executable_path/../Frameworks (offset 12)\n"
            )
            rpaths = flint_cli._extract_macho_rpaths(otool_l_sample)
            self.assertEqual(rpaths, ["@executable_path/../Frameworks"])
            self.assertEqual(
                flint_cli._resolve_macos_dylib_path("@rpath/libA.dylib", exe_dir, exe_dir, rpaths),
                lib_a.resolve(),
            )
            self.assertEqual(
                flint_cli._resolve_macos_dylib_path("@loader_path/nested/libB.dylib", lib_dir, exe_dir, rpaths),
                lib_b.resolve(),
            )

        # 6. Multi-OS shipping: install.sh Darwin darwin-arm64 dry-run, release.yml macOS/Windows jobs, ci.yml sc_ok + Studio smoke
        inst_res = subprocess.run(
            ["bash", str(TOOLS / "install.sh"), "--from-release", "v5.1.0", "--dry-run"],
            cwd=str(ROOT),
            env={**os.environ, "FLINT_INSTALL_OS_OVERRIDE": "Darwin", "FLINT_INSTALL_ARCH_OVERRIDE": "arm64"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(inst_res.returncode, 0, inst_res.stderr)
        self.assertIn("flint-sdk-5.1.0-darwin-arm64.tar.gz", inst_res.stdout)

        rel_yml = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertIn("build-sdk-macos:", rel_yml)
        self.assertIn("darwin-arm64", rel_yml)
        self.assertIn("build-sdk-windows:", rel_yml)
        self.assertIn("windows-x86_64", rel_yml)

        ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("FLINT_HEADLESS=1 ./build/flint-studio-macos --headless-smoke", ci_yml)
        self.assertIn("if not cw_init:", ci_yml)
        self.assertIn("if not sc_ok:", ci_yml)
        self.assertIn("quantum_frames=256", ci_yml)

    def test_v12b_engine_so_dlopen_pkg_cache_sha256_multi_os_shipping_and_cli(self):
        import ctypes
        from unittest import mock

        # 1. `libflint_engine.so` build + ctypes dlopen (`flint_engine_abi_version`, `flint_engine_build_stamp`) + size cap
        flint_sh_src = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        self.assertIn("_flint_write_engine_so_shim", flint_sh_src)
        self.assertIn("_flint_verify_engine_so_dlopen", flint_sh_src)
        self.assertIn("FLINT_ENGINE_SO", flint_sh_src)
        self.assertIn("--link-engine", flint_sh_src)
        self.assertIn("source_sha256", flint_sh_src)
        self.assertIn("SHA-256 mismatch", flint_sh_src)

        try:
            _mojo_bin, mojo_env = flint_cli._resolve_mojo_env(ROOT)
            has_mojo = True
        except FileNotFoundError:
            mojo_env = os.environ.copy()
            has_mojo = False

        if has_mojo:
            with tempfile.TemporaryDirectory(prefix="flint_v12b_engine_so_") as tmp:
                so_path = Path(tmp) / "libflint_engine.so"
                eres = subprocess.run(
                    ["bash", str(TOOLS / "flint.sh"), "engine-so", "--fast", "--verify", "--out", str(so_path)],
                    cwd=str(ROOT),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(eres.returncode, 0, f"engine-so --verify failed:\n{eres.stdout}\n{eres.stderr}")
                self.assertTrue(so_path.is_file())
                # Size cap: thin C-ABI engine core library must stay well under 64 MiB
                self.assertLess(so_path.stat().st_size, 64 * 1024 * 1024)
                lib = ctypes.CDLL(str(so_path))
                lib.flint_engine_abi_version.restype = ctypes.c_int32
                abi = int(lib.flint_engine_abi_version())
                self.assertGreaterEqual(abi, 11)
                lib.flint_engine_build_stamp.argtypes = [ctypes.c_void_p, ctypes.c_int32]
                lib.flint_engine_build_stamp.restype = ctypes.c_int32
                buf = ctypes.create_string_buffer(256)
                slen = int(lib.flint_engine_build_stamp(ctypes.addressof(buf), 256))
                self.assertGreater(slen, 0)
                self.assertGreater(len(buf.raw[:slen].decode("utf-8", "replace").strip()), 0)
                self.assertTrue((ROOT / "build" / ".flint_engine_shim" / "flint_engine_shim.mojo").is_file())

        # 2. Build labs in parallel, then time them in isolation.
        ci_sh_src = (TOOLS / "ci.sh").read_text(encoding="utf-8")
        self.assertIn("FLINT_CI_JOBS", ci_sh_src)
        self.assertIn("_lab_pids", ci_sh_src)
        self.assertLess(ci_sh_src.index('wait "$_lpid"'), ci_sh_src.index('bash tools/flint.sh lab "$_lname"'))
        self.assertIn("wait -n", ci_sh_src)
        self.assertIn("FAIL lab_${_lname}", ci_sh_src)

        # 3. Windows `tools/install.ps1` SHA-256 verification + %LOCALAPPDATA%\flint\bin PATH installer
        ps1_path = TOOLS / "install.ps1"
        self.assertTrue(ps1_path.is_file(), "tools/install.ps1 must exist")
        ps1_src = ps1_path.read_text(encoding="utf-8")
        self.assertIn("Get-FileHash", ps1_src)
        self.assertIn("-Algorithm SHA256", ps1_src)
        self.assertIn("LOCALAPPDATA", ps1_src)
        self.assertIn("SetEnvironmentVariable", ps1_src)
        self.assertIn("flint-sdk-$ver-windows-x86_64.zip", ps1_src)
        self.assertIn("SHA256SUMS.txt", ps1_src)
        self.assertIn("Refusing unverified install", ps1_src)

        # 4. Recursive PE import BFS in `_bundle_windows_dlls()`
        with tempfile.TemporaryDirectory(prefix="flint_v12b_pe_bfs_") as tmp:
            troot = Path(tmp)
            bin_d = troot / "bin"
            dep_d = troot / "deps"
            lib_d = troot / "out_lib"
            bin_d.mkdir()
            dep_d.mkdir()
            exe_p = bin_d / "app.exe"
            mid_p = dep_d / "mid_engine.dll"
            leaf_p = dep_d / "leaf_codec.dll"
            sys_p = dep_d / "KERNEL32.dll"
            for p in (exe_p, mid_p, leaf_p, sys_p):
                p.write_bytes(b"MZ" + b"\x00" * 64)

            fake_graph = {
                exe_p.resolve(): ["mid_engine.dll", "KERNEL32.dll", "api-ms-win-crt-runtime-l1-1-0.dll"],
                mid_p.resolve(): ["leaf_codec.dll", "ntdll.dll"],
                leaf_p.resolve(): ["mid_engine.dll"],  # cycle check
            }
            with mock.patch.object(
                flint_cli,
                "_list_pe_imported_dlls",
                side_effect=lambda p: fake_graph.get(Path(p).resolve(), []),
            ):
                bundled = flint_cli._bundle_windows_dlls(exe_p, lib_d, search_dirs=[dep_d])
            self.assertEqual(bundled, ["mid_engine.dll", "leaf_codec.dll"])
            self.assertTrue((lib_d / "mid_engine.dll").is_file())
            self.assertTrue((lib_d / "leaf_codec.dll").is_file())
            self.assertFalse((lib_d / "KERNEL32.dll").exists())

        # 5. `osx-arm64` pixi scaffold + `FLINT_MOJO_BIN`/`mojo.exe` lookup
        common_files = flint_cli._common_project_files("demo_app", "studio-game")
        self.assertIn("osx-arm64", common_files["pixi.toml"])
        with tempfile.TemporaryDirectory(prefix="flint_v12b_mojo_env_") as tmp:
            fake_bin_dir = Path(tmp) / "bin"
            fake_lib_dir = Path(tmp) / "lib"
            fake_bin_dir.mkdir()
            fake_lib_dir.mkdir()
            fake_mojo_exe = fake_bin_dir / "mojo.exe"
            fake_mojo_exe.write_bytes(b"MZ")
            os.chmod(fake_mojo_exe, 0o755)
            with mock.patch.dict(os.environ, {"FLINT_MOJO_BIN": str(fake_mojo_exe)}, clear=False):
                resolved_bin, resolved_env = flint_cli._resolve_mojo_env(Path(tmp))
            self.assertEqual(Path(resolved_bin).resolve(), fake_mojo_exe.resolve())
            self.assertEqual(Path(resolved_env["FLINT_MOJO_BIN"]).resolve(), fake_mojo_exe.resolve())

        # 6. `gameplay.dll`/`gameplay.dylib` staging & fail-closed real signing hooks (retiring silent ad-hoc `-`)
        with tempfile.TemporaryDirectory(prefix="flint_v12b_ship_") as tmp:
            proj = Path(tmp) / "ship_demo"
            (proj / "build").mkdir(parents=True)
            (proj / "assets").mkdir(parents=True)
            (proj / "assets" / "scene.txt").write_text("ok\n", encoding="utf-8")
            (proj / "flint.toml").write_text(
                '[project]\nname = "ship_demo"\nversion = "1.0.0"\n',
                encoding="utf-8",
            )
            (proj / "build" / "ship_demo.exe").write_bytes(b"MZ" + b"\x00" * 64)
            (proj / "build" / "gameplay.dll").write_bytes(b"MZ" + b"\x00" * 64)
            (proj / "build" / "macos").mkdir(parents=True)
            (proj / "build" / "macos" / "ship_demo").write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 64)
            (proj / "build" / "gameplay.dylib").write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 64)

            # Windows stages gameplay.dll (next to exe in bin/) and fails closed if FLINT_SIGN_RELEASE=1 without WINDOWS_SIGN_CERT
            with mock.patch.dict(os.environ, {"FLINT_SIGN_RELEASE": "0", "WINDOWS_SIGN_CERT": ""}, clear=False):
                wres = flint_cli.publish_project("windows", project_dir=proj, out_dir=Path(tmp) / "out_win", dry_run=False, root=ROOT)
            self.assertTrue(wres["manifest"]["gameplay_bundled"])
            self.assertTrue((Path(wres["out_dir"]) / "bin" / "gameplay.dll").is_file())
            with mock.patch.dict(os.environ, {"FLINT_SIGN_RELEASE": "1", "WINDOWS_SIGN_CERT": ""}, clear=False):
                with self.assertRaises(RuntimeError):
                    flint_cli.publish_project("windows", project_dir=proj, out_dir=Path(tmp) / "out_win_fail", dry_run=False, root=ROOT)

            # macOS stages gameplay.dylib, avoids silent `--sign -`, fails closed if FLINT_SIGN_RELEASE=1 without identity,
            # and emits Developer ID + notarytool commands when APPLE_SIGNING_IDENTITY + APPLE_NOTARY_PROFILE are set
            with mock.patch.dict(
                os.environ,
                {
                    "FLINT_SIGN_RELEASE": "0",
                    "APPLE_SIGNING_IDENTITY": "",
                    "APPLE_NOTARY_PROFILE": "",
                    "FLINT_ALLOW_ADHOC_SIGN": "",
                },
                clear=False,
            ):
                mres = flint_cli.publish_project("macos", project_dir=proj, out_dir=Path(tmp) / "out_mac", dry_run=False, root=ROOT)
            self.assertTrue(mres["manifest"]["gameplay_bundled"])
            app_bundle = Path(mres["manifest"]["app_bundle"])
            self.assertTrue((app_bundle / "Contents" / "Frameworks" / "gameplay.dylib").is_file())
            sign_cmds = [c for c in mres["manifest"]["commands"] if c and c[0] == "codesign"]
            self.assertTrue(sign_cmds)
            self.assertNotIn("-", sign_cmds[0])
            with mock.patch.dict(
                os.environ,
                {"FLINT_SIGN_RELEASE": "1", "APPLE_SIGNING_IDENTITY": "", "FLINT_ALLOW_ADHOC_SIGN": ""},
                clear=False,
            ):
                with self.assertRaises(RuntimeError):
                    flint_cli.publish_project("macos", project_dir=proj, out_dir=Path(tmp) / "out_mac_fail", dry_run=False, root=ROOT)
            with mock.patch.dict(
                os.environ,
                {
                    "FLINT_SIGN_RELEASE": "0",
                    "APPLE_SIGNING_IDENTITY": "Developer ID Application: Flint Test (TEAM12345)",
                    "APPLE_NOTARY_PROFILE": "flint-notary",
                },
                clear=False,
            ):
                mres_id = flint_cli.publish_project("macos", project_dir=proj, out_dir=Path(tmp) / "out_mac_id", dry_run=True, root=ROOT)
            self.assertTrue(mres_id["manifest"]["signing_identity_set"])
            self.assertTrue(mres_id["manifest"]["notarization_configured"])
            flat_cmds = [" ".join(c) for c in mres_id["manifest"]["commands"]]
            self.assertTrue(any("Developer ID Application: Flint Test" in s for s in flat_cmds))
            self.assertTrue(any("xcrun notarytool submit" in s for s in flat_cmds))
            self.assertTrue(any("xcrun stapler staple" in s for s in flat_cmds))

        # 7. CLI `flint unrender`, `flint dxf ortho`, `flint fuzz` 9 targets, `qualify_graphics.sh` HDR-FLIP/certify, CI/Release workflows
        self.assertIn("unrender", flint_cli.CLI_SUBCOMMANDS)
        ures = subprocess.run(
            [sys.executable, str(TOOLS / "flint_cli.py"), "unrender", "fit", "--dry-run", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ures.returncode, 0, ures.stderr)
        udata = json.loads(ures.stdout)
        self.assertTrue(udata["ok"])
        self.assertEqual(udata["module"], "flint.render.unrender_fit")

        dxf_help = subprocess.run(
            [sys.executable, str(TOOLS / "flint_cli.py"), "dxf", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dxf_help.returncode, 0, dxf_help.stderr)
        self.assertIn("ortho", dxf_help.stdout)

        for tgt in ("exr", "glb", "usd"):
            fres = subprocess.run(
                [sys.executable, str(TOOLS / "flint_cli.py"), "fuzz", "--target", tgt, "--dry-run", "--json"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fres.returncode, 0, f"flint fuzz --target {tgt} dry-run failed: {fres.stderr}")

        qual_src = (TOOLS / "qualify_graphics.sh").read_text(encoding="utf-8")
        self.assertIn("hdr_flip_error", qual_src)
        self.assertIn("certify_asset", qual_src)
        self.assertIn("--verify-hdr", qual_src)
        self.assertIn("--certify-asset", qual_src)

        ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("./build/flint-studio-win.exe --headless-smoke", ci_yml)
        self.assertIn('ww.initialize(320, 240, "Flint Win32 Smoke")', ci_yml)
        self.assertIn('os_mmap_file("pixi.toml"', ci_yml)

        rel_yml = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertIn("APPLE_SIGNING_IDENTITY", rel_yml)
        self.assertIn("APPLE_NOTARY_PROFILE", rel_yml)
        self.assertIn("WINDOWS_SIGN_CERT", rel_yml)
        self.assertIn("tools/install.ps1", rel_yml)

    def test_v13b_unrender_tool_strict_pkg_cache_live_engine_shim_and_trust_policy(self):
        # 1. Standalone tools/unrender_tool.mojo replaces _UNRENDER_RUNNER_MOJO and is wired into flint.sh gate
        tool_src = TOOLS / "unrender_tool.mojo"
        self.assertTrue(tool_src.is_file(), "tools/unrender_tool.mojo must exist")
        cli_src = (TOOLS / "flint_cli.py").read_text(encoding="utf-8")
        self.assertNotIn("_UNRENDER_RUNNER_MOJO", cli_src)
        self.assertIn("unrender_tool.mojo", cli_src)

        flint_sh_src = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        self.assertIn("tools/unrender_tool.mojo", flint_sh_src)
        self.assertIn("build/flint-unrender", flint_sh_src)

        for action in ("camera", "residuals", "walk-clearance", "fit", "certify"):
            ures = subprocess.run(
                [sys.executable, str(TOOLS / "flint_cli.py"), "unrender", action, "--dry-run", "--json"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ures.returncode, 0, f"flint unrender {action} --dry-run failed: {ures.stderr}")
            udata = json.loads(ures.stdout)
            self.assertTrue(udata["ok"])
            self.assertEqual(udata["action"], action)
            self.assertTrue(udata["tool_src"].endswith("tools/unrender_tool.mojo"))
            self.assertIn("--Werror", udata["build_cmd"])

        # 2. Fail-closed `pkg-cache --strict && pkg-cache --verify --strict` in tools/ci.sh --pr-fast (no silent fallback)
        ci_sh_src = (TOOLS / "ci.sh").read_text(encoding="utf-8")
        self.assertIn("pkg-cache --strict", ci_sh_src)
        self.assertIn("pkg-cache --verify --strict", ci_sh_src)
        self.assertNotIn("continuing in source mode", ci_sh_src)

        # 3. Complete FlintEngineShim C-ABI methods & cmd_gameplay_so linking against libflint_engine.so
        for method_sig in (
            "def abi_version(self)",
            "def build_stamp(self)",
            "def world_new(self)",
            "def world_free(self,",
            "def quat_mul(self,",
            "def log_info(self,",
        ):
            self.assertIn(method_sig, flint_sh_src, f"Missing FlintEngineShim method {method_sig} in tools/flint.sh")
        self.assertIn("--link-so", flint_sh_src)

        # 4. Unified HotReloadTrustPolicy via create_game_hot_reload_host + resolve_effective_plugin_pubkey
        #    + add_standard_plugin_roots installed in _STUDIO_GAME_MAIN_MOJO scaffold (#025, #108)
        with tempfile.TemporaryDirectory(prefix="flint_v13b_trust_") as tmp:
            proj = Path(tmp) / "trust_game"
            flint_cli.scaffold_project(proj, template="studio-game", sdk_root=ROOT)
            main_mojo = (proj / "src" / "main.mojo").read_text(encoding="utf-8")
            self.assertIn("create_game_hot_reload_host(app)", main_mojo)
            self.assertIn("resolve_effective_plugin_pubkey", main_mojo)
            self.assertNotIn('trust_policy.add_trusted_root(".")', main_mojo)
            self.assertIn("gameplay.trust_policy.add_standard_plugin_roots(trust_root)", main_mojo)

    def test_v14b_live_flint_engine_shim_mojo_guest_post_link_stamps_webgpu_and_pkg_cache(self):
        # 1. Zero compile-time `flint.core.build_stamp` imports in build_info.mojo & bench_suite.mojo (#027)
        bi_src = (ROOT / "src" / "flint" / "core" / "build_info.mojo").read_text(encoding="utf-8")
        bs_src = (ROOT / "src" / "flint" / "lab" / "bench_suite.mojo").read_text(encoding="utf-8")
        self.assertNotIn("flint.core.build_stamp", bi_src)
        self.assertNotIn("flint.core.build_stamp", bs_src)
        self.assertIn("FLINT_BUILD_STAMP", bi_src)
        self.assertIn("__flint_stamp", bi_src)
        self.assertIn(".flntstmp", bi_src)
        self.assertIn("read_elf_note_flint_stamp", bi_src)
        self.assertIn("read_macho_flint_stamp", bi_src)
        self.assertIn("read_pe_flint_stamp", bi_src)

        # 2. flint.sh defaults cmd_gameplay_so & cmd_sketch to link_engine=1, passes --link-so in cmd_sketch,
        #    and switches cmd_pkg_cache freshness from `find -newer` to `compute_layer_closure` SHA-256 (#027, #107)
        flint_sh_src = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        self.assertIn('link_engine="${FLINT_USE_ENGINE_SO:-1}"', flint_sh_src)
        self.assertIn("sketch_link_args+=(--link-so", flint_sh_src)
        self.assertIn("compute_layer_closure", flint_sh_src)
        pkg_cache_start = flint_sh_src.index("cmd_pkg_cache()")
        pkg_cache_end = flint_sh_src.index("write_build_stamp()")
        pkg_cache_body = flint_sh_src[pkg_cache_start:pkg_cache_end]
        self.assertNotIn("-newer", pkg_cache_body, "cmd_pkg_cache must not use mtime `find -newer` freshness checks")

        # 3. tools/ci.sh --pr-fast parallelizes impacted test suite builds across available cores (#107)
        ci_sh_src = (TOOLS / "ci.sh").read_text(encoding="utf-8")
        self.assertIn("_pr_build_jobs", ci_sh_src)
        self.assertIn("_pr_pids", ci_sh_src)

        # 4. WebGPU shader module validation & zero empty catch (_) {} swallowing WGSL errors (#033)
        for js_name in ("sketch_webgpu.js", "sketch_webgpu_compute.js"):
            js_src = (TOOLS / js_name).read_text(encoding="utf-8")
            self.assertIn('pushErrorScope("validation")', js_src)
            self.assertIn("popErrorScope()", js_src)
            self.assertIn("getCompilationInfo()", js_src)
            self.assertNotIn("catch (_) {}", js_src)
            # Only the single validated wrapper helper may call device.createShaderModule directly
            self.assertEqual(js_src.count("device.createShaderModule("), 1, f"Unwrapped createShaderModule in {js_name}")

        # 5. sketch_wasm.py generate_worker_bootstrap_js() sizes shared heap via Math.max(worldHb, pcgHb) (#034)
        import sketch_wasm
        worker_js = sketch_wasm.generate_worker_bootstrap_js({"world_wasm": "", "pcg_wasm": ""})
        self.assertIn("Math.max(worldHb, pcgHb)", worker_js)
        self.assertIn("worldEx.__heap_base", worker_js)
        self.assertIn("pcgEx.__heap_base", worker_js)

        # 6. End-to-end LIVE `FlintEngineShim` Mojo guest test: build libflint_engine.so, compile a real
        #    Mojo guest importing FlintEngineShim and calling world_new, quat_mul, log_info & world_free, and run it! (#027)
        try:
            mojo_bin, mojo_env = flint_cli._resolve_mojo_env(ROOT)
            has_mojo = True
        except FileNotFoundError:
            mojo_bin, mojo_env = "", os.environ.copy()
            has_mojo = False

        if has_mojo:
            with tempfile.TemporaryDirectory(prefix="flint_v14b_shim_guest_") as tmp:
                tdir = Path(tmp)
                so_path = tdir / "libflint_engine.so"
                eres = subprocess.run(
                    ["bash", str(TOOLS / "flint.sh"), "engine-so", "--fast", "--verify", "--out", str(so_path)],
                    cwd=str(ROOT),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(eres.returncode, 0, f"engine-so build failed:\n{eres.stdout}\n{eres.stderr}")
                self.assertTrue(so_path.is_file())
                shim_dir = ROOT / "build" / ".flint_engine_shim"
                self.assertTrue((shim_dir / "flint_engine_shim.mojo").is_file())

                guest_src = tdir / "live_shim_guest.mojo"
                guest_src.write_text(
                    'from std.math import abs\n'
                    'from std.testing import assert_true\n'
                    'from flint.core.math import Quat\n'
                    'from flint_engine_shim import FlintEngineShim\n\n'
                    'def main() raises:\n'
                    '    var shim = FlintEngineShim()\n'
                    f'    assert_true(shim.open("{so_path.as_posix()}"))\n'
                    '    assert_true(shim.has_full_abi())\n'
                    '    var abi = shim.abi_version()\n'
                    '    assert_true(abi >= 11)\n'
                    '    var stamp = shim.build_stamp()\n'
                    '    assert_true(stamp.byte_length() > 0)\n'
                    '    var w = shim.world_new()\n'
                    '    assert_true(w != 0)\n'
                    '    var qa = Quat(0.0, 0.70710677, 0.0, 0.70710677)\n'
                    '    var qb = Quat(0.0, 0.70710677, 0.0, 0.70710677)\n'
                    '    var q = shim.quat_mul(qa, qb)\n'
                    '    assert_true(abs(q.y - Float32(1.0)) < Float32(1e-3))\n'
                    '    assert_true(abs(q.w) < Float32(1e-3))\n'
                    '    var logged = shim.log_info("v14b-shim-guest-ok")\n'
                    '    assert_true(logged == 18)\n'
                    '    assert_true(shim.world_free(w))\n'
                    '    shim.close()\n'
                    '    print("SHIM_GUEST_OK abi=" + String(abi) + " stamp=" + stamp)\n',
                    encoding="utf-8",
                )
                guest_bin = tdir / "live_shim_guest"
                bres = subprocess.run(
                    [
                        mojo_bin, "build", str(guest_src),
                        "-I", str(ROOT / "src"),
                        "-I", str(shim_dir),
                        "-O1", "--fp-mode", "contract=off", "--Werror",
                        "-o", str(guest_bin),
                    ],
                    cwd=str(ROOT),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(bres.returncode, 0, f"Mojo guest compile failed:\n{bres.stdout}\n{bres.stderr}")
                rres = subprocess.run(
                    [str(guest_bin)],
                    cwd=str(ROOT),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(rres.returncode, 0, f"Mojo guest execution failed:\n{rres.stdout}\n{rres.stderr}")
                self.assertIn("SHIM_GUEST_OK abi=11", rres.stdout)


class TestFlintV15BZeroBuildStampQualifyMotionAndCompileTimeKits(unittest.TestCase):
    def test_zero_build_stamp_scripts_sha256_qualify_and_retired_motion_editor(self):
        qualify_txt = (TOOLS / "qualify_graphics.sh").read_text(encoding="utf-8")
        self.assertNotIn("comptime BUILD_COMMIT", qualify_txt)
        self.assertNotIn("src/flint/core/build_stamp.mojo", qualify_txt)
        self.assertIn("_compute_flip_source_sha256", qualify_txt)
        self.assertIn(".sha256", qualify_txt)

        r1_r7_common = (ROOT / "tests" / "e2e_opaque" / "r1_r7_suite" / "common.sh").read_text(encoding="utf-8")
        self.assertNotIn("comptime BUILD_COMMIT", r1_r7_common)
        self.assertNotIn("src/flint/core/build_stamp.mojo", r1_r7_common)

        tweak_common = (ROOT / "tests" / "e2e_opaque" / "tweak_copilot" / "common.sh").read_text(encoding="utf-8")
        self.assertNotIn("comptime BUILD_COMMIT", tweak_common)
        self.assertNotIn("src/flint/core/build_stamp.mojo", tweak_common)

        hyg_txt = (ROOT / "tests" / "test_hygiene_and_cooker.mojo").read_text(encoding="utf-8")
        self.assertNotIn("from flint.core.build_stamp import", hyg_txt)

        flint_sh_txt = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        self.assertNotIn("examples/motion/main.mojo", flint_sh_txt)
        self.assertIn("--panel timeline", flint_sh_txt)
        self.assertIn("motion-editor)", flint_sh_txt)

    def test_compile_time_flint_kits_registry_generates_and_compiles_engine_plugins(self):
        import flint_pkg

        mojo_bin, mojo_env = flint_cli._resolve_mojo_env(ROOT)
        with tempfile.TemporaryDirectory(prefix="flint-v15b-kits-") as td:
            proj = Path(td) / "kit-game"
            proj.mkdir(parents=True)
            add_res = flint_pkg.pkg_add(proj, "kit-mcp-director")
            self.assertTrue(add_res["ok"])
            reg_path = proj / ".flint" / "packages" / "flint_kits_registry.mojo"
            self.assertTrue(reg_path.is_file())
            reg_src = reg_path.read_text(encoding="utf-8")
            self.assertIn("from kit_mcp_director import McpDirectorKit", reg_src)
            self.assertEqual(list((proj / ".flint" / "packages").glob("_flint_kit_*.mojo")), [])
            self.assertIn("def register_installed_kit_plugins(mut app: EngineApp) -> Int:", reg_src)
            self.assertIn("register_kit_plugin(", reg_src)
            self.assertIn("McpDirectorKit()", reg_src)

            if mojo_bin:
                harness = proj / "check_kits.mojo"
                out_bin = proj / "check_kits"
                harness.write_text(
                    "from std.testing import assert_equal, assert_true\n"
                    "from flint.app.engine_app import AppConfig, EngineApp\n"
                    "from flint.app.game_runtime import (\n"
                    "    GameRuntimeConfig,\n"
                    "    InstalledKitPluginsResource,\n"
                    "    add_game_plugins_with_kits,\n"
                    ")\n"
                    "from flint_kits_registry import (\n"
                    "    COMPILED_FLINT_KIT_PLUGIN_COUNT,\n"
                    "    register_installed_kit_plugins,\n"
                    ")\n\n"
                    "def main() raises:\n"
                    "    assert_equal(COMPILED_FLINT_KIT_PLUGIN_COUNT, 1)\n"
                    '    var app = EngineApp(AppConfig(title="kit-compile-test", headless=True, worker_threads=0))\n'
                    "    var added = add_game_plugins_with_kits[register_installed_kit_plugins](\n"
                    '        app, GameRuntimeConfig(title="kit-compile-test", width=64, height=64, headless=True)\n'
                    "    )\n"
                    "    assert_equal(added, 1)\n"
                    "    var kopt = app.resources.get_ptr[InstalledKitPluginsResource]()\n"
                    "    assert_true(Bool(kopt))\n"
                    "    assert_true(kopt.value()[unsafe_offset=0].compile_time_registered)\n"
                    '    assert_true(kopt.value()[unsafe_offset=0].has_plugin("McpDirectorKit"))\n'
                    "    app.shutdown()\n"
                    '    print("COMPTIME_KITS_OK")\n',
                    encoding="utf-8",
                )
                kit_inc_flags = []
                for inc_p in flint_pkg.collect_kit_include_paths(proj):
                    kit_inc_flags.extend(["-I", str(inc_p)])
                bres = subprocess.run(
                    [
                        mojo_bin,
                        "build",
                        str(harness),
                        "-I",
                        str(ROOT / "src"),
                        *kit_inc_flags,
                        "-O1",
                        "--fp-mode",
                        "contract=off",
                        "--Werror",
                        "-o",
                        str(out_bin),
                    ],
                    cwd=str(ROOT),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(bres.returncode, 0, f"Compile-time kits build failed:\n{bres.stdout}\n{bres.stderr}")
                rres = subprocess.run(
                    [str(out_bin)],
                    cwd=str(ROOT),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(rres.returncode, 0, f"Compile-time kits run failed:\n{rres.stdout}\n{rres.stderr}")
                self.assertIn("COMPTIME_KITS_OK", rres.stdout)

    def test_v16b_kits_scaffold_and_itch_multi_channel(self):
        """v16-B (#036, #108): Verifies scaffold_project() generates initial no-op
        .flint/packages/flint_kits_registry.mojo, _STUDIO_GAME_MAIN_MOJO calls
        add_game_plugins_with_kits[register_installed_kit_plugins], and publish_project(target='itch')
        supports windows/macos/all channels."""
        with tempfile.TemporaryDirectory(prefix="flint-v16b-scaffold-") as td:
            proj = Path(td) / "kits_game"
            flint_cli.scaffold_project(proj, template="studio-game", sdk_root=ROOT)
            reg_path = proj / ".flint" / "packages" / "flint_kits_registry.mojo"
            self.assertTrue(reg_path.is_file(), "scaffold_project must emit initial flint_kits_registry.mojo")
            reg_src = reg_path.read_text(encoding="utf-8")
            self.assertIn("COMPILED_FLINT_KIT_PLUGIN_COUNT: Int = 0", reg_src)
            self.assertIn("def register_installed_kit_plugins(mut app: EngineApp) -> Int:", reg_src)

            main_src = (proj / "src" / "main.mojo").read_text(encoding="utf-8")
            self.assertIn("from flint_kits_registry import register_installed_kit_plugins", main_src)
            self.assertIn("add_game_plugins_with_kits[register_installed_kit_plugins](", main_src)

            run_sh = (proj / "tools" / "run.sh").read_text(encoding="utf-8")
            self.assertIn('.flint/packages', run_sh)

            # Itch windows, macos, and all multi-channel publish manifests
            win_res = flint_cli.publish_project(
                "itch", project_dir=proj, dry_run=True, itch_channel="windows", itch_user="demo", itch_game="kits_game"
            )
            self.assertTrue(win_res["ok"])
            self.assertEqual(win_res["manifest"]["channels"], ["windows"])
            self.assertTrue((Path(win_res["out_dir"]) / ".itch.toml").is_file())
            self.assertTrue((Path(win_res["out_dir"]) / "windows" / ".itch.toml").is_file())
            self.assertTrue(any("demo/kits_game:windows" in " ".join(c) for c in win_res["commands"]))

            mac_res = flint_cli.publish_project(
                "itch", project_dir=proj, dry_run=True, itch_channel="macos", itch_user="demo", itch_game="kits_game"
            )
            self.assertTrue(mac_res["ok"])
            self.assertEqual(mac_res["manifest"]["channels"], ["macos"])
            self.assertTrue((Path(mac_res["out_dir"]) / ".itch.toml").is_file())
            self.assertTrue((Path(mac_res["out_dir"]) / "macos" / ".itch.toml").is_file())
            self.assertTrue(any("demo/kits_game:macos" in " ".join(c) for c in mac_res["commands"]))

            all_res = flint_cli.publish_project(
                "itch", project_dir=proj, dry_run=True, itch_channel="all", itch_user="demo", itch_game="kits_game"
            )
            self.assertTrue(all_res["ok"])
            self.assertEqual(all_res["manifest"]["channels"], ["html5", "linux", "windows", "macos"])
            butler_cmds = [c for c in all_res["commands"] if c and c[0] == "butler"]
            self.assertEqual(len(butler_cmds), 4)
            for ch in ("html5", "linux", "windows", "macos"):
                self.assertTrue(any(f"demo/kits_game:{ch}" in " ".join(c) for c in butler_cmds))
                sub = "web" if ch == "html5" else ch
                self.assertTrue((Path(all_res["out_dir"]) / sub).is_dir())


class TestFlintV17BMobilePkgOsMainSharedGraphAndGate(unittest.TestCase):
    def test_v17b_android_apk_and_ios_ipa_mobile_packaging_targets(self):
        """v17-B (#032): Verifies android-apk & ios-ipa dry-run staging, XML/plist validity,
        .flpk bundling, ZIP archive contents, CLI dispatch via flint.sh, and clean SDK-absent reporting."""
        import plistlib
        import xml.etree.ElementTree as ET
        import zipfile
        import flint_pkg

        with tempfile.TemporaryDirectory(prefix="flint-v17b-mobile-") as td:
            proj = Path(td) / "mobile_game"
            (proj / "src").mkdir(parents=True)
            (proj / "assets").mkdir(parents=True)
            (proj / "flint.toml").write_text(
                '[project]\nname = "sky_glider"\nversion = "1.2.3"\nentry = "src/main.mojo"\n',
                encoding="utf-8",
            )
            (proj / "src" / "main.mojo").write_text("def main():\n    pass\n", encoding="utf-8")
            (proj / "assets" / "level.txt").write_text("hello-mobile-flpk", encoding="utf-8")

            # 1. Android APK dry-run via tools/flint.sh package --target android-apk --dry-run --json
            apk_out = Path(td) / "out_apk"
            ares = subprocess.run(
                [
                    "bash",
                    str(TOOLS / "flint.sh"),
                    "package",
                    "--target",
                    "android-apk",
                    "--out",
                    str(apk_out),
                    "--package-id",
                    "com.flint.skyglider",
                    "--dry-run",
                    "--json",
                ],
                cwd=str(proj),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ares.returncode, 0, f"android-apk dry-run failed:\n{ares.stdout}\n{ares.stderr}")
            apk_rep = json.loads(ares.stdout)
            self.assertTrue(apk_rep["ok"])
            self.assertTrue(apk_rep["dry_run"])
            self.assertEqual(apk_rep["package_id"], "com.flint.skyglider")
            manifest_path = Path(apk_rep["manifest_path"])
            self.assertTrue(manifest_path.is_file())
            root_xml = ET.fromstring(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(root_xml.attrib.get("package"), "com.flint.skyglider")
            self.assertIn("android.app.NativeActivity", manifest_path.read_text(encoding="utf-8"))
            self.assertIn("android.hardware.vulkan.level", manifest_path.read_text(encoding="utf-8"))
            flpk_bytes = Path(apk_rep["flpk_path"]).read_bytes()
            self.assertEqual(flpk_bytes[:4], b"FLPK")
            with zipfile.ZipFile(apk_rep["apk_path"], "r") as zf:
                names = set(zf.namelist())
                self.assertIn("AndroidManifest.xml", names)
                self.assertIn("assets/assets.flpk", names)
                self.assertIn("META-INF/MANIFEST.MF", names)

            # 2. iOS IPA dry-run via tools/flint.sh ios-ipa --dry-run --json
            ipa_out = Path(td) / "out_ipa"
            ires = subprocess.run(
                [
                    "bash",
                    str(TOOLS / "flint.sh"),
                    "ios-ipa",
                    "--out",
                    str(ipa_out),
                    "--bundle-id",
                    "com.flint.skyglider.ios",
                    "--dry-run",
                    "--json",
                ],
                cwd=str(proj),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ires.returncode, 0, f"ios-ipa dry-run failed:\n{ires.stdout}\n{ires.stderr}")
            ipa_rep = json.loads(ires.stdout)
            self.assertTrue(ipa_rep["ok"])
            self.assertTrue(ipa_rep["dry_run"])
            self.assertEqual(ipa_rep["bundle_id"], "com.flint.skyglider.ios")
            plist_path = Path(ipa_rep["plist_path"])
            self.assertTrue(plist_path.is_file())
            plist_data = plistlib.loads(plist_path.read_bytes())
            self.assertEqual(plist_data["CFBundleIdentifier"], "com.flint.skyglider.ios")
            self.assertEqual(plist_data["CFBundleShortVersionString"], "1.2.3")
            self.assertTrue(plist_data["CADisableMinimumFrameDurationOnPhone"])
            self.assertIn("metal", plist_data["UIRequiredDeviceCapabilities"])
            self.assertEqual(Path(ipa_rep["flpk_path"]).read_bytes()[:4], b"FLPK")
            with zipfile.ZipFile(ipa_rep["ipa_path"], "r") as zf:
                names = set(zf.namelist())
                self.assertIn("Payload/sky_glider.app/Info.plist", names)
                self.assertIn("Payload/sky_glider.app/assets/assets.flpk", names)

            # 3. SDK-absent non-dry-run reports actionable error cleanly
            if not flint_pkg.detect_android_sdk()["ready"]:
                no_sdk = flint_pkg.package_android_apk(proj, Path(td) / "no_sdk_apk", dry_run=False)
                self.assertFalse(no_sdk["ok"])
                self.assertIn("ANDROID_NDK_HOME", no_sdk.get("error", ""))
            if not flint_pkg.detect_ios_sdk()["ready"]:
                no_ios = flint_pkg.package_ios_ipa(proj, Path(td) / "no_sdk_ipa", dry_run=False)
                self.assertFalse(no_ios["ok"])
                self.assertIn("Xcode", no_ios.get("error", ""))

    def test_v17b_os_aware_studio_main_zero_build_stamp_shared_graph_and_physics_trig_gate(self):
        """v17-B (#027, #035, #107): Verifies OS-aware _STUDIO_GAME_MAIN_MOJO, retired
        _ensure_build_stamp & build_stamp.mojo emitters, single-pass shared layer closure batching,
        --shared .deps.sha256 freshness, and verify_physics_detmath_trig gate helper."""
        import flint_import_graph

        # 1. OS-aware _STUDIO_GAME_MAIN_MOJO & zero _ensure_build_stamp in flint_cli.py
        cli_src = (TOOLS / "flint_cli.py").read_text(encoding="utf-8")
        self.assertNotIn("def _ensure_build_stamp(", cli_src)
        self.assertNotIn("_ensure_build_stamp(", cli_src)
        with tempfile.TemporaryDirectory(prefix="flint-v17b-main-") as td:
            proj = Path(td) / "os_game"
            flint_cli.scaffold_project(proj, template="studio-game", sdk_root=ROOT)
            main_src = (proj / "src" / "main.mojo").read_text(encoding="utf-8")
            self.assertIn("from std.sys.info import CompilationTarget", main_src)
            self.assertIn("CompilationTarget.is_linux()", main_src)
            self.assertIn("CompilationTarget.is_macos()", main_src)
            self.assertIn("bin/gameplay.dll", main_src)
            self.assertIn("Contents/Frameworks/gameplay.dylib", main_src)
            self.assertIn("build/gameplay.so", main_src)

        # 2. flint.sh retires legacy build_stamp.mojo emitter, parallelizes pkg-cache via FLINT_CI_JOBS,
        #    and enables .deps.sha256 freshness on --shared builds
        flint_sh_src = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        ws_start = flint_sh_src.index("write_build_stamp()")
        ws_end = flint_sh_src.index("cmd_sync()", ws_start)
        ws_body = flint_sh_src[ws_start:ws_end]
        self.assertIn("export FLINT_NO_BUILD_STAMP_MOJO=1", ws_body)
        self.assertNotIn("comptime BUILD_COMMIT", ws_body)
        self.assertIn("layer-closures-sha256", flint_sh_src)
        self.assertIn("FLINT_CI_JOBS", flint_sh_src)
        self.assertIn("verify_physics_detmath_trig", flint_sh_src)

        # 3. Single shared ImportGraphResolver batch pass produces identical closures & 64-char SHA-256 digests
        all_layers = ["core", "assets", "physics", "audio", "render", "studio"]
        batch = flint_import_graph.compute_layer_closures_batch(ROOT, all_layers, exclude_build_stamp=True)
        self.assertEqual(sorted(batch.keys()), sorted(all_layers))
        for layer in all_layers:
            rec = batch[layer]
            self.assertEqual(len(str(rec["source_sha256"])), 64)
            self.assertEqual(rec["subpackages"], flint_import_graph.compute_layer_closure(ROOT, layer))
        # v26 + v34-s6 import-graph SCC separation invariants:
        # `core` stays strictly foundational (`['core', 'platform']`), runtime layers never pull studio/devtools/sketch,
        # and exact file-level closures yield 6 distinct `exact_source_sha256` cache keys across all 6 pkg-cache layers!
        self.assertEqual(batch["core"]["subpackages"], ["core", "platform"])
        self.assertEqual(batch["core"]["exact_subpackages"], ["core", "platform"])
        self.assertLessEqual(int(batch["core"]["exact_file_count"]), 45)
        self.assertNotEqual(batch["core"]["source_sha256"], batch["studio"]["source_sha256"])
        exact_shas = set()
        for layer in all_layers:
            es = str(batch[layer]["exact_source_sha256"])
            self.assertEqual(len(es), 64)
            exact_shas.add(es)
        self.assertEqual(len(exact_shas), len(all_layers), "All 6 pkg-cache layers must have distinct exact SHA-256 keys")
        for rt_layer in ("assets", "physics", "audio", "render"):
            for forbidden in ("studio", "devtools", "sketch"):
                self.assertNotIn(forbidden, batch[rt_layer]["subpackages"])
                self.assertNotIn(forbidden, batch[rt_layer]["exact_subpackages"])
            self.assertNotEqual(batch[rt_layer]["source_sha256"], batch["studio"]["source_sha256"])
        self.assertLess(int(batch["physics"]["exact_file_count"]), int(batch["render"]["exact_file_count"]))
        self.assertLess(int(batch["render"]["exact_file_count"]), int(batch["studio"]["exact_file_count"]))

        # 4. verify_physics_detmath_trig passes on clean detmath dir and rejects std.math trig imports
        with tempfile.TemporaryDirectory(prefix="flint-v17b-trig-") as td:
            clean_dir = Path(td) / "clean_phys"
            dirty_dir = Path(td) / "dirty_phys"
            clean_dir.mkdir()
            dirty_dir.mkdir()
            (clean_dir / "body.mojo").write_text(
                "from std.math import abs, max, min, sqrt\nfrom flint.core.detmath import det_sin, det_cos\n",
                encoding="utf-8",
            )
            (dirty_dir / "bad.mojo").write_text(
                "from std.math import (\n    abs,\n    cos,\n    sin,\n)\n",
                encoding="utf-8",
            )
            r_ok = subprocess.run(
                ["bash", str(TOOLS / "flint.sh"), "check-physics-trig", str(clean_dir)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_ok.returncode, 0, f"clean dir failed:\n{r_ok.stdout}\n{r_ok.stderr}")
            r_bad = subprocess.run(
                ["bash", str(TOOLS / "flint.sh"), "check-physics-trig", str(dirty_dir)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_bad.returncode, 0, "dirty dir with std.math sin/cos must fail")
            self.assertIn("bad.mojo", r_bad.stderr)

        # 5. Live compile_mojo --shared writes .opt (shared=1) + .deps.sha256 and skips rebuild on 2nd run
        try:
            _mojo_bin, mojo_env = flint_cli._resolve_mojo_env(ROOT)
            has_mojo = True
        except FileNotFoundError:
            mojo_env = os.environ.copy()
            has_mojo = False

        if has_mojo:
            with tempfile.TemporaryDirectory(prefix="flint-v17b-shared-fresh-") as td:
                tdir = Path(td)
                src_f = tdir / "tiny_shared.mojo"
                out_so = tdir / "libtiny_shared.so"
                src_f.write_text(
                    '@export("tiny_v17b_add")\ndef tiny_v17b_add(a: Int32, b: Int32) abi("C") -> Int32:\n    return a + b\n',
                    encoding="utf-8",
                )
                r1 = subprocess.run(
                    ["bash", str(TOOLS / "flint.sh"), "compile-one", "--shared", str(src_f), str(out_so), "-O1", ""],
                    cwd=str(ROOT),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(r1.returncode, 0, f"1st --shared compile failed:\n{r1.stdout}\n{r1.stderr}")
                self.assertTrue(out_so.is_file())
                self.assertTrue(Path(str(out_so) + ".opt").is_file())
                self.assertIn("shared=1", Path(str(out_so) + ".opt").read_text(encoding="utf-8"))
                self.assertTrue(Path(str(out_so) + ".deps.sha256").is_file())
                r2 = subprocess.run(
                    ["bash", str(TOOLS / "flint.sh"), "compile-one", "--shared", str(src_f), str(out_so), "-O1", ""],
                    cwd=str(ROOT),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(r2.returncode, 0, f"2nd --shared compile failed:\n{r2.stdout}\n{r2.stderr}")
                self.assertIn("Up-to-date:", r2.stdout)


class TestFlintV18BWasmSpeechHapticsFontsHotReloadCiMojopkg(unittest.TestCase):
    def test_v18b_wasm_exports_runtime_js_webgpu_diag_cross_os_fonts_hotreload_ci_mojopkg(self):
        """v18-B (#025, #027, #031, #033, #034, #035, #099, #107, #108): Verifies unstripped WASM
        speech/haptics exports, sketch_runtime.js main-thread & worker forwarding, non-silent WebGPU
        compute error diagnostics, cross-OS UI fonts + unified HotReloadHost in _STUDIO_GAME_MAIN_MOJO,
        zero build_stamp in E2E tests, and FLINT_USE_MOJOPKG + .deps.sha256 caching in ci.yml."""
        import re
        import sketch_wasm

        # 1. All 10 flint_speech_* and flint_world_*_haptic_rumble exports in WORLD_RUNTIME_EXPORTS
        expected_exports = (
            "flint_world_set_haptic_rumble",
            "flint_world_get_haptic_rumble",
            "flint_world_consume_haptic_rumble",
            "flint_world_clear_haptic_rumble",
            "flint_speech_enqueue",
            "flint_speech_poll",
            "flint_speech_clear",
            "flint_speech_seq",
            "flint_speech_rate",
            "flint_speech_interrupt_flag",
        )
        for sym in expected_exports:
            self.assertIn(sym, sketch_wasm.WORLD_RUNTIME_EXPORTS, f"Missing {sym} in WORLD_RUNTIME_EXPORTS")

        # 2. Dedicated Worker bootstrap drains haptics & speech on step
        worker_js = sketch_wasm.generate_worker_bootstrap_js(
            sketch_wasm.build_worker_manifest({"world": "world.wasm"})
        )
        self.assertIn("flint_world_consume_haptic_rumble", worker_js)
        self.assertIn("flint_speech_poll", worker_js)

        # 3. sketch_runtime.js wires haptics & speech in loadFlintWorldRuntime.step & worker responses
        rt_src = (TOOLS / "sketch_runtime.js").read_text(encoding="utf-8")
        self.assertIn("flint_world_consume_haptic_rumble", rt_src)
        self.assertIn("flint_speech_poll", rt_src)
        self.assertIn("vibrationActuator", rt_src)
        self.assertIn("navigator.vibrate", rt_src)
        self.assertIn("window.speechSynthesis", rt_src)

        # Live Node.js smoke executing _flintDispatchHapticRumble + _flintWebSpeechSpeak + worker step forwarding
        node_script = (
            rt_src
            + "\n"
            + r"""
(async () => {
  const events = [];
  globalThis.window = {
    speechSynthesis: {
      cancel: () => events.push("speech:cancel"),
      speak: (u) => events.push(`speech:speak:${u.text}:${u.rate}`),
    },
  };
  globalThis.SpeechSynthesisUtterance = class {
    constructor(text) { this.text = text; this.rate = 1; }
  };
  let padActive = true;
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      getGamepads: () => (padActive ? [{
        vibrationActuator: {
          playEffect: (kind, opts) => {
            events.push(`pad:${kind}:${opts.strongMagnitude}:${opts.weakMagnitude}:${opts.duration}`);
            return Promise.resolve("complete");
          },
        },
      }] : []),
      vibrate: (ms) => { events.push(`vibrate:${ms}`); return true; },
    },
  });
  // Direct dual-rumble path
  if (_flintDispatchHapticRumble(0.75, 0.25, 120, 0) !== 1) throw Error("Expected vibrationActuator dispatch");
  // Fallback navigator.vibrate path when no gamepad
  padActive = false;
  if (_flintDispatchHapticRumble(0.5, 0.5, 80, 0) !== 1) throw Error("Expected navigator.vibrate fallback");
  // Worker step response forwarding in loadFlintWorldWorkerRuntime
  padActive = true;
  globalThis.createFlintUnifiedWasmWorker = () => ({
    workerEnabled: true,
    start: async () => ({ hasWorld: true, hasPcg: false, worldPtr: 65536 }),
    readLatestSlab: () => ({ slab: new Float32Array(0), count: 0 }),
    step: async () => ({
      hash: "abcd",
      haptic: { low: 0.9, high: 0.3, durationMs: 140 },
      speech: { text: "Jump ready", interrupt: 1, rate: 1.25 },
    }),
    terminate: () => {},
  });
  const w = await loadFlintWorldWorkerRuntime({ flintModule: new Uint8Array([0, 97, 115, 109]) }, null, {});
  w.step(1 / 60);
  await new Promise((r) => setTimeout(r, 10));
  const joined = events.join("|");
  if (!joined.includes("pad:dual-rumble:0.75:0.25:120")) throw Error("Missing direct rumble: " + joined);
  if (!joined.includes("vibrate:80")) throw Error("Missing vibrate fallback: " + joined);
  if (!joined.includes("pad:dual-rumble:0.9:0.3:140")) throw Error("Missing worker rumble: " + joined);
  if (!joined.includes("speech:cancel|speech:speak:Jump ready:1.25")) throw Error("Missing worker speech: " + joined);
})().catch((e) => { console.error(e); process.exit(1); });
"""
        )
        nres = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
        self.assertEqual(nres.returncode, 0, f"sketch_runtime.js haptics/speech Node test failed:\n{nres.stdout}\n{nres.stderr}")

        # 4. tools/sketch_web.html removes silent `catch (_) {}` WebGPU init swallowing
        html_src = (TOOLS / "sketch_web.html").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"catch\s*\(\s*_\s*\)\s*\{\s*\}", html_src),
            "tools/sketch_web.html must not contain silent catch (_) {}",
        )
        self.assertIn("webgpuComputeError", html_src)
        self.assertIn("webgpuFallbackReason", html_src)

        # 5. _STUDIO_GAME_MAIN_MOJO has Windows/macOS/relative UI fonts & unified hot-reload wiring
        main_src = flint_cli._STUDIO_GAME_MAIN_MOJO
        for tok in (
            "assets/fonts/ui.ttf",
            "/System/Library/Fonts/SFNSMono.ttf",
            "C:/Windows/Fonts/consola.ttf",
            "create_game_hot_reload_host",
            "resolve_effective_plugin_pubkey",
            "add_standard_plugin_roots",
        ):
            self.assertIn(tok, main_src, f"Missing {tok} in _STUDIO_GAME_MAIN_MOJO")

        # 6. .github/workflows/ci.yml enables FLINT_USE_MOJOPKG=1 + build/pkgs/.deps.sha256 caching across jobs
        ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertNotIn("_ensure_build_stamp", ci_yml)
        for job_name in ("cpu:", "studio:", "e2e-studio:", "e2e-creative-3d:"):
            start = ci_yml.index(f"  {job_name}")
            # Slice until next top-level job header (2 spaces + identifier + colon)
            m_next = re.search(r"\n  [a-z0-9-]+:\n", ci_yml[start + 10 :])
            block = ci_yml[start : start + 10 + m_next.start()] if m_next else ci_yml[start:]
            self.assertIn('FLINT_USE_MOJOPKG: "1"', block, f"Missing FLINT_USE_MOJOPKG in job {job_name}")
            self.assertIn("build/pkgs/.deps.sha256", block, f"Missing build/pkgs/.deps.sha256 cache in job {job_name}")


class TestFlintV19BMobileApkIpaPackagingAndCi(unittest.TestCase):
    def test_v19b_android_apk_aapt2_zipalign_apksigner_fail_closed_and_ios_moltenvk_codesign(self):
        """v19-B (#032): Verifies real Android aapt2/zipalign/apksigner + binary AXML + staging of
        multi-file assets/.flint/packages/lib/<abi>, fail-closed require_signed=True, iOS MoltenVK
        bundling + codesign, and the android-apk-verify CI job."""
        import zipfile
        import flint_pkg

        with tempfile.TemporaryDirectory(prefix="flint-v19b-mobile-") as td:
            base = Path(td)
            proj = base / "v19b_mobile_app"
            (proj / "src").mkdir(parents=True)
            (proj / "assets" / "textures").mkdir(parents=True)
            (proj / ".flint" / "packages" / "demo_kit" / "src").mkdir(parents=True)
            (proj / "lib" / "arm64-v8a").mkdir(parents=True)
            (proj / "flint.toml").write_text(
                '[project]\nname = "V19BMobile"\nversion = "2.1.0"\nentry = "src/main.mojo"\n',
                encoding="utf-8",
            )
            (proj / "src" / "main.mojo").write_text("def main():\n    pass\n", encoding="utf-8")
            (proj / "assets" / "level.txt").write_text("level-1", encoding="utf-8")
            (proj / "assets" / "textures" / "sky.png").write_bytes(b"\x89PNG\r\n\x1a\nDEMO")
            (proj / ".flint" / "packages" / "demo_kit" / "src" / "kit.mojo").write_text("comptime K: Int = 1\n", encoding="utf-8")
            (proj / "lib" / "arm64-v8a" / "libhelper.so").write_bytes(b"\x7fELF" + b"\x00" * 60)

            # 1. Pure-Python AXML fallback + multi-file assets/.flint/packages/lib staging & fail-closed require_signed
            old_env = os.environ.copy()
            try:
                empty_bin = base / "empty_bin"
                empty_bin.mkdir()
                os.environ["PATH"] = str(empty_bin)
                os.environ.pop("ANDROID_HOME", None)
                os.environ.pop("ANDROID_SDK_ROOT", None)
                os.environ.pop("ANDROID_NDK_HOME", None)
                os.environ.pop("MOLTENVK_FRAMEWORK", None)
                os.environ.pop("VULKAN_SDK", None)

                # Staging unsigned succeeds on dry_run=True and writes valid binary AXML via python_axml
                stg_rep = flint_pkg.package_android_apk(
                    proj, base / "apk_staging", package_id="com.flint.v19b", dry_run=True, require_signed=False
                )
                self.assertTrue(stg_rep["ok"], stg_rep)
                self.assertTrue(stg_rep["binary_axml"])
                self.assertEqual(stg_rep["axml_encoder"], "python_axml")
                self.assertFalse(stg_rep["zipaligned"])
                self.assertFalse(stg_rep["signed"])
                self.assertEqual(stg_rep["packaging_mode"], "staging_unsigned")
                self.assertIn("level.txt", stg_rep["staged_assets"])
                self.assertIn("textures/sky.png", stg_rep["staged_assets"])
                self.assertIn("demo_kit/src/kit.mojo", stg_rep["staged_packages"])
                self.assertIn("libhelper.so", stg_rep["staged_libs"])
                with zipfile.ZipFile(stg_rep["apk_path"], "r") as zf:
                    axml = zf.read("AndroidManifest.xml")
                    self.assertEqual(axml[:4], b"\x03\x00\x08\x00")
                    names = set(zf.namelist())
                    self.assertIn("assets/assets.flpk", names)
                    self.assertIn("assets/level.txt", names)
                    self.assertIn("assets/textures/sky.png", names)
                    self.assertIn("assets/flint_packages/demo_kit/src/kit.mojo", names)
                    self.assertIn("lib/arm64-v8a/libhelper.so", names)

                # Fail-closed: require_signed=True without build-tools MUST return ok=False!
                fail_apk = flint_pkg.package_android_apk(
                    proj, base / "apk_fail_signed", package_id="com.flint.v19b", dry_run=True, require_signed=True
                )
                self.assertFalse(fail_apk["ok"], "require_signed=True without build-tools must fail closed")
                self.assertEqual(fail_apk["packaging_mode"], "staging_unsigned")
                self.assertTrue(bool(fail_apk.get("error")), "Expected actionable error message")

                # Fail-closed iOS IPA: require_signed=True without MoltenVK/codesign MUST return ok=False!
                fail_ipa = flint_pkg.package_ios_ipa(
                    proj, base / "ipa_fail_signed", bundle_id="com.flint.v19b.ios", dry_run=True, require_signed=True
                )
                self.assertFalse(fail_ipa["ok"], "iOS require_signed=True without MoltenVK/codesign must fail closed")
                self.assertFalse(fail_ipa["moltenvk_bundled"])
                self.assertFalse(fail_ipa["signed"])
                self.assertEqual(fail_ipa["packaging_mode"], "staging_unsigned")
                self.assertIn("MoltenVK", fail_ipa.get("error", ""))

                # 2. Mock Android build-tools (aapt2, zipalign, apksigner, keytool) + mock codesign on PATH
                mock_bin = base / "mock_bin"
                mock_bin.mkdir()
                invocations_log = base / "tool_invocations.log"

                def _write_mock_tool(name: str, body: str) -> None:
                    p = mock_bin / name
                    p.write_text(f"#!{sys.executable}\nimport os, shutil, sys, zipfile\n{body}\n", encoding="utf-8")
                    p.chmod(0o755)

                _write_mock_tool(
                    "aapt2",
                    f"""
open({str(invocations_log)!r}, "a").write("aapt2 " + " ".join(sys.argv[1:]) + "\\n")
out_idx = sys.argv.index("-o") + 1
out_apk = sys.argv[out_idx]
with zipfile.ZipFile(out_apk, "w") as zf:
    zf.writestr("AndroidManifest.xml", b"\\x03\\x00\\x08\\x00\\x20\\x00\\x00\\x00MOCK_AAPT2_AXML________")
    zf.writestr("resources.arsc", b"\\x02\\x00\\x0c\\x00MOCKARSC")
""",
                )
                _write_mock_tool(
                    "zipalign",
                    f"""
open({str(invocations_log)!r}, "a").write("zipalign " + " ".join(sys.argv[1:]) + "\\n")
shutil.copy2(sys.argv[-2], sys.argv[-1])
""",
                )
                _write_mock_tool(
                    "keytool",
                    f"""
open({str(invocations_log)!r}, "a").write("keytool " + " ".join(sys.argv[1:]) + "\\n")
ks_idx = sys.argv.index("-keystore") + 1
open(sys.argv[ks_idx], "wb").write(b"MOCK_KEYSTORE")
""",
                )
                _write_mock_tool(
                    "apksigner",
                    f"""
open({str(invocations_log)!r}, "a").write("apksigner " + " ".join(sys.argv[1:]) + "\\n")
out_idx = sys.argv.index("--out") + 1
shutil.copy2(sys.argv[-1], sys.argv[out_idx])
with zipfile.ZipFile(sys.argv[out_idx], "a") as zf:
    zf.writestr("META-INF/CERT.SF", b"Signature-Version: 1.0\\n")
""",
                )
                _write_mock_tool(
                    "codesign",
                    f"""
open({str(invocations_log)!r}, "a").write("codesign " + " ".join(sys.argv[1:]) + "\\n")
target = sys.argv[-1]
if target.endswith(".app"):
    os.makedirs(os.path.join(target, "_CodeSignature"), exist_ok=True)
    open(os.path.join(target, "_CodeSignature", "CodeResources"), "w").write("<plist/>")
""",
                )

                os.environ["PATH"] = str(mock_bin)

                # 2a. Android debug_signed via auto-generated debug.keystore
                dbg_apk = flint_pkg.package_android_apk(
                    proj, base / "apk_debug_signed", package_id="com.flint.v19b", dry_run=True, require_signed=True
                )
                self.assertTrue(dbg_apk["ok"], dbg_apk)
                self.assertTrue(dbg_apk["binary_axml"])
                self.assertEqual(dbg_apk["axml_encoder"], "aapt2")
                self.assertTrue(dbg_apk["zipaligned"])
                self.assertTrue(dbg_apk["signed"])
                self.assertEqual(dbg_apk["packaging_mode"], "debug_signed")
                self.assertIn("META-INF/CERT.SF", dbg_apk["apk_entries"])
                self.assertIn("resources.arsc", dbg_apk["apk_entries"])

                # 2b. Android release_signed via explicit --keystore / --ks-pass / --ks-key-alias
                rel_ks = base / "release.jks"
                rel_ks.write_bytes(b"RELEASE_KEYSTORE")
                rel_apk = flint_pkg.package_android_apk(
                    proj,
                    base / "apk_release_signed",
                    package_id="com.flint.v19b",
                    keystore=rel_ks,
                    ks_pass="s3cr3t",
                    ks_key_alias="flint_rel",
                    dry_run=True,
                    require_signed=True,
                )
                self.assertTrue(rel_apk["ok"], rel_apk)
                self.assertEqual(rel_apk["packaging_mode"], "release_signed")

                # 3. iOS MoltenVK.framework bundling + codesign (debug_signed & release_signed)
                mvk_fw = base / "MoltenVK.framework"
                mvk_fw.mkdir()
                (mvk_fw / "MoltenVK").write_bytes(b"\xcf\xfa\xed\xfeMOLTENVK")
                (mvk_fw / "Info.plist").write_text("<plist/>", encoding="utf-8")

                os.environ["MOLTENVK_FRAMEWORK"] = str(mvk_fw)
                dbg_ipa = flint_pkg.package_ios_ipa(
                    proj, base / "ipa_debug_signed", bundle_id="com.flint.v19b.ios", dry_run=True, require_signed=True
                )
                self.assertTrue(dbg_ipa["ok"], dbg_ipa)
                self.assertTrue(dbg_ipa["moltenvk_bundled"])
                self.assertTrue(dbg_ipa["signed"])
                self.assertEqual(dbg_ipa["packaging_mode"], "debug_signed")
                self.assertIn("Payload/v19bmobile.app/Frameworks/MoltenVK.framework/MoltenVK", dbg_ipa["ipa_entries"])
                self.assertIn("Payload/v19bmobile.app/_CodeSignature/CodeResources", dbg_ipa["ipa_entries"])

                rel_ipa = flint_pkg.package_ios_ipa(
                    proj,
                    base / "ipa_release_signed",
                    bundle_id="com.flint.v19b.ios",
                    moltenvk_framework=mvk_fw,
                    sign_identity="Apple Distribution: Flint Studio",
                    dry_run=True,
                    require_signed=True,
                )
                self.assertTrue(rel_ipa["ok"], rel_ipa)
                self.assertEqual(rel_ipa["packaging_mode"], "release_signed")

                log_text = invocations_log.read_text(encoding="utf-8")
                self.assertIn("aapt2 link", log_text)
                self.assertIn("zipalign -f -p 4", log_text)
                self.assertIn("keytool -genkeypair", log_text)
                self.assertIn("apksigner sign", log_text)
                self.assertIn("--ks-key-alias flint_rel", log_text)
                self.assertIn("codesign --force --sign -", log_text)
                self.assertIn("Apple Distribution: Flint Studio", log_text)
            finally:
                os.environ.clear()
                os.environ.update(old_env)

        # 4. Verify `.github/workflows/ci.yml` includes `android-apk-verify` job with aapt2/zipalign/apksigner verify
        ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("android-apk-verify:", ci_yml)
        self.assertIn("android-actions/setup-android", ci_yml)
        self.assertIn("--require-signed", ci_yml)
        self.assertIn("apksigner verify", ci_yml)
        self.assertIn("zipalign -c -v 4", ci_yml)
        self.assertIn("detect_android_sdk", ci_yml)


class TestFlintV20BFailClosedPackagingMultiFileKitsAndFuzzSeeds(unittest.TestCase):
    def test_v20b_fail_closed_host_os_package_guard_wsl2_kits_plugin_kit_and_multifile_kits(self):
        """v20-B (#036, #107): Verifies fail-closed cmd_package host-OS guard for --profile windows/macos,
        WSL2 kit staging (.flint/packages + flint-lock.toml + run-wsl.sh -I), plugin-kit entry/[exports]/
        kit_verify_self() finalization, multi-file kit imports without _flint_kit_* flattening, mobile
        APK/IPA -I .flint/packages/<kit>/src paths, upfront ci.sh pkg-cache, and all 9 fuzz corpus seeds."""
        import flint_pkg

        mojo_bin, mojo_env = flint_cli._resolve_mojo_env(ROOT)

        with tempfile.TemporaryDirectory(prefix="flint-v20b-pkg-") as td:
            base = Path(td)

            # 1. Fail-closed cmd_package() host-OS guard: --profile windows and --profile macos MUST fail on Linux
            guard_proj = base / "guard_game"
            (guard_proj / "src").mkdir(parents=True)
            (guard_proj / "src" / "main.mojo").write_text("def main():\n    pass\n", encoding="utf-8")
            (guard_proj / "flint.toml").write_text(
                '[project]\nname = "GuardGame"\nversion = "1.0.0"\nentry = "src/main.mojo"\n\n'
                '[build_profiles.windows]\nplatform = "windows"\noptimization = "O1"\n\n'
                '[build_profiles.macos]\nplatform = "macos"\noptimization = "O1"\n\n'
                '[build_profiles.wsl2]\nplatform = "windows-wsl2"\noptimization = "O1"\n',
                encoding="utf-8",
            )
            linux_env = {**os.environ, "FLINT_PACKAGE_HOST_OS_OVERRIDE": "Linux"}
            for prof, expected_tok in (("windows", ".exe"), ("macos", ".app")):
                res = subprocess.run(
                    ["bash", str(TOOLS / "flint.sh"), "package", "--profile", prof],
                    cwd=str(guard_proj),
                    env=linux_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0, f"--profile {prof} MUST fail closed on Linux")
                self.assertIn("Refusing to wrap", res.stderr)
                self.assertIn(expected_tok, res.stderr)
                self.assertFalse((guard_proj / "build" / "packages" / prof).exists())

            # 2. plugin-kit scaffolding via tools/flint.sh new emits entry, [exports], defaultable __init__, and kit_verify_self()
            kit_proj = base / "my-awesome-kit"
            kres = subprocess.run(
                ["bash", str(TOOLS / "flint.sh"), "new", str(kit_proj), "--template", "plugin-kit"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(kres.returncode, 0, f"flint.sh new --template plugin-kit failed:\n{kres.stdout}\n{kres.stderr}")
            pkg_meta = flint_pkg.parse_flint_pkg_toml(kit_proj / "flint-pkg.toml")
            self.assertEqual(pkg_meta["package"].get("entry"), "src/my_awesome_kit/plugin.mojo")
            self.assertIn("KitPlugin", pkg_meta["exports"].get("plugins", []))
            plugin_src = (kit_proj / "src" / "my_awesome_kit" / "plugin.mojo").read_text(encoding="utf-8")
            self.assertIn("def kit_verify_self() -> Bool:", plugin_src)
            self.assertIn("def __init__(out self, enabled: Bool = True):", plugin_src)
            if mojo_bin:
                ver_standalone = flint_pkg.pkg_verify(kit_proj, compile_werror=True, root=ROOT)
                self.assertTrue(ver_standalone["ok"], f"Standalone plugin-kit pkg_verify failed: {ver_standalone}")

            # 3. Multi-file kit with sibling helper module imports cleanly without `_flint_kit_*` flattening
            multi_src = base / "multi-mod-kit"
            (multi_src / "src" / "multi_mod_kit").mkdir(parents=True)
            (multi_src / "flint-pkg.toml").write_text(
                '[package]\n'
                'name = "multi-mod-kit"\n'
                'version = "1.0.0"\n'
                'license = "Apache-2.0"\n'
                'flint_version = ">=5.0.0"\n'
                'zero_c_deps = true\n'
                'targets = ["native", "studio"]\n'
                'entry = "src/multi_mod_kit/plugin.mojo"\n\n'
                '[exports]\n'
                'plugins = ["MultiModKitPlugin"]\n\n'
                '[dependencies]\n',
                encoding="utf-8",
            )
            (multi_src / "src" / "multi_mod_kit" / "__init__.mojo").write_text('"""multi_mod_kit"""\n', encoding="utf-8")
            (multi_src / "src" / "multi_mod_kit" / "helper.mojo").write_text(
                "def magic_kit_value() -> Int:\n    return 2026\n",
                encoding="utf-8",
            )
            (multi_src / "src" / "multi_mod_kit" / "plugin.mojo").write_text(
                "from flint.app.engine_app import EngineApp, EnginePlugin\n"
                "from multi_mod_kit.helper import magic_kit_value\n\n"
                "struct MultiModKitPlugin(EnginePlugin, Copyable, Movable):\n"
                "    var val: Int\n\n"
                "    def __init__(out self):\n"
                "        self.val = magic_kit_value()\n\n"
                "    def build(self, mut app: EngineApp):\n"
                "        _ = app\n"
                "        _ = self.val\n\n"
                "def kit_verify_self() -> Bool:\n"
                "    var p = MultiModKitPlugin()\n"
                "    return p.val == 2026\n",
                encoding="utf-8",
            )

            game_proj = base / "multi_kit_game"
            (game_proj / "src").mkdir(parents=True)
            (game_proj / "flint.toml").write_text(
                '[project]\nname = "MultiKitGame"\nversion = "1.0.0"\nentry = "src/main.mojo"\n\n'
                '[build_profiles.wsl2]\nplatform = "windows-wsl2"\noptimization = "O1"\n',
                encoding="utf-8",
            )
            (game_proj / "src" / "main.mojo").write_text(
                "from flint.app.engine_app import AppConfig, EngineApp\n"
                "from flint_kits_registry import COMPILED_FLINT_KIT_PLUGIN_COUNT, register_installed_kit_plugins\n\n"
                "def main():\n"
                '    var app = EngineApp(AppConfig(title="mk", headless=True, worker_threads=0))\n'
                "    _ = register_installed_kit_plugins(app)\n"
                "    _ = COMPILED_FLINT_KIT_PLUGIN_COUNT\n"
                "    app.shutdown()\n",
                encoding="utf-8",
            )
            add_res = flint_pkg.pkg_add(game_proj, f"path:{multi_src}")
            self.assertTrue(add_res["ok"])
            reg_src = (game_proj / ".flint" / "packages" / "flint_kits_registry.mojo").read_text(encoding="utf-8")
            self.assertIn("from multi_mod_kit.plugin import MultiModKitPlugin", reg_src)
            self.assertEqual(list((game_proj / ".flint" / "packages").glob("_flint_kit_*.mojo")), [])

            inc_paths = [str(p) for p in flint_pkg.collect_kit_include_paths(game_proj)]
            self.assertIn(str((game_proj / ".flint" / "packages").resolve()), inc_paths)
            self.assertIn(str((game_proj / ".flint" / "packages" / "multi-mod-kit" / "src").resolve()), inc_paths)

            # 4. Mobile APK & IPA cross_compile_cmd include -I .flint/packages and per-kit -I .flint/packages/<kit>/src
            apk_rep = flint_pkg.package_android_apk(game_proj, base / "out_apk", dry_run=True)
            self.assertTrue(apk_rep["ok"])
            apk_plan = json.loads(Path(apk_rep["build_plan"]).read_text(encoding="utf-8"))
            apk_cmd = apk_plan["cross_compile_cmd"]
            self.assertIn(str((game_proj / ".flint" / "packages").resolve()), apk_cmd)
            self.assertIn(str((game_proj / ".flint" / "packages" / "multi-mod-kit" / "src").resolve()), apk_cmd)

            ipa_rep = flint_pkg.package_ios_ipa(game_proj, base / "out_ipa", dry_run=True)
            self.assertTrue(ipa_rep["ok"])
            ipa_plan = json.loads(Path(ipa_rep["build_plan"]).read_text(encoding="utf-8"))
            ipa_cmd = ipa_plan["cross_compile_cmd"]
            self.assertIn(str((game_proj / ".flint" / "packages").resolve()), ipa_cmd)
            self.assertIn(str((game_proj / ".flint" / "packages" / "multi-mod-kit" / "src").resolve()), ipa_cmd)

            if mojo_bin:
                # Verify multi-file kit compiles & runs via pkg_verify(--Werror)
                ver_multi = flint_pkg.pkg_verify(game_proj, compile_werror=True, root=ROOT)
                self.assertTrue(ver_multi["ok"], f"Multi-file kit pkg_verify failed: {ver_multi}")

                # Verify windows-wsl2 staging copies .flint/packages + flint-lock.toml & generates run-wsl.sh with -I .flint/packages
                wsl_out = base / "out_wsl2"
                wres = subprocess.run(
                    ["bash", str(TOOLS / "flint.sh"), "package", "--profile", "wsl2", "--out", str(wsl_out)],
                    cwd=str(game_proj),
                    env=mojo_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(wres.returncode, 0, f"windows-wsl2 package failed:\n{wres.stdout}\n{wres.stderr}")
                self.assertTrue((wsl_out / "wsl-source" / "game" / ".flint" / "packages" / "flint_kits_registry.mojo").is_file())
                self.assertTrue((wsl_out / "wsl-source" / "game" / "flint-lock.toml").is_file())
                run_wsl = (wsl_out / "run-wsl.sh").read_text(encoding="utf-8")
                self.assertIn("$kit/game/.flint/packages", run_wsl)
                self.assertIn('pkg_incs+=(-I "$kit_src")', run_wsl)

        # 5. (#107) All 9 fuzz corpus targets have committed seeds in tests/fuzz_corpus/ and ci.sh runs pkg-cache upfront
        corpus_dir = ROOT / "tests" / "fuzz_corpus"
        for seed_name in (
            "flpk_minimal.flpk",
            "b3dm_minimal.b3dm",
            "webp_minimal.webp",
            "mp4_minimal.mp4",
            "dxf_minimal.dxf",
            "net_minimal.pkt",
            "exr_minimal.exr",
            "glb_minimal.glb",
            "usd_minimal.usda",
        ):
            sp = corpus_dir / seed_name
            self.assertTrue(sp.is_file() and sp.stat().st_size > 0, f"Missing fuzz corpus seed: {sp}")

        ci_sh_src = (TOOLS / "ci.sh").read_text(encoding="utf-8")
        self.assertLess(
            ci_sh_src.index("pkg-cache --strict"),
            ci_sh_src.index('if [[ "$pr_fast" -eq 1 ]]'),
            "tools/ci.sh must run pkg-cache --strict && pkg-cache --verify --strict upfront before --pr-fast branch",
        )
        self.assertIn("FLINT_FUZZ_REQUIRE_CORPUS=1", ci_sh_src)

    def test_v21b_cli_kits_and_ci_fuzz_coverage(self):
        """Verifies v21-B (#036, #107):
          1. `scaffold_project(..., template='plugin-kit')` directly emits `entry`, `[exports]`,
             defaultable `KitPlugin.__init__`, and `kit_verify_self()` matching `flint_pkg.ensure_plugin_kit_scaffold`.
          2. `_STUDIO_GAME_RUN_SH` (`tools/run.sh`) includes `-I .flint/packages` and per-kit `-I .flint/packages/*/src`.
          3. `_cmd_test`, `_is_binary_fresh`, `_compile_mojo_incremental`, and `_stage_native_release_payload`
             wire `flint_pkg.collect_kit_include_paths(project_dir)` and detect kit edits cleanly.
          4. EVERY suite in `CORE_TEST_SUITES` (including `test_flint_v11g_studio_hardening` and
             `test_flint_v11g_media_and_ui`) maps into `compute_ci_plan` and `tools/ci.sh` with zero omissions.
          5. Editing `tests/fuzz_corpus/flpk_minimal.flpk` triggers `run_fuzz=True` in `compute_ci_plan`.
        """
        import flint_pkg

        # 1. (#036) Direct `scaffold_project(..., template="plugin-kit")` parity with `ensure_plugin_kit_scaffold`
        with tempfile.TemporaryDirectory(prefix="flint-v21b-kits-") as tmp:
            base = Path(tmp)
            kit_proj = base / "direct-kit"
            rep = flint_cli.scaffold_project(kit_proj, template="plugin-kit", sdk_root=ROOT)
            self.assertTrue(rep["ok"])
            meta = flint_pkg.parse_flint_pkg_toml(kit_proj / "flint-pkg.toml")
            self.assertEqual(meta["package"].get("entry"), "src/direct_kit/plugin.mojo")
            self.assertEqual(meta["exports"].get("plugins"), ["KitPlugin"])
            psrc = (kit_proj / "src" / "direct_kit" / "plugin.mojo").read_text(encoding="utf-8")
            self.assertIn("def __init__(out self, enabled: Bool = True):", psrc)
            self.assertIn("def kit_verify_self() -> Bool:", psrc)
            ens = flint_pkg.ensure_plugin_kit_scaffold(kit_proj)
            self.assertTrue(ens["ok"])
            self.assertFalse(ens["updated"], f"scaffold_project should already match ensure_plugin_kit_scaffold: {ens}")

            # 2. (#036) `_STUDIO_GAME_RUN_SH` passes bash -n and adds per-kit `-I .flint/packages/*/src`
            game_proj = base / "kit-game"
            flint_cli.scaffold_project(game_proj, template="studio-game", sdk_root=ROOT)
            run_sh = game_proj / "tools" / "run.sh"
            run_sh_txt = run_sh.read_text(encoding="utf-8")
            self.assertIn(".flint/packages", run_sh_txt)
            self.assertIn("${_kit_dir}/src", run_sh_txt)
            bn = subprocess.run(["bash", "-n", str(run_sh)], capture_output=True, text=True, check=False)
            self.assertEqual(bn.returncode, 0, bn.stderr)

            # 3. (#036) Wire multi-file kit into project -> `_cmd_test`, `_is_binary_fresh`, `_compile_mojo_incremental`
            multi_src = base / "demo-kit"
            (multi_src / "src" / "demo_kit").mkdir(parents=True)
            (multi_src / "flint-pkg.toml").write_text(
                '[package]\nname = "demo-kit"\nversion = "1.0.0"\nlicense = "Apache-2.0"\n'
                'flint_version = ">=5.0.0"\nzero_c_deps = true\ntargets = ["native"]\n'
                'entry = "src/demo_kit/plugin.mojo"\n\n[exports]\nplugins = ["DemoKitPlugin"]\n\n[dependencies]\n',
                encoding="utf-8",
            )
            (multi_src / "src" / "demo_kit" / "__init__.mojo").write_text('"""demo_kit"""\n', encoding="utf-8")
            (multi_src / "src" / "demo_kit" / "helper.mojo").write_text("def kit_val() -> Int:\n    return 77\n", encoding="utf-8")
            (multi_src / "src" / "demo_kit" / "plugin.mojo").write_text(
                "from flint.app.engine_app import EngineApp, EnginePlugin\n"
                "from demo_kit.helper import kit_val\n\n"
                "struct DemoKitPlugin(EnginePlugin, Copyable, Movable):\n"
                "    var v: Int\n"
                "    def __init__(out self):\n        self.v = kit_val()\n"
                "    def build(self, mut app: EngineApp):\n        _ = app\n\n"
                "def kit_verify_self() -> Bool:\n    return DemoKitPlugin().v == 77\n",
                encoding="utf-8",
            )
            add_r = flint_pkg.pkg_add(game_proj, f"path:{multi_src}")
            self.assertTrue(add_r["ok"], add_r)
            kit_src_inc = str((game_proj / ".flint" / "packages" / "demo-kit" / "src").resolve())

            # `_cmd_test --dry-run --json` includes per-kit `-I` paths!
            (game_proj / "tests").mkdir(exist_ok=True)
            test_mojo = game_proj / "tests" / "test_uses_kit.mojo"
            test_mojo.write_text(
                "from demo_kit.helper import kit_val\n"
                "from std.testing import assert_equal\n\n"
                "def main() raises:\n    assert_equal(kit_val(), 77)\n",
                encoding="utf-8",
            )
            tproc = subprocess.run(
                [sys.executable, str(TOOLS / "flint_cli.py"), "test", "--project", str(game_proj), "--dry-run", "--json"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(tproc.returncode, 0, tproc.stdout + tproc.stderr)
            tdata = json.loads(tproc.stdout)
            self.assertTrue(tdata["ok"])
            t_cmd = tdata["tests"][0]["build_cmd"]
            self.assertIn(kit_src_inc, t_cmd, f"Expected per-kit -I in flint test build_cmd: {t_cmd}")

            # `_is_binary_fresh` invalidates when a kit helper `.mojo` is modified (mtime & SHA-256 modes!)
            fake_bin = game_proj / "build" / "test_uses_kit"
            fake_bin.parent.mkdir(parents=True, exist_ok=True)
            fake_bin.write_bytes(b"ELF")
            os.chmod(fake_bin, 0o755)
            env_base = dict(os.environ)
            Path(f"{fake_bin}.opt").write_text(flint_cli._compute_opt_tag("-O1", env_base, ROOT) + "\n", encoding="utf-8")
            kit_helper_installed = game_proj / ".flint" / "packages" / "demo-kit" / "src" / "demo_kit" / "helper.mojo"
            now = time.time()
            os.utime(test_mojo, (now - 20, now - 20))
            os.utime(kit_helper_installed, (now - 20, now - 20))
            os.utime(fake_bin, (now - 5, now - 5))
            kit_incs = flint_pkg.collect_kit_include_paths(game_proj)
            flint_import_graph.write_hash_manifest(test_mojo, fake_bin, [ROOT / "src", game_proj / "src", *kit_incs], exclude_build_stamp=True, root=ROOT)
            self.assertTrue(
                flint_cli._is_binary_fresh(test_mojo, fake_bin, "-O1", env_base, now - 30, now - 30, root=ROOT, cwd=game_proj)
            )
            # Editing the kit helper MUST mark binary stale (both SHA-256 and mtime fallback)!
            kit_helper_installed.write_text("def kit_val() -> Int:\n    return 88\n", encoding="utf-8")
            os.utime(kit_helper_installed, (now + 10, now + 10))
            self.assertFalse(
                flint_cli._is_binary_fresh(test_mojo, fake_bin, "-O1", env_base, now - 30, now - 30, root=ROOT, cwd=game_proj),
                "SHA-256 freshness MUST invalidate binary when an installed kit source changes",
            )
            env_naive = dict(env_base, FLINT_NAIVE_FRESHNESS="1")
            Path(f"{fake_bin}.opt").write_text(flint_cli._compute_opt_tag("-O1", env_naive, ROOT) + "\n", encoding="utf-8")
            self.assertFalse(
                flint_cli._is_binary_fresh(test_mojo, fake_bin, "-O1", env_naive, now - 30, now - 30, root=ROOT, cwd=game_proj),
                "mtime freshness fallback MUST invalidate binary when an installed kit source changes",
            )

            # `_stage_native_release_payload` stages gameplay.so cleanly on Linux when prebuilt (without flint.sh package)
            lin_proj = base / "lin_stage_proj"
            (lin_proj / "build").mkdir(parents=True)
            (lin_proj / "build" / "lin_stage_proj").write_bytes(b"\x7fELF" + b"\x00" * 32)
            os.chmod(lin_proj / "build" / "lin_stage_proj", 0o755)
            (lin_proj / "build" / "gameplay.so").write_bytes(b"\x7fELF" + b"\x00" * 32)
            cmds_l: List[List[str]] = []
            exec_l: List[Dict[str, Any]] = []
            l_res = flint_cli._stage_native_release_payload(
                lin_proj, "lin_stage_proj", "lin-stage-proj", {}, None,
                base / "l_out" / "bin", base / "l_out" / "lib", base / "l_out" / "assets",
                ROOT, False, cmds_l, exec_l, target_os="linux",
            )
            self.assertTrue(l_res["binary_staged"])
            self.assertTrue(l_res["gameplay_bundled"])
            self.assertTrue((base / "l_out" / "lib" / "gameplay.so").is_file())

        # 4. (#107) EVERY suite in CORE_TEST_SUITES maps into compute_ci_plan AND tools/ci.sh (zero silent omissions!)
        core_suites = flint_import_graph._parse_core_suites(ROOT)
        self.assertGreaterEqual(len(core_suites), 15)
        self.assertIn("test_flint_v11g_studio_hardening", core_suites)
        self.assertIn("test_flint_v11g_media_and_ui", core_suites)

        ci_sh_src = (TOOLS / "ci.sh").read_text(encoding="utf-8")
        self.assertIn("test_flint_v11g_studio_hardening", ci_sh_src)
        self.assertIn("test_flint_v11g_media_and_ui", ci_sh_src)
        self.assertIn("tests/test_flint_v*_*.mojo", ci_sh_src)

        for suite_name in core_suites:
            plan = flint_import_graph.compute_ci_plan(
                root=ROOT, changed_files=[f"tests/{suite_name}.mojo"], base_ref="HEAD"
            )
            self.assertTrue(plan["ok"])
            self.assertIn(suite_name, plan["impacted_core_suites"], f"CORE_TEST_SUITES entry missing from impacted_core_suites: {suite_name}")
            self.assertTrue(
                len(plan["ci_suite_tokens"]) > 0,
                f"CORE_TEST_SUITES entry '{suite_name}' silently dropped from ci_suite_tokens!",
            )
            if suite_name == "test_flint_v11g_studio_hardening":
                self.assertIn("v11g_studio_hardening", plan["ci_suite_tokens"])
            elif suite_name == "test_flint_v11g_media_and_ui":
                self.assertIn("v11g_media_and_ui", plan["ci_suite_tokens"])

        # 5. (#107) Editing tests/fuzz_corpus/flpk_minimal.flpk triggers run_fuzz=True
        fuzz_plan = flint_import_graph.compute_ci_plan(
            root=ROOT, changed_files=["tests/fuzz_corpus/flpk_minimal.flpk"], base_ref="HEAD"
        )
        self.assertTrue(fuzz_plan["ok"])
        self.assertTrue(fuzz_plan["run_fuzz"], "Editing tests/fuzz_corpus/flpk_minimal.flpk MUST set run_fuzz=True")

    def test_v22g_publish_fail_closed_distributors_studio_game_and_ci_hardening(self) -> None:
        """v22-G: fail-closed AppImage/Flatpak publish, Windows ZIP/SHA256/NSIS, studio-game executable_dir(), CI cache & smoke hardening."""
        import hashlib
        import zipfile
        from unittest import mock

        # 1. (#108) _STUDIO_GAME_MAIN_MOJO resolves Contents/Resources & ../ via executable_dir(), no hardcoded build/gameplay.so, win-64 in pixi.toml
        self.assertIn("executable_dir", flint_cli._STUDIO_GAME_MAIN_MOJO)
        self.assertIn("Contents/Resources", flint_cli._STUDIO_GAME_MAIN_MOJO)
        self.assertIn("_resolve_content_root", flint_cli._STUDIO_GAME_MAIN_MOJO)

        with tempfile.TemporaryDirectory(prefix="flint_v22g_cli_") as td:
            base = Path(td)
            scaf_dir = base / "studio_sample"
            rep = flint_cli.scaffold_project(scaf_dir, template="studio-game", name="studio_sample")
            self.assertTrue(rep["ok"])
            flint_toml = (scaf_dir / "flint.toml").read_text(encoding="utf-8")
            self.assertNotIn('gameplay_output = "build/gameplay.so"', flint_toml)
            pixi_toml = (scaf_dir / "pixi.toml").read_text(encoding="utf-8")
            self.assertIn('"win-64"', pixi_toml)

            # Prepare a minimal publishable project with prebuilt fake binary (no flint.toml so Linux stages prebuilt ELF directly)
            pub_proj = base / "pub_game"
            (pub_proj / "build").mkdir(parents=True)
            (pub_proj / "assets").mkdir(parents=True)
            (pub_proj / "assets" / "hello.txt").write_text("hi\n", encoding="utf-8")
            elf_bin = pub_proj / "build" / "pub_game"
            elf_bin.write_bytes(b"\x7fELF" + b"\x00" * 64)
            os.chmod(elf_bin, 0o755)
            exe_bin = pub_proj / "build" / "pub_game.exe"
            exe_bin.write_bytes(b"MZ" + b"\x00" * 64)

            # 2. (#036) AppImage fails closed when appimagetool is missing or exits non-zero
            orig_which = flint_cli.shutil.which
            with mock.patch.object(flint_cli.shutil, "which", side_effect=lambda c: None if c == "appimagetool" else orig_which(c)):
                r_miss = flint_cli.publish_project(
                    "appimage", project_dir=pub_proj, out_dir=base / "out_ai_miss",
                    dry_run=False, root=ROOT,
                )
            self.assertFalse(r_miss["ok"])
            self.assertFalse(r_miss["bundle_built"])
            self.assertIn("appimagetool", r_miss.get("error", ""))

            # Explicit dir_only=True succeeds with bundle_built=False
            with mock.patch.object(flint_cli.shutil, "which", side_effect=lambda c: None if c == "appimagetool" else orig_which(c)):
                r_dir = flint_cli.publish_project(
                    "appimage", project_dir=pub_proj, out_dir=base / "out_ai_dir",
                    dry_run=False, dir_only=True, root=ROOT,
                )
            self.assertTrue(r_dir["ok"])
            self.assertFalse(r_dir["bundle_built"])
            self.assertTrue((Path(r_dir["manifest"]["appdir"]) / "AppRun").is_file())

            # Failing appimagetool executable MUST fail closed
            fake_bin_dir = base / "fake_tools"
            fake_bin_dir.mkdir()
            fail_ai = fake_bin_dir / "appimagetool"
            fail_ai.write_text("#!/bin/sh\necho boom >&2\nexit 7\n", encoding="utf-8")
            os.chmod(fail_ai, 0o755)
            with mock.patch.object(flint_cli.shutil, "which", side_effect=lambda c: str(fail_ai) if c == "appimagetool" else orig_which(c)):
                r_fail = flint_cli.publish_project(
                    "appimage", project_dir=pub_proj, out_dir=base / "out_ai_fail",
                    dry_run=False, root=ROOT,
                )
            self.assertFalse(r_fail["ok"])
            self.assertFalse(r_fail["bundle_built"])
            self.assertIn("exit 7", r_fail.get("error", ""))

            # Succeeding appimagetool sets ok=True, bundle_built=True, SHA256SUMS.txt
            ok_ai = fake_bin_dir / "appimagetool_ok"
            ok_ai.write_text('#!/bin/sh\nprintf "AI_BIN" > "$2"\nexit 0\n', encoding="utf-8")
            os.chmod(ok_ai, 0o755)
            with mock.patch.object(flint_cli.shutil, "which", side_effect=lambda c: str(ok_ai) if c == "appimagetool" else orig_which(c)):
                r_ok = flint_cli.publish_project(
                    "appimage", project_dir=pub_proj, out_dir=base / "out_ai_ok",
                    dry_run=False, root=ROOT,
                )
            self.assertTrue(r_ok["ok"])
            self.assertTrue(r_ok["bundle_built"])
            self.assertTrue((base / "out_ai_ok" / "SHA256SUMS.txt").is_file())

            # 3. (#036) Flatpak fails closed when flatpak-builder is missing or fails, succeeds with flatpak build-bundle -> .flatpak
            with mock.patch.object(flint_cli.shutil, "which", side_effect=lambda c: None if c in ("flatpak-builder", "flatpak") else orig_which(c)):
                r_fp_miss = flint_cli.publish_project(
                    "flatpak", project_dir=pub_proj, out_dir=base / "out_fp_miss",
                    dry_run=False, root=ROOT,
                )
            self.assertFalse(r_fp_miss["ok"])
            self.assertFalse(r_fp_miss["bundle_built"])
            self.assertIn("flatpak-builder", r_fp_miss.get("error", ""))

            ok_fpb = fake_bin_dir / "flatpak-builder"
            ok_fpb.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(ok_fpb, 0o755)
            ok_fp = fake_bin_dir / "flatpak"
            ok_fp.write_text('#!/bin/sh\n# flatpak build-bundle <repo> <out.flatpak> <app_id>\nprintf "FLATPAK_BUNDLE" > "$3"\nexit 0\n', encoding="utf-8")
            os.chmod(ok_fp, 0o755)

            def _fp_which(cmd: str) -> Optional[str]:
                if cmd == "flatpak-builder":
                    return str(ok_fpb)
                if cmd == "flatpak":
                    return str(ok_fp)
                return orig_which(cmd)

            with mock.patch.object(flint_cli.shutil, "which", side_effect=_fp_which):
                r_fp_ok = flint_cli.publish_project(
                    "flatpak", project_dir=pub_proj, out_dir=base / "out_fp_ok",
                    dry_run=False, root=ROOT,
                )
            self.assertTrue(r_fp_ok["ok"])
            self.assertTrue(r_fp_ok["bundle_built"])
            self.assertTrue(Path(r_fp_ok["manifest"]["output_flatpak"]).is_file())
            self.assertTrue((base / "out_fp_ok" / "SHA256SUMS.txt").is_file())

            # 4. (#036) Windows native distributor produces portable .zip + verified SHA256SUMS.txt + NSIS .nsi
            r_win = flint_cli.publish_project(
                "windows", project_dir=pub_proj, out_dir=base / "out_win",
                dry_run=False, root=ROOT,
            )
            self.assertTrue(r_win["ok"])
            self.assertTrue(r_win["bundle_built"])
            win_zip = Path(r_win["manifest"]["portable_zip"])
            self.assertTrue(win_zip.is_file())
            with zipfile.ZipFile(win_zip, "r") as zf:
                znames = set(zf.namelist())
                self.assertTrue(any(n.endswith("bin/pub_game.exe") for n in znames))
                self.assertTrue(any(n.endswith("assets/hello.txt") for n in znames))
            win_sums = (base / "out_win" / "SHA256SUMS.txt").read_text(encoding="utf-8")
            expected_digest = hashlib.sha256(win_zip.read_bytes()).hexdigest()
            self.assertIn(f"{expected_digest}  {win_zip.name}", win_sums)
            self.assertTrue(Path(r_win["manifest"]["nsis_script"]).is_file())

        # 5. (#107 & #031) CI workflow cache sidecars, macos-smoke fail-closed assertions, out-of-root studio-game publish smoke, flint.sh .so freshness
        ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("build/*.deps.sha256", ci_yml)
        self.assertIn("build/*.opt", ci_yml)
        self.assertIn("build/graphics-qualification/flint-flip-check.sha256", ci_yml)
        self.assertIn("if not cw_init:", ci_yml)
        self.assertIn("if not sc_ok:", ci_yml)
        self.assertIn("if not ca_opened or not ca_buf_configured:", ci_yml)
        self.assertGreaterEqual(ci_yml.count("--template studio-game"), 2)
        self.assertIn("publish macos", ci_yml)
        self.assertIn("publish windows", ci_yml)

        flint_sh = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        # Neither cmd_gameplay_so nor cmd_engine_so should pass redundant --no-fresh to compile_mojo --shared
        for fn_hdr in ("cmd_gameplay_so() {", "cmd_engine_so() {"):
            idx = flint_sh.find(fn_hdr)
            self.assertNotEqual(idx, -1, f"Missing {fn_hdr} in tools/flint.sh")
            end = flint_sh.find("\n}\n", idx)
            fn_body = flint_sh[idx : end if end != -1 else idx + 8000]
            self.assertIn("compile_mojo --shared", fn_body)
            self.assertNotIn("compile_mojo --shared --no-fresh", fn_body)

    def test_v23f_mobile_entry_shims_outer_dmg_itch_arch_appimage_and_ci_cache(self) -> None:
        """v23-F (#032, #036, #107): Verifies:
          1. (#032) Pure-Mojo Android/iOS auto-generated bootstrap shims (`@export("flint_android_main")`,
             `run_ios_application_main`), skip when user source already defines them, `--Werror` compile check,
             and non-dry-run NDK `android-apk-verify` CI workflow checks.
          2. (#036) Mocked `darwin` outer-`.dmg` `hdiutil` + `codesign`/`notarytool`/`stapler`,
             non-recursive `publish_project("itch")` zipping (no nested `*-win64.zip`), and host-arch AppImage naming.
          3. (#107) `pr-fast-gate` cache key includes `src/flint/**/*.mojo` + `tools/qualify_graphics.sh`,
             and `tools/flint.sh` + `flint_cli._compile_mojo_incremental` pass `-I build/pkgs` whenever `mojopkg=1`.
        """
        import zipfile
        from unittest import mock

        import flint_pkg

        with tempfile.TemporaryDirectory(prefix="flint_v23f_") as td:
            base = Path(td)

            # 1. (#032) Auto-generated Android & iOS entry shims + skip when user already defines entry
            std_proj = base / "std_mobile_game"
            (std_proj / "src").mkdir(parents=True)
            (std_proj / "src" / "main.mojo").write_text("def main():\n    pass\n", encoding="utf-8")
            (std_proj / "flint.toml").write_text(
                '[project]\nname = "StdMobile"\nversion = "1.0.0"\nentry = "src/main.mojo"\n',
                encoding="utf-8",
            )
            apk_rep = flint_pkg.package_android_apk(std_proj, base / "out_apk_std", dry_run=True, root=ROOT)
            ipa_rep = flint_pkg.package_ios_ipa(std_proj, base / "out_ipa_std", dry_run=True, root=ROOT)
            self.assertTrue(apk_rep["ok"])
            self.assertTrue(apk_rep["shim_generated"])
            apk_shim = Path(apk_rep["shim_path"])
            self.assertTrue(apk_shim.is_file())
            apk_shim_txt = apk_shim.read_text(encoding="utf-8")
            self.assertIn('@export("flint_android_main")', apk_shim_txt)
            self.assertIn("ANativeActivity_onCreate", apk_shim_txt)
            self.assertIn("register_android_main_entry", apk_shim_txt)
            self.assertIn("from main import main as _flint_user_main", apk_shim_txt)

            self.assertTrue(ipa_rep["ok"])
            self.assertTrue(ipa_rep["shim_generated"])
            ipa_shim = Path(ipa_rep["shim_path"])
            self.assertTrue(ipa_shim.is_file())
            ipa_shim_txt = ipa_shim.read_text(encoding="utf-8")
            self.assertIn("run_ios_application_main", ipa_shim_txt)
            self.assertIn("from flint.platform.ios_window import run_ios_application_main", ipa_shim_txt)
            self.assertIn("from main import main as _flint_user_main", ipa_shim_txt)

            # Compile both auto-generated shims with real Mojo 1.3 --Werror
            mojo_bin, mojo_env = flint_cli._resolve_mojo_env(ROOT)
            if mojo_bin:
                host_so = base / "libstd_android.so"
                p_and = subprocess.run(
                    [
                        mojo_bin, "build", str(apk_shim), "--emit", "shared-lib",
                        "-I", str(ROOT / "src"), "-I", str(std_proj / "src"),
                        "-O1", "--fp-mode", "contract=off", "--Werror", "-o", str(host_so),
                    ],
                    env=mojo_env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_and.returncode, 0, f"Android shim --Werror build failed:\n{p_and.stdout}\n{p_and.stderr}")
                host_ios = base / "std_ios_bin"
                p_ios = subprocess.run(
                    [
                        mojo_bin, "build", str(ipa_shim),
                        "-I", str(ROOT / "src"), "-I", str(std_proj / "src"),
                        "-O1", "--fp-mode", "contract=off", "--Werror", "-o", str(host_ios),
                    ],
                    env=mojo_env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_ios.returncode, 0, f"iOS shim --Werror build failed:\n{p_ios.stdout}\n{p_ios.stderr}")

            # Skip shim injection when user already defines @export("flint_android_main") or run_ios_application_main
            custom_proj = base / "custom_mobile_game"
            (custom_proj / "src").mkdir(parents=True)
            (custom_proj / "src" / "main.mojo").write_text(
                '@export("flint_android_main")\n'
                'def flint_android_main(p: Int) abi("C"):\n    _ = p\n'
                'def main():\n    _ = run_ios_application_main()\n',
                encoding="utf-8",
            )
            apk_skip = flint_pkg.package_android_apk(custom_proj, base / "out_apk_skip", dry_run=True, root=ROOT)
            ipa_skip = flint_pkg.package_ios_ipa(custom_proj, base / "out_ipa_skip", dry_run=True, root=ROOT)
            self.assertFalse(apk_skip["shim_generated"])
            self.assertEqual(apk_skip["shim_path"], "")
            self.assertFalse(ipa_skip["shim_generated"])
            self.assertEqual(ipa_skip["shim_path"], "")

            # 2. (#036) Mocked darwin outer-.dmg hdiutil + codesign + notarytool + stapler
            pub_proj = base / "pub_game"
            (pub_proj / "build").mkdir(parents=True)
            (pub_proj / "assets").mkdir(parents=True)
            (pub_proj / "assets" / "hello.txt").write_text("hi\n", encoding="utf-8")
            mac_bin = pub_proj / "build" / "pub_game"
            mac_bin.write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 64)
            os.chmod(mac_bin, 0o755)
            exe_bin = pub_proj / "build" / "pub_game.exe"
            exe_bin.write_bytes(b"MZ" + b"\x00" * 64)

            recorded_cmds: List[List[str]] = []
            orig_run = flint_cli.subprocess.run
            orig_which = flint_cli.shutil.which

            def _mock_darwin_run(cmd, *args, **kwargs):
                if isinstance(cmd, (list, tuple)) and cmd:
                    head = Path(str(cmd[0])).name
                    if head in ("codesign", "ditto", "xcrun", "hdiutil"):
                        recorded_cmds.append([str(c) for c in cmd])
                        if head == "hdiutil" and len(cmd) >= 2:
                            dmg_target = Path(str(cmd[-1]))
                            dmg_target.parent.mkdir(parents=True, exist_ok=True)
                            dmg_target.write_bytes(b"UDZO_FAKE_DMG_BYTES")
                        elif head == "ditto" and len(cmd) >= 2:
                            Path(str(cmd[-1])).write_bytes(b"PK\x03\x04FAKE")
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                return orig_run(cmd, *args, **kwargs)

            def _mock_darwin_which(cmd: str) -> Optional[str]:
                if cmd in ("codesign", "xcrun", "hdiutil", "ditto"):
                    return f"/usr/bin/{cmd}"
                return orig_which(cmd)

            with (
                mock.patch.object(flint_cli.sys, "platform", "darwin"),
                mock.patch.object(flint_cli.shutil, "which", side_effect=_mock_darwin_which),
                mock.patch.object(flint_cli.subprocess, "run", side_effect=_mock_darwin_run),
                mock.patch.dict(
                    os.environ,
                    {
                        "FLINT_SIGN_RELEASE": "1",
                        "APPLE_SIGNING_IDENTITY": "Developer ID Application: Flint (TEAM99)",
                        "APPLE_NOTARY_PROFILE": "flint-ci-notary",
                    },
                    clear=False,
                ),
            ):
                mac_rep = flint_cli.publish_project(
                    "macos",
                    project_dir=pub_proj,
                    out_dir=base / "out_macos_signed",
                    dry_run=False,
                    root=ROOT,
                )
            self.assertTrue(mac_rep["ok"], mac_rep)
            self.assertTrue(mac_rep["bundle_built"])
            self.assertTrue(mac_rep["dmg_signed"])
            self.assertTrue(mac_rep["dmg_notarized"])
            self.assertTrue(mac_rep["manifest"]["dmg_signed"])
            self.assertTrue(mac_rep["manifest"]["dmg_notarized"])
            dmg_path = Path(mac_rep["manifest"]["output_dmg"])
            self.assertTrue(dmg_path.is_file())
            # Verify hdiutil -> codesign(dmg) -> notarytool(dmg) -> stapler(dmg) execution order
            idx_hdiutil = next(i for i, c in enumerate(recorded_cmds) if c[0] == "hdiutil")
            idx_dmg_sign = next(i for i, c in enumerate(recorded_cmds) if c[0] == "codesign" and str(dmg_path) in c)
            idx_dmg_notary = next(
                i for i, c in enumerate(recorded_cmds) if c[:3] == ["xcrun", "notarytool", "submit"] and str(dmg_path) in c
            )
            idx_dmg_staple = next(
                i for i, c in enumerate(recorded_cmds) if c[:3] == ["xcrun", "stapler", "staple"] and str(dmg_path) in c
            )
            self.assertLess(idx_hdiutil, idx_dmg_sign)
            self.assertLess(idx_dmg_sign, idx_dmg_notary)
            self.assertLess(idx_dmg_notary, idx_dmg_staple)

            # 3. (#036) publish_project("itch", itch_channel="windows") MUST NOT recursively embed *-win64.zip
            itch_out = base / "out_itch_win"
            itch_rep = flint_cli.publish_project(
                "itch",
                project_dir=pub_proj,
                out_dir=itch_out,
                itch_channel="windows",
                dry_run=False,
                root=ROOT,
            )
            self.assertTrue(itch_rep["ok"])
            itch_win_zip = itch_out / itch_rep["manifest"]["windows_zip"]
            self.assertTrue(itch_win_zip.is_file())
            with zipfile.ZipFile(itch_win_zip, "r") as zf:
                znames = zf.namelist()
                self.assertIn(".itch.toml", znames)
                self.assertIn("run.bat", znames)
                self.assertTrue(any(n.endswith("bin/pub_game.exe") for n in znames), znames)
                nested_zips = [n for n in znames if n.lower().endswith(".zip")]
                self.assertEqual(nested_zips, [], f"itch windows zip must not recursively embed archives: {nested_zips}")

            # 4. (#036) Host-arch AppImage naming via platform.machine()
            for mach, expected_arch in (("aarch64", "aarch64"), ("x86_64", "x86_64")):
                with mock.patch.object(flint_cli.platform, "machine", return_value=mach):
                    ai_rep = flint_cli.publish_project(
                        "appimage",
                        project_dir=pub_proj,
                        out_dir=base / f"out_ai_{expected_arch}",
                        dry_run=True,
                        root=ROOT,
                    )
                self.assertTrue(ai_rep["ok"])
                self.assertEqual(ai_rep["manifest"]["arch"], expected_arch)
                self.assertTrue(
                    ai_rep["manifest"]["output_appimage"].endswith(f"-{expected_arch}.AppImage"),
                    ai_rep["manifest"]["output_appimage"],
                )

            # 5. (#107) `_compile_mojo_incremental` passes `-I .../build/pkgs` whenever `_compute_opt_tag` stamps `mojopkg=1`
            fake_root = base / "fake_root"
            (fake_root / "src" / "flint").mkdir(parents=True)
            (fake_root / "tests").mkdir(parents=True)
            (fake_root / "build" / "pkgs" / "flint").mkdir(parents=True)
            (fake_root / "build" / "pkgs" / "flint" / "core.mojoc").write_bytes(b"MOJOC")
            sample_src = fake_root / "tests" / "sample.mojo"
            sample_src.write_text("def main():\n    pass\n", encoding="utf-8")
            arg_log = fake_root / "mojo_args.txt"
            fake_mojo = fake_root / "fake_mojo.sh"
            fake_mojo.write_text(
                "#!/bin/sh\n"
                f'printf "%s\\n" "$@" > "{arg_log}"\n'
                'out=""\n'
                'while [ $# -gt 0 ]; do\n'
                '  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi\n'
                'done\n'
                'printf "#!/bin/sh\\nexit 0\\n" > "$out"\n'
                'chmod +x "$out"\n',
                encoding="utf-8",
            )
            os.chmod(fake_mojo, 0o755)
            out_bin = fake_root / "build" / "sample_bin"
            inc_env = dict(os.environ, FLINT_USE_MOJOPKG="1", FLINT_NAIVE_FRESHNESS="1")
            pkgs = fake_root / "build" / "pkgs"
            marker = pkgs / "flint" / "__init__.mojo"
            marker.touch()
            ok_src, _, err_src, _ = flint_cli._compile_mojo_incremental(
                str(fake_mojo), sample_src, out_bin, "-O1", inc_env, 0.0, 0.0, force_build=True, root=fake_root
            )
            self.assertTrue(ok_src, err_src)
            src_args = arg_log.read_text(encoding="utf-8").splitlines()
            self.assertFalse(any(Path(arg).parts[-2:] == ("build", "pkgs") for arg in src_args))
            self.assertIn("mojopkg=0", Path(f"{out_bin}.opt").read_text(encoding="utf-8"))
            (pkgs / "flint.mojoc").write_bytes(b"MOJOC")
            self.assertFalse(flint_cli._has_mojopkg_cache(fake_root))
            marker.unlink()
            (pkgs / "flint.mojoc").write_bytes(b"")
            self.assertFalse(flint_cli._has_mojopkg_cache(fake_root))
            (pkgs / "flint.mojoc").write_bytes(b"MOJOC")
            ok_b, cached_b, err_b, _ = flint_cli._compile_mojo_incremental(
                str(fake_mojo), sample_src, out_bin, "-O1", inc_env, 0.0, 0.0, force_build=True, root=fake_root
            )
            self.assertTrue(ok_b, err_b)
            self.assertFalse(cached_b)
            logged_args = arg_log.read_text(encoding="utf-8").splitlines()
            opt_txt = Path(f"{out_bin}.opt").read_text(encoding="utf-8").strip()
            self.assertIn("mojopkg=1", opt_txt)
            self.assertIn("-I", logged_args)
            inc_vals = [logged_args[i + 1] for i in range(len(logged_args) - 1) if logged_args[i] == "-I"]
            self.assertTrue(
                any(v == "build/pkgs" or v.endswith("/build/pkgs") for v in inc_vals),
                f"Expected -I build/pkgs when mojopkg=1, got {inc_vals}",
            )

        # 6. (#032 & #107) CI workflow & flint.sh assertions
        ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        pr_fast_idx = ci_yml.find("pr-fast-gate:")
        cpu_idx = ci_yml.find("\n  cpu:\n")
        self.assertNotEqual(pr_fast_idx, -1)
        self.assertNotEqual(cpu_idx, -1)
        pr_fast_block = ci_yml[pr_fast_idx:cpu_idx]
        self.assertIn("'src/flint/**/*.mojo'", pr_fast_block)
        self.assertIn("'tools/qualify_graphics.sh'", pr_fast_block)
        self.assertIn("flint-v7-cache-${{ runner.os }}-${{ runner.arch }}-", pr_fast_block)

        apk_idx = ci_yml.find("android-apk-verify:")
        mac_idx = ci_yml.find("\n  macos-smoke:\n")
        self.assertNotEqual(apk_idx, -1)
        self.assertNotEqual(mac_idx, -1)
        apk_block = ci_yml[apk_idx:mac_idx]
        self.assertNotIn("--dry-run", apk_block, "android-apk-verify must run without --dry-run")
        self.assertIn("ANDROID_NDK_ROOT", apk_block)
        self.assertIn("sdkmanager", apk_block)
        self.assertIn("shim_generated", apk_block)
        self.assertIn("compiled_native", apk_block)

        flint_sh = (TOOLS / "flint.sh").read_text(encoding="utf-8")
        self.assertIn('inc_args+=("-I" "${ROOT}/build/pkgs")', flint_sh)
        self.assertIn('FLINT_USE_MOJOPKG="$use_mojopkg" compute_opt_tag', flint_sh)


class TestStudioGate(unittest.TestCase):
    def test_studio_cache_tracks_project_pin_without_invalidating_other_targets(self):
        with tempfile.TemporaryDirectory(prefix="flint-studio-pin-") as tmp:
            script = r"""
source tools/flint.sh
ROOT="$1"
CALLER_PWD="$ROOT"
mkdir -p "$ROOT/examples/studio" "$ROOT/src"
studio="$ROOT/examples/studio/main.mojo"
other="$ROOT/src/other.mojo"
touch "$studio" "$other"
_compute_flint_build_stamp() { printf '%s mojo 1.2.0' "$revision"; }
fake_compiler() {
    while [[ "$1" != -o ]]; do shift; done
    printf '%s' "$revision" > "$2"
}
MOJO_BIN=fake_compiler
revision=first
compile_mojo "$studio" "$ROOT/host"
compile_mojo "$other" "$ROOT/other"
is_binary_fresh "$studio" "$ROOT/host"
revision=second
is_binary_fresh "$other" "$ROOT/other"
compile_mojo "$studio" "$ROOT/host"
[[ "$(cat "$ROOT/host")" == second ]]
is_binary_fresh "$studio" "$ROOT/host"
"""
            result = subprocess.run(
                ["bash", "-c", script, "test", tmp], cwd=ROOT, capture_output=True, text=True,
                env=dict(os.environ, FLINT_LIB_ONLY="1", FLINT_NAIVE_FRESHNESS="1",
                         FLINT_FORCE_BUILD="0", FLINT_USE_MOJOPKG="0", FLINT_EMBED_ELF_NOTE="0"),
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_failed_suite_preserves_status_and_cleans_up_in_conditional(self):
        with tempfile.TemporaryDirectory(prefix="flint-studio-gate-") as tmp:
            suite = Path(tmp) / "test_failure"
            suite.write_text('#!/bin/sh\ntest -d "$XDG_STATE_HOME" || exit 42\nexit 37\n')
            suite.chmod(0o700)
            # A conditional suppresses Bash errexit throughout the function.
            proc = subprocess.run(
                ["bash", "-c", 'source tools/flint.sh; run_studio_suite_bin "$1" || exit $?', "test", str(suite)],
                cwd=ROOT,
                env=dict(os.environ, FLINT_LIB_ONLY="1", MOJO=sys.executable, TMPDIR=tmp),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 37, proc.stdout + proc.stderr)
            self.assertEqual(list(Path(tmp).glob("flint-studio-test-state.*")), [])


class TestFlintV34CrossOsCiAndMobileScaffolds(unittest.TestCase):
    def test_v34_mobile_scaffolds_wasm_static_and_cross_os_ci(self) -> None:
        """v34 Stream 4: Verifies `verify_mobile_scaffolds.py`, `test_wasm_browser_features.py --static-only`,
        and `.github/workflows/ci.yml` cross-OS CI matrix (`wasm-browser-e2e`, `macos-cross-verify`,
        `windows-x64-verify`) with pinned 40-char SHA actions."""
        import re
        import shutil

        import verify_mobile_scaffolds

        # 1. `tools/verify_mobile_scaffolds.py --json` passes cleanly with exit 0
        vproc = subprocess.run(
            [sys.executable, str(TOOLS / "verify_mobile_scaffolds.py"), "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(vproc.returncode, 0, f"verify_mobile_scaffolds.py failed:\n{vproc.stdout}\n{vproc.stderr}")
        vrep = json.loads(vproc.stdout)
        self.assertTrue(vrep["ok"], vrep)
        self.assertTrue(vrep["android"]["checks"]["jni_1to1_match"])
        self.assertTrue(vrep["android"]["checks"]["manifest_no_deprecated_package"])
        self.assertTrue(vrep["android"]["checks"]["audiofocus_loss_clears_has_audio_focus"])
        self.assertTrue(vrep["android"]["checks"]["abandon_audio_focus_guarded"])
        self.assertGreaterEqual(len(vrep["android"]["checks"]["expected_jni_symbols"]), 4)
        self.assertTrue(vrep["ios"]["checks"]["silgen_1to1_match"])
        self.assertTrue(vrep["ios"]["checks"]["plist_launch_screen"])
        self.assertTrue(vrep["ios"]["checks"]["weak_display_link_proxy"])
        self.assertTrue(vrep["ios"]["checks"]["view_did_disappear_invalidates_display_link"])
        self.assertTrue(vrep["ios"]["checks"]["deinit_invalidates_display_link"])
        self.assertGreaterEqual(len(vrep["ios"]["checks"]["swift_silgen_symbols"]), 7)

        # Negative test: breaking deprecated manifest package= or iOS @export parity MUST fail closed
        with tempfile.TemporaryDirectory(prefix="flint-v34-mobile-neg-") as td:
            fake_root = Path(td)
            shutil.copytree(ROOT / "templates" / "mobile", fake_root / "templates" / "mobile")
            (fake_root / "src" / "flint" / "platform").mkdir(parents=True)
            shutil.copy2(
                ROOT / "src" / "flint" / "platform" / "android_window.mojo",
                fake_root / "src" / "flint" / "platform" / "android_window.mojo",
            )
            shutil.copy2(
                ROOT / "src" / "flint" / "platform" / "ios_window.mojo",
                fake_root / "src" / "flint" / "platform" / "ios_window.mojo",
            )
            self.assertTrue(verify_mobile_scaffolds.verify_all(fake_root)["ok"])

            man_p = fake_root / "templates" / "mobile" / "android" / "AndroidManifest.xml"
            man_p.write_text(
                man_p.read_text(encoding="utf-8").replace(
                    "<manifest ", '<manifest package="com.flint.engine" ', 1
                ),
                encoding="utf-8",
            )
            ios_m = fake_root / "src" / "flint" / "platform" / "ios_window.mojo"
            ios_m.write_text(
                ios_m.read_text(encoding="utf-8").replace('\n@export("flint_ios_tick")', '\n# removed', 1),
                encoding="utf-8",
            )
            bad_rep = verify_mobile_scaffolds.verify_all(fake_root)
            self.assertFalse(bad_rep["ok"])
            self.assertFalse(bad_rep["android"]["ok"])
            self.assertFalse(bad_rep["ios"]["ok"])

        # 2. `tools/test_wasm_browser_features.py --static-only` passes without Mojo
        wproc = subprocess.run(
            [sys.executable, str(TOOLS / "test_wasm_browser_features.py"), "--static-only"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(wproc.returncode, 0, f"test_wasm_browser_features.py --static-only failed:\n{wproc.stdout}\n{wproc.stderr}")

        # 3. `.github/workflows/ci.yml` cross-OS jobs, tools-web-cli wiring, and 40-char pinned action SHAs
        ci_yml_path = ROOT / ".github" / "workflows" / "ci.yml"
        ci_yml = ci_yml_path.read_text(encoding="utf-8")

        # Every `uses:` line in ci.yml MUST pin a full 40-char hex SHA
        uses_refs = re.findall(r"^\s*-?\s*uses:\s*([^\s#]+)", ci_yml, flags=re.MULTILINE)
        self.assertGreaterEqual(len(uses_refs), 10)
        for ref in uses_refs:
            self.assertRegex(
                ref,
                r"^[^@]+@[0-9a-f]{40}$",
                f"CI action reference must be pinned to a 40-char commit SHA: {ref}",
            )

        # Slice tools-web-cli job and verify dead `if command -v mojo` is gone
        twc_start = ci_yml.index("\n  tools-web-cli:\n")
        apk_start = ci_yml.index("\n  android-apk-verify:\n")
        twc_block = ci_yml[twc_start:apk_start]
        self.assertIn("python3 tools/verify_mobile_scaffolds.py", twc_block)
        self.assertIn("python3 tools/test_wasm_browser_features.py --static-only", twc_block)
        self.assertNotIn("if command -v mojo", twc_block)

        # Verify new cross-OS jobs exist with expected runners & verification commands
        try:
            import yaml  # type: ignore

            doc = yaml.safe_load(ci_yml)
            jobs = doc["jobs"]
            self.assertIn("wasm-browser-e2e", jobs)
            self.assertEqual(jobs["wasm-browser-e2e"]["runs-on"], "ubuntu-24.04")
            self.assertEqual(jobs["wasm-browser-e2e"]["permissions"], {"contents": "read"})
            self.assertIn("macos-cross-verify", jobs)
            self.assertEqual(jobs["macos-cross-verify"]["runs-on"], "macos-15")
            self.assertEqual(jobs["macos-cross-verify"]["permissions"], {"contents": "read"})
            self.assertIn("windows-x64-verify", jobs)
            self.assertEqual(jobs["windows-x64-verify"]["runs-on"], "windows-latest")
            self.assertEqual(jobs["windows-x64-verify"]["permissions"], {"contents": "read"})
        except ImportError:
            pass

        for required_tok in (
            "wasm-browser-e2e:",
            "python3 tools/test_wasm_browser_features.py --live",
            "macos-cross-verify:",
            "swiftc -parse templates/mobile/ios/FlintViewController.swift",
            "tests/test_flint_v6_w2_studio_ui_i18n.mojo",
            "windows-x64-verify:",
            "jit_compile_x86_64_win64",
            "tests/test_flint_v6_wasm_jit.mojo",
        ):
            self.assertIn(required_tok, ci_yml, f"Missing expected CI token in ci.yml: {required_tok}")


class TestFlintV35SketchPickBvh(unittest.TestCase):
    def test_v35_sketch_pick_bvh_syntax_and_suite(self) -> None:
        """v35 Stream 2: Zero-dependency flat TypedArray BVH2 ray-picking accelerator in tools/sketch_pick.js."""
        import shutil

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node runtime not available in PATH")

        # 1. Syntax check tools/sketch_pick.js
        chk = subprocess.run(
            [node_bin, "--check", str(TOOLS / "sketch_pick.js")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(chk.returncode, 0, f"node --check tools/sketch_pick.js failed:\n{chk.stdout}\n{chk.stderr}")

        # 2. Run comprehensive BVH2 parity, invalidation & 61,952-tri benchmark suite
        bvh_test = ROOT / "tests" / "test_sketch_pick_bvh.mjs"
        self.assertTrue(bvh_test.is_file(), f"Missing {bvh_test}")
        res = subprocess.run(
            [node_bin, str(bvh_test)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"test_sketch_pick_bvh.mjs failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("PASS: test_sketch_pick_bvh", res.stdout)

        # 3. Verify existing createFlintPicker tree parity regression still passes
        legacy = ROOT / "tests" / "e2e_creative_3d" / "common" / "web_pick_tree_check.js"
        if legacy.is_file():
            lres = subprocess.run(
                [node_bin, str(legacy)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(lres.returncode, 0, f"web_pick_tree_check.js failed:\n{lres.stdout}\n{lres.stderr}")


if __name__ == "__main__":
    unittest.main()
