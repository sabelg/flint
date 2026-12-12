"""Unit & integration tests for Flint Engine v5 Bet L:
- Pure-Mojo `flint pkg` registry/lockfile (`search`, `add`, `update`, `remove`, `verify`)
- 6 seeded official pure-Mojo `flint-kits` + SHA-256 `flint-lock.toml` tamper detection
- Zero-C-dep static audit + real `mojo build --Werror` kit verification
- Decentralized `path:` and `git+file://` package sources
- Commercial PWA (`manifest.webmanifest`, offline `sw.js`, IndexedDB `flint-idb-save.js`)
- Complete itch.io dual HTML5 + Linux bundle (`-html5.zip` & `-linux.zip`)
- Zero-npm `.vsix` IDE Companion packager & `.github/workflows/release.yml` YAML validation
"""
from __future__ import annotations

import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import flint_cli
import flint_pkg


def _minimal_scene_v7() -> bytes:
    out = bytearray()
    out.extend(struct.pack("<III", 7, 24, 1))
    out.extend(struct.pack("<8f", 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 55.0, 0.0))
    out.extend(struct.pack("<III", 0, 0, 0))
    out.extend(struct.pack("<8f4I", -0.5, 0.9, 0.7, 3.0, 3.0, 3.0, 1.0, 1.0, 0x102030, 0x081018, 0, 0))
    out.extend(struct.pack("<I", 0))
    out.extend(struct.pack("<II", 0, 0))
    return bytes(out)


class TestFlintPkgRegistryAndLockfile(unittest.TestCase):
    EXPECTED_KITS = (
        "kit-stylized-shaders",
        "kit-vehicle-arcade",
        "kit-character-locomotion",
        "kit-voxel-blocks",
        "kit-cycles-packs",
        "kit-mcp-director",
    )

    def test_six_seeded_official_kits_searchable(self):
        hits = flint_pkg.search_packages("")
        names = {h["name"] for h in hits}
        for kit in self.EXPECTED_KITS:
            self.assertIn(kit, names, f"Missing official seeded kit '{kit}'")
        self.assertEqual(len(hits), 6)
        for h in hits:
            self.assertTrue(h["zero_c_deps"])
            self.assertEqual(h["license"], "Apache-2.0")

        shader_hits = flint_pkg.search_packages("flook")
        self.assertEqual([h["name"] for h in shader_hits], ["kit-stylized-shaders"])

    def test_add_update_verify_tamper_and_remove_lifecycle(self):
        with tempfile.TemporaryDirectory(prefix="flint-pkg-life-") as tmp:
            proj = Path(tmp) / "game"
            proj.mkdir()

            # Install 2 official kits via CLI entrypoint
            rc1 = flint_cli.main(["pkg", "add", "kit-stylized-shaders", "--project", str(proj), "--json"])
            self.assertEqual(rc1, 0)
            rc2 = flint_cli.main(["pkg", "add", "kit-mcp-director", "--project", str(proj), "--json"])
            self.assertEqual(rc2, 0)

            lock_path = proj / flint_pkg.LOCKFILE_NAME
            self.assertTrue(lock_path.is_file())
            lock = flint_pkg.parse_lockfile(lock_path)
            locked_names = [p["name"] for p in lock["packages"]]
            self.assertEqual(locked_names, ["kit-mcp-director", "kit-stylized-shaders"])
            for p in lock["packages"]:
                self.assertEqual(len(p["sha256"]), 64)
                self.assertTrue(p["zero_c_deps"])

            # Verify SHA-256 + zero-C-dep + real mojo build --Werror compilation!
            vrep = flint_pkg.pkg_verify(proj, compile_werror=True, root=ROOT)
            self.assertTrue(vrep["ok"], f"pkg_verify failed: {vrep}")
            self.assertEqual(vrep["verified_count"], 2)
            for r in vrep["results"]:
                self.assertTrue(r["sha256_ok"])
                self.assertTrue(r["zero_c_deps_ok"])
                self.assertTrue(r["werror_compile_ok"])

            # Tamper with an installed kit file -> SHA-256 verification MUST fail!
            kit_file = proj / ".flint" / "packages" / "kit-mcp-director" / "src" / "kit_mcp_director.mojo"
            kit_file.write_text(kit_file.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
            tamper_rep = flint_pkg.pkg_verify(proj, compile_werror=False, root=ROOT)
            self.assertFalse(tamper_rep["ok"])

            # Update restores canonical kit and refreshes lockfile
            urep = flint_pkg.pkg_update(proj, "kit-mcp-director")
            self.assertTrue(urep["ok"])
            self.assertEqual(urep["updated"], ["kit-mcp-director"])
            vrep2 = flint_pkg.pkg_verify(proj, compile_werror=False, root=ROOT)
            self.assertTrue(vrep2["ok"])

            # Remove one kit cleanly
            rrep = flint_pkg.pkg_remove(proj, "kit-mcp-director")
            self.assertTrue(rrep["ok"])
            self.assertEqual(rrep["remaining"], 1)
            self.assertFalse((proj / ".flint" / "packages" / "kit-mcp-director").exists())

    def test_all_six_official_kits_pass_zero_c_and_werror(self):
        with tempfile.TemporaryDirectory(prefix="flint-pkg-all6-") as tmp:
            proj = Path(tmp) / "all6"
            proj.mkdir()
            for kit in self.EXPECTED_KITS:
                rep = flint_pkg.pkg_add(proj, kit)
                self.assertTrue(rep["ok"], f"Failed adding {kit}")
            vrep = flint_pkg.pkg_verify(proj, compile_werror=True, root=ROOT)
            self.assertTrue(vrep["ok"], f"6-kit verification failed: {json.dumps(vrep, indent=2)}")
            self.assertEqual(vrep["verified_count"], 6)

    def test_zero_c_dep_rejects_native_wrappers(self):
        with tempfile.TemporaryDirectory(prefix="flint-pkg-cdep-") as tmp:
            base = Path(tmp)
            proj = base / "proj"
            proj.mkdir()

            bad_pkg = base / "bad-sdl-kit"
            (bad_pkg / "src").mkdir(parents=True)
            flint_pkg.write_flint_pkg_toml(
                bad_pkg / "flint-pkg.toml",
                {
                    "package": {
                        "name": "bad-sdl-kit",
                        "version": "0.1.0",
                        "zero_c_deps": True,
                        "entry": "src/bad.mojo",
                    },
                    "dependencies": {},
                },
            )
            (bad_pkg / "src" / "bad.mojo").write_text(
                'from std.ffi import external_call\ndef init():\n    _ = external_call["SDL_Init", Int32]()\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                flint_pkg.pkg_add(proj, f"path:{bad_pkg}")

            # Also reject C/C++ files / CMakeLists.txt
            bad_cmake = base / "bad-cmake-kit"
            bad_cmake.mkdir()
            (bad_cmake / "CMakeLists.txt").write_text("project(nope)\n", encoding="utf-8")
            (bad_cmake / "wrapper.cpp").write_text("int x() { return 0; }\n", encoding="utf-8")
            audit = flint_pkg.check_zero_c_deps(bad_cmake)
            self.assertFalse(audit["ok"])
            self.assertTrue(len(audit["violations"]) >= 2)

    def test_decentralized_path_and_git_sources(self):
        with tempfile.TemporaryDirectory(prefix="flint-pkg-git-") as tmp:
            base = Path(tmp)
            proj = base / "proj"
            proj.mkdir()

            # Create a clean local git repo kit
            kit_repo = base / "community-rune-kit"
            (kit_repo / "src").mkdir(parents=True)
            flint_pkg.write_flint_pkg_toml(
                kit_repo / "flint-pkg.toml",
                {
                    "package": {
                        "name": "community-rune-kit",
                        "version": "1.2.3",
                        "license": "Apache-2.0",
                        "zero_c_deps": True,
                        "targets": ["native", "wasm"],
                        "entry": "src/community_rune_kit.mojo",
                    },
                    "dependencies": {},
                },
            )
            (kit_repo / "src" / "community_rune_kit.mojo").write_text(
                "def kit_verify_self() -> Bool:\n    return True\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-q"], cwd=str(kit_repo), check=True)
            subprocess.run(["git", "config", "user.email", "test@flint.dev"], cwd=str(kit_repo), check=True)
            subprocess.run(["git", "config", "user.name", "Flint Test"], cwd=str(kit_repo), check=True)
            subprocess.run(["git", "add", "."], cwd=str(kit_repo), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init kit"], cwd=str(kit_repo), check=True)

            # Install via decentralized git+file:// URL
            rep = flint_pkg.pkg_add(proj, f"git+file://{kit_repo}")
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["package"]["name"], "community-rune-kit")
            self.assertEqual(rep["package"]["version"], "1.2.3")
            vrep = flint_pkg.pkg_verify(proj, compile_werror=True, root=ROOT)
            self.assertTrue(vrep["ok"], f"git kit verify failed: {vrep}")


class TestCommercialPwaItchVsixAndRelease(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="flint-pub-betl-")
        self.base = Path(self._tmp.name)
        self.proj = self.base / "cinderfall-demo"
        flint_cli.scaffold_project(self.proj, template="studio-game")
        self.scene = self.base / "scene_v7.bin"
        self.scene.write_bytes(_minimal_scene_v7())

    def tearDown(self):
        self._tmp.cleanup()

    def test_publish_pwa_manifest_sw_and_idb_save_bridge(self):
        out = self.base / "out-pwa"
        rep = flint_cli.publish_project(
            "pwa",
            project_dir=self.proj,
            out_dir=out,
            scene_bin=self.scene,
            entry_file=self.proj / "src" / "gameplay.mojo",
            dry_run=False,
        )
        self.assertTrue(rep["ok"])
        self.assertTrue(rep["manifest"]["pwa"])

        wm = json.loads((out / "manifest.webmanifest").read_text(encoding="utf-8"))
        self.assertEqual(wm["display"], "standalone")
        self.assertEqual(wm["start_url"], "./index.html")
        self.assertEqual(len(wm["icons"]), 2)
        self.assertTrue((out / "icon-192.png").is_file())
        self.assertTrue((out / "icon-512.png").is_file())

        sw_txt = (out / "sw.js").read_text(encoding="utf-8")
        self.assertIn("caches.open", sw_txt)
        self.assertIn("flint-idb-save.js", sw_txt)
        self.assertNotIn("Cross-Origin-Embedder-Policy", sw_txt)

        idb_txt = (out / "flint-idb-save.js").read_text(encoding="utf-8")
        self.assertIn("FlintInventorySave", idb_txt)
        self.assertIn("saveSlot", idb_txt)
        self.assertIn("loadSlot", idb_txt)
        self.assertIn("indexedDB.open", idb_txt)

        html_txt = (out / "index.html").read_text(encoding="utf-8")
        self.assertIn('href="./manifest.webmanifest"', html_txt)
        self.assertIn("flint-idb-save.js", html_txt)
        self.assertIn("serviceWorker.register", html_txt)

    def test_publish_itch_dual_html5_and_linux_zips(self):
        # Place a dummy executable binary to test Linux staging
        bin_dir = self.proj / "build"
        bin_dir.mkdir(parents=True, exist_ok=True)
        fake_bin = bin_dir / "cinderfall-demo"
        fake_bin.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        os.chmod(fake_bin, 0o755)

        out = self.base / "out-itch"
        rep = flint_cli.publish_project(
            "itch",
            project_dir=self.proj,
            out_dir=out,
            scene_bin=self.scene,
            entry_file=self.proj / "src" / "gameplay.mojo",
            itch_user="flintstudio",
            itch_game="cinderfall-keep",
            itch_channel="both",
            dry_run=False,
        )
        self.assertTrue(rep["ok"])
        m = rep["manifest"]
        self.assertEqual(m["channels"], ["html5", "linux"])
        html5_zip = out / m["html5_zip"]
        linux_zip = out / m["linux_zip"]
        self.assertTrue(html5_zip.is_file(), "Missing itch HTML5 zip")
        self.assertTrue(linux_zip.is_file(), "Missing itch Linux zip")

        with zipfile.ZipFile(html5_zip, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("index.html", names)
            self.assertIn("manifest.webmanifest", names)
            self.assertIn("sw.js", names)
            self.assertIn("flint-idb-save.js", names)

        with zipfile.ZipFile(linux_zip, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("run.sh", names)
            self.assertIn(".itch.toml", names)
            self.assertIn("MANIFEST.txt", names)
            self.assertIn("bin/cinderfall_demo", names)
            self.assertIn("binary_staged=true", zf.read("MANIFEST.txt").decode("utf-8"))

    def test_vsix_packaging_helper_and_cli(self):
        out_vsix = self.base / "flint-engine-companion-5.0.0.vsix"
        rc = flint_cli.main(["vsix", "--version", "5.0.0", "--out", str(out_vsix), "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(out_vsix.is_file())
        with zipfile.ZipFile(out_vsix, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("[Content_Types].xml", names)
            self.assertIn("extension.vsixmanifest", names)
            self.assertIn("extension/package.json", names)
            self.assertIn("extension/extension.js", names)
            self.assertIn("extension/extension.toml", names)
            manifest_xml = zf.read("extension.vsixmanifest").decode("utf-8")
            self.assertIn('Id="flint-engine-companion"', manifest_xml)
            self.assertIn('Version="5.0.0"', manifest_xml)

    def test_release_yml_valid_and_includes_vsix(self):
        release_yml = ROOT / ".github" / "workflows" / "release.yml"
        txt = release_yml.read_text(encoding="utf-8")
        self.assertIn("flint_cli.py vsix", txt)
        self.assertIn("flint-engine-companion-", txt)
        self.assertIn("flint-sdk-latest-linux-", txt)
        try:
            import yaml  # type: ignore
            parsed = yaml.safe_load(txt)
            self.assertIn("jobs", parsed)
            self.assertIn("build-sdk", parsed["jobs"])
        except ImportError:
            pass

    def test_check_orphans_clean(self):
        rep = flint_cli.check_orphans(ROOT)
        self.assertTrue(rep["ok"], f"Orphan check failed: {rep}")


if __name__ == "__main__":
    unittest.main()
