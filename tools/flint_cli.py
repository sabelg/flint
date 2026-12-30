#!/usr/bin/env python3
"""Flint Engine v5 Unified E2E & Test Orchestration CLI (`tools/flint_cli.py`).

Stdlib-only Python 3.8+ orchestrator unifying all 4 Flint E2E frameworks:
  1. `e2e`             — Core engine opaque-box E2E (`tests/test_e2e.mojo` + `tests/e2e/tier*`)
  2. `e2e_opaque`      — Standalone opaque CLI/runtime/gated E2E (`tests/e2e_opaque/`)
  3. `e2e_creative_3d` — Creative 3D / Stage3D / WebGL2 E2E (`tests/e2e_creative_3d/`)
  4. `e2e_studio`      — Flint Studio & Game Shipping E2E (`tests/e2e_studio/`)

Provides:
  - Unified test discovery (`--list`) and anti-orphan verification (`--check-orphans`)
    across top-level `tests/test_*.mojo` and all 4 E2E frameworks.
  - Bounded parallel compilation (`--jobs N`, defaulting to `os.cpu_count()`) with
    incremental freshness checks for `.mojo` targets (`--Werror --fp-mode contract=off`).
  - Tier selection (`--tier 1|2|3|4|5|all|extended`), substring filtering (`--filter`),
    per-suite wall-clock timing, clean exit codes, and optional `--json` summary output.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import hmac
import json
import os
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent.parent

ALL_SUITES = ("e2e", "e2e_opaque", "e2e_creative_3d", "e2e_studio")

SUITE_ALIASES: Dict[str, str] = {
    "e2e": "e2e",
    "core": "e2e",
    "e2e_opaque": "e2e_opaque",
    "e2e-opaque": "e2e_opaque",
    "opaque": "e2e_opaque",
    "e2e_creative_3d": "e2e_creative_3d",
    "e2e-creative-3d": "e2e_creative_3d",
    "creative": "e2e_creative_3d",
    "creative3d": "e2e_creative_3d",
    "e2e_studio": "e2e_studio",
    "e2e-studio": "e2e_studio",
    "studio": "e2e_studio",
}


def _default_jobs() -> int:
    return max(1, os.cpu_count() or 1)


def _normalize_suites(raw_suites: Sequence[str]) -> List[str]:
    if not raw_suites:
        return list(ALL_SUITES)
    out: List[str] = []
    for item in raw_suites:
        for tok in item.split(","):
            tok = tok.strip().lower()
            if not tok:
                continue
            if tok == "all":
                for s in ALL_SUITES:
                    if s not in out:
                        out.append(s)
                continue
            canonical = SUITE_ALIASES.get(tok)
            if canonical is None:
                raise ValueError(
                    f"Unknown suite '{tok}'. Expected one of: all, {', '.join(ALL_SUITES)}"
                )
            if canonical not in out:
                out.append(canonical)
    return out if out else list(ALL_SUITES)


def _parse_tiers(raw_tier: str) -> Tuple[str, List[int]]:
    """Returns `(normalized_label, tier_numbers)`."""
    t = raw_tier.strip().lower()
    if t == "all":
        return ("all", [1, 2, 3, 4, 5])
    if t == "extended":
        return ("extended", [2, 3, 4])
    tiers: List[int] = []
    for tok in t.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in ("1", "2", "3", "4", "5"):
            raise ValueError(
                f"Invalid --tier '{raw_tier}'. Expected 1, 2, 3, 4, 5, all, extended, or comma list."
            )
        num = int(tok)
        if num not in tiers:
            tiers.append(num)
    if not tiers:
        raise ValueError(f"Invalid --tier '{raw_tier}'.")
    tiers.sort()
    label = ",".join(str(x) for x in tiers)
    return (label, tiers)


def _resolve_mojo_env(root: Path = ROOT) -> Tuple[str, Dict[str, str]]:
    """Resolves Mojo 1.3 binary (`FLINT_MOJO_BIN` / `MOJO` / pixi / `PATH`, supporting `mojo.exe` & `mojo`)
    and returns `(mojo_bin, env_dict)`."""
    env = os.environ.copy()
    is_win = sys.platform.startswith("win")
    exe_names = ("mojo.exe", "mojo") if is_win else ("mojo", "mojo.exe")

    def _is_mojo_file(p: Path) -> bool:
        if not p.is_file():
            return False
        if is_win or p.name.lower().endswith(".exe"):
            return True
        return os.access(str(p), os.X_OK)

    def _find_in_prefix(prefix: Path) -> Optional[Path]:
        for sub in (prefix / "bin", prefix / "Scripts", prefix):
            for name in exe_names:
                cand = sub / name
                if _is_mojo_file(cand):
                    return cand
        return None

    def _apply_prefix(prefix: Path, mojo_path: Optional[Path] = None) -> Tuple[str, Dict[str, str]]:
        resolved_mojo = mojo_path if mojo_path is not None else (_find_in_prefix(prefix) or (prefix / "bin" / exe_names[0]))
        env["MOJO"] = str(resolved_mojo)
        env["FLINT_MOJO_BIN"] = str(resolved_mojo)
        env["MOJO_PREFIX"] = str(prefix)
        env["MODULAR_HOME"] = str(prefix / "share" / "max")
        lib_dir = str(prefix / "lib")
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}{os.pathsep}{prev_ld}" if prev_ld else lib_dir
        prev_path = env.get("PATH", "")
        bin_dir = str(resolved_mojo.parent)
        env["PATH"] = f"{bin_dir}{os.pathsep}{prev_path}" if prev_path else bin_dir
        return (str(resolved_mojo), env)

    for env_key in ("FLINT_MOJO_BIN", "MOJO"):
        explicit = env.get(env_key, "").strip()
        if not explicit:
            continue
        p = Path(explicit)
        if _is_mojo_file(p):
            rp = p.resolve()
            if rp.parent.name.lower() in ("bin", "scripts") and (rp.parent.parent / "lib").is_dir():
                return _apply_prefix(rp.parent.parent, rp)
            env["MOJO"] = str(rp)
            env["FLINT_MOJO_BIN"] = str(rp)
            return (str(rp), env)

    candidates: List[Path] = [
        root / ".pixi" / "envs" / "default",
        root.parent / ".pixi" / "envs" / "default",
    ]
    # Also probe git common dir parent for shared worktrees
    try:
        res = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            common_dir = Path(res.stdout.strip())
            if not common_dir.is_absolute():
                common_dir = (root / common_dir).resolve()
            candidates.append(common_dir.parent / ".pixi" / "envs" / "default")
    except OSError:
        pass
    candidates.append(Path.home() / ".pixi" / "envs" / "turbomojo")

    for prefix in candidates:
        mojo_cand = _find_in_prefix(prefix)
        if mojo_cand is not None:
            return _apply_prefix(prefix, mojo_cand)

    which_mojo = shutil.which(exe_names[0]) or shutil.which(exe_names[1])
    if which_mojo:
        env["MOJO"] = which_mojo
        return (which_mojo, env)

    raise FileNotFoundError(
        "Mojo 1.3 compiler not found. Run 'pixi install' or set MOJO=/path/to/mojo."
    )


def _has_mojopkg_cache(root: Path = ROOT) -> bool:
    pkgs = root / "build" / "pkgs"
    # Match flint.sh: a whole-engine cache requires an unshadowed root package.
    if (pkgs / "flint" / "__init__.mojo").is_file():
        return False
    return any(p.is_file() and p.stat().st_size > 0 for p in (pkgs / "flint.mojoc", pkgs / "flint.mojopkg"))


def _compute_opt_tag(opt: str, env: Dict[str, str], root: Path = ROOT) -> str:
    werror = env.get("FLINT_WERROR", "1")
    det_fp = env.get("FLINT_DETERMINISTIC_FP", "1")
    strip = env.get("FLINT_STRIP_SOURCE_PATHS", "0")
    use_pkg = "1" if (env.get("FLINT_USE_MOJOPKG", "1") == "1" and _has_mojopkg_cache(root)) else "0"
    gc_sec = env.get("FLINT_GC_SECTIONS", "1")
    tag = f"{opt}|relinc_v2|werror={werror}|fp={det_fp}|strip={strip}|mojopkg={use_pkg}|gc={gc_sec}"
    if env.get("FLINT_PACKAGE_LINE_TABLES", "0") == "1":
        tag += "|lines=1"
    if env.get("FLINT_STAMP_IN_OPT_TAG", "0") == "1":
        stamp_file = root / "src" / "flint" / "core" / "build_stamp.mojo"
        stamp_sig = "missing"
        if stamp_file.is_file():
            stamp_sig = hashlib.sha256(stamp_file.read_bytes()).hexdigest()[:16]
        tag += f"|stamp={stamp_sig}"
    return tag


def _newest_mojo_mtime(directory: Path) -> float:
    newest = 0.0
    if not directory.is_dir():
        return newest
    for dirpath, _dirnames, filenames in os.walk(directory):
        for fn in filenames:
            if fn.endswith(".mojo"):
                try:
                    mt = os.stat(os.path.join(dirpath, fn)).st_mtime
                    if mt > newest:
                        newest = mt
                except OSError:
                    pass
    return newest


def _load_import_graph_module(root: Path = ROOT):
    tools_dir = str(root / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        import flint_import_graph
        return flint_import_graph
    except Exception:
        return None


def _load_flint_pkg_module(root: Path = ROOT):
    tools_dir = str(root / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        import flint_pkg
        return flint_pkg
    except Exception:
        return None


def _collect_kit_include_paths(project_dir: Path, root: Path = ROOT) -> List[Path]:
    """Collects `.flint/packages` plus per-kit include dirs via `flint_pkg.collect_kit_include_paths` (#036)."""
    fp = _load_flint_pkg_module(root)
    if fp is not None and hasattr(fp, "collect_kit_include_paths"):
        try:
            return list(fp.collect_kit_include_paths(project_dir))
        except Exception:
            pass
    pkgs_dir = project_dir.resolve() / ".flint" / "packages"
    out: List[Path] = []
    if not pkgs_dir.is_dir():
        return out
    out.append(pkgs_dir)
    for child in sorted(pkgs_dir.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name == "__pycache__":
            continue
        src_dir = child / "src"
        if src_dir.is_dir():
            out.append(src_dir.resolve())
        elif any(f.is_file() and f.name != "__init__.mojo" for f in child.glob("*.mojo")):
            out.append(child.resolve())
    return out


def _is_binary_fresh(
    src: Path,
    out: Path,
    opt: str,
    env: Dict[str, str],
    src_tree_mtime: float,
    tests_tree_mtime: float,
    force_build: bool = False,
    root: Path = ROOT,
    extra_inc_dirs: Sequence[Path] = (),
    cwd: Optional[Path] = None,
) -> bool:
    if force_build or env.get("FLINT_FORCE_BUILD", "0") == "1":
        return False
    if not (out.is_file() and os.access(out, os.X_OK)):
        return False
    opt_file = Path(f"{out}.opt")
    if not opt_file.is_file():
        return False
    try:
        prev_tag = opt_file.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    if prev_tag != _compute_opt_tag(opt, env, root):
        return False
    kit_inc_dirs: List[Path] = []
    seen_kit_dirs: set = set()
    for pkg_base in (cwd if cwd is not None else root, root):
        for kd in _collect_kit_include_paths(pkg_base, root=root):
            rk = kd.resolve()
            if rk not in seen_kit_dirs:
                seen_kit_dirs.add(rk)
                kit_inc_dirs.append(rk)
    # v8: Content-SHA256 `.deps.sha256` transitive import-graph freshness check (survives mtime resets).
    if env.get("FLINT_NAIVE_FRESHNESS", "0") != "1":
        ig = _load_import_graph_module(root)
        if ig is not None:
            inc_dirs: List[Path] = [root / "src", root / "tests"]
            for d in (*extra_inc_dirs, *kit_inc_dirs):
                rd = d.resolve()
                if rd.is_dir() and rd not in inc_dirs:
                    inc_dirs.append(rd)
            try:
                manifest_path = Path(f"{out}.deps.sha256")
                if manifest_path.is_file():
                    fresh, _deps, _trigger = ig.check_binary_fresh(
                        src, out, inc_dirs, exclude_build_stamp=True, root=root
                    )
                    return bool(fresh)
            except Exception:
                pass
    try:
        out_mtime = out.stat().st_mtime
        if src.stat().st_mtime > out_mtime:
            return False
    except OSError:
        return False
    if src_tree_mtime > out_mtime:
        return False
    for kd in kit_inc_dirs:
        if _newest_mojo_mtime(kd) > out_mtime:
            return False
    try:
        src.relative_to(root / "tests")
        if tests_tree_mtime > out_mtime:
            return False
    except ValueError:
        pass
    return True


def _compile_mojo_incremental(
    mojo_bin: str,
    src: Path,
    out: Path,
    opt: str,
    env: Dict[str, str],
    src_tree_mtime: float,
    tests_tree_mtime: float,
    force_build: bool = False,
    root: Path = ROOT,
    extra_inc_dirs: Sequence[Path] = (),
    cwd: Optional[Path] = None,
    werror: Optional[bool] = None,
    deterministic_fp: Optional[bool] = None,
) -> Tuple[bool, bool, str, float]:
    """Incrementally compiles `src` -> `out` with `.deps.sha256` content-hash manifests.

    Returns `(ok, skipped_cached, stderr_or_stdout, elapsed_sec)`.
    """
    t0 = time.monotonic()
    eff_env = dict(env)
    if deterministic_fp is not None:
        eff_env["FLINT_DETERMINISTIC_FP"] = "1" if deterministic_fp else "0"
    if werror is not None:
        eff_env["FLINT_WERROR"] = "1" if werror else "0"
    inc_dirs: List[Path] = []
    seen_incs: set = set()
    for base_d in (root / "src", root / "tests", *extra_inc_dirs):
        if base_d.is_dir():
            rb = base_d.resolve()
            if rb not in seen_incs:
                seen_incs.add(rb)
                inc_dirs.append(rb)
    for pkg_base in (cwd if cwd is not None else root, root):
        for kit_inc in _collect_kit_include_paths(pkg_base, root=root):
            rk = kit_inc.resolve()
            if rk.is_dir() and rk not in seen_incs:
                seen_incs.add(rk)
                inc_dirs.append(rk)

    if _is_binary_fresh(
        src,
        out,
        opt,
        eff_env,
        src_tree_mtime,
        tests_tree_mtime,
        force_build,
        root,
        extra_inc_dirs=extra_inc_dirs,
        cwd=cwd,
    ):
        return (True, True, "", time.monotonic() - t0)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".flint-cli-link-{out.name}-", dir=str(out.parent)))
    tmp_bin = stage_dir / out.name
    run_cwd = cwd if cwd is not None else root
    try:
        try:
            rel_src = str(src.relative_to(run_cwd))
        except ValueError:
            rel_src = str(src)
        use_mojopkg = eff_env.get("FLINT_USE_MOJOPKG", "1") == "1" and _has_mojopkg_cache(root)
        eff_env["FLINT_USE_MOJOPKG"] = "1" if use_mojopkg else "0"
        cmd = [mojo_bin, "build", rel_src, "-o", str(tmp_bin)]
        if use_mojopkg:
            pkgs_dir = (root / "build" / "pkgs").resolve()
            try:
                pkgs_arg = str(pkgs_dir.relative_to(run_cwd))
            except ValueError:
                pkgs_arg = str(pkgs_dir)
            cmd.extend(["-I", pkgs_arg])
        for inc_d in inc_dirs:
            try:
                inc_arg = str(inc_d.relative_to(run_cwd))
            except ValueError:
                inc_arg = str(inc_d)
            cmd.extend(["-I", inc_arg])
        cmd.append(opt)
        if eff_env.get("FLINT_DETERMINISTIC_FP", "1") != "0":
            cmd.extend(["--fp-mode", "contract=off"])
        if eff_env.get("FLINT_WERROR", "1") != "0":
            cmd.append("--Werror")
        res = subprocess.run(
            cmd,
            cwd=str(run_cwd),
            env=eff_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            combined = (res.stdout or "") + (res.stderr or "")
            return (False, False, combined.strip(), time.monotonic() - t0)
        os.chmod(tmp_bin, os.stat(tmp_bin).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        opt_tmp = stage_dir / f"{out.name}.opt"
        opt_tmp.write_text(_compute_opt_tag(opt, eff_env, root) + "\n", encoding="utf-8")
        os.replace(tmp_bin, out)
        os.replace(opt_tmp, Path(f"{out}.opt"))
        ig = _load_import_graph_module(root)
        if ig is not None:
            try:
                ig.write_hash_manifest(src, out, inc_dirs, exclude_build_stamp=True, root=root)
            except Exception:
                pass
        return (True, False, "", time.monotonic() - t0)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Unified E2E Discovery
# ---------------------------------------------------------------------------

def _opaque_tiers_for_name(name: str, gated: bool) -> List[int]:
    if gated:
        return [1, 2, 3, 4]
    if "_t1_t2_" in name:
        return [1, 2]
    m = re.search(r"_t([1-5])_", name)
    if m:
        return [int(m.group(1))]
    # Top-level live CLI/copilot tests belong to Tier 1 by default.
    return [1]


def discover_suite_tests(
    suite: str,
    tiers: Sequence[int],
    flt: str = "",
    include_gated: bool = True,
    root: Path = ROOT,
) -> List[Dict[str, Any]]:
    """Discovers tests for a single E2E framework."""
    tier_set = set(tiers)
    items: List[Dict[str, Any]] = []

    if suite == "e2e":
        e2e_dir = root / "tests" / "e2e"
        tier_dirs = [
            (1, "tier1_coverage"),
            (2, "tier2_boundary"),
            (3, "tier3_cross_feature"),
            (4, "tier4_real_world"),
            (5, "tier5_adversarial"),
        ]
        for tnum, dname in tier_dirs:
            if tnum not in tier_set:
                continue
            tdir = e2e_dir / dname
            if not tdir.is_dir():
                continue
            for p in sorted(tdir.glob("*.mojo")):
                rel = str(p.relative_to(root))
                if flt and flt not in rel:
                    continue
                items.append(
                    {
                        "suite": "e2e",
                        "tier": tnum,
                        "kind": "mojo_module",
                        "path": rel,
                        "gated": False,
                        "executable": True,
                    }
                )
        return items

    if suite == "e2e_opaque":
        odir = root / "tests" / "e2e_opaque"
        if odir.is_dir():
            live = sorted(list(odir.glob("test_*.mojo")) + list(odir.glob("test_*.sh")))
            for p in live:
                rel = str(p.relative_to(root))
                if flt and flt not in rel:
                    continue
                ptiers = _opaque_tiers_for_name(p.name, gated=False)
                if not any(t in tier_set for t in ptiers):
                    continue
                items.append(
                    {
                        "suite": "e2e_opaque",
                        "tier": ptiers[0],
                        "kind": "mojo" if p.suffix == ".mojo" else "sh",
                        "path": rel,
                        "gated": False,
                        "executable": True if p.suffix == ".mojo" else os.access(p, os.X_OK),
                    }
                )
            gdir = odir / "gated"
            if include_gated and gdir.is_dir():
                gated_files = sorted(list(gdir.glob("test_*.mojo")) + list(gdir.glob("test_*.sh")))
                for p in gated_files:
                    rel = str(p.relative_to(root))
                    if flt and flt not in rel:
                        continue
                    items.append(
                        {
                            "suite": "e2e_opaque",
                            "tier": 0,
                            "kind": "mojo" if p.suffix == ".mojo" else "sh",
                            "path": rel,
                            "gated": True,
                            "executable": True if p.suffix == ".mojo" else os.access(p, os.X_OK),
                        }
                    )
        return items

    if suite in ("e2e_creative_3d", "e2e_studio"):
        base = root / "tests" / suite
        for tnum in sorted(t for t in tier_set if 1 <= t <= 4):
            tdir = base / f"tier{tnum}"
            if not tdir.is_dir():
                continue
            found = sorted(
                list(tdir.glob(f"t{tnum}_*.sh")) + list(tdir.glob(f"t{tnum}_*.mojo"))
            )
            for p in found:
                rel = str(p.relative_to(root))
                if flt and flt not in rel:
                    continue
                items.append(
                    {
                        "suite": suite,
                        "tier": tnum,
                        "kind": "mojo" if p.suffix == ".mojo" else "sh",
                        "path": rel,
                        "gated": False,
                        "executable": True if p.suffix == ".mojo" else os.access(p, os.X_OK),
                    }
                )
        return items

    raise ValueError(f"Unknown suite '{suite}'")


# ---------------------------------------------------------------------------
# Anti-Orphan Audit across Top-Level + All 4 E2E Frameworks
# ---------------------------------------------------------------------------

def _parse_bash_array(script_text: str, array_name: str) -> List[str]:
    pattern = re.compile(rf"^{re.escape(array_name)}=\((.*?)\n\)", re.MULTILINE | re.DOTALL)
    m = pattern.search(script_text)
    if not m:
        return []
    body = m.group(1)
    entries: List[str] = []
    for raw_line in body.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        for tok in line.split():
            tok = tok.strip().strip('"').strip("'")
            if tok:
                entries.append(tok)
    return entries


def check_orphans(root: Path = ROOT, e2e_only: bool = False) -> Dict[str, Any]:
    """Verifies zero unregistered top-level tests and zero orphaned/unexecutable E2E tests."""
    top_orphans: List[str] = []
    e2e_orphans: List[str] = []
    nonexec_scripts: List[str] = []
    counts: Dict[str, int] = {}

    if not e2e_only:
        flint_sh = (root / "tools" / "flint.sh").read_text(encoding="utf-8")
        registered = set(
            _parse_bash_array(flint_sh, "CORE_TEST_SUITES")
            + _parse_bash_array(flint_sh, "STUDIO_TEST_SUITES")
            + _parse_bash_array(flint_sh, "TEST_RUNNER_ALLOWLIST")
        )
        top_files = sorted((root / "tests").glob("test_*.mojo"))
        counts["top_level_mojo"] = len(top_files)
        for p in top_files:
            stem = p.stem
            if stem.startswith("test_flint_v5_"):
                continue
            if stem not in registered:
                top_orphans.append(str(p.relative_to(root)))

    # 1. tests/e2e/tier*/*.mojo must all be imported in tests/test_e2e.mojo
    e2e_main = (root / "tests" / "test_e2e.mojo").read_text(encoding="utf-8")
    e2e_mods = sorted((root / "tests" / "e2e").glob("tier*/*.mojo"))
    counts["e2e"] = len(e2e_mods)
    for p in e2e_mods:
        if p.stem not in e2e_main:
            e2e_orphans.append(str(p.relative_to(root)))

    # 2. tests/e2e_opaque
    odir = root / "tests" / "e2e_opaque"
    opaque_count = 0
    if odir.is_dir():
        for p in sorted(odir.iterdir()):
            if not p.is_file() or p.name == "run_e2e_opaque.sh":
                continue
            if p.name.startswith("test_") and p.suffix in (".mojo", ".sh"):
                opaque_count += 1
                if p.suffix == ".sh" and not os.access(p, os.X_OK):
                    nonexec_scripts.append(str(p.relative_to(root)))
            else:
                e2e_orphans.append(str(p.relative_to(root)))
        gdir = odir / "gated"
        if gdir.is_dir():
            for p in sorted(gdir.iterdir()):
                if not p.is_file():
                    continue
                if p.name.startswith("test_") and p.suffix in (".mojo", ".sh"):
                    opaque_count += 1
                    if p.suffix == ".sh" and not os.access(p, os.X_OK):
                        nonexec_scripts.append(str(p.relative_to(root)))
                else:
                    e2e_orphans.append(str(p.relative_to(root)))
    counts["e2e_opaque"] = opaque_count

    # 3 & 4. tests/e2e_creative_3d and tests/e2e_studio
    for suite in ("e2e_creative_3d", "e2e_studio"):
        sdir = root / "tests" / suite
        scount = 0
        for tnum in (1, 2, 3, 4):
            tdir = sdir / f"tier{tnum}"
            if not tdir.is_dir():
                continue
            for p in sorted(tdir.iterdir()):
                if not p.is_file():
                    continue
                if p.name.startswith(f"t{tnum}_") and p.suffix in (".mojo", ".sh"):
                    scount += 1
                    if p.suffix == ".sh" and not os.access(p, os.X_OK):
                        nonexec_scripts.append(str(p.relative_to(root)))
                else:
                    e2e_orphans.append(str(p.relative_to(root)))
        counts[suite] = scount

    ok = not (top_orphans or e2e_orphans or nonexec_scripts)
    return {
        "ok": ok,
        "counts": counts,
        "top_level_orphans": top_orphans,
        "e2e_orphans": e2e_orphans,
        "non_executable_scripts": nonexec_scripts,
    }


# ---------------------------------------------------------------------------
# Suite Execution
# ---------------------------------------------------------------------------

def _opaque_timeout_for(path: Path, default_timeout: int, env: Dict[str, str]) -> int:
    if path.name == "test_gated_m5_m6_cli.sh":
        cli_t = int(env.get("FLINT_E2E_CLI_TIMEOUT", "1200"))
        return max(default_timeout, cli_t)
    if path.name == "test_t4_cli_workflows.sh":
        return max(default_timeout, 600)
    if path.name in ("test_r1_r7_t1_smoke.sh", "test_r1_r7_t2_boundary.sh"):
        return max(default_timeout, 900)
    if path.name.startswith("test_r1_r7_t"):
        return max(default_timeout, 600)
    return default_timeout


def _run_suite_e2e(
    mojo_bin: str,
    env: Dict[str, str],
    tiers: Sequence[int],
    flt: str,
    opt: str,
    force_build: bool,
    src_mtime: float,
    tests_mtime: float,
    quiet: bool,
    root: Path = ROOT,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    discovered = discover_suite_tests("e2e", tiers, flt=flt, root=root)
    if flt and not discovered:
        return {
            "suite": "e2e",
            "status": "skipped",
            "exit_code": 0,
            "discovered": 0,
            "passed": 0,
            "failed": 0,
            "pending": 0,
            "duration_sec": round(time.monotonic() - t0, 3),
        }

    src = root / "tests" / "test_e2e.mojo"
    out = root / "build" / "flint-e2e"
    ok_build, cached, build_out, build_sec = _compile_mojo_incremental(
        mojo_bin, src, out, opt, env, src_mtime, tests_mtime, force_build, root
    )
    if not ok_build:
        if not quiet:
            sys.stderr.write(f"[flint-cli] [FAIL] e2e build failed:\n{build_out}\n")
        return {
            "suite": "e2e",
            "status": "failed",
            "exit_code": 1,
            "discovered": len(discovered),
            "passed": 0,
            "failed": 1,
            "pending": 0,
            "build_cached": cached,
            "build_sec": round(build_sec, 3),
            "duration_sec": round(time.monotonic() - t0, 3),
            "error": build_out[-2000:],
        }

    if not quiet:
        tag = "cached" if cached else f"built in {build_sec:.1f}s"
        print(f"[flint-cli] Running e2e (build/flint-e2e, {tag})...", flush=True)

    run_res = subprocess.run(
        [str(out)],
        cwd=str(root),
        env=env,
        capture_output=quiet,
        text=True,
        check=False,
    )
    passed = 1 if run_res.returncode == 0 else 0
    failed = 0 if run_res.returncode == 0 else 1
    return {
        "suite": "e2e",
        "status": "passed" if run_res.returncode == 0 else "failed",
        "exit_code": run_res.returncode,
        "discovered": len(discovered),
        "passed": passed,
        "failed": failed,
        "pending": 0,
        "build_cached": cached,
        "build_sec": round(build_sec, 3),
        "duration_sec": round(time.monotonic() - t0, 3),
    }


def _run_suite_e2e_opaque(
    mojo_bin: str,
    env: Dict[str, str],
    tiers: Sequence[int],
    flt: str,
    opt: str,
    jobs: int,
    strict: bool,
    force_build: bool,
    src_mtime: float,
    tests_mtime: float,
    quiet: bool,
    root: Path = ROOT,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    items = discover_suite_tests("e2e_opaque", tiers, flt=flt, include_gated=True, root=root)
    if not items:
        return {
            "suite": "e2e_opaque",
            "status": "skipped",
            "exit_code": 0,
            "discovered": 0,
            "passed": 0,
            "failed": 0,
            "pending": 0,
            "duration_sec": round(time.monotonic() - t0, 3),
        }

    default_timeout = int(env.get("FLINT_E2E_TIMEOUT", "120"))
    mojo_items = [it for it in items if it["kind"] == "mojo"]
    compiled: Dict[str, Tuple[bool, bool, str, Path]] = {}

    def _build_one(it: Dict[str, Any]) -> Tuple[str, Tuple[bool, bool, str, Path]]:
        src = root / it["path"]
        prefix = "e2e_opaque_gated_" if it["gated"] else "e2e_opaque_"
        out = root / "build" / f"{prefix}{src.stem}"
        ok, cached, err, _sec = _compile_mojo_incremental(
            mojo_bin, src, out, opt, env, src_mtime, tests_mtime, force_build, root
        )
        return (it["path"], (ok, cached, err, out))

    if mojo_items:
        worker_count = max(1, min(jobs, len(mojo_items)))
        if not quiet:
            print(
                f"[flint-cli] [e2e_opaque] Compiling {len(mojo_items)} .mojo test(s) ({opt}, jobs={worker_count})...",
                flush=True,
            )
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
            for path_key, result in pool.map(_build_one, mojo_items):
                compiled[path_key] = result

    live_pass = 0
    live_fail = 0
    gated_pass = 0
    gated_pending = 0
    gated_fail = 0
    test_results: List[Dict[str, Any]] = []

    for it in items:
        rel = it["path"]
        src = root / rel
        is_gated = bool(it["gated"])
        tt0 = time.monotonic()
        if it["kind"] == "mojo":
            ok_build, cached, build_err, out_bin = compiled[rel]
            if not ok_build:
                status = "pending" if (is_gated and not strict) else "failed"
                if is_gated:
                    if strict:
                        gated_fail += 1
                    else:
                        gated_pending += 1
                else:
                    live_fail += 1
                if not quiet:
                    if status == "pending":
                        print(f"[GATED: PENDING] {rel}", flush=True)
                    else:
                        sys.stderr.write(f"[FAIL] {rel} (compile failed):\n{build_err}\n")
                test_results.append(
                    {"path": rel, "gated": is_gated, "status": status, "duration_sec": round(time.monotonic() - tt0, 3)}
                )
                continue
            cmd = [str(out_bin)]
            t_sec = default_timeout
        else:
            cmd = ["bash", str(src)]
            t_sec = _opaque_timeout_for(src, default_timeout, env)

        if not quiet and not is_gated:
            print(f"[RUN: LIVE] {rel}", flush=True)
        try:
            res = subprocess.run(
                cmd,
                cwd=str(root),
                env=env,
                capture_output=quiet or is_gated,
                text=True,
                timeout=t_sec,
                check=False,
            )
            rc = res.returncode
            out_txt = (res.stdout or "") + (res.stderr or "")
        except subprocess.TimeoutExpired:
            rc = 124
            out_txt = f"Timed out after {t_sec}s"

        if rc == 0:
            if is_gated:
                gated_pass += 1
                if not quiet:
                    print(f"[GATED: PASS] {rel}", flush=True)
            else:
                live_pass += 1
                if not quiet:
                    print(f"[PASS: LIVE] {rel}", flush=True)
            status = "passed"
        else:
            if is_gated and not strict:
                gated_pending += 1
                status = "pending"
                if not quiet:
                    print(f"[GATED: PENDING] {rel}", flush=True)
            else:
                if is_gated:
                    gated_fail += 1
                else:
                    live_fail += 1
                status = "failed"
                if not quiet:
                    if is_gated and out_txt:
                        sys.stderr.write(out_txt + "\n")
                    tag = "GATED: FAIL" if is_gated else "FAIL: LIVE"
                    sys.stderr.write(f"[{tag}] {rel} (exit={rc})\n")

        test_results.append(
            {"path": rel, "gated": is_gated, "status": status, "duration_sec": round(time.monotonic() - tt0, 3)}
        )

    total_fail = live_fail + (gated_fail if strict else 0)
    return {
        "suite": "e2e_opaque",
        "status": "passed" if total_fail == 0 else "failed",
        "exit_code": 0 if total_fail == 0 else 1,
        "discovered": len(items),
        "passed": live_pass + gated_pass,
        "failed": total_fail,
        "pending": gated_pending,
        "live_passed": live_pass,
        "live_failed": live_fail,
        "gated_passed": gated_pass,
        "gated_pending": gated_pending,
        "gated_failed": gated_fail,
        "strict": strict,
        "duration_sec": round(time.monotonic() - t0, 3),
        "tests": test_results,
    }


def _run_delegated_tier_runner(
    suite: str,
    script_rel: str,
    env: Dict[str, str],
    tiers: Sequence[int],
    flt: str,
    opt: str,
    jobs: int,
    extra_flags: Sequence[str],
    quiet: bool,
    root: Path = ROOT,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    valid_tiers = [t for t in tiers if 1 <= t <= 4]
    items = discover_suite_tests(suite, valid_tiers, flt=flt, root=root)
    if not items:
        return {
            "suite": suite,
            "status": "skipped",
            "exit_code": 0,
            "discovered": 0,
            "passed": 0,
            "failed": 0,
            "pending": 0,
            "duration_sec": round(time.monotonic() - t0, 3),
        }

    # Invoke with --tier all if all 4 tiers selected, else once per requested tier
    tier_args = ["all"] if valid_tiers == [1, 2, 3, 4] else [str(t) for t in valid_tiers]
    overall_rc = 0
    for targ in tier_args:
        cmd = [
            "bash",
            str(root / script_rel),
            "--tier",
            targ,
            "--opt",
            opt,
            "--jobs",
            str(max(1, jobs)),
        ]
        if flt:
            cmd.extend(["--filter", flt])
        cmd.extend(extra_flags)
        if not quiet:
            print(
                f"[flint-cli] Running {suite} (tier={targ}, opt={opt}, jobs={jobs})...",
                flush=True,
            )
        res = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            capture_output=quiet,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            overall_rc = res.returncode
            break

    return {
        "suite": suite,
        "status": "passed" if overall_rc == 0 else "failed",
        "exit_code": overall_rc,
        "discovered": len(items),
        "passed": len(items) if overall_rc == 0 else 0,
        "failed": 0 if overall_rc == 0 else 1,
        "pending": 0,
        "duration_sec": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flint_cli.py",
        description="Unified incremental E2E & test orchestration CLI for Flint Engine v5.",
    )
    p.add_argument(
        "--suite",
        "-s",
        action="append",
        default=[],
        help="Suites to select: all, e2e, e2e_opaque, e2e_creative_3d, e2e_studio (repeatable or comma-separated; default: all).",
    )
    p.add_argument(
        "--tier",
        default="all",
        help="Tier selection: 1, 2, 3, 4, 5, all, extended (tiers 2-4), or comma list (default: all).",
    )
    p.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=_default_jobs(),
        help=f"Bounded parallel build jobs (default: os.cpu_count() = {_default_jobs()}).",
    )
    p.add_argument(
        "--opt",
        default="-O3",
        choices=("-O0", "-O1", "-O2", "-O3"),
        help="Optimization level for compiled Mojo tests (default: -O3).",
    )
    p.add_argument(
        "--filter",
        default="",
        help="Substring filter applied to test relative paths.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="For e2e_opaque: require gated M1-M6 tests to pass (fail on pending).",
    )
    p.add_argument(
        "--area",
        default="",
        help="For e2e_studio: filter by requirement area (r1|m0|m1|m2|m3|all).",
    )
    p.add_argument(
        "--phase",
        default="",
        help="For e2e_creative_3d: filter by phase (m1|m2|m3|m4|m5|all).",
    )
    p.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Preserve temporary runner directories for e2e_studio / e2e_creative_3d.",
    )
    p.add_argument(
        "--force-build",
        action="store_true",
        help="Bypass incremental freshness cache and force recompilation.",
    )
    p.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop executing remaining suites after the first failure.",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List discovered tests across selected E2E frameworks and exit 0.",
    )
    p.add_argument(
        "--check-orphans",
        action="store_true",
        help="Verify zero unregistered top-level tests and zero orphaned/non-executable E2E tests.",
    )
    p.add_argument(
        "--e2e-only",
        action="store_true",
        help="With --check-orphans, audit only the 4 E2E framework directories.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary output.",
    )
    return p


def _normalize_argv(argv: Sequence[str]) -> List[str]:
    """Converts `--opt -O1` into `--opt=-O1` so argparse does not mistake `-O1` for a flag."""
    out: List[str] = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--opt" and i + 1 < n and argv[i + 1] in ("-O0", "-O1", "-O2", "-O3"):
            out.append(f"--opt={argv[i + 1]}")
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


# ---------------------------------------------------------------------------
# Zero-Clone Global CLI: `new`, `publish`, `doctor` (Stdlib-Only Python 3.8+)
# ---------------------------------------------------------------------------

FLINT_CLI_VERSION = "5.0.0"
DEFAULT_PROJECT_TEMPLATE = "studio-game"
PROJECT_TEMPLATES = (
    "sketch",
    "web-interactive",
    "studio-game",
    "multiplayer-sandbox",
    "plugin-kit",
    "mod-wasm",
)
PUBLISH_TARGETS = ("web", "pwa", "steamdeck", "appimage", "flatpak", "itch", "windows", "macos", "server")

# Single source of truth for all Flint CLI & `tools/flint.sh` commands, categories, usage & help.
COMMAND_REGISTRY: Tuple[Dict[str, str], ...] = (
    # Native Python CLI commands (`tools/flint_cli.py`)
    {"name": "new", "handler": "native", "category": "Project & Workflow", "usage": "new <dir> [--template <name>] [--force]", "summary": "Scaffold a standalone Flint project with flint.toml, pixi.toml & run.sh"},
    {"name": "run", "handler": "native", "category": "Project & Workflow", "usage": "run [--fast|-O1] [--project <dir>] [-- <args>]", "summary": "Build and run a Flint game project incrementally"},
    {"name": "test", "handler": "native", "category": "Project & Workflow", "usage": "test [unit|e2e|v5|cad-v6|studio|--check-orphans|--project <dir>]", "summary": "Run engine or project verification suites"},
    {"name": "pkg", "handler": "native", "category": "Project & Workflow", "usage": "pkg <add|remove|install|list|verify|search|init>", "summary": "Manage pure-Mojo Flint Kits & transitive dependencies"},
    {"name": "mod", "handler": "native", "category": "Project & Workflow", "usage": "mod <new|inspect|sign|verify> [args]", "summary": "Scaffold, inspect, sign & verify sandboxed Wasm 2.0 .flmod mods"},
    {"name": "publish", "handler": "native", "category": "Project & Workflow", "usage": "publish <web|pwa|steamdeck|appimage|flatpak|itch|windows|macos|server>", "summary": "Package and stage cross-platform release bundles"},
    {"name": "doctor", "handler": "native", "category": "Toolchain & CI", "usage": "doctor [--json] [--fix]", "summary": "Check Mojo 1.3, Vulkan ICD, Wayland/X11/KMS, Audio, disk & cache health"},
    {"name": "doc", "handler": "native", "category": "Toolchain & CI", "usage": "doc [--out docs/API_REFERENCE.md] [--json] [--check-coverage]", "summary": "Generate searchable Pure-Mojo 1.3 API reference docs & verify docstring coverage"},
    {"name": "ci-plan", "handler": "native", "category": "Toolchain & CI", "usage": "ci-plan [--base <ref>] [--changed <file>] [--json]", "summary": "Compute transitive import-graph impact plan for <15m PR CI"},
    {"name": "fuzz", "handler": "native", "category": "Toolchain & CI", "usage": "fuzz [--iters N] [--target all|flpk|b3dm|webp|mp4|dxf|net|exr|glb|usd|wasm]", "summary": "Run deterministic pure-Mojo binary decoder & Wasm JIT fuzzer"},
    {"name": "cache-prune", "handler": "native", "category": "Toolchain & CI", "usage": "cache-prune [--max-gb N] [--dry-run]", "summary": "LRU-prune .mojo_cache and crash dumps"},
    {"name": "crash", "handler": "native", "category": "Toolchain & CI", "usage": "crash symbolize <crash_log> [--binary PATH] [--symbols-dir PATH] [--json]", "summary": "Symbolize Flint crash logs against ELF binaries or split debug archives"},
    {"name": "toml-get", "handler": "native", "category": "Toolchain & CI", "usage": "toml-get <flint.toml> <section> <key>", "summary": "Query typed fields from flint.toml"},
    {"name": "sdk-root", "handler": "native", "category": "Toolchain & CI", "usage": "sdk-root", "summary": "Print absolute Flint SDK root directory"},
    {"name": "version", "handler": "native", "category": "Toolchain & CI", "usage": "version", "summary": "Print Flint CLI version"},
    {"name": "relay", "handler": "native", "category": "Runtime & Networking", "usage": "relay [--udp-port N] [--ws-port N] [--ws-bridge]", "summary": "Run pure-Mojo UDP room relay & RFC 6455 WebSocket bridge"},
    {"name": "vsix", "handler": "native", "category": "IDE & Authoring", "usage": "vsix [--out <path>]", "summary": "Build VS Code / Antigravity companion extension"},
    {"name": "vfx", "handler": "native", "category": "Creative & Procedural Tools", "usage": "vfx <presets|export|validate|recombine|eval|bench>", "summary": "Executable .flvfx Effect Trees & VFX-Bench QA"},
    {"name": "studies", "handler": "native", "category": "Creative & Procedural Tools", "usage": "studies <list|bake|qa|wind-check|export-glsl>", "summary": "Microstructure PBR, SDF sculpt QA & wind Jacobian"},
    {"name": "visualize", "handler": "native", "category": "Creative & Procedural Tools", "usage": "visualize <presets|route|qa|export-html>", "summary": "3D CAD cutaways, QA gate & offline HTML5 explainers"},
    {"name": "cad", "handler": "native", "category": "Creative & Procedural Tools", "usage": "cad <presets|measure|validate|boolean|export-step|v6|mcp>", "summary": "Exact B-Rep solids, 48-op v6 CAD/GPU/Anim/QA/Transport/VFX/SciVis/Depth/Open3D/Sections CLI"},
    {"name": "cad-agent", "handler": "native", "category": "Creative & Procedural Tools", "usage": "cad-agent <demo|fit-test|e1-e4|tools|all>", "summary": "CADIO-parity co-edit CAD agent, allow_paths sandbox, fit tests & E1-E4 suite"},
    {"name": "anim", "handler": "native", "category": "Creative & Procedural Tools", "usage": "anim <demo|presets|agent|all>", "summary": "Neko-Animator 6-ecosystem auto-rig, 2-bone IK, timeline pins, GLB & MCP"},
    {"name": "uspace", "handler": "native", "category": "Creative & Procedural Tools", "usage": "uspace <demo|streamlink|qa|all> [--dir DIR]", "summary": "Uspace-parity StreamLink memory, causal voxel fusion, 3-state spatial QA & PLY/GLB/TUM"},
    {"name": "vibe", "handler": "native", "category": "Creative & Procedural Tools", "usage": "vibe <quad|rear|pose|studio|all> [--dir DIR]", "summary": "OpenVibeModel-parity tri-state quad-mesh QA, rear-profile, pose rigidity & NDC camera lock"},
    {"name": "luxcore", "handler": "native", "category": "Creative & Procedural Tools", "usage": "luxcore <spectral|bidir|volumes|pipeline|all> [--dir DIR]", "summary": "LuxCore-parity spectral dispersion, thin-film, PSSMLT, BIDIRVM/PhotonGI, Woodcock volumes & Light Groups"},
    {"name": "mitsuba", "handler": "native", "category": "Creative & Procedural Tools", "usage": "mitsuba <prb|projective|largesteps|polarized|spectral|all> [--dir DIR]", "summary": "Mitsuba 3-parity PRB, Projective silhouettes, LargeSteps, Mueller polarized & Jakob-Hanika upsampling"},
    {"name": "appleseed", "handler": "native", "category": "Creative & Procedural Tools", "usage": "appleseed <lighttree|ggx|bssrdf|adaptive|lens|all> [--dir DIR]", "summary": "Appleseed-parity LightTree, Kulla-Conty GGX/Hair, Burley/RW BSSRDF, Adaptive/Cryptomatte & Double-Gauss lens"},
    {"name": "ospray", "handler": "native", "category": "Creative & Procedural Tools", "usage": "ospray <simd8|isosurface|squad|sortlast|all> [--dir DIR]", "summary": "OSPRay-parity SIMD-8 ray packets, SciVis volumes/isosurfaces/clipping, SphericalQuad & 4-rank sort-last MPI"},
    {"name": "depthpro", "handler": "native", "category": "Creative & Procedural Tools", "usage": "depthpro <fov|streaming|quant16|all> [--dir DIR]", "summary": "Depth Pro 2-parity metric depth, median FOV lock, buffered/causal-KV DepthStream & 16-bit/PLY export"},
    {"name": "open3d", "handler": "native", "category": "Creative & Procedural Tools", "usage": "open3d <icp|posegraph|tsdf|filters|all> [--dir DIR]", "summary": "Open3D-parity FPFH/Symmetric-ICP, PoseGraph line-process, TSDF mesh extraction, PCA OBB, SOR, RANSAC, DBSCAN & Taubin"},
    {"name": "sections", "handler": "native", "category": "Creative & Procedural Tools", "usage": "sections <bearing|filter|baseball|all> [--dir DIR]", "summary": "Sections-parity dual-distance SDF cutaways, zero-overlap/1D/polar metrology, slice map & NRRD0005 export"},
    {"name": "joehigan", "handler": "native", "category": "Creative & Procedural Tools", "usage": "joehigan <bust|export|qa|all> [--dir DIR]", "summary": "Pure-Mojo 7-part Joe Higan 3D anime character bust, 84 hair blades, hoodie collar, QA & GLB/OBJ/PPM export"},
    {"name": "charstudio", "handler": "native", "category": "Creative & Procedural Tools", "usage": "charstudio <econ|haircut|deca|hamer|wham|keemap|export|all> [--dir DIR]", "summary": "7-pillar Character Studio (ECON, Gaussian Haircut, DECA, HaMeR, WHAM, Keemap & Vesper 28-bone skinned GLB)"},
    {"name": "merita", "handler": "native", "category": "Creative & Procedural Tools", "usage": "merita <garment|motion|head|all> [--dir DIR]", "summary": "Clean-room MeRiTA-parity crotch/hem/arm-clearance cleanup, level-pose/unseen-legs/toe-roll/hand-touch & living-head oral/eye GLB"},
    {"name": "sotai", "handler": "native", "category": "Creative & Procedural Tools", "usage": "sotai <pc|mobile|qa|all> [--dir DIR]", "summary": "Dual-LOD (16,704 PC / 3,500 Mobile) Universal Shared Base Body, 93 sparse glTF morphs (66 shrink + 27 body), neck-socket & outfit QA"},
    {"name": "cvqa", "handler": "native", "category": "Creative & Procedural Tools", "usage": "cvqa <checkup|repair|holdout|peek|sheet|all> [--dir DIR]", "summary": "Pure-Mojo OpenCV-parity CV-QA v2: 4-view + 3-view Holdout split, hair-off peek, 4x defect crop, camera-hash lock, 12-tile .ppm sheet & rollback"},
    {"name": "foundry", "handler": "native", "category": "Creative & Procedural Tools", "usage": "foundry <garment|handcraft|kimodo|mira|all> [--dir DIR]", "summary": "Pure-Mojo Unified Character Foundry: GarmentCode 10-panel 2D sewing+drape, Handcraft 64 hand clips, Kimodo text-to-motion & Mira GLB"},
    {"name": "animepilot", "handler": "native", "category": "Creative & Procedural Tools", "usage": "animepilot <face|gait|knees|springs|all> [--dir DIR]", "summary": "Pure-Mojo Anime Pilot: curve-drawn eyes/blink/glisten, 2-tone tinted toon, 6-pace Stroll->Sprint gait, anti-collapse knees & coupled springs"},
    {"name": "gis", "handler": "native", "category": "Creative & Procedural Tools", "usage": "gis <crs|dem|osm|delaunay|georender|all> [--dir DIR]", "summary": "Clean-room Pure-Mojo GIS: EPSG:3857/tiles/scale check, SRTM/GeoTIFF DEM, SHP/OSM Drop-to-Terrain, Bowyer-Watson Delaunay TIN & Georender .tfw/.glb"},
    {"name": "threeview", "handler": "native", "category": "Creative & Procedural Tools", "usage": "threeview <quote|professional|all> [--dir DIR]", "summary": "Pure-Mojo STEP-to-Three-View drafting: SHA-256, feature/MRR recognition, GB/T First-Angle + Section A-A, edge handles, Sheet-2 routing & DXF/SVG"},
    {"name": "threert", "handler": "native", "category": "Creative & Procedural Tools", "usage": "threert [scene|all] [--merged] [--verify-vulkan]", "summary": "ThreeRT flat Scene-Packet Bridge, CIELAB dE76 & Hybrid RT vs Raster Vulkan bench"},
    {"name": "wgsl", "handler": "native", "category": "Creative & Procedural Tools", "usage": "wgsl [preset|--opt N|--check-spirv|--verify-vulkan]", "summary": "Pure-Mojo 1.3 -> WebGPU WGSL + full-body SPIR-V 1.5 compiler & GB10 verifier"},
    {"name": "web", "handler": "native", "category": "Creative & Procedural Tools", "usage": "web <build|dev|run|new|check|deploy> <project> [options]", "summary": "Scaffold, check, JIT-run, build (WASM+WGSL+SPIR-V) & deploy Pure-Mojo web apps"},
    {"name": "scan", "handler": "native", "category": "Creative & Procedural Tools", "usage": "scan <demos|inspect|reconstruct>", "summary": "Pure-Mojo Scan-to-CAD Drone Harness (PLY/PCD/GLB -> B-Rep/STEP/DXF)"},
    {"name": "arch", "handler": "native", "category": "Creative & Procedural Tools", "usage": "arch <zoning|program|axon|bom|verify>", "summary": "Pure-Mojo Architectural Suite (3D zoning, space programming, HLR axon & CSI BOM)"},
    {"name": "char", "handler": "native", "category": "Creative & Procedural Tools", "usage": "char <groom-presets|groom-bind|wardrobe-demo|fit-capsules|audit-glb>", "summary": "Pure-Mojo Character Groom (.cbhair/.cbbind), Wardrobe Conforming & GLB Conformance Guard"},
    {"name": "figure", "handler": "native", "category": "Creative & Procedural Tools", "usage": "figure <check|build|view|strip|faces|film> RECIPE.flfig", "summary": "Rigged characters from cross-section tables, with multi-angle review sheets and GLB export"},
    {"name": "motion", "handler": "native", "category": "Creative & Procedural Tools", "usage": "motion <eases|spring|stagger|timeline|morph>", "summary": "Pure-Mojo Anime v4 Motion Engine (easings, perceptual springs, 2D staggers, additive timelines & morphs)"},
    {"name": "dxf", "handler": "native", "category": "Creative & Procedural Tools", "usage": "dxf <inspect|export|diff|extrude|viewer|ortho>", "summary": "ASCII DXF inspect/diff, B-Rep extrude, orthographic projection & CAD HTML viewer"},
    {"name": "unrender", "handler": "native", "category": "Creative & Procedural Tools", "usage": "unrender <camera|multiview|reconstruct|residuals|walk-clearance|fit|certify> [options]", "summary": "Inverse-rendering camera VP solver, residuals, walk-clearance, PBR fit & asset certification"},
    {"name": "rig", "handler": "native", "category": "Creative & Procedural Tools", "usage": "rig <spec|eval|inertia|contact-sheet>", "summary": "Rig-Pipe DSL, SDLS/FABRIK IK, inertia & contact sheet"},
    {"name": "game", "handler": "native", "category": "Creative & Procedural Tools", "usage": "game <list|verify|arena>", "summary": "Dual Human/RL AgentEnv verifier & AI Practice Arena"},
    {"name": "meshqa", "handler": "native", "category": "Creative & Procedural Tools", "usage": "meshqa <analyze|repair|prompts|scale|auth-test>", "summary": "Mesh QA/repair, expert 3D prompts, scale & MCP auth"},
    {"name": "pbr", "handler": "native", "category": "Creative & Procedural Tools", "usage": "pbr <list|search|recommend|synth|blend|verify|export-llms>", "summary": "50-material exact-periodic PBR atlas & verifier"},
    {"name": "bench3d", "handler": "native", "category": "Creative & Procedural Tools", "usage": "bench3d <score|cond-demo|dedup-check>", "summary": "3D shape benchmark (CD/F@0.01/F@0.05/NC) & dedup"},
    {"name": "video", "handler": "native", "category": "Creative & Procedural Tools", "usage": "video <presets|render>", "summary": "Programmatic video renderer (.gif/.y4m/.wav/.svg/.html)"},
    {"name": "vmesh", "handler": "native", "category": "Creative & Procedural Tools", "usage": "vmesh <...>", "summary": "Virtual meshlet DAG baking & inspection"},
    {"name": "reel", "handler": "native", "category": "Creative & Procedural Tools", "usage": "reel <...>", "summary": "3D product render reels & exploded-view explainers"},
    {"name": "sfm", "handler": "native", "category": "Creative & Procedural Tools", "usage": "sfm <...>", "summary": "Structure-from-Motion / photogrammetry CLI"},
    {"name": "plan", "handler": "native", "category": "Creative & Procedural Tools", "usage": "plan <...>", "summary": "Architectural floorplan & solver CLI"},
    {"name": "impostor", "handler": "native", "category": "Creative & Procedural Tools", "usage": "impostor <...>", "summary": "Octahedral impostor atlas baking"},
    {"name": "city", "handler": "native", "category": "Creative & Procedural Tools", "usage": "city <...>", "summary": "City GIS / urban district reconstruction"},
    {"name": "models", "handler": "native", "category": "Creative & Procedural Tools", "usage": "models <...>", "summary": "Manage local AI/ML model weights"},
    {"name": "charpipe", "handler": "native", "category": "Creative & Procedural Tools", "usage": "charpipe <...>", "summary": "Character authoring & rigging pipeline"},
    {"name": "furnish", "handler": "native", "category": "Creative & Procedural Tools", "usage": "furnish <...>", "summary": "Procedural interior & stall furnishing workflow"},
    {"name": "acvd", "handler": "native", "category": "Creative & Procedural Tools", "usage": "acvd <...>", "summary": "ACVD isotropic mesh remeshing workflow"},
    {"name": "picture-world", "handler": "native", "category": "Creative & Procedural Tools", "usage": "picture-world <...>", "summary": "Photo-to-3D world reconstruction builder"},
    # Delegated engine commands (`tools/flint.sh`)
    {"name": "build", "handler": "flint.sh", "category": "Engine & Build", "usage": "build [target] [--force] [-j N]", "summary": "Compile engine targets or flint.toml project with incremental skip"},
    {"name": "pkg-cache", "handler": "flint.sh", "category": "Engine & Build", "usage": "pkg-cache [--force]", "summary": "Build precompiled build/pkgs/flint/*.mojoc layer packages"},
    {"name": "clean", "handler": "flint.sh", "category": "Engine & Build", "usage": "clean [--all] [--cache] [--prune-cache N] [--tmp] [--dry-run]", "summary": "Remove staging dirs, stale binaries, .mojo_cache & /tmp artifacts"},
    {"name": "gameplay-so", "handler": "flint.sh", "category": "Engine & Build", "usage": "gameplay-so [--fast|--debug|--release] [--out path.so]", "summary": "Compile hot-reloadable gameplay .so plugin"},
    {"name": "engine-so", "handler": "flint.sh", "category": "Engine & Build", "usage": "engine-so [--fast|--debug|--release] [--out path.so]", "summary": "Compile shared libflint_engine.so engine core library"},
    {"name": "pack", "handler": "flint.sh", "category": "Engine & Build", "usage": "pack <out.flpk> <files...>", "summary": "Bundle loose assets into a single .flpk VFS archive"},
    {"name": "package", "handler": "flint.sh", "category": "Engine & Build", "usage": "package [out_dir] [--profile <name>] [--symbols <dir>]", "summary": "Build self-contained release bundle (Linux ELF, Windows .exe/WSL2, macOS .app)"},
    {"name": "gate", "handler": "flint.sh", "category": "Engine & Build", "usage": "gate", "summary": "Run full standalone verification gate (sync + build + unit/e2e/v5 + shot)"},
    {"name": "sync", "handler": "flint.sh", "category": "Engine & Build", "usage": "sync [deepsong_dir]", "summary": "Harvest game-agnostic libraries & run Zero-Leak Gate"},
    {"name": "studio", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "studio [--headless-smoke|--mcp-stdio|--ide|--takes|--compare ...]", "summary": "Launch Flint Studio visual editor, motion tools or TurboMojo IDE"},
    {"name": "mcp", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "mcp [...]", "summary": "Build and launch Flint Studio headless MCP v2 stdio server"},
    {"name": "sketch", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "sketch <art.mojo> [--shots|--web|--fast]", "summary": "Hot-reload creative sketch (.so) with persistent window/camera/tweaks"},
    {"name": "preview", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "preview <spark|world|studio|cycles|cinderfall|file|dir>", "summary": "Live preview: rebuild on .mojo save and hot-swap window"},
    {"name": "lab", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "lab <physics|anim|render|audio_ui|net|world_stream|all> [--fast]", "summary": "Compile & run <2s subsystem labs"},
    {"name": "play", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "play", "summary": "Launch interactive minimal_spark 2D+3D showcase"},
    {"name": "play-cinderfall", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "play-cinderfall [--shots|--headless-smoke]", "summary": "Launch Cinderfall Keep 3D vertical slice"},
    {"name": "world", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "world [--shots|--check-recovery]", "summary": "Launch 512m x 512m AAA Vulkan Open-World sandbox"},
    {"name": "kms", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "kms [--probe]", "summary": "Run bare-display DRM/KMS demo from a text console"},
    {"name": "kms3d", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "kms3d", "summary": "GPU 3D on bare display via VK_KHR_display"},
    {"name": "cycles", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "cycles <live|render|query> ...", "summary": "Pure-Mojo TidalCycles-style live pattern synth"},
    {"name": "shot", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "shot", "summary": "Render deterministic headless PNG to build/shots/flint_spark.png"},
    {"name": "character-course", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "character-course [--capture|--frames|--recovery-bench]", "summary": "Play, capture or benchmark the character course"},
    {"name": "prisma", "handler": "flint.sh", "category": "Creative & Procedural Tools", "usage": "prisma <inspect|live|set|diff|preview|render|export|import|validate|benchmark|suite|compare|cycles|view|web|gallery|animate|lab> ...", "summary": "Author Prisma Studio scenes and render on MAX, CPU or WebGPU"},
    {"name": "model", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "model <RECIPE>", "summary": "Inspect and export a parametric model recipe"},
    {"name": "fern", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "fern <IMAGE> <PREFIX>", "summary": "Bake an upright frond into near, medium and far GLBs"},
    {"name": "first-art-edit", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "first-art-edit", "summary": "Repaint the miniature car starter sketch"},
    {"name": "art-review", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "art-review ui", "summary": "Open the shot review and landscape tools"},
    {"name": "art-review-worker", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "art-review-worker <renderer|finisher|clearance>", "summary": "Build art-review helper worker binaries"},
    {"name": "render-sequence", "handler": "flint.sh", "category": "Interactive & Studio", "usage": "render-sequence <JOB.json> <OUTPUT>", "summary": "Render multi-frame sequence job"},
)

CLI_SUBCOMMANDS: Tuple[str, ...] = tuple(c["name"] for c in COMMAND_REGISTRY if c["handler"] == "native")
DELEGATED_FLINT_SH_COMMANDS: Tuple[str, ...] = tuple(c["name"] for c in COMMAND_REGISTRY if c["handler"] == "flint.sh")


def render_unified_help(fmt: str = "cli") -> str:
    """Renders unified command help from `COMMAND_REGISTRY` for both `flint` and `tools/flint.sh`."""
    if fmt == "json":
        return json.dumps(
            {
                "version": FLINT_CLI_VERSION,
                "commands": list(COMMAND_REGISTRY),
                "native_count": len(CLI_SUBCOMMANDS),
                "delegated_count": len(DELEGATED_FLINT_SH_COMMANDS),
            },
            indent=2,
        )
    lines: List[str] = []
    if fmt == "flint-sh":
        lines.append(f"Flint Engine v{FLINT_CLI_VERSION} CLI (Pure Mojo 1.3 — Unified COMMAND_REGISTRY)")
        lines.append("Usage: bash tools/flint.sh <command> [options]")
    else:
        lines.append(f"Flint Engine v{FLINT_CLI_VERSION} Global CLI (Unified COMMAND_REGISTRY)")
        lines.append("Usage: flint <command> [options]")
        lines.append("       flint --list | --check-orphans | --suite <name> [--tier <1..5|all>] [options]")
    lines.append("")
    by_cat: Dict[str, List[Dict[str, str]]] = {}
    for entry in COMMAND_REGISTRY:
        by_cat.setdefault(entry["category"], []).append(entry)
    for cat, entries in by_cat.items():
        lines.append(f"{cat}:")
        for e in entries:
            lines.append(f"  {e['usage']:44s} {e['summary']}")
        lines.append("")
    lines.append("Use `flint <command> --help` for subcommand options.")
    return "\n".join(lines)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "flint_app"


def _kebabify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "flint-app"


def _titleize(name: str) -> str:
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", name.strip()) if p]
    return " ".join(p.capitalize() for p in parts) if parts else "Flint Project"


def _strip_toml_comment(raw: str) -> str:
    """Strips `#` comments outside single/double-quoted TOML strings."""
    q = ""
    esc = False
    for idx, ch in enumerate(raw):
        if not q:
            if ch == "#":
                return raw[:idx]
            if ch in ('"', "'"):
                q = ch
                esc = False
        elif q == '"':
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                q = ""
        elif ch == "'":
            q = ""
    return raw


def _parse_simple_toml(path: Path) -> Dict[str, Dict[str, str]]:
    """Minimal stdlib-only TOML section/key parser for `flint.toml`."""
    sections: Dict[str, Dict[str, str]] = {"": {}}
    if not path.is_file():
        return sections
    cur = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = _strip_toml_comment(raw).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = line[1:-1].strip()
            sections.setdefault(cur, {})
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            sections.setdefault(cur, {})[key] = val
    return sections


def _encode_png_rgba(width: int, height: int, rgba_rows: Sequence[bytes]) -> bytes:
    """Pure-Python stdlib PNG encoder (zero external deps) for OG cards & icons."""
    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    raw = bytearray()
    for row in rgba_rows:
        raw.append(0)  # Filter type 0 (None)
        raw.extend(row)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _generate_card_png(
    path: Path,
    width: int = 1200,
    height: int = 630,
    top_rgb: Tuple[int, int, int] = (24, 52, 58),
    bottom_rgb: Tuple[int, int, int] = (8, 20, 22),
    accent_rgb: Tuple[int, int, int] = (255, 138, 43),
) -> Path:
    """Generates a valid deterministic gradient + amber horizon PNG card."""
    rows: List[bytes] = []
    band_lo = int(height * 0.72)
    band_hi = int(height * 0.75)
    for y in range(height):
        t = y / max(1, height - 1)
        if band_lo <= y < band_hi:
            r, g, b = accent_rgb
        else:
            r = int(top_rgb[0] * (1.0 - t) + bottom_rgb[0] * t)
            g = int(top_rgb[1] * (1.0 - t) + bottom_rgb[1] * t)
            b = int(top_rgb[2] * (1.0 - t) + bottom_rgb[2] * t)
        pixel = bytes((r & 0xFF, g & 0xFF, b & 0xFF, 255))
        rows.append(pixel * width)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_encode_png_rgba(width, height, rows))
    return path


def _write_text_file(path: Path, content: str, executable: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if executable:
        os.chmod(path, 0o755)
    return str(path)


_STUDIO_GAME_RUN_SH = '#!/usr/bin/env bash\nset -euo pipefail\nAPP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"\nFLINT_ROOT="${FLINT_ROOT:-}"\nif [[ -z "$FLINT_ROOT" ]]; then\n    for cand in "${APP_ROOT}/../flint" "${HOME}/flint"; do\n        if [[ -d "${cand}/src/flint" ]]; then\n            FLINT_ROOT="$cand"\n            break\n        fi\n    done\nfi\nif [[ -z "$FLINT_ROOT" || ! -d "${FLINT_ROOT}/src/flint" ]]; then\n    echo "[Flint] ERROR: Set FLINT_ROOT=/path/to/flint before running." >&2\n    exit 1\nfi\nmkdir -p "${APP_ROOT}/build"\n\nMOJO_BIN="${MOJO:-}"\nif [[ -z "$MOJO_BIN" ]]; then\n    if [[ -x "${APP_ROOT}/.pixi/envs/default/bin/mojo" ]]; then\n        PFX="${APP_ROOT}/.pixi/envs/default"\n        export MOJO_PREFIX="$PFX"\n        export MODULAR_HOME="${PFX}/share/max"\n        export LD_LIBRARY_PATH="${PFX}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n        MOJO_BIN="${PFX}/bin/mojo"\n    elif [[ -x "${FLINT_ROOT}/.pixi/envs/default/bin/mojo" ]]; then\n        PFX="${FLINT_ROOT}/.pixi/envs/default"\n        export MOJO_PREFIX="$PFX"\n        export MODULAR_HOME="${PFX}/share/max"\n        export LD_LIBRARY_PATH="${PFX}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n        MOJO_BIN="${PFX}/bin/mojo"\n    else\n        MOJO_BIN="mojo"\n    fi\nfi\n\n_read_toml() {\n    local sec="[$1]" k="$2"\n    [[ -f "${APP_ROOT}/flint.toml" ]] || return 1\n    awk -v sec="$sec" -v k="$k" \'\n        function strip_toml_comment(s,    i, n, ch, q, esc, sq) {\n            sq = sprintf("%c", 39)\n            n = length(s)\n            q = ""\n            esc = 0\n            for (i = 1; i <= n; i++) {\n                ch = substr(s, i, 1)\n                if (q == "") {\n                    if (ch == "#") return substr(s, 1, i - 1)\n                    if (ch == "\\"" || ch == sq) { q = ch; esc = 0 }\n                } else if (q == "\\"") {\n                    if (esc) esc = 0\n                    else if (ch == "\\\\") esc = 1\n                    else if (ch == "\\"") q = ""\n                } else if (ch == sq) {\n                    q = ""\n                }\n            }\n            return s\n        }\n        BEGIN { in_sec = 0; found = 0 }\n        { gsub(/\\r$/, "") }\n        /^[[:space:]]*\\[/ {\n            hdr = strip_toml_comment($0); gsub(/^[[:space:]]+|[[:space:]]+$/, "", hdr)\n            in_sec = (hdr == sec); next\n        }\n        in_sec {\n            line = strip_toml_comment($0)\n            eq = index(line, "=")\n            if (eq > 0) {\n                key_part = substr(line, 1, eq - 1)\n                gsub(/^[[:space:]]+|[[:space:]]+$/, "", key_part)\n                if (key_part == k) {\n                    val = substr(line, eq + 1)\n                    gsub(/^[[:space:]]+|[[:space:]]+$/, "", val)\n                    n = length(val)\n                    q = sprintf("%c", 39)\n                    if (n >= 2 && ((substr(val, 1, 1) == "\\"" && substr(val, n, 1) == "\\"") || (substr(val, 1, 1) == q && substr(val, n, 1) == q))) {\n                        val = substr(val, 2, n - 2)\n                    }\n                    print val; found = 1; exit 0\n                }\n            }\n        }\n        END { if (!found) exit 1 }\n    \' "${APP_ROOT}/flint.toml"\n}\n\nPROJ_NAME="$(_read_toml project name || basename "$APP_ROOT")"\nPROJ_ENTRY="$(_read_toml project entry || echo "src/main.mojo")"\nTOML_FLINT_VER="$(_read_toml engine flint_version || true)"\nTOML_WERROR="$(_read_toml engine werror || echo "true")"\nTOML_DET_FP="$(_read_toml engine deterministic_fp || echo "true")"\n[[ -z "$PROJ_NAME" ]] && PROJ_NAME="$(basename "$APP_ROOT")"\n[[ -z "$PROJ_ENTRY" ]] && PROJ_ENTRY="src/main.mojo"\n\n_check_flint_version() {\n    local pin="$1"\n    pin="${pin#"${pin%%[![:space:]]*}"}"\n    pin="${pin%"${pin##*[![:space:]]}"}"\n    [[ -n "$pin" ]] || return 0\n    local engine_commit="dev"\n    if git -C "$FLINT_ROOT" rev-parse --short HEAD >/dev/null 2>&1; then\n        engine_commit="$(git -C "$FLINT_ROOT" rev-parse --short HEAD)"\n    elif [[ -f "${FLINT_ROOT}/src/flint/core/build_stamp.mojo" ]]; then\n        engine_commit="$(awk -F\'"\' \'/BUILD_COMMIT/{print $2; exit}\' "${FLINT_ROOT}/src/flint/core/build_stamp.mojo" || echo "dev")"\n    fi\n    local op="" rest="$pin"\n    case "$rest" in\n        ">="*|"<="*|"=="*|"~="*) op="${rest:0:2}"; rest="${rest#??}" ;;\n        ">"*|"<"*|"="*|"~"*|"^"*) op="${rest:0:1}"; rest="${rest#?}" ;;\n    esac\n    rest="${rest#"${rest%%[![:space:]]*}"}"\n    if [[ "$rest" == v* || "$rest" == V* ]]; then\n        rest="${rest#?}"\n    fi\n    local ver_part="$rest" commit_part=""\n    if [[ "$rest" == *"+"* ]]; then\n        ver_part="${rest%%+*}"\n        commit_part="${rest#*+}"\n    fi\n    ver_part="${ver_part%%-*}"\n    if [[ ! "$ver_part" =~ ^[0-9]+(\\.[0-9]+){0,2}$ ]]; then\n        echo "[Flint] ERROR: flint_version invalid \'${pin}\'." >&2\n        return 1\n    fi\n    local maj="" min="0" pat="0" extra_ver=""\n    IFS=\'.\' read -r maj min pat extra_ver <<<"$ver_part"\n    min="${min:-0}"\n    pat="${pat:-0}"\n    if [[ -z "$maj" || -n "$extra_ver" || ! "$maj" =~ ^[0-9]+$ || ! "$min" =~ ^[0-9]+$ || ! "$pat" =~ ^[0-9]+$ ]]; then\n        echo "[Flint] ERROR: flint_version invalid \'${pin}\'." >&2\n        return 1\n    fi\n    local eng_maj=5 eng_min=0 eng_pat=0 cmp=0\n    if (( eng_maj != 10#$maj )); then\n        if (( eng_maj > 10#$maj )); then cmp=1; else cmp=-1; fi\n    elif (( eng_min != 10#$min )); then\n        if (( eng_min > 10#$min )); then cmp=1; else cmp=-1; fi\n    elif (( eng_pat != 10#$pat )); then\n        if (( eng_pat > 10#$pat )); then cmp=1; else cmp=-1; fi\n    fi\n    local ver_ok=0\n    case "$op" in\n        ">=") if (( cmp >= 0 )); then ver_ok=1; fi ;;\n        ">")  if (( cmp > 0 )); then ver_ok=1; fi ;;\n        "<=") if (( cmp <= 0 )); then ver_ok=1; fi ;;\n        "<")  if (( cmp < 0 )); then ver_ok=1; fi ;;\n        "^"|"~"|"~=") if (( 10#$maj == eng_maj && cmp >= 0 )); then ver_ok=1; fi ;;\n        *)    if (( cmp == 0 )); then ver_ok=1; fi ;;\n    esac\n    if [[ "$ver_ok" -ne 1 ]]; then\n        echo "[Flint] ERROR: flint_version mismatch: project requires \'${pin}\', incompatible with Flint Engine ${eng_maj}.${eng_min}.${eng_pat}+${engine_commit}." >&2\n        return 1\n    fi\n    commit_part="${commit_part#"${commit_part%%[![:space:]]*}"}"\n    commit_part="${commit_part%"${commit_part##*[![:space:]]}"}"\n    if [[ -n "$commit_part" && "$commit_part" != "dirty" && "$engine_commit" != "dev" && "$commit_part" != "$engine_commit" ]]; then\n        echo "[Flint] ERROR: flint_version commit mismatch: project pins \'${pin}\', engine commit is \'${engine_commit}\'." >&2\n        return 1\n    fi\n    return 0\n}\n_check_flint_version "$TOML_FLINT_VER" || exit 1\n\nBIN="${APP_ROOT}/build/${PROJ_NAME}"\nif [[ -f "${FLINT_ROOT}/tools/flint.sh" ]]; then\n    # The SDK tracks transitive source, package and build option changes.\n    driver="$(cd "$FLINT_ROOT" && pwd)/tools/flint.sh"\n    compiler="$(command -v "$MOJO_BIN")"\n    [[ "$compiler" == /* ]] || compiler="$PWD/$compiler"\n    (cd "$APP_ROOT" && MOJO="$compiler" bash "$driver" build)\nelse\n    # Source-only SDK without the build driver.\n    BUILD_FLAGS=("-O3")\n    [[ "$TOML_DET_FP" != "false" ]] && BUILD_FLAGS+=("--fp-mode" "contract=off")\n    [[ "$TOML_WERROR" != "false" && "${FLINT_WERROR:-1}" != "0" ]] && BUILD_FLAGS+=("--Werror")\n\n    PKGS_INC=()\n    if [[ -d "${APP_ROOT}/.flint/packages" ]]; then\n        PKGS_INC+=("-I" "${APP_ROOT}/.flint/packages")\n        for _kit_dir in "${APP_ROOT}/.flint/packages"/*; do\n            [[ -d "$_kit_dir" ]] || continue\n            if [[ -d "${_kit_dir}/src" ]]; then\n                PKGS_INC+=("-I" "${_kit_dir}/src")\n            elif compgen -G "${_kit_dir}/*.mojo" >/dev/null; then\n                PKGS_INC+=("-I" "${_kit_dir}")\n            fi\n        done\n    fi\n    "$MOJO_BIN" build "${APP_ROOT}/${PROJ_ENTRY}" -o "$BIN" \\\n        -I "${FLINT_ROOT}/src" -I "${APP_ROOT}/src" "${PKGS_INC[@]}" \\\n        "${BUILD_FLAGS[@]}"\nfi\ncd "$APP_ROOT"\nexec "$BIN" "$@"\n'

_STUDIO_GAME_MAIN_MOJO = r'''"""Flint Engine v5 game: __FLINT_APP_NAME__.

`add_game_plugins` installs the full engine (physics, audio, animation, navigation, AI, assets and
the Vulkan renderer that Studio uses), so the level you build in Studio is the level you ship.
Gameplay code can live here as ECS systems, or in `src/gameplay.mojo` as a hot-reloadable `.so`
(`tools/flint.sh gameplay-so`, reloaded live in Studio's Play mode).
"""
from std.ffi import external_call
from std.math import atan2, cos, max, min, sin, sqrt
from std.sys import argv
from std.sys.info import CompilationTarget
from flint.app import (
    AppConfig,
    EngineApp,
    FrameTime,
    Resource,
    Resources,
    STAGE_POST_UPDATE,
    STAGE_UPDATE,
)
from flint.app.flow import GameFlow
from flint.app.game_runtime import GameRuntimeConfig, add_game_plugins_with_kits, create_game_hot_reload_host, register_game_codecs
from flint_kits_registry import register_installed_kit_plugins
from flint.app.hot_reload import HotReloadHost, is_packaged_or_release_runtime, resolve_effective_plugin_pubkey
from flint.app.settings import GameSettings
from flint.app.window_plugin import WindowStateResource
from flint.assets.image import write_png
from flint.assets.server import AssetServer
from flint.audio.server import AudioServer
from flint.core.build_info import check_flint_version_pin
from flint.core.jobs import JobPool
from flint.core.log import flush_log, start_log
from flint.core.math import Vec3
from flint.devtools.tweaks import TweakPanel
from flint.ecs import ParallelCommands, World, comp_hash64
from flint.input.input_map import ACTION_BOOL, InputContext, InputMap
from flint.input.plugin import InputStateResource
from flint.platform.kms import on_virtual_console
from flint.platform.os import (
    env_flag,
    env_value,
    executable_dir,
    file_size,
    get_time,
    is_directory,
    make_dirs,
    parent_directory,
    read_bytes,
)
from flint.render.font import SdfFont
from flint.render.plugin import CameraComponent, RenderPluginStateResource
from flint.render.render_world import RENDER_TIER_2_AAA_VISBUFFER_RT, ScalableRenderer
from flint.scene import ComponentRegistry, LocalTransform


struct GameConfig(Copyable, Movable):
    var app_name: String
    var entry_scene: String
    var gameplay_output: String
    var flint_version: String
    var window_title: String
    var window_width: Int
    var window_height: Int
    var vsync: Bool
    var fixed_hz: Int
    var net_tick_hz: Int
    var net_max_rollback_ticks: Int
    var net_mtu_bytes: Int
    var pack_output: String

    def __init__(out self):
        self.app_name = "__FLINT_APP_NAME__"
        self.entry_scene = "assets/main.flscn"
        self.gameplay_output = ""
        self.flint_version = ""
        self.window_title = "__FLINT_APP_NAME__"
        self.window_width = 1280
        self.window_height = 720
        self.vsync = True
        self.fixed_hz = 60
        self.net_tick_hz = 60
        self.net_max_rollback_ticks = 8
        self.net_mtu_bytes = 1180
        self.pack_output = "build/assets.flpk"


def _is_abs_path(path: String) -> Bool:
    var b = path.as_bytes()
    if len(b) == 0:
        return False
    if b[0] == 47 or b[0] == 92:
        return True
    if len(b) >= 2 and b[1] == 58:
        return True
    return False


def _join_root(root: String, rel: String) -> String:
    if rel.byte_length() == 0:
        return root
    if _is_abs_path(rel) or root.byte_length() == 0 or root == ".":
        return rel
    return root + "/" + rel


def _has_project_content(dir_path: String) -> Bool:
    if dir_path.byte_length() == 0:
        return False
    return (
        file_size(dir_path + "/flint.toml") > 0
        or file_size(dir_path + "/assets.flpk") > 0
        or is_directory(dir_path + "/assets", follow_symlinks=True)
    )


def _resolve_content_root() -> Tuple[String, String, Bool]:
    """Resolves `(content_root, bundle_root, is_bundle_layout)` relative to `executable_dir()`
    so macOS `.app` (`Contents/Resources/`) and packaged `bin/` (`../`) builds launch cleanly
    from any working directory (#108)."""
    var exe_dir = executable_dir()
    if exe_dir.byte_length() > 0:
        var exe_parent = parent_directory(exe_dir)
        if exe_parent.byte_length() > 0 and exe_parent != ".":
            var mac_res = exe_parent + "/Resources"
            if _has_project_content(mac_res):
                return (mac_res, exe_parent, True)
            var share_res = exe_parent + "/share/flint"
            if _has_project_content(share_res):
                return (share_res, exe_parent, True)
            if _has_project_content(exe_parent):
                var is_dev_build = exe_dir.endswith("/build") or exe_dir.endswith("\\build")
                return (exe_parent, exe_parent, not is_dev_build)
        if _has_project_content(exe_dir):
            return (exe_dir, exe_dir, False)
    return (String("."), String("."), False)


def _trim_ascii(bytes: Span[UInt8, _], start: Int, end: Int) -> String:
    var s = start
    var e = end
    while s < e and (bytes[s] == 32 or bytes[s] == 9):
        s += 1
    while e > s and (bytes[e - 1] == 32 or bytes[e - 1] == 9 or bytes[e - 1] == 13):
        e -= 1
    var out = List[UInt8](capacity=max(0, e - s))
    for i in range(s, e):
        out.append(bytes[i])
    return String(unsafe_from_utf8=out)


def _unquote(text: String) -> String:
    var b = text.as_bytes()
    var n = len(b)
    if n >= 2 and ((b[0] == 34 and b[n - 1] == 34) or (b[0] == 39 and b[n - 1] == 39)):
        var out = List[UInt8](capacity=n - 2)
        for i in range(1, n - 1):
            out.append(b[i])
        return String(unsafe_from_utf8=out)
    return text


def _parse_int(text: String, fallback: Int) -> Int:
    var b = text.as_bytes()
    var n = len(b)
    if n == 0:
        return fallback
    var i = 0
    var sign = 1
    if b[0] == 45:
        sign = -1
        i = 1
    if i >= n:
        return fallback
    var val = 0
    while i < n:
        if b[i] < 48 or b[i] > 57:
            return fallback
        val = val * 10 + Int(b[i] - 48)
        i += 1
    return sign * val


def _load_flint_toml(content_root: String = ".") -> GameConfig:
    var cfg = GameConfig()
    var raw = read_bytes(_join_root(content_root, "flint.toml"))
    if len(raw) == 0 and content_root != ".":
        raw = read_bytes("flint.toml")
    if len(raw) == 0:
        return cfg^
    var section = String("")
    var assets_pack_output = String("")
    var project_pak_path = String("")
    var assets_pak_path = String("")
    var line_start = 0
    var n = len(raw)
    for idx in range(n + 1):
        if idx < n and raw[idx] != 10:
            continue
        var line_end = idx
        var quote_char: UInt8 = 0
        var escaped = False
        for c in range(line_start, line_end):
            var ch = raw[c]
            if quote_char == 0:
                if ch == 34 or ch == 39:
                    quote_char = ch
                    escaped = False
                elif ch == 35:
                    line_end = c
                    break
            else:
                if quote_char == 34 and escaped:
                    escaped = False
                elif quote_char == 34 and ch == 92:
                    escaped = True
                elif ch == quote_char:
                    quote_char = 0
        var trimmed = _trim_ascii(raw, line_start, line_end)
        line_start = idx + 1
        var tb = trimmed.as_bytes()
        if len(tb) == 0:
            continue
        if len(tb) >= 2 and tb[0] == 91 and tb[len(tb) - 1] == 93:
            section = _trim_ascii(tb, 1, len(tb) - 1)
            continue
        var eq_pos = -1
        for c in range(len(tb)):
            if tb[c] == 61:
                eq_pos = c
                break
        if eq_pos <= 0:
            continue
        var key = _trim_ascii(tb, 0, eq_pos)
        var val = _unquote(_trim_ascii(tb, eq_pos + 1, len(tb)))
        if section == "project":
            if key == "name" and val.byte_length() > 0:
                cfg.app_name = val
            elif key == "entry_scene" and val.byte_length() > 0:
                cfg.entry_scene = val
            elif key == "gameplay_output" and val.byte_length() > 0:
                cfg.gameplay_output = val
            elif key == "pak_path" and val.byte_length() > 0 and project_pak_path.byte_length() == 0:
                project_pak_path = val
        elif section == "engine" and key == "flint_version":
            cfg.flint_version = val
        elif section == "window":
            if key == "title" and val.byte_length() > 0:
                cfg.window_title = val
            elif key == "width":
                cfg.window_width = max(64, _parse_int(val, cfg.window_width))
            elif key == "height":
                cfg.window_height = max(64, _parse_int(val, cfg.window_height))
            elif key == "vsync":
                cfg.vsync = val == "true"
        elif section == "physics" and key == "fixed_hz":
            cfg.fixed_hz = max(1, _parse_int(val, cfg.fixed_hz))
        elif section == "net":
            if key == "tick_hz":
                cfg.net_tick_hz = max(1, _parse_int(val, cfg.net_tick_hz))
            elif key == "max_rollback_ticks":
                cfg.net_max_rollback_ticks = max(0, _parse_int(val, cfg.net_max_rollback_ticks))
            elif key == "mtu_bytes":
                cfg.net_mtu_bytes = max(256, _parse_int(val, cfg.net_mtu_bytes))
        elif section == "assets":
            if key == "pack_output" and val.byte_length() > 0 and assets_pack_output.byte_length() == 0:
                assets_pack_output = val
            elif key == "pak_path" and val.byte_length() > 0 and assets_pak_path.byte_length() == 0:
                assets_pak_path = val
    if assets_pack_output.byte_length() > 0:
        cfg.pack_output = assets_pack_output
    elif project_pak_path.byte_length() > 0:
        cfg.pack_output = project_pak_path
    elif assets_pak_path.byte_length() > 0:
        cfg.pack_output = assets_pak_path
    return cfg^


struct GameStateResource(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.game.GameStateResource")
    var headless: Bool
    var cam_yaw: Float32
    var cam_dist: Float32
    var cam_height: Float32
    var cam_init: Bool
    var init_yaw: Float32
    var init_dist: Float32
    var init_height: Float32
    var last_tweak_rev: Int
    var ui_font: SdfFont
    var ui_font_slot: Int

    def __init__(out self, headless: Bool, var ui_font: SdfFont = SdfFont(), ui_font_slot: Int = -1):
        self.headless = headless
        self.cam_yaw = Float32(0.785398)
        self.cam_dist = Float32(8.485281)
        self.cam_height = Float32(3.6)
        self.cam_init = False
        self.init_yaw = Float32(0.785398)
        self.init_dist = Float32(8.485281)
        self.init_height = Float32(3.6)
        self.last_tweak_rev = 0
        self.ui_font = ui_font^
        self.ui_font_slot = ui_font_slot


def _init_camera_tweaks(mut app: EngineApp, headless: Bool):
    var st_opt = app.resources.get_ptr_mut[GameStateResource]()
    var tw_opt = app.resources.get_ptr_mut[TweakPanel]()
    if not st_opt or not tw_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]
    ref tweaks = tw_opt.value()[unsafe_offset=0]
    var cams = app.world.query_entities(app.world.bit_for[CameraComponent]().union(app.world.bit_for[LocalTransform]()))
    for i in range(len(cams)):
        var cc = app.world.get_ptr[CameraComponent](cams[i])
        var lt = app.world.get_ptr[LocalTransform](cams[i])
        if not cc or not lt or not cc.value()[unsafe_offset=0].active:
            continue
        var p = lt.value()[unsafe_offset=0].translation
        state.init_dist = max(Float32(1.0), sqrt(p.x * p.x + p.z * p.z))
        state.init_yaw = atan2(p.z, p.x)
        state.init_height = p.y
        state.cam_dist = state.init_dist
        state.cam_yaw = state.init_yaw
        state.cam_height = state.init_height
        state.cam_init = True
        break
    _ = tweaks.number("camera.distance", state.init_dist, Float32(2.0), Float32(40.0), Float32(0.25))
    _ = tweaks.number("camera.height", state.init_height, Float32(0.5), Float32(20.0), Float32(0.25))
    _ = tweaks.number("camera.orbit_speed", Float32(1.5), Float32(0.1), Float32(6.0), Float32(0.1))
    _ = tweaks.toggle("camera.auto_orbit", False)
    _ = tweaks.action("camera.reset_view")
    if not headless:
        _ = tweaks.load()


def _sys_game_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Example gameplay: A/D (or arrows) orbit the scene camera; F6 opens the tweak panel; Esc quits."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr_mut[GameStateResource]()
    if not st_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt and ft_opt.value()[unsafe_offset=0].delta_seconds > Float32(0.0):
        dt = ft_opt.value()[unsafe_offset=0].delta_seconds

    var tw_opt = resources.get_ptr_mut[TweakPanel]()
    var panel_used = False
    var imap_opt = resources.get_ptr[InputMap]()
    if not state.headless:
        if imap_opt and imap_opt.value()[unsafe_offset=0].just_pressed("quit"):
            var win_opt = resources.get_ptr_mut[WindowStateResource]()
            if win_opt:
                win_opt.value()[unsafe_offset=0].request_close()
            return
        if tw_opt:
            var in_opt = resources.get_ptr_mut[InputStateResource]()
            if in_opt:
                var pointer_scale = Float32(1.0)
                var win_opt = resources.get_ptr[WindowStateResource]()
                if win_opt and win_opt.value()[unsafe_offset=0].width > 0:
                    pointer_scale = Float32(tw_opt.value()[unsafe_offset=0].canvas_w) / Float32(
                        win_opt.value()[unsafe_offset=0].width
                    )
                panel_used = tw_opt.value()[unsafe_offset=0].handle_input(
                    in_opt.value()[unsafe_offset=0].input, pointer_scale
                )

    var orbit = Float32(0.0)
    var orbit_speed = Float32(1.5)
    var camera_dirty = False
    if not state.headless and tw_opt:
        ref tw = tw_opt.value()[unsafe_offset=0]
        if tw.find("camera.orbit_speed") >= 0:
            orbit_speed = tw.get("camera.orbit_speed")
        if tw.fired("camera.reset_view"):
            state.cam_yaw = state.init_yaw
            state.cam_dist = state.init_dist
            state.cam_height = state.init_height
            _ = tw.set("camera.distance", state.init_dist)
            _ = tw.set("camera.height", state.init_height)
            camera_dirty = True
        if tw.on("camera.auto_orbit"):
            orbit += orbit_speed * dt
        if tw.revision != state.last_tweak_rev:
            state.last_tweak_rev = tw.revision
            if tw.find("camera.distance") >= 0:
                state.cam_dist = tw.get("camera.distance")
            if tw.find("camera.height") >= 0:
                state.cam_height = tw.get("camera.height")
            camera_dirty = True

    if not state.headless and not panel_used and imap_opt:
        ref imap = imap_opt.value()[unsafe_offset=0]
        if imap.is_down("orbit_left"):
            orbit -= orbit_speed * dt
        if imap.is_down("orbit_right"):
            orbit += orbit_speed * dt

    var cams = world.query_entities(world.bit_for[CameraComponent]().union(world.bit_for[LocalTransform]()))
    for i in range(len(cams)):
        var cc = world.get_ptr_mut[CameraComponent](cams[i])
        var lt = world.get_ptr_mut[LocalTransform](cams[i])
        if not cc or not lt or not cc.value()[unsafe_offset=0].active:
            continue
        if not state.cam_init:
            var p = lt.value()[unsafe_offset=0].translation
            state.init_dist = max(Float32(1.0), sqrt(p.x * p.x + p.z * p.z))
            state.init_yaw = atan2(p.z, p.x)
            state.init_height = p.y
            state.cam_dist = state.init_dist
            state.cam_yaw = state.init_yaw
            state.cam_height = state.init_height
            state.cam_init = True
        if orbit != Float32(0.0) or camera_dirty:
            state.cam_yaw += orbit
            var eye = Vec3(cos(state.cam_yaw) * state.cam_dist, state.cam_height, sin(state.cam_yaw) * state.cam_dist)
            lt.value()[unsafe_offset=0].translation = eye
            cc.value()[unsafe_offset=0].look_target_offset = Vec3(0.0, 0.8, 0.0) - eye
        break


def _sys_game_ui(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Emits `TweakPanel` into `RenderPluginStateResource.ui_draw_list` before `STAGE_LAST`."""
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr[GameStateResource]()
    var tw_opt = resources.get_ptr_mut[TweakPanel]()
    var rps_opt = resources.get_ptr_mut[RenderPluginStateResource]()
    var rend_opt = resources.get_ptr[ScalableRenderer]()
    if not st_opt or not tw_opt or not rps_opt or not rend_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]
    ref renderer = rend_opt.value()[unsafe_offset=0]
    tw_opt.value()[unsafe_offset=0].render(
        rps_opt.value()[unsafe_offset=0].ui_draw_list,
        renderer.width,
        renderer.height,
        state.ui_font_slot,
        state.ui_font,
    )


def _setup_input(mut app: EngineApp, settings: GameSettings):
    var imap_opt = app.resources.get_ptr_mut[InputMap]()
    if not imap_opt:
        return
    ref imap = imap_opt.value()[unsafe_offset=0]
    _ = imap.register_action("orbit_left", ACTION_BOOL)
    _ = imap.register_action("orbit_right", ACTION_BOOL)
    _ = imap.register_action("quit", ACTION_BOOL)
    var ctx = InputContext("gameplay", priority=10)
    ctx.bind_key("orbit_left", 65)    # A
    ctx.bind_key("orbit_left", 263)   # Left
    ctx.bind_key("orbit_right", 68)   # D
    ctx.bind_key("orbit_right", 262)  # Right
    ctx.bind_key("quit", 256)         # Esc
    imap.add_context(ctx^)
    imap.push_context("gameplay")
    _ = settings.load_bindings(imap)  # the player's saved rebinding, if any


def _load_game_ui_font(mut ui_font: SdfFont, content_root: String = ".") -> Bool:
    """Loads a UI font from relative bundled/project assets first, then cross-OS system paths
    (macOS, Linux, Windows) so `ui_font_slot` never stays `-1` on non-Linux hosts (#031, #035)."""
    var candidates = List[String]()
    candidates.append(_join_root(content_root, "assets/fonts/ui.ttf"))
    candidates.append(_join_root(content_root, "assets/fonts/DejaVuSansMono.ttf"))
    candidates.append(_join_root(content_root, "assets/ui.ttf"))
    candidates.append("assets/fonts/ui.ttf")
    candidates.append("assets/fonts/DejaVuSansMono.ttf")
    candidates.append("assets/ui.ttf")
    candidates.append("Contents/Resources/assets/fonts/ui.ttf")
    comptime if CompilationTarget.is_macos():
        candidates.append("/System/Library/Fonts/SFNSMono.ttf")
        candidates.append("/System/Library/Fonts/Supplemental/Courier New.ttf")
        candidates.append("/System/Library/Fonts/Supplemental/Arial.ttf")
        candidates.append("/Library/Fonts/Arial.ttf")
        candidates.append("/System/Library/Fonts/Monaco.ttf")
    elif CompilationTarget.is_linux():
        candidates.append("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
        candidates.append("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf")
        candidates.append("/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf")
        candidates.append("/usr/share/fonts/TTF/DejaVuSansMono.ttf")
    else:
        var windir = env_value("WINDIR")
        if windir.byte_length() > 0:
            candidates.append(windir + "/Fonts/consola.ttf")
            candidates.append(windir + "/Fonts/segoeui.ttf")
            candidates.append(windir + "/Fonts/arial.ttf")
        candidates.append("C:/Windows/Fonts/consola.ttf")
        candidates.append("C:/Windows/Fonts/segoeui.ttf")
        candidates.append("C:/Windows/Fonts/arial.ttf")
        candidates.append("C:/Windows/Fonts/lucon.ttf")
    for i in range(len(candidates)):
        var p = candidates[i]
        if file_size(p) > 0:
            if ui_font.load_msdf(p, 40, 6) or ui_font.load_ttf(p, 40, 6):
                return True
    return False


def _shutdown(mut app: EngineApp, mut gameplay: HotReloadHost) -> Int:
    if gameplay.is_loaded():
        _ = gameplay.unload(app.world, app.resources)
    _ = flush_log()
    app.shutdown()
    return 0


def _run_game() -> Int:
    var root_info = _resolve_content_root()
    var content_root = root_info[0]
    var bundle_root = root_info[1]
    var bundle_layout = root_info[2]
    var exe_dir = executable_dir()
    var cfg = _load_flint_toml(content_root)
    var ver_check = check_flint_version_pin(cfg.flint_version)
    if not ver_check[0]:
        print("[" + cfg.app_name + "] ERROR: " + ver_check[1])
        return 1

    _ = start_log(cfg.app_name)
    var headless_smoke = False
    var shots_mode = False
    var out_png = String("")
    var args = argv()
    var ai = 1
    while ai < len(args):
        var a = String(args[ai])
        if a == "--smoke" or a == "--headless-smoke":
            headless_smoke = True
        elif a == "--shots":
            shots_mode = True
        elif a == "--out" and ai + 1 < len(args):
            out_png = String(args[ai + 1])
            ai += 1
        ai += 1

    var no_display = env_flag("FLINT_HEADLESS")
    comptime if CompilationTarget.is_linux():
        if (
            not no_display
            and env_value("FLINT_BACKEND").byte_length() == 0
            and env_value("WAYLAND_DISPLAY").byte_length() == 0
            and env_value("DISPLAY").byte_length() == 0
            and not on_virtual_console()
        ):
            no_display = True
    var effective_headless = headless_smoke or shots_mode or no_display

    # Player settings (resolution, volumes, bindings) live in this game's own user-data folder.
    var settings = GameSettings.load(cfg.app_name)
    if file_size(settings.path()) <= 0:
        settings.width = cfg.window_width
        settings.height = cfg.window_height
        settings.vsync = cfg.vsync

    # Packaged builds read from the .flpk pack first, then loose files under `<content_root>/assets/`.
    var assets = AssetServer(enable_watcher=not effective_headless)
    var pack_primary = _join_root(content_root, cfg.pack_output)
    var pack_root = _join_root(content_root, "assets.flpk")
    if file_size(pack_primary) > 0:
        _ = assets.mount_flpk(pack_primary)
    elif file_size(pack_root) > 0:
        _ = assets.mount_flpk(pack_root)
    elif file_size(cfg.pack_output) > 0:
        _ = assets.mount_flpk(cfg.pack_output)
    elif file_size("assets.flpk") > 0:
        _ = assets.mount_flpk("assets.flpk")
    var assets_dir = _join_root(content_root, "assets")
    if is_directory(assets_dir, follow_symlinks=True):
        assets.loose_root = assets_dir
        assets.index_loose_directory()
    elif is_directory("assets", follow_symlinks=True):
        assets.loose_root = "assets"
        assets.index_loose_directory()

    var app_cfg = AppConfig(
        title=cfg.window_title,
        headless=effective_headless,
        fixed_hz=Float32(cfg.fixed_hz),
        enable_crash_handler=True,
    )
    var app = EngineApp(app_cfg^)
    app.insert_resource[AssetServer](assets^)  # AssetPlugin reuses this server and its mounts
    var w = settings.width if not effective_headless else cfg.window_width
    var h = settings.height if not effective_headless else cfg.window_height
    var packaged_mode = (
        env_flag("FLINT_PACKAGED")
        or bundle_layout
        or cfg.gameplay_output == "lib/gameplay.so"
        or cfg.gameplay_output == "Contents/Frameworks/gameplay.dylib"
        or cfg.gameplay_output == "bin/gameplay.dll"
    )
    var release_mode = is_packaged_or_release_runtime(dev_mode=not packaged_mode, packaged=packaged_mode)
    var trust_root = bundle_root if (bundle_layout and bundle_root.byte_length() > 0) else content_root
    var plugin_pubkey = resolve_effective_plugin_pubkey("", content_root, release_mode=release_mode)
    _ = add_game_plugins_with_kits[register_installed_kit_plugins](
        app,
        GameRuntimeConfig(
            title=cfg.window_title,
            width=w,
            height=h,
            headless=effective_headless,
            render_tier=RENDER_TIER_2_AAA_VISBUFFER_RT,
            asset_root=assets_dir,
            hot_reload_assets=not effective_headless,
            vsync=settings.vsync,
            project_root=content_root,
            dev_mode=not release_mode,
            packaged=release_mode,
            plugin_trust_root=trust_root,
            plugin_ed25519_pubkey_hex=plugin_pubkey,
        ),
    )
    var ui_font = SdfFont()
    var ui_font_slot = -1
    if not effective_headless:
        var rend_opt = app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            if _load_game_ui_font(ui_font, content_root):
                ui_font_slot = rend_opt.value()[unsafe_offset=0].register_ui_font(ui_font)
                if ui_font_slot >= 0:
                    ui_font.mark_clean()
                else:
                    ui_font = SdfFont()
    app.insert_resource[GameStateResource](GameStateResource(effective_headless, ui_font^, ui_font_slot))
    if not app.resources.has[TweakPanel]():
        app.insert_resource[TweakPanel](TweakPanel())
    app.insert_resource[GameFlow](GameFlow(game_id=cfg.app_name))
    app.insert_resource[GameSettings](settings.copy())  # a settings menu edits this; render scale applies live
    _ = app.add_system(STAGE_UPDATE, "game.update", _sys_game_update, exclusive=True)
    _ = app.add_system(STAGE_POST_UPDATE, "game.ui", _sys_game_ui, exclusive=True)
    _setup_input(app, settings)

    var reg = ComponentRegistry.with_builtins()
    register_game_codecs(reg)
    reg.ensure_registered_in_world(app.world)

    var loaded = False
    var srv_opt = app.resources.get_ptr_mut[AssetServer]()
    var flow_opt = app.resources.get_ptr_mut[GameFlow]()
    if srv_opt and flow_opt:
        loaded = flow_opt.value()[unsafe_offset=0].transition_to_scene(
            app.world, reg, srv_opt.value()[unsafe_offset=0], cfg.entry_scene
        )
    if not loaded:
        print("[" + cfg.app_name + "] ERROR: could not load entry_scene: " + cfg.entry_scene)
        _ = flush_log()
        app.shutdown()
        return 1

    _init_camera_tweaks(app, effective_headless)
    app.startup()
    var gameplay = create_game_hot_reload_host(app)
    gameplay.trust_policy.add_standard_plugin_roots(trust_root)
    if content_root != trust_root:
        gameplay.trust_policy.add_standard_plugin_roots(content_root)
    var env_plugin = env_value("FLINT_GAMEPLAY_PLUGIN")
    var plugin_required = env_plugin.byte_length() > 0 or cfg.gameplay_output == "lib/gameplay.so"
    var plugin_path = env_plugin
    if plugin_path.byte_length() == 0 and cfg.gameplay_output.byte_length() > 0:
        var cand_c = _join_root(content_root, cfg.gameplay_output)
        var cand_b = _join_root(bundle_root, cfg.gameplay_output)
        if file_size(cand_c) > 0:
            plugin_path = cand_c
        elif file_size(cand_b) > 0:
            plugin_path = cand_b
        else:
            plugin_path = cand_c
    if plugin_path.byte_length() == 0 or file_size(plugin_path) <= 0:
        comptime if CompilationTarget.is_macos():
            var p1 = _join_root(bundle_root, "Frameworks/gameplay.dylib")
            var p2 = _join_root(content_root, "Contents/Frameworks/gameplay.dylib")
            var p3 = _join_root(content_root, "build/gameplay.dylib")
            if file_size(p1) > 0:
                plugin_path = p1
            elif file_size(p2) > 0:
                plugin_path = p2
            elif file_size(p3) > 0:
                plugin_path = p3
        elif CompilationTarget.is_linux():
            var p1 = _join_root(bundle_root, "lib/gameplay.so")
            var p2 = _join_root(content_root, "lib/gameplay.so")
            var p3 = _join_root(content_root, "build/gameplay.so")
            if file_size(p1) > 0:
                plugin_path = p1
            elif file_size(p2) > 0:
                plugin_path = p2
            elif file_size(p3) > 0:
                plugin_path = p3
        else:
            var p1 = _join_root(exe_dir, "gameplay.dll")
            var p2 = _join_root(bundle_root, "bin/gameplay.dll")
            var p3 = _join_root(content_root, "build/gameplay.dll")
            if file_size(p1) > 0:
                plugin_path = p1
            elif file_size(p2) > 0:
                plugin_path = p2
            elif file_size(p3) > 0:
                plugin_path = p3
    if plugin_required or (plugin_path.byte_length() > 0 and file_size(plugin_path) > 0):
        if not gameplay.load_or_reload(plugin_path, app.world, app.resources):
            print("[" + cfg.app_name + "] ERROR: " + gameplay.last_error)
            _ = _shutdown(app, gameplay)
            return 1
    var au_opt = app.resources.get_ptr[AudioServer]()
    if au_opt:
        _ = settings.apply_audio(au_opt.value()[unsafe_offset=0])

    if effective_headless:
        var steps = 4 if headless_smoke else 2
        for _ in range(steps):
            var dt = Float32(1.0) / Float32(max(1, cfg.fixed_hz))
            if gameplay.is_loaded():
                _ = gameplay.step(app.world, app.resources, dt)
            app.step_one_frame(dt)
        var shot_target = out_png
        if shots_mode and shot_target.byte_length() == 0:
            shot_target = "build/shots/" + cfg.app_name + ".png"
        if shot_target.byte_length() > 0:
            var pdir = parent_directory(shot_target)
            if pdir.byte_length() > 0 and pdir != ".":
                _ = make_dirs(pdir)
            var r_opt = app.resources.get_ptr[ScalableRenderer]()
            if r_opt:
                ref r = r_opt.value()[unsafe_offset=0]
                var px = r.readback_pixels()
                if not write_png(shot_target, px, r.width, r.height):
                    print("[" + cfg.app_name + "] ERROR: could not write screenshot: " + shot_target)
                    _ = _shutdown(app, gameplay)
                    return 1
            else:
                _ = _shutdown(app, gameplay)
                return 1
        print(
            "[" + cfg.app_name + "] Headless v5 frame loop OK ("
            + String(cfg.window_width) + "x" + String(cfg.window_height)
            + ", fixed_hz=" + String(cfg.fixed_hz)
            + ", entities=" + String(len(app.world.entities)) + ")."
        )
        return _shutdown(app, gameplay)

    var win_opt = app.resources.get_ptr_mut[WindowStateResource]()
    if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
        print("[" + cfg.app_name + "] No display available; exiting cleanly. Use '--headless-smoke' or '--shots'.")
        return _shutdown(app, gameplay)
    settings.apply_window(win_opt.value()[unsafe_offset=0])

    var last_t = get_time()
    while True:
        var wo = app.resources.get_ptr[WindowStateResource]()
        if not wo or not wo.value()[unsafe_offset=0].is_open():
            break
        var now = get_time()
        var dt = Float32(min(0.05, max(0.001, now - last_t)))
        last_t = now
        if gameplay.is_loaded():
            _ = gameplay.step(app.world, app.resources, dt)
        app.step_one_frame(dt)

    var live_opt = app.resources.get_ptr[GameSettings]()
    if live_opt:
        settings = live_opt.value()[unsafe_offset=0].copy()
    var im_opt = app.resources.get_ptr[InputMap]()
    if im_opt:
        _ = settings.save_bindings(im_opt.value()[unsafe_offset=0])
    _ = settings.save()
    return _shutdown(app, gameplay)


def main():
    var rc = _run_game()
    if rc != 0:
        external_call["exit", NoneType](Int32(rc))
'''


def _common_project_files(app_name: str, template: str) -> Dict[str, str]:
    """Common `pixi.toml` and `.gitignore` emitted for every `flint new` template."""
    if template == "plugin-kit":
        tasks_block = (
            "[tasks]\n"
            'test = "flint test"\n'
            'verify = "flint pkg verify"\n'
        )
    elif template == "studio-game":
        tasks_block = (
            "[tasks]\n"
            'play = "bash tools/run.sh"\n'
            'play-fast = "flint run --fast"\n'
        )
    elif template in ("sketch", "web-interactive"):
        tasks_block = (
            "[tasks]\n"
            'play = "flint sketch main.mojo"\n'
        )
    else:
        tasks_block = (
            "[tasks]\n"
            'play = "flint run"\n'
            'play-fast = "flint run --fast"\n'
        )
    pixi_toml = (
        "[workspace]\n"
        f'name = "{app_name}"\n'
        'version = "0.1.0"\n'
        'description = "Pure-Mojo 1.3 standalone project powered by Flint Engine v5"\n'
        'channels = ["https://conda.modular.com/max", "conda-forge"]\n'
        'platforms = ["linux-64", "linux-aarch64", "osx-arm64", "win-64"]\n\n'
        "# Windows uses the native Mojo SDK on PATH.\n"
        "[target.unix.dependencies]\n"
        'mojo = ">=1.3.0,<1.4"\n'
        'max-core = ">=26.8,<26.9"\n\n'
        + tasks_block
    )
    gitignore = (
        "build/\n"
        "dist/\n"
        ".pixi/\n"
        "*.flpk\n"
        "*.flcook\n"
        "*.png\n"
    )
    return {
        "pixi.toml": pixi_toml,
        ".gitignore": gitignore,
    }


def _resolve_engine_commit(root: Path = ROOT) -> str:
    proc = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    stamp = root / "src" / "flint" / "core" / "build_stamp.mojo"
    if stamp.is_file():
        m = re.search(r'BUILD_COMMIT[^"]*"([^"]+)"', stamp.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return m.group(1)
    return "dev"


def _template_files(
    template: str,
    project_name: str,
    flint_version: str,
    *,
    preserve_raw_name: bool = False,
) -> Dict[str, str]:
    slug = _slugify(project_name)
    kebab = _kebabify(project_name)
    raw_name = project_name.strip() or kebab
    pkg_name = raw_name if preserve_raw_name else kebab
    title = _titleize(project_name)
    common = _common_project_files(pkg_name, template)
    base_toml = (
        f"[project]\n"
        f'name = "{pkg_name}"\n'
        f'title = "{title}"\n'
        f'version = "0.1.0"\n'
        f'template = "{template}"\n\n'
        f"[engine]\n"
        f'flint_version = "{flint_version}"\n'
        f"deterministic_fp = true\n"
        f"werror = true\n\n"
        f"[publish.web]\n"
        f"hosted = true\n"
        f'og_title = "{title}"\n'
        f'og_description = "Interactive 3D experience built with Flint Engine v5."\n\n'
        f"[publish.steamdeck]\n"
        f'resolution = "1280x800"\n'
        f"gamescope = true\n\n"
        f"[publish.linux]\n"
        f'app_id = "org.flintengine.{slug}"\n\n'
        f"[publish.itch]\n"
        f'channels = ["html5", "linux"]\n'
    )

    if template == "sketch":
        sketch_toml = base_toml.replace(
            f'template = "{template}"\n',
            f'template = "{template}"\nentry = "main.mojo"\n',
        )
        return {
            **common,
            "flint.toml": sketch_toml,
            "main.mojo": (
                f'"""{title} — Flint v5 Creative 3D Sketch (`sketch` template)."""\n'
                "from flint.core.math import Vec3\n"
                "from flint.procedural.shapes import box, sphere\n"
                "from flint.procedural.textures import mat_pbr\n"
                "from flint.sketch import Stage3D\n\n\n"
                "def animate(mut stage: Stage3D, dt: Float32):\n"
                '    var hero = stage.find("hero")\n'
                '    var angle = stage.state_get("angle") + dt * stage.tweak_get("spin")\n'
                '    stage.state_set("angle", angle)\n'
                "    stage.set_rot(hero, Vec3(0.0, angle, 0.0))\n\n\n"
                "def main():\n"
                f'    var stage = Stage3D("{title}", mood="overcast_studio")\n'
                "    var coral = mat_pbr(Vec3(0.85, 0.28, 0.14), roughness=0.35)\n"
                "    var floor_mat = mat_pbr(Vec3(0.18, 0.22, 0.26), roughness=0.85)\n"
                '    _ = stage.add(sphere(0.9), coral, pos=Vec3(0.0, 0.9, 0.0), name="hero")\n'
                '    _ = stage.add(box(24.0, 0.2, 24.0), floor_mat, pos=Vec3(0.0, -0.1, 0.0), name="ground")\n'
                '    _ = stage.tweak_number("spin", 35.0, -180.0, 180.0, 1.0)\n'
                "    stage.set_camera(Vec3(3.2, 2.2, 4.2), Vec3(0.0, 0.7, 0.0))\n"
                "    stage.on_frame(animate)\n"
                "    stage.run()\n"
            ),
            "README.md": (
                f"# {title}\n\n"
                "Created with `flint new --template sketch`.\n\n"
                "## Quick Start\n"
                "```bash\n"
                "flint sketch main.mojo\n"
                "flint publish web --project .\n"
                "```\n"
            ),
        }

    if template == "web-interactive":
        web_toml = base_toml.replace(
            f'template = "{template}"\n',
            f'template = "{template}"\nentry = "main.mojo"\nbehavior = "behavior.mojo"\n',
        )
        return {
            **common,
            "flint.toml": web_toml,
            "behavior.mojo": (
                f'"""{title} — Target-portable Freestanding WASM32 Sketch Behavior (`--web-runtime`)."""\n'
                "from flint.sketch.browser import (\n"
                "    find_draw,\n"
                "    orbit_controls,\n"
                "    set_rotation,\n"
                "    state_get,\n"
                "    state_get_int,\n"
                "    state_set,\n"
                "    state_set_int,\n"
                ")\n\n\n"
                '@export("flint_control")\n'
                'def flint_control(key: Int32, value: Float32) abi("C"):\n'
                "    if key == 0:\n"
                "        state_set(1, value)\n\n\n"
                '@export("flint_read")\n'
                'def flint_read(key: Int32) abi("C") -> Float32:\n'
                "    return state_get(Int(key))\n\n\n"
                '@export("flint_frame")\n'
                'def flint_frame(dt: Float32, time: Float32) abi("C"):\n'
                "    _ = time\n"
                "    if state_get_int(0) == 0:\n"
                "        orbit_controls()\n"
                '        state_set_int(2, find_draw("hero"))\n'
                "        state_set(1, Float32(45.0))\n"
                "        state_set_int(0, 1)\n"
                "    var speed = state_get(1)\n"
                "    var angle = state_get(3) + dt * speed\n"
                "    state_set(3, angle)\n"
                "    var hero = state_get_int(2)\n"
                "    if hero >= 0:\n"
                "        set_rotation(hero, Float32(0.0), angle, Float32(0.0))\n"
            ),
            "main.mojo": (
                f'"""{title} — Dual-Target Native Vulkan + Browser WebGL2/WASM Interactive Sketch."""\n'
                "from flint.core.math import Vec3\n"
                "from flint.procedural.shapes import box, sphere\n"
                "from flint.procedural.textures import mat_pbr\n"
                "from flint.sketch import Stage3D\n\n\n"
                "def animate(mut stage: Stage3D, dt: Float32):\n"
                '    var hero = stage.find("hero")\n'
                '    var angle = stage.state_get("angle") + dt * stage.tweak_get("spin")\n'
                '    stage.state_set("angle", angle)\n'
                "    stage.set_rot(hero, Vec3(0.0, angle, 0.0))\n\n\n"
                "def main():\n"
                f'    var stage = Stage3D("{title}", mood="overcast_studio")\n'
                "    var orb = mat_pbr(Vec3(0.20, 0.68, 0.88), roughness=0.25, metallic=0.2)\n"
                "    var floor_mat = mat_pbr(Vec3(0.16, 0.20, 0.24), roughness=0.82)\n"
                '    _ = stage.add(sphere(0.8), orb, pos=Vec3(0.0, 0.85, 0.0), name="hero")\n'
                '    _ = stage.add(box(20.0, 0.2, 20.0), floor_mat, pos=Vec3(0.0, -0.1, 0.0), name="ground")\n'
                '    _ = stage.tweak_number("spin", 45.0, -180.0, 180.0, 1.0)\n'
                "    stage.set_camera(Vec3(3.0, 2.0, 4.0), Vec3(0.0, 0.7, 0.0))\n"
                "    stage.on_frame(animate)\n"
                "    stage.run()\n"
            ),
            "README.md": (
                f"# {title}\n\n"
                "Created with `flint new --template web-interactive`.\n\n"
                "Supports zero-npm offline & hosted WebGL2 + freestanding WASM publishing (`flint publish web --project .`).\n"
            ),
        }

    if template == "studio-game":
        studio_toml = (
            "[project]\n"
            f'name = "{pkg_name}"\n'
            f'title = "{title}"\n'
            'version = "0.1.0"\n'
            f'template = "{template}"\n'
            'entry = "src/main.mojo"\n'
            'entry_scene = "assets/main.flscn"\n'
            'gameplay_entry = "src/gameplay.mojo"\n\n'
            "[engine]\n"
            f'flint_version = "{flint_version}"\n'
            "deterministic_fp = true\n"
            "werror = true\n\n"
            "[window]\n"
            f'title = "{pkg_name}"\n'
            "width = 1280\n"
            "height = 720\n"
            "vsync = true\n\n"
            "[physics]\n"
            "fixed_hz = 60\n\n"
            "[net]\n"
            "tick_hz = 60\n"
            "max_rollback_ticks = 8\n"
            "mtu_bytes = 1180\n\n"
            "[assets]\n"
            'pack_output = "build/assets.flpk"\n\n'
            "[publish.web]\n"
            "hosted = true\n"
            f'og_title = "{title}"\n'
            'og_description = "Interactive 3D experience built with Flint Engine v5."\n\n'
            "[publish.steamdeck]\n"
            'resolution = "1280x800"\n'
            "gamescope = true\n\n"
            "[publish.linux]\n"
            f'app_id = "org.flintengine.{slug}"\n\n'
            "[publish.itch]\n"
            'channels = ["html5", "linux"]\n\n'
            "[agent]\n"
            "# The AI agent behind Flint Studio's Agents panel: any ACP agent command.\n"
            '# command = "claude-agent-acp"\n'
        )
        scene_json = json.dumps(
            {
                "format": "flscn",
                "version": 2,
                "name": "main",
                "entities": [
                    {
                        "slot": 0,
                        "parent": -1,
                        "components": {
                            "LocalTransform": {"translation": [0.0, -0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [16.0, 1.0, 16.0]},
                            "GlobalTransform": {"translation": [0.0, -0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [16.0, 1.0, 16.0]},
                            "RigidBodyComponent": {"motion_mode": 0, "mass": 0.0, "can_sleep": True},
                            "ColliderComponent": {"shape": 2, "half_extents": [8.0, 0.5, 8.0], "is_trigger": False},
                            "MeshRendererComponent": {"mesh_id": 0, "material_id": 0, "cast_shadows": True, "visible": True},
                            "MaterialOverrideComponent": {"material_id": 0, "base_color": [0.18, 0.24, 0.34], "roughness": 0.82, "metallic": 0.05, "enabled": True},
                            "StudioEntityMetaComponent": {"name": "Ground", "enabled": True},
                        },
                    },
                    {
                        "slot": 1,
                        "parent": -1,
                        "components": {
                            "LocalTransform": {"translation": [0.0, 1.2, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.1, 1.1, 1.1]},
                            "GlobalTransform": {"translation": [0.0, 1.2, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.1, 1.1, 1.1]},
                            "RigidBodyComponent": {"motion_mode": 2, "mass": 1.0, "can_sleep": True},
                            "ColliderComponent": {"shape": 2, "half_extents": [0.55, 0.55, 0.55], "is_trigger": False},
                            "MeshRendererComponent": {"mesh_id": 0, "material_id": 0, "cast_shadows": True, "visible": True},
                            "MaterialOverrideComponent": {"material_id": 0, "base_color": [0.95, 0.58, 0.16], "roughness": 0.28, "metallic": 0.25, "enabled": True},
                            "StudioEntityMetaComponent": {"name": "Cube", "enabled": True},
                        },
                    },
                    {
                        "slot": 2,
                        "parent": -1,
                        "components": {
                            "LocalTransform": {"translation": [6.0, 3.6, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                            "GlobalTransform": {"translation": [6.0, 3.6, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                            "CameraComponent": {"fov_y_deg": 55.0, "near_z": 0.10, "far_z": 250.0, "exposure": 1.0, "active": True, "look_target_offset": [-6.0, -2.6, -6.0]},
                            "AudioListenerComponent": {"active": True},
                            "StudioEntityMetaComponent": {"name": "MainCamera", "enabled": True},
                        },
                    },
                    {
                        "slot": 3,
                        "parent": -1,
                        "components": {
                            "LocalTransform": {"translation": [4.0, 6.0, 4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                            "GlobalTransform": {"translation": [4.0, 6.0, 4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                            "PointLightComponent": {"radiance": [12.0, 10.0, 8.0], "radius": 28.0, "enabled": True},
                            "StudioEntityMetaComponent": {"name": "PointLight", "enabled": True},
                        },
                    },
                    {
                        "slot": 4,
                        "parent": -1,
                        "components": {
                            "LocalTransform": {"translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                            "GlobalTransform": {"translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                            "EnvironmentComponent": {"sun_dir": [0.378803, 0.797480, -0.458551], "sun_radiance": [3.2, 3.0, 2.7], "exposure": 1.0, "ibl_intensity": 1.0, "turbidity": 2.5, "enabled": True},
                            "StudioEntityMetaComponent": {"name": "Environment", "enabled": True},
                        },
                    },
                ],
            },
            indent=2,
        ) + "\n"
        return {
            **common,
            "flint.toml": studio_toml,
            "assets/main.flscn": scene_json,
            "tools/run.sh": _STUDIO_GAME_RUN_SH,
            "src/main.mojo": _STUDIO_GAME_MAIN_MOJO.replace("__FLINT_APP_NAME__", pkg_name),
            "src/gameplay.mojo": (
                f'"""{title} — Hot-Reloadable Studio Gameplay Module (`FlintPluginApiV2`)."""\n'
                "from flint.app.hot_reload import FLINT_PLUGIN_API_VERSION, FlintPluginApiV2\n\n\n"
                '@export("flint_plugin_api_version")\n'
                'def flint_plugin_api_version() abi("C") -> UInt32:\n'
                "    return FLINT_PLUGIN_API_VERSION\n\n\n"
                '@export("flint_plugin_on_load")\n'
                'def flint_plugin_on_load(api_ptr: Int, world_ptr: Int, res_ptr: Int, is_reload: Int32) abi("C") -> Int32:\n'
                "    _ = res_ptr\n"
                "    _ = is_reload\n"
                "    if api_ptr == 0 or world_ptr == 0:\n"
                "        return Int32(-1)\n"
                "    ref api = Pointer[FlintPluginApiV2, ImmAnyOrigin](unsafe_from_address=api_ptr)[unsafe_offset=0]\n"
                "    if not api.is_valid():\n"
                "        return Int32(-2)\n"
                "    return Int32(0)\n\n\n"
                '@export("flint_plugin_on_step")\n'
                'def flint_plugin_on_step(api_ptr: Int, world_ptr: Int, res_ptr: Int, dt: Float32) abi("C") -> Int32:\n'
                "    _ = res_ptr\n"
                "    _ = dt\n"
                "    if api_ptr == 0 or world_ptr == 0:\n"
                "        return Int32(-1)\n"
                "    return Int32(1)\n\n\n"
                '@export("flint_plugin_on_unload")\n'
                'def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> None:\n'
                "    pass\n"
            ),
            "README.md": (
                f"# {pkg_name}\n\n"
                "Standalone Pure-Mojo 1.3 game project powered by **Flint Engine v5** (`studio-game` template).\n\n"
                "## Quick Start\n"
                "- Interactive run: `flint run` (or `FLINT_ROOT=/path/to/flint bash tools/run.sh`)\n"
                "- Headless smoke test: `FLINT_ROOT=/path/to/flint bash tools/run.sh --headless-smoke`\n"
                "- Open in Flint Studio: `flint studio`\n"
                "- Build hot-reload gameplay `.so`: `flint gameplay-so`\n"
                "- Release bundle: `flint package` (or `flint publish steamdeck|appimage|flatpak --project .`)\n"
            ),
        }

    if template == "multiplayer-sandbox":
        mp_toml = base_toml.replace(
            f'template = "{template}"\n',
            f'template = "{template}"\nentry = "src/main.mojo"\n',
        )
        return {
            **common,
            "flint.toml": mp_toml,
            "src/main.mojo": (
                f'"""{title} — Deterministic 2-Peer GGPO Rollback Multiplayer Sandbox."""\n'
                "from flint.net.rollback import (\n"
                "    PhysicsRollbackAdapter,\n"
                "    PhysicsRollbackInput,\n"
                "    RollbackSession,\n"
                ")\n"
                "from flint.net.socket_udp import NetEndpoint\n"
                "from flint.net.virtual_sim import VirtualNetSim\n\n\n"
                "def main():\n"
                "    var sim = VirtualNetSim(seed=42)\n"
                "    var ep0 = sim.create_ipv4_peer(0, 7700)\n"
                "    var ep1 = sim.create_ipv4_peer(1, 7701)\n"
                "    var peers = List[NetEndpoint]()\n"
                "    peers.append(ep0.local_endpoint())\n"
                "    peers.append(ep1.local_endpoint())\n\n"
                "    var world0 = PhysicsRollbackAdapter.create_arena(num_peers=2)\n"
                "    var world1 = PhysicsRollbackAdapter.create_arena(num_peers=2)\n"
                "    var s0 = RollbackSession[PhysicsRollbackInput](\n"
                "        local_peer_id=0, peer_endpoints=peers, input_delay_ticks=2, max_rollback_ticks=8\n"
                "    )\n"
                "    var s1 = RollbackSession[PhysicsRollbackInput](\n"
                "        local_peer_id=1, peer_endpoints=peers, input_delay_ticks=2, max_rollback_ticks=8\n"
                "    )\n"
                "    s0.enable_rift_pacing = False\n"
                "    s1.enable_rift_pacing = False\n"
                "    s0.bind_world(world0)\n"
                "    s1.bind_world(world1)\n\n"
                "    var move_in = PhysicsRollbackInput(1.5, 0.0, 0.5, 0.0, 0)\n"
                "    for _ in range(16):\n"
                "        var now = sim.now_ms()\n"
                "        _ = s0.step_frame(move_in, world0, ep0, now)\n"
                "        _ = s1.step_frame(move_in, world1, ep1, now)\n"
                "        sim.advance_ms(1000.0 / 60.0)\n"
                '    print("Flint multiplayer sandbox synced; confirmed_tick=", s0.confirmed_tick, "desync=", s0.desync_detected)\n'
            ),
            "README.md": (
                f"# {title}\n\n"
                "Created with `flint new --template multiplayer-sandbox`.\n"
            ),
        }

    if template == "mod-wasm":
        mod_id = f"com.flint.{kebab}"
        mod_toml = (
            "[mod]\n"
            f'mod_id = "{mod_id}"\n'
            'version = "0.1.0"\n'
            'capabilities = ["ecs_read", "events", "log"]\n'
            "fuel_limit = 50000\n"
            "max_events = 64\n"
            "max_spawns = 16\n"
            "max_memory_pages = 4\n"
            'wasm_path = "build/mod.wasm"\n'
            'signature = ""\n'
        )
        wat_src = (
            f";; {title} — Flint Engine Sandboxed Wasm 2.0 Mod (WAT)\n"
            ";; Compile with: wat2wasm src/mod.wat -o build/mod.wasm\n"
            "(module\n"
            '  (import "env" "flint_get_time" (func $flint_get_time (result f64)))\n'
            '  (import "env" "flint_ecs_entity_count" (func $flint_ecs_entity_count (result i32)))\n'
            '  (import "env" "flint_emit_event" (func $flint_emit_event (param i32 f64) (result i32)))\n'
            '  (import "env" "flint_log" (func $flint_log (param i32 i32) (result i32)))\n\n'
            '  (memory (export "memory") 1 4)\n'
            '  (data (i32.const 0) "Flint Wasm mod initialized")\n\n'
            '  (func (export "on_init") (result i32)\n'
            "    (drop (call $flint_log (i32.const 0) (i32.const 26)))\n"
            "    (call $flint_ecs_entity_count)\n"
            "  )\n\n"
            '  (func (export "on_tick") (param $tick i32) (result i32)\n'
            "    (local $t f64)\n"
            "    (local.set $t (call $flint_get_time))\n"
            "    (drop (call $flint_emit_event (local.get $tick) (local.get $t)))\n"
            "    (i32.add (local.get $tick) (i32.const 1))\n"
            "  )\n"
            ")\n"
        )
        cargo_toml = (
            "[package]\n"
            f'name = "{slug}"\n'
            'version = "0.1.0"\n'
            'edition = "2021"\n\n'
            "[lib]\n"
            'crate-type = ["cdylib"]\n\n'
            "[profile.release]\n"
            'opt-level = "z"\n'
            "lto = true\n"
            'panic = "abort"\n'
        )
        rust_lib = (
            f"//! {title} — Flint Engine Sandboxed Wasm 2.0 Mod (Rust wasm32-unknown-unknown)\n"
            "//!\n"
            "//! Build with:\n"
            "//!   rustup target add wasm32-unknown-unknown\n"
            "//!   cargo build --manifest-path rust/Cargo.toml --target wasm32-unknown-unknown --release\n"
            f"//!   cp rust/target/wasm32-unknown-unknown/release/{slug}.wasm build/mod.wasm\n\n"
            "#![no_std]\n\n"
            'extern "C" {\n'
            "    fn flint_get_time() -> f64;\n"
            "    fn flint_ecs_entity_count() -> i32;\n"
            "    fn flint_emit_event(event_id: i32, payload: f64) -> i32;\n"
            "    fn flint_log(ptr: i32, len: i32) -> i32;\n"
            "}\n\n"
            'static INIT_MSG: &[u8] = b"Flint Rust Wasm mod initialized";\n\n'
            "#[no_mangle]\n"
            'pub extern "C" fn on_init() -> i32 {\n'
            "    unsafe {\n"
            "        flint_log(INIT_MSG.as_ptr() as i32, INIT_MSG.len() as i32);\n"
            "        flint_ecs_entity_count()\n"
            "    }\n"
            "}\n\n"
            "#[no_mangle]\n"
            'pub extern "C" fn on_tick(tick: i32) -> i32 {\n'
            "    unsafe {\n"
            "        let t = flint_get_time();\n"
            "        flint_emit_event(tick, t);\n"
            "    }\n"
            "    tick.wrapping_add(1)\n"
            "}\n\n"
            "#[panic_handler]\n"
            "fn panic(_info: &core::panic::PanicInfo) -> ! {\n"
            "    core::arch::wasm32::unreachable()\n"
            "}\n"
        )
        build_sh = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "mkdir -p build\n"
            'if command -v wat2wasm >/dev/null 2>&1; then\n'
            '    wat2wasm src/mod.wat -o build/mod.wasm\n'
            '    echo "[mod] Compiled src/mod.wat -> build/mod.wasm"\n'
            'elif command -v cargo >/dev/null 2>&1; then\n'
            '    cargo build --manifest-path rust/Cargo.toml --target wasm32-unknown-unknown --release\n'
            f'    cp "rust/target/wasm32-unknown-unknown/release/{slug}.wasm" build/mod.wasm\n'
            '    echo "[mod] Compiled rust/src/lib.rs -> build/mod.wasm"\n'
            "else\n"
            '    echo "[mod] Install wat2wasm (wabt) or Rust wasm32-unknown-unknown to recompile build/mod.wasm." >&2\n'
            "    exit 1\n"
            "fi\n"
        )
        return {
            **common,
            "flint.toml": base_toml,
            "flint_mod.toml": mod_toml,
            "src/mod.wat": wat_src,
            "rust/Cargo.toml": cargo_toml,
            "rust/src/lib.rs": rust_lib,
            "tools/build_mod.sh": build_sh,
            "README.md": (
                f"# {title}\n\n"
                "Sandboxed WebAssembly 2.0 mod project for **Flint Engine** (`mod-wasm` template).\n\n"
                "## Quick Start\n"
                "```bash\n"
                "# 1. Inspect starter Wasm exports, imports & required capabilities\n"
                "flint mod inspect flint_mod.toml\n\n"
                "# 2. Rebuild from WAT (wat2wasm) or Rust (wasm32-unknown-unknown)\n"
                "bash tools/build_mod.sh\n\n"
                "# 3. Sign & pack into a verified .flmod container (Ed25519 or HMAC-SHA256)\n"
                "flint mod sign flint_mod.toml --key dev-secret --out build/mod.flmod --update-manifest\n\n"
                "# 4. Verify signature, Wasm validity & capability policy\n"
                "flint mod verify build/mod.flmod --key dev-secret\n"
                "```\n"
            ),
        }

    # plugin-kit
    entry_rel = f"src/{slug}/plugin.mojo"
    pkg_toml = (
        "[package]\n"
        f'name = "{kebab}"\n'
        'version = "0.1.0"\n'
        'license = "Apache-2.0"\n'
        f'flint_version = "{flint_version}"\n'
        "zero_c_deps = true\n"
        'targets = ["native", "wasm", "studio"]\n'
        f'entry = "{entry_rel}"\n\n'
        "[exports]\n"
        'plugins = ["KitPlugin"]\n\n'
        "[dependencies]\n"
    )
    return {
        **common,
        "flint-pkg.toml": pkg_toml,
        "flint.toml": base_toml,
        f"src/{slug}/__init__.mojo": f'"""Pure-Mojo Flint plugin kit: {title}."""\n',
        entry_rel: (
            f'"""{title} — Reusable Pure-Mojo Flint Engine Plugin Kit."""\n'
            "from flint.app.engine_app import EngineApp, EnginePlugin\n\n\n"
            "struct KitPlugin(Copyable, Movable, EnginePlugin):\n"
            "    var enabled: Bool\n\n"
            "    def __init__(out self, enabled: Bool = True):\n"
            "        self.enabled = enabled\n\n"
            "    def name(self) -> String:\n"
            f'        return "{kebab}"\n\n'
            "    def build(self, mut app: EngineApp):\n"
            "        if not self.enabled:\n"
            "            return\n"
            "        _ = app.config.fixed_hz\n\n\n"
            "def kit_verify_self() -> Bool:\n"
            "    var p = KitPlugin(True)\n"
            "    return p.enabled and p.name().byte_length() > 0\n"
        ),
        "tests/test_plugin.mojo": (
            f'"""Smoke test for {kebab} plugin kit."""\n'
            "from flint.app.engine_app import AppConfig, EngineApp\n"
            f"from {slug}.plugin import KitPlugin\n"
            "from std.testing import assert_equal\n\n\n"
            "def main() raises:\n"
            "    var p = KitPlugin(True)\n"
            f'    assert_equal(p.name(), "{kebab}")\n'
            "    var app = EngineApp(AppConfig(headless=True))\n"
            "    app.add_plugin(p)\n"
        ),
        "README.md": (
            f"# {title}\n\n"
            "Pure-Mojo Flint plugin kit (`flint-pkg.toml`, zero C/C++ deps).\n"
        ),
    }


def _ide_and_mcp_files(project_name: str, template: str, sdk_root: Path, flint_version: str) -> Dict[str, str]:
    sdk_src = str((sdk_root / "src").resolve())
    include_paths = ["src", sdk_src, ".flint/packages"]
    entry_file = "main.mojo" if template in ("sketch", "web-interactive") else "src/main.mojo"
    if template == "studio-game":
        entry_file = "src/gameplay.mojo"
    elif template == "plugin-kit":
        entry_file = f"src/{_slugify(project_name)}/plugin.mojo"
    elif template == "mod-wasm":
        entry_file = "src/mod.wat"

    vscode_settings = json.dumps(
        {
            "mojo.lsp.includePaths": include_paths,
            "files.associations": {
                "*.flscn": "json",
                "*.flmat": "json",
                "*.flprefab": "json",
            },
            "flint.sdkPath": str(sdk_root.resolve()),
            "flint.mcpCommand": ["flint", "mcp"],
        },
        indent=2,
    ) + "\n"

    if template in ("sketch", "web-interactive"):
        tasks_list = [
            {
                "label": "Flint: Preview Sketch",
                "type": "shell",
                "command": f"flint sketch {entry_file}",
                "group": {"kind": "build", "isDefault": True},
            },
            {
                "label": "Flint: Publish Web",
                "type": "shell",
                "command": "flint publish web --project .",
                "group": "build",
            },
            {
                "label": "Flint: Doctor",
                "type": "shell",
                "command": "flint doctor --fix",
                "group": "test",
            },
        ]
    elif template == "studio-game":
        tasks_list = [
            {
                "label": "Flint: Run Game",
                "type": "shell",
                "command": "flint run",
                "group": {"kind": "build", "isDefault": True},
            },
            {
                "label": "Flint: Build Gameplay .so",
                "type": "shell",
                "command": "flint gameplay-so",
                "group": "build",
            },
            {
                "label": "Flint: Open Studio",
                "type": "shell",
                "command": "flint studio",
                "group": "build",
            },
            {
                "label": "Flint: Package Release",
                "type": "shell",
                "command": "flint package",
                "group": "build",
            },
            {
                "label": "Flint: Doctor",
                "type": "shell",
                "command": "flint doctor --fix",
                "group": "test",
            },
        ]
    elif template == "plugin-kit":
        tasks_list = [
            {
                "label": "Flint: Verify Plugin Kit",
                "type": "shell",
                "command": "flint pkg verify .",
                "group": {"kind": "build", "isDefault": True},
            },
            {
                "label": "Flint: Doctor",
                "type": "shell",
                "command": "flint doctor --fix",
                "group": "test",
            },
        ]
    elif template == "mod-wasm":
        tasks_list = [
            {
                "label": "Flint: Inspect Wasm Mod",
                "type": "shell",
                "command": "flint mod inspect flint_mod.toml",
                "group": {"kind": "build", "isDefault": True},
            },
            {
                "label": "Flint: Build Wasm Mod",
                "type": "shell",
                "command": "bash tools/build_mod.sh",
                "group": "build",
            },
            {
                "label": "Flint: Verify Wasm Mod",
                "type": "shell",
                "command": "flint mod verify flint_mod.toml",
                "group": "test",
            },
        ]
    else:  # multiplayer-sandbox
        tasks_list = [
            {
                "label": "Flint: Run Sandbox",
                "type": "shell",
                "command": "flint run",
                "group": {"kind": "build", "isDefault": True},
            },
            {
                "label": "Flint: Doctor",
                "type": "shell",
                "command": "flint doctor --fix",
                "group": "test",
            },
        ]

    vscode_tasks = json.dumps(
        {
            "version": "2.0.0",
            "tasks": tasks_list,
        },
        indent=2,
    ) + "\n"

    zed_settings = json.dumps(
        {
            "lsp": {
                "mojo": {
                    "initialization_options": {
                        "include_paths": include_paths,
                    }
                }
            },
            "context_servers": {
                "flint": {
                    "command": {
                        "path": "flint",
                        "args": ["mcp"],
                    }
                }
            },
        },
        indent=2,
    ) + "\n"

    turbomojo_toml = (
        "[project]\n"
        f'name = "{_kebabify(project_name)}"\n'
        f'entry = "{entry_file}"\n'
        f'flint_version = "{flint_version}"\n\n'
        "[compiler]\n"
        f'include_paths = {json.dumps(include_paths)}\n'
        'flags = ["--fp-mode", "contract=off", "--Werror"]\n\n'
        "[mcp]\n"
        'command = ["flint", "mcp"]\n'
    )

    mcp_json = json.dumps(
        {
            "mcpServers": {
                "flint": {
                    "command": "flint",
                    "args": ["mcp"],
                    "env": {
                        "FLINT_PROJECT_DIR": ".",
                    },
                }
            }
        },
        indent=2,
    ) + "\n"

    return {
        ".vscode/settings.json": vscode_settings,
        ".vscode/tasks.json": vscode_tasks,
        ".zed/settings.json": zed_settings,
        ".turbomojo.toml": turbomojo_toml,
        ".mcp.json": mcp_json,
    }


_INITIAL_FLINT_KITS_REGISTRY_MOJO = (
    '"""Auto-generated by `flint new` / `flint pkg` — compile-time pure-Mojo Flint Kits `EnginePlugin` registry (#036)."""\n'
    "from std.collections import List\n"
    "from flint.app.engine_app import EngineApp\n"
    "from flint.app.game_runtime import InstalledKitPluginsResource\n\n"
    "comptime INSTALLED_FLINT_KIT_COUNT: Int = 0\n"
    "comptime INSTALLED_FLINT_KIT_PLUGIN_COUNT: Int = 0\n"
    "comptime COMPILED_FLINT_KIT_PLUGIN_COUNT: Int = 0\n\n\n"
    "def installed_flint_kit_names() -> List[String]:\n"
    "    var out = List[String]()\n"
    "    return out^\n\n\n"
    "def installed_flint_kit_plugin_names() -> List[String]:\n"
    "    var out = List[String]()\n"
    "    return out^\n\n\n"
    "def installed_flint_kit_plugin_count() -> Int:\n"
    "    return INSTALLED_FLINT_KIT_PLUGIN_COUNT\n\n\n"
    "def register_installed_kit_plugins(mut app: EngineApp) -> Int:\n"
    '    """Installs all compiled Flint Kit `EnginePlugin`s onto `app` at compile time (#036)."""\n'
    "    if not app.resources.has[InstalledKitPluginsResource]():\n"
    "        app.insert_resource[InstalledKitPluginsResource](InstalledKitPluginsResource())\n"
    "    var res_opt = app.resources.get_ptr_mut[InstalledKitPluginsResource]()\n"
    "    if res_opt:\n"
    "        res_opt.value()[unsafe_offset=0].registry_loaded = True\n"
    "        res_opt.value()[unsafe_offset=0].compile_time_registered = True\n"
    "    return 0\n"
)


def scaffold_project(
    target_dir: Path,
    *,
    template: str = DEFAULT_PROJECT_TEMPLATE,
    name: str = "",
    flint_version: str = "^5.0",
    sdk_root: Path = ROOT,
    force: bool = False,
    pin_commit: bool = False,
    preserve_raw_name: bool = False,
) -> Dict[str, Any]:
    """Scaffolds a new Flint Engine v5 project + IDE/MCP workspace configs."""
    if template not in PROJECT_TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Expected one of: {', '.join(PROJECT_TEMPLATES)}")
    resolved_dir = target_dir.resolve()
    if resolved_dir.exists() and not resolved_dir.is_dir():
        raise FileExistsError(f"Target path exists and is not a directory: {resolved_dir}")
    for sub_dir in ("src", "assets", "tools"):
        cand = resolved_dir / sub_dir
        if cand.is_symlink() or (cand.exists() and not cand.is_dir()):
            raise FileExistsError(f"Project directory is occupied: {cand}")
    if resolved_dir.exists() and any(resolved_dir.iterdir()) and not force:
        raise FileExistsError(f"Directory is not empty: {resolved_dir} (pass --force to overwrite)")
    resolved_dir.mkdir(parents=True, exist_ok=True)
    proj_name = name.strip() or resolved_dir.name
    eff_version = f"5.0.0+{_resolve_engine_commit(sdk_root)}" if pin_commit else flint_version

    files: Dict[str, str] = {}
    files.update(_template_files(template, proj_name, eff_version, preserve_raw_name=preserve_raw_name))
    files.update(_ide_and_mcp_files(proj_name, template, sdk_root, eff_version))
    files[".flint/packages/flint_kits_registry.mojo"] = _INITIAL_FLINT_KITS_REGISTRY_MOJO

    created: List[str] = []
    for rel_path, content in sorted(files.items()):
        _write_text_file(resolved_dir / rel_path, content, executable=(rel_path.endswith(".sh")))
        created.append(rel_path)
    if template == "mod-wasm":
        starter_wasm = resolved_dir / "build" / "mod.wasm"
        starter_wasm.parent.mkdir(parents=True, exist_ok=True)
        starter_wasm.write_bytes(_build_starter_mod_wasm())
        created.append("build/mod.wasm")

    return {
        "ok": True,
        "command": "new",
        "project_dir": str(resolved_dir),
        "name": proj_name if preserve_raw_name else _kebabify(proj_name),
        "template": template,
        "flint_version": eff_version,
        "created_files": created,
    }


def _cmd_new(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(
        prog="flint new",
        description="Scaffold a clean Flint Engine v5 project with VS Code, Zed, TurboMojo, and MCP configs.",
    )
    p.add_argument("directory", type=Path, help="Target directory for the new project.")
    p.add_argument(
        "--template",
        "-t",
        default=DEFAULT_PROJECT_TEMPLATE,
        choices=PROJECT_TEMPLATES,
        help=f"Project template (default: {DEFAULT_PROJECT_TEMPLATE}).",
    )
    p.add_argument("--name", default="", help="Override project display/package name.")
    p.add_argument("--flint-version", default="^5.0", help="Flint version constraint for flint.toml.")
    p.add_argument("--pin-commit", action="store_true", help="Pin flint_version to 5.0.0+<git-short-sha>.")
    p.add_argument("--preserve-raw-name", action="store_true", help="Preserve directory basename verbatim as project name.")
    p.add_argument("--sdk-path", type=Path, default=ROOT, help="Flint SDK root path for LSP include paths.")
    p.add_argument("--force", action="store_true", help="Allow scaffolding into a non-empty directory.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = p.parse_args(argv)
    try:
        report = scaffold_project(
            args.directory,
            template=args.template,
            name=args.name,
            flint_version=args.flint_version,
            sdk_root=args.sdk_path,
            force=args.force,
            pin_commit=args.pin_commit,
            preserve_raw_name=args.preserve_raw_name,
        )
    except (ValueError, FileExistsError, OSError) as exc:
        sys.stderr.write(f"[flint new] ERROR: {exc}\n")
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"[flint new] Scaffolded '{report['name']}' ({report['template']}) at {report['project_dir']}")
        for rel in report["created_files"]:
            print(f"  + {rel}")
    return 0


def _build_steam_input_vdf(app_title: str, slug: str) -> str:
    return (
        '"Action Manifest"\n'
        "{\n"
        '    "configurations"\n'
        "    {\n"
        '        "controller_neptune"\n'
        "        {\n"
        '            "0"\n'
        "            {\n"
        f'                "path" "steam_input_{slug}.vdf"\n'
        "            }\n"
        "        }\n"
        "    }\n"
        '    "actions"\n'
        "    {\n"
        '        "GameControls"\n'
        "        {\n"
        f'            "title" "{app_title} Controls"\n'
        '            "StickPadGyro"\n'
        "            {\n"
        '                "Move"\n'
        "                {\n"
        '                    "title" "Move"\n'
        '                    "input_mode" "joystick_move"\n'
        "                }\n"
        '                "Camera"\n'
        "                {\n"
        '                    "title" "Camera"\n'
        '                    "input_mode" "joystick_camera"\n'
        "                }\n"
        "            }\n"
        '            "Button"\n'
        "            {\n"
        '                "Jump" "Jump"\n'
        '                "Interact" "Interact"\n'
        '                "Pause" "Pause"\n'
        '                "TweakPanel" "Toggle F6 Tweak Panel"\n'
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
    )


def _emit_pwa_bundle(
    dest: Path,
    title: str,
    kebab: str,
    app_ver: str,
    entry_html: Path,
) -> List[str]:
    """Emits PWA `manifest.webmanifest`, offline `sw.js`, IndexedDB `inventory_save` bridge
    `flint-idb-save.js`, and mobile icons, wiring them cleanly into `index.html`."""
    out_files: List[str] = []

    icon192 = dest / "icon-192.png"
    icon512 = dest / "icon-512.png"
    _generate_card_png(icon192, 192, 192)
    _generate_card_png(icon512, 512, 512)
    out_files.extend([str(icon192), str(icon512)])

    manifest_obj = {
        "name": title,
        "short_name": title[:24],
        "id": f"/{kebab}/",
        "start_url": "./index.html",
        "scope": "./",
        "display": "standalone",
        "orientation": "landscape",
        "background_color": "#081416",
        "theme_color": "#ff8a2b",
        "description": f"{title} — Flint Engine v5 WebGPU/WASM Offline-Capable PWA",
        "icons": [
            {"src": "./icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
            {"src": "./icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
        ],
    }
    wm_path = dest / "manifest.webmanifest"
    _write_text_file(wm_path, json.dumps(manifest_obj, indent=2) + "\n")
    out_files.append(str(wm_path))

    sw_js = (
        f'// Flint Engine v5 Offline Service Worker (zero COOP/COEP required)\n'
        f'const CACHE_NAME = "flint-{kebab}-v{app_ver}";\n'
        f'const ASSET_CACHE_NAME = "flint-{kebab}-assets-v{app_ver}";\n'
        'const STREAMED_ASSET_RE = /\\.assets\\/[^/]+\\.deflate$/i;\n'
        'const CORE_ASSETS = [\n'
        '  "./",\n'
        '  "./index.html",\n'
        '  "./manifest.webmanifest",\n'
        '  "./flint-idb-save.js",\n'
        '  "./flint-viewer.mjs",\n'
        '  "./icon-192.png",\n'
        '  "./icon-512.png",\n'
        '  "./og-preview.png"\n'
        '];\n'
        'self.addEventListener("install", (event) => {\n'
        '  event.waitUntil(\n'
        '    caches.open(CACHE_NAME).then((cache) => cache.addAll(CORE_ASSETS).catch(() => undefined))\n'
        '  );\n'
        '  self.skipWaiting();\n'
        '});\n'
        'self.addEventListener("activate", (event) => {\n'
        '  event.waitUntil(\n'
        '    caches.keys().then((keys) =>\n'
        '      Promise.all(\n'
        '        keys\n'
        '          .filter((k) => k !== CACHE_NAME && k !== ASSET_CACHE_NAME)\n'
        '          .map((k) => caches.delete(k))\n'
        '      )\n'
        '    )\n'
        '  );\n'
        '  self.clients.claim();\n'
        '});\n'
        'self.addEventListener("fetch", (event) => {\n'
        '  if (event.request.method !== "GET") return;\n'
        '  const reqUrl = new URL(event.request.url);\n'
        '  if (STREAMED_ASSET_RE.test(reqUrl.pathname)) {\n'
        '    event.respondWith(\n'
        '      caches.open(ASSET_CACHE_NAME).then((cache) =>\n'
        '        cache.match(event.request).then((cached) => {\n'
        '          if (cached) return cached;\n'
        '          return fetch(event.request).then((resp) => {\n'
        '            if (resp && resp.status === 200 && (resp.type === "basic" || resp.type === "cors")) {\n'
        '              const clone = resp.clone();\n'
        '              const putPromise = cache.put(event.request, clone).catch(() => undefined);\n'
        '              if (typeof event.waitUntil === "function") event.waitUntil(putPromise);\n'
        '            }\n'
        '            return resp;\n'
        '          });\n'
        '        })\n'
        '      )\n'
        '    );\n'
        '    return;\n'
        '  }\n'
        '  event.respondWith(\n'
        '    caches.match(event.request).then((cached) => {\n'
        '      if (cached) return cached;\n'
        '      return fetch(event.request).then((resp) => {\n'
        '        if (resp && resp.status === 200 && resp.type === "basic") {\n'
        '          const clone = resp.clone();\n'
        '          const putPromise = caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone)).catch(() => undefined);\n'
        '          if (typeof event.waitUntil === "function") event.waitUntil(putPromise);\n'
        '        }\n'
        '        return resp;\n'
        '      });\n'
        '    })\n'
        '  );\n'
        '});\n'
    )
    sw_path = dest / "sw.js"
    _write_text_file(sw_path, sw_js)
    out_files.append(str(sw_path))

    idb_js = (
        f'// Flint Engine v5 IndexedDB `inventory_save` Bridge (`SaveSlotManager` parity)\n'
        '(function (global) {\n'
        f'  const DB_NAME = "flint_inventory_save_{kebab}";\n'
        '  const STORE_NAME = "save_slots";\n'
        '  const DB_VERSION = 1;\n'
        '  function openDb() {\n'
        '    return new Promise((resolve, reject) => {\n'
        '      if (typeof indexedDB === "undefined") {\n'
        '        reject(new Error("IndexedDB unavailable"));\n'
        '        return;\n'
        '      }\n'
        '      const req = indexedDB.open(DB_NAME, DB_VERSION);\n'
        '      req.onupgradeneeded = () => {\n'
        '        const db = req.result;\n'
        '        if (!db.objectStoreNames.contains(STORE_NAME)) {\n'
        '          db.createObjectStore(STORE_NAME, { keyPath: "slot" });\n'
        '        }\n'
        '      };\n'
        '      req.onsuccess = () => resolve(req.result);\n'
        '      req.onerror = () => reject(req.error);\n'
        '    });\n'
        '  }\n'
        '  async function saveSlot(slot, payloadHexOrBytes, meta) {\n'
        '    const db = await openDb();\n'
        '    return new Promise((resolve, reject) => {\n'
        '      const tx = db.transaction(STORE_NAME, "readwrite");\n'
        '      const record = {\n'
        '        slot: String(slot),\n'
        '        payload: payloadHexOrBytes,\n'
        '        meta: meta || {},\n'
        '        updatedAt: Date.now()\n'
        '      };\n'
        '      tx.objectStore(STORE_NAME).put(record);\n'
        '      tx.oncomplete = () => resolve(record);\n'
        '      tx.onerror = () => reject(tx.error);\n'
        '    });\n'
        '  }\n'
        '  async function loadSlot(slot) {\n'
        '    const db = await openDb();\n'
        '    return new Promise((resolve, reject) => {\n'
        '      const tx = db.transaction(STORE_NAME, "readonly");\n'
        '      const req = tx.objectStore(STORE_NAME).get(String(slot));\n'
        '      req.onsuccess = () => resolve(req.result || null);\n'
        '      req.onerror = () => reject(req.error);\n'
        '    });\n'
        '  }\n'
        '  async function listSlots() {\n'
        '    const db = await openDb();\n'
        '    return new Promise((resolve, reject) => {\n'
        '      const tx = db.transaction(STORE_NAME, "readonly");\n'
        '      const req = tx.objectStore(STORE_NAME).getAllKeys();\n'
        '      req.onsuccess = () => resolve(req.result || []);\n'
        '      req.onerror = () => reject(req.error);\n'
        '    });\n'
        '  }\n'
        '  async function deleteSlot(slot) {\n'
        '    const db = await openDb();\n'
        '    return new Promise((resolve, reject) => {\n'
        '      const tx = db.transaction(STORE_NAME, "readwrite");\n'
        '      tx.objectStore(STORE_NAME).delete(String(slot));\n'
        '      tx.oncomplete = () => resolve(true);\n'
        '      tx.onerror = () => reject(tx.error);\n'
        '    });\n'
        '  }\n'
        '  global.FlintInventorySave = { DB_NAME, STORE_NAME, saveSlot, loadSlot, listSlots, deleteSlot };\n'
        '})(typeof window !== "undefined" ? window : globalThis);\n'
    )
    idb_path = dest / "flint-idb-save.js"
    _write_text_file(idb_path, idb_js)
    out_files.append(str(idb_path))

    if entry_html.is_file():
        html = entry_html.read_text(encoding="utf-8", errors="ignore")
        head_inject = (
            '<link rel="manifest" href="./manifest.webmanifest">\n'
            '<meta name="theme-color" content="#ff8a2b">\n'
            '<meta name="mobile-web-app-capable" content="yes">\n'
            '<meta name="apple-mobile-web-app-capable" content="yes">\n'
            '<script src="./flint-idb-save.js"></script>\n'
            '<script>if ("serviceWorker" in navigator) { window.addEventListener("load", () => { navigator.serviceWorker.register("./sw.js").catch((err) => { console.warn("[Flint PWA] service worker registration failed:", err); }); }); }</script>\n'
        )
        if "manifest.webmanifest" not in html:
            if "</head>" in html:
                html = html.replace("</head>", head_inject + "</head>", 1)
            else:
                html = head_inject + html
            entry_html.write_text(html, encoding="utf-8")

    return out_files


def _is_system_shared_lib(lib_name: str) -> bool:
    """True for core OS / GPU / audio / C-runtime libraries that must NOT be bundled."""
    system_prefixes = (
        "linux-vdso",
        "ld-linux",
        "libc.so",
        "libm.so",
        "libdl.so",
        "libpthread.so",
        "librt.so",
        "libgcc_s.so",
        "libstdc++.so",
        "libvulkan.so",
        "libwayland-",
        "libX11.so",
        "libxcb",
        "libdrm.so",
        "libasound.so",
        "libpulse",
        "libGL",
        "libEGL",
    )
    return lib_name.startswith(system_prefixes)


def _bundle_runtime_shared_libs(binary_path: Path, lib_dir: Path) -> List[str]:
    """Copies non-system Mojo/MAX runtime `.so` dependencies referenced by `binary_path` into `lib_dir`."""
    bundled: List[str] = []
    if not binary_path.is_file() or not shutil.which("ldd"):
        return bundled
    lib_dir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(["ldd", str(binary_path)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return bundled
    for line in res.stdout.splitlines():
        m = re.search(r"^\s*([^\s]+)\s+=>\s+(/[^\s]+)\s+\(", line)
        if not m:
            continue
        soname, resolved = m.group(1), Path(m.group(2))
        if _is_system_shared_lib(soname):
            continue
        if resolved.is_file():
            dst = lib_dir / soname
            if not dst.exists():
                shutil.copy2(resolved, dst)
            bundled.append(soname)
    return bundled


_WINDOWS_SYSTEM_DLLS = frozenset({
    "kernel32.dll",
    "kernelbase.dll",
    "ntdll.dll",
    "user32.dll",
    "gdi32.dll",
    "advapi32.dll",
    "shell32.dll",
    "ole32.dll",
    "oleaut32.dll",
    "combase.dll",
    "ws2_32.dll",
    "winmm.dll",
    "imm32.dll",
    "shlwapi.dll",
    "bcrypt.dll",
    "crypt32.dll",
    "secur32.dll",
    "rpcrt4.dll",
    "msvcrt.dll",
    "ucrtbase.dll",
    "vulkan-1.dll",
    "d3d12.dll",
    "dxgi.dll",
    "xinput1_4.dll",
    "xinput9_1_0.dll",
    "avrt.dll",
    "mmdevapi.dll",
    "propsys.dll",
})


def _list_pe_imported_dlls(exe_path: Path) -> List[str]:
    """Pure-Python PE32/PE32+ import directory parser returning imported DLL names."""
    try:
        data = exe_path.read_bytes()
    except OSError:
        return []
    if len(data) < 0x40 or data[:2] != b"MZ":
        return []
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 24 > len(data) or data[pe_off:pe_off + 4] != b"PE\x00\x00":
        return []
    num_sections = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    if opt_off + opt_size > len(data) or opt_size < 96:
        return []
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x20B:  # PE32+
        dd_off = opt_off + 112
    elif magic == 0x10B:  # PE32
        dd_off = opt_off + 96
    else:
        return []
    if dd_off + 16 > len(data):
        return []
    imp_rva, imp_size = struct.unpack_from("<II", data, dd_off + 8)
    if imp_rva == 0 or imp_size == 0:
        return []

    sec_off = opt_off + opt_size
    sections: List[Tuple[int, int, int]] = []
    for i in range(num_sections):
        off = sec_off + i * 40
        if off + 40 > len(data):
            break
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, off + 8)
        span = max(vsize, raw_size)
        sections.append((vaddr, span, raw_ptr))

    def _rva_to_off(rva: int) -> int:
        for vaddr, span, raw_ptr in sections:
            if vaddr <= rva < vaddr + span:
                file_off = raw_ptr + (rva - vaddr)
                if 0 <= file_off < len(data):
                    return file_off
        return -1

    desc_off = _rva_to_off(imp_rva)
    if desc_off < 0:
        return []
    dlls: List[str] = []
    seen: set[str] = set()
    pos = desc_off
    while pos + 20 <= len(data):
        orig_thunk, _ts, _fwd, name_rva, first_thunk = struct.unpack_from("<IIIII", data, pos)
        if orig_thunk == 0 and name_rva == 0 and first_thunk == 0:
            break
        pos += 20
        name_off = _rva_to_off(name_rva)
        if name_off < 0:
            continue
        nul = data.find(b"\x00", name_off)
        if nul <= name_off:
            continue
        dll_name = data[name_off:nul].decode("ascii", errors="ignore").strip()
        if dll_name and dll_name.lower() not in seen:
            seen.add(dll_name.lower())
            dlls.append(dll_name)
    return dlls


def _bundle_windows_dlls(
    exe_path: Path,
    lib_dir: Path,
    search_dirs: Sequence[Path] = (),
) -> List[str]:
    """Recursively stages transitive non-system PE imported DLLs via BFS alongside a Windows release payload."""
    bundled: List[str] = []
    lib_dir.mkdir(parents=True, exist_ok=True)
    dirs: List[Path] = [exe_path.parent]
    for d in search_dirs:
        if d.is_dir() and d not in dirs:
            dirs.append(d)
    for env_path in os.environ.get("PATH", "").split(os.pathsep):
        if env_path:
            p = Path(env_path)
            if p.is_dir() and p not in dirs:
                dirs.append(p)

    queue: List[Path] = [exe_path]
    scanned_paths: Set[Path] = set()
    bundled_lower: Set[str] = set()

    while queue:
        cur = queue.pop(0)
        cur_resolved = cur.resolve() if cur.exists() else cur
        if cur_resolved in scanned_paths:
            continue
        scanned_paths.add(cur_resolved)
        imports = _list_pe_imported_dlls(cur)
        if not imports:
            continue
        local_dirs: List[Path] = [cur.parent] if cur.parent.is_dir() else []
        for d in dirs:
            if d not in local_dirs:
                local_dirs.append(d)
        for dll in imports:
            low = dll.lower()
            if low in _WINDOWS_SYSTEM_DLLS or low.startswith("api-ms-win-") or low.startswith("ext-ms-win-"):
                continue
            if low in bundled_lower:
                continue
            found: Optional[Path] = None
            for d in local_dirs:
                cand = d / dll
                if cand.is_file():
                    found = cand
                    break
            if found is not None:
                dst = lib_dir / dll
                if not dst.exists():
                    shutil.copy2(found, dst)
                bundled_lower.add(low)
                bundled.append(dll)
                queue.append(found)
    return bundled


def _extract_macho_rpaths(otool_l_stdout: str) -> List[str]:
    """Parses `LC_RPATH` load command paths from `otool -l` output."""
    rpaths: List[str] = []
    in_rpath = False
    for raw in otool_l_stdout.splitlines():
        line = raw.strip()
        if line.startswith("cmd "):
            in_rpath = line.split() == ["cmd", "LC_RPATH"]
            continue
        if in_rpath and line.startswith("path "):
            rest = line[len("path "):].strip()
            path_part = rest.split(" (offset", 1)[0].strip()
            if path_part and path_part not in rpaths:
                rpaths.append(path_part)
            in_rpath = False
    return rpaths


def _resolve_macos_dylib_path(
    dep: str,
    loader_dir: Path,
    exe_dir: Path,
    rpaths: Sequence[str],
    extra_search_dirs: Sequence[Path] = (),
) -> Optional[Path]:
    """Resolves a Mach-O dylib install-name (`@rpath/...`, `@loader_path/...`, `@executable_path/...`,
    or absolute path) to an existing `.dylib` file on disk."""
    candidates: List[Path] = []
    if dep.startswith("@loader_path/"):
        rel = dep[len("@loader_path/"):]
        candidates.append((loader_dir / rel).resolve())
    elif dep.startswith("@executable_path/"):
        rel = dep[len("@executable_path/"):]
        candidates.append((exe_dir / rel).resolve())
    elif dep.startswith("@rpath/"):
        rel = dep[len("@rpath/"):]
        for rp in rpaths:
            expanded = rp
            if expanded.startswith("@loader_path"):
                expanded = str(loader_dir) + expanded[len("@loader_path"):]
            elif expanded.startswith("@executable_path"):
                expanded = str(exe_dir) + expanded[len("@executable_path"):]
            candidates.append((Path(expanded) / rel).resolve())
        for sdir in extra_search_dirs:
            candidates.append((sdir / rel).resolve())
            candidates.append((sdir / Path(rel).name).resolve())
    else:
        candidates.append(Path(dep))
        for sdir in extra_search_dirs:
            candidates.append((sdir / Path(dep).name).resolve())

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _bundle_macos_dylibs(
    bin_path: Path,
    frameworks_dir: Path,
    dry_run: bool = False,
    extra_search_dirs: Sequence[Path] = (),
) -> Tuple[List[str], bool]:
    """Recursively copies non-system Mach-O dylibs (including transitive `@rpath` and `@loader_path`
    dependencies) into `Frameworks/` and rewrites install names via `otool -L`/`-l` + `install_name_tool`."""
    bundled: List[str] = []
    rpath_hardened = False
    if dry_run or not bin_path.is_file() or not shutil.which("otool"):
        return (bundled, rpath_hardened)
    frameworks_dir.mkdir(parents=True, exist_ok=True)
    int_tool = shutil.which("install_name_tool")
    exe_dir = bin_path.parent.resolve()

    search_dirs: List[Path] = [exe_dir, frameworks_dir.resolve(), *list(extra_search_dirs)]
    for env_key in ("DYLD_FALLBACK_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        for part in os.environ.get(env_key, "").split(":"):
            if part and Path(part).is_dir():
                search_dirs.append(Path(part).resolve())
    for std_dir in (Path("/opt/homebrew/lib"), Path("/usr/local/lib")):
        if std_dir.is_dir():
            search_dirs.append(std_dir)

    # BFS queue entries: (target_macho_to_patch, original_source_dir_for_loader_path, is_root_exe)
    queue: List[Tuple[Path, Path, bool]] = [(bin_path, exe_dir, True)]
    visited_targets: set[str] = set()
    bundled_set: set[str] = set()
    accumulated_rpaths: List[str] = []

    while queue:
        target_path, orig_loader_dir, is_root = queue.pop(0)
        target_key = str(target_path.resolve())
        if target_key in visited_targets:
            continue
        visited_targets.add(target_key)

        res_l = subprocess.run(["otool", "-L", str(target_path)], capture_output=True, text=True, check=False)
        if res_l.returncode != 0:
            continue
        res_lc = subprocess.run(["otool", "-l", str(target_path)], capture_output=True, text=True, check=False)
        item_rpaths = list(accumulated_rpaths)
        if res_lc.returncode == 0:
            for rp in _extract_macho_rpaths(res_lc.stdout):
                if rp not in item_rpaths:
                    item_rpaths.append(rp)
                if rp not in accumulated_rpaths:
                    accumulated_rpaths.append(rp)

        lines = res_l.stdout.splitlines()
        start_idx = 1 if is_root else 2  # dylibs list their own install name on line 1
        rewrites: List[Tuple[str, str]] = []
        for line in lines[start_idx:]:
            dep = line.strip().split(" ", 1)[0].strip()
            if not dep:
                continue
            if dep.startswith("/System/Library/") or dep.startswith("/usr/lib/"):
                continue
            base = Path(dep).name
            if not base.endswith(".dylib"):
                continue
            resolved = _resolve_macos_dylib_path(dep, orig_loader_dir, exe_dir, item_rpaths, search_dirs)
            if resolved is None:
                continue
            dst = frameworks_dir / base
            if base not in bundled_set:
                if not dst.exists() or dst.resolve() != resolved.resolve():
                    shutil.copy2(resolved, dst)
                    os.chmod(dst, 0o755)
                bundled_set.add(base)
                bundled.append(base)
                if int_tool:
                    subprocess.run(
                        [int_tool, "-id", f"@rpath/{base}", str(dst)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                queue.append((dst, resolved.parent.resolve(), False))
            if dep != f"@rpath/{base}":
                rewrites.append((dep, f"@rpath/{base}"))

        if int_tool:
            if is_root:
                add_r = subprocess.run(
                    [int_tool, "-add_rpath", "@executable_path/../Frameworks", str(target_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                rpath_hardened = add_r.returncode == 0 or "already" in (add_r.stderr or "").lower()
            for old_dep, new_dep in rewrites:
                subprocess.run(
                    [int_tool, "-change", old_dep, new_dep, str(target_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
    return (bundled, rpath_hardened)


def _stage_native_release_payload(
    proj: Path,
    slug: str,
    kebab: str,
    proj_sec: Dict[str, Any],
    entry_file: Optional[Path],
    bin_dir: Path,
    lib_dir: Path,
    assets_dir: Path,
    root: Path,
    dry_run: bool,
    commands: List[List[str]],
    executed: List[Dict[str, Any]],
    symbols_dir: Optional[Path] = None,
    target_os: str = "linux",
    title: str = "",
) -> Dict[str, Any]:
    """Unified native release stager for Linux, Windows, and macOS.

    - Linux routes through `tools/flint.sh package` (`chrpath -r '$ORIGIN/../lib'`,
      `--strip-all` + `--gc-sections`, `.flpk`, `lib/gameplay.so`, optional `--symbols`).
    - Windows & macOS resolve `[project] entry` / `entry_file` via `_resolve_mojo_env`,
      stage loose `assets/`, `flint.toml`, and `.flpk` archives, and bundle PE DLL imports
      or Mach-O `otool -L` / `@rpath` dylibs into `lib_dir`.
    """
    bin_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    resolved_entry: Optional[Path] = None
    if entry_file is not None and entry_file.is_file():
        resolved_entry = entry_file
    elif proj_sec.get("entry") and (proj / str(proj_sec["entry"])).is_file():
        resolved_entry = proj / str(proj_sec["entry"])
    elif (proj / "src" / "main.mojo").is_file():
        resolved_entry = proj / "src" / "main.mojo"
    elif (proj / "main.mojo").is_file():
        resolved_entry = proj / "main.mojo"

    bin_name = f"{slug}.exe" if target_os == "windows" else slug
    dst_bin = bin_dir / bin_name
    staged_bin = False
    bundled_libs: List[str] = []
    flpk_staged = False
    assets_staged = False
    gameplay_bundled = False
    rpath_hardened = False

    if target_os in ("windows", "macos"):
        app_title = title or slug
        # Set a baseline Metal target on Apple Silicon builders without a visible GPU.
        accelerator_args = (
            ["--target-accelerator", "apple-m1"]
            if target_os == "macos" and platform.machine().lower() in ("arm64", "aarch64") else []
        )
        if target_os == "windows":
            cands = (
                proj / "build" / bin_name,
                proj / "dist" / "windows" / "bin" / bin_name,
                proj / "build" / f"{kebab}.exe",
            )
            native_host = sys.platform.startswith("win")
        else:
            cands = (
                proj / "build" / "macos" / slug,
                proj / "dist" / "macos" / f"{app_title}.app" / "Contents" / "MacOS" / slug,
                proj / "build" / slug,
            )
            native_host = sys.platform == "darwin"

        for cand in cands:
            if cand.is_file():
                if not dry_run:
                    shutil.copy2(cand, dst_bin)
                    if target_os == "macos":
                        os.chmod(dst_bin, 0o755)
                staged_bin = True
                break

        if not staged_bin and native_host and resolved_entry is not None:
            try:
                mojo_bin, mojo_env = _resolve_mojo_env(root)
            except FileNotFoundError:
                mojo_bin, mojo_env = shutil.which("mojo") or "mojo", dict(os.environ)
            build_cmd = [
                mojo_bin,
                "build",
                *accelerator_args,
                str(resolved_entry),
                "-I",
                str(root / "src"),
            ]
            if (proj / "src").is_dir():
                build_cmd.extend(["-I", str(proj / "src")])
            for kit_inc in _collect_kit_include_paths(proj, root=root):
                build_cmd.extend(["-I", str(kit_inc)])
            build_cmd.extend([
                "-O3",
                "--fp-mode",
                "contract=off",
                "--Werror",
            ])
            if target_os == "macos":
                build_cmd.extend(["-Xlinker", "-dead_strip"])
            build_cmd.extend(["-o", str(dst_bin)])
            commands.append(build_cmd)
            if not dry_run:
                res = subprocess.run(build_cmd, cwd=str(proj), env=mojo_env, capture_output=True, text=True, check=False)
                executed.append({
                    "cmd": build_cmd,
                    "returncode": res.returncode,
                    "stderr": res.stderr.strip(),
                })
                if res.returncode != 0:
                    detail = (res.stderr or res.stdout or "").strip()
                    raise RuntimeError(f"Native {target_os} build failed (exit {res.returncode}): {detail}")
                if target_os == "macos":
                    os.chmod(dst_bin, 0o755)
                staged_bin = dst_bin.is_file()

        if not dry_run and not staged_bin:
            hint_bin = f"build/{bin_name}" if target_os == "windows" else f"build/macos/{slug}"
            raise RuntimeError(
                f"{target_os} native binary '{hint_bin}' was not built or found; "
                "cross-compilation from another OS is unsupported (pass --dry-run to preview manifests only, "
                f"or build natively on {target_os} / stage a compiled binary first)."
            )

        if not dry_run and staged_bin and dst_bin.is_file():
            if target_os == "windows":
                bundled_libs = _bundle_windows_dlls(
                    dst_bin,
                    lib_dir,
                    search_dirs=[proj / "build", proj / "lib", bin_dir, root / "build"],
                )
            else:
                bundled_libs, rpath_hardened = _bundle_macos_dylibs(dst_bin, lib_dir, dry_run=dry_run)

        # Stage hot-reloadable gameplay shared library (`gameplay.dll` on Windows, `gameplay.dylib` on macOS)
        gp_ext = "dll" if target_os == "windows" else "dylib"
        gp_name = f"gameplay.{gp_ext}"
        gp_dst = lib_dir / gp_name
        gp_cands = (
            proj / "build" / gp_name,
            proj / "build" / target_os / gp_name,
            proj / "lib" / gp_name,
            proj / "dist" / target_os / "lib" / gp_name,
        )
        gp_found: Optional[Path] = None
        for gp_cand in gp_cands:
            if gp_cand.is_file():
                gp_found = gp_cand
                break
        if gp_found is not None:
            if not dry_run:
                shutil.copy2(gp_found, gp_dst)
                if target_os == "macos":
                    os.chmod(gp_dst, 0o755)
            gameplay_bundled = True
        else:
            gp_entry_rel = str(proj_sec.get("gameplay_entry", "") or "src/gameplay.mojo")
            gp_src = proj / gp_entry_rel
            if gp_src.is_file() and native_host:
                try:
                    mojo_bin_gp, mojo_env_gp = _resolve_mojo_env(root)
                except FileNotFoundError:
                    mojo_bin_gp, mojo_env_gp = shutil.which("mojo.exe") or shutil.which("mojo") or "mojo", dict(os.environ)
                gp_cmd = [
                    mojo_bin_gp,
                    "build",
                    *accelerator_args,
                    "--emit",
                    "shared-lib",
                    str(gp_src),
                    "-I",
                    str(root / "src"),
                ]
                if (proj / "src").is_dir():
                    gp_cmd.extend(["-I", str(proj / "src")])
                for kit_inc in _collect_kit_include_paths(proj, root=root):
                    gp_cmd.extend(["-I", str(kit_inc)])
                gp_cmd.extend(["-O3", "--fp-mode", "contract=off", "--Werror", "-o", str(gp_dst)])
                commands.append(gp_cmd)
                if not dry_run:
                    gp_res = subprocess.run(gp_cmd, cwd=str(proj), env=mojo_env_gp, capture_output=True, text=True, check=False)
                    executed.append({"cmd": gp_cmd, "returncode": gp_res.returncode, "stderr": gp_res.stderr.strip()})
                    if gp_res.returncode != 0:
                        detail = (gp_res.stderr or gp_res.stdout or "").strip()
                        raise RuntimeError(f"Native {target_os} {gp_name} build failed (exit {gp_res.returncode}): {detail}")
                    if target_os == "macos":
                        os.chmod(gp_dst, 0o755)
                    gameplay_bundled = gp_dst.is_file()
        if not dry_run and gameplay_bundled and gp_dst.is_file():
            if target_os == "windows":
                extra_dlls = _bundle_windows_dlls(
                    gp_dst,
                    lib_dir,
                    search_dirs=[proj / "build", proj / "lib", bin_dir, root / "build"],
                )
                for dll in extra_dlls:
                    if dll not in bundled_libs:
                        bundled_libs.append(dll)
            else:
                extra_dylibs, gp_rpath = _bundle_macos_dylibs(gp_dst, lib_dir, dry_run=dry_run)
                for dy in extra_dylibs:
                    if dy not in bundled_libs:
                        bundled_libs.append(dy)
                rpath_hardened = rpath_hardened or gp_rpath

        for flpk_cand in (proj / "build" / "assets.flpk", proj / "assets.flpk", *sorted(proj.glob("*.flpk"))):
            if flpk_cand.is_file():
                if not dry_run:
                    shutil.copy2(flpk_cand, assets_dir / flpk_cand.name)
                flpk_staged = True
                break
        if (proj / "flint.toml").is_file() and not dry_run:
            shutil.copy2(proj / "flint.toml", assets_dir / "flint.toml")
        loose_assets = proj / "assets"
        if loose_assets.is_dir() and any(loose_assets.iterdir()):
            if not dry_run:
                dst_assets = assets_dir / "assets"
                if dst_assets.exists():
                    shutil.rmtree(dst_assets)
                shutil.copytree(loose_assets, dst_assets)
            assets_staged = True

        return {
            "binary_staged": staged_bin,
            "binary_path": str(dst_bin) if staged_bin else "",
            "libs_bundled": bundled_libs,
            "gameplay_bundled": gameplay_bundled,
            "rpath_hardened": rpath_hardened,
            "flpk_staged": flpk_staged,
            "assets_staged": assets_staged,
        }

    flint_sh = root / "tools" / "flint.sh"
    use_flint_package = flint_sh.is_file() and ((proj / "flint.toml").is_file() or resolved_entry is not None)

    if use_flint_package:
        stage_out = (proj / "build" / f".flint-publish-stage-{slug}").resolve()
        pkg_cmd: List[str] = [
            "bash",
            str(flint_sh),
            "package",
            "--out",
            str(stage_out),
            "--name",
            slug,
        ]
        if not (proj / "flint.toml").is_file() and resolved_entry is not None:
            pkg_cmd.extend(["--target", str(resolved_entry)])
        if symbols_dir is not None:
            pkg_cmd.extend(["--symbols", str(symbols_dir.resolve())])
        commands.append(pkg_cmd)

        if not dry_run:
            if stage_out.exists():
                shutil.rmtree(stage_out, ignore_errors=True)
            res = subprocess.run(pkg_cmd, cwd=str(proj), capture_output=True, text=True, check=False)
            executed.append({
                "cmd": pkg_cmd,
                "returncode": res.returncode,
                "stderr": res.stderr.strip(),
            })
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()
                raise RuntimeError(
                    f"flint.sh package failed (exit {res.returncode}): {detail}"
                    if detail
                    else f"flint.sh package failed (exit {res.returncode})"
                )
            staged_src_bin = stage_out / "bin" / slug
            if staged_src_bin.is_file():
                shutil.copy2(staged_src_bin, dst_bin)
                os.chmod(dst_bin, 0o755)
                staged_bin = True
                rpath_hardened = True
            stage_lib = stage_out / "lib"
            if stage_lib.is_dir():
                for lib_f in sorted(stage_lib.iterdir()):
                    if lib_f.is_file():
                        shutil.copy2(lib_f, lib_dir / lib_f.name)
                        bundled_libs.append(lib_f.name)
                        if lib_f.name == "gameplay.so":
                            gameplay_bundled = True
            for flpk_f in sorted(stage_out.glob("*.flpk")):
                shutil.copy2(flpk_f, assets_dir / flpk_f.name)
                flpk_staged = True
            if (stage_out / "flint.toml").is_file():
                shutil.copy2(stage_out / "flint.toml", assets_dir / "flint.toml")
            if (stage_out / "MANIFEST.txt").is_file():
                shutil.copy2(stage_out / "MANIFEST.txt", assets_dir / "MANIFEST.txt")
            stage_assets = stage_out / "assets"
            if stage_assets.is_dir() and any(stage_assets.iterdir()):
                dst_assets = assets_dir / "assets"
                if dst_assets.exists():
                    shutil.rmtree(dst_assets)
                shutil.copytree(stage_assets, dst_assets)
                assets_staged = True
            shutil.rmtree(stage_out, ignore_errors=True)
    else:
        for cand in (
            proj / "build" / kebab,
            proj / "build" / slug,
            proj / "dist" / kebab / "bin" / kebab,
            proj / "dist" / kebab / "bin" / slug,
        ):
            if cand.is_file() and os.access(cand, os.X_OK):
                if not dry_run:
                    shutil.copy2(cand, dst_bin)
                    os.chmod(dst_bin, 0o755)
                staged_bin = True
                break
        if not dry_run and staged_bin and dst_bin.is_file():
            bundled_libs = _bundle_runtime_shared_libs(dst_bin, lib_dir)

    # Ensure Linux `gameplay.so` is staged cleanly even when prebuilt or falling back outside `flint.sh package` (#036).
    if not gameplay_bundled:
        gp_dst_linux = lib_dir / "gameplay.so"
        gp_cands_linux = (
            proj / "build" / "gameplay.so",
            proj / "build" / "linux" / "gameplay.so",
            proj / "lib" / "gameplay.so",
            proj / "dist" / "linux" / "lib" / "gameplay.so",
        )
        gp_found_linux: Optional[Path] = None
        for gp_cand in gp_cands_linux:
            if gp_cand.is_file():
                gp_found_linux = gp_cand
                break
        if gp_found_linux is not None:
            if not dry_run:
                shutil.copy2(gp_found_linux, gp_dst_linux)
                os.chmod(gp_dst_linux, 0o755)
                if "gameplay.so" not in bundled_libs:
                    bundled_libs.append("gameplay.so")
            gameplay_bundled = True
        elif not use_flint_package:
            gp_entry_rel = str(proj_sec.get("gameplay_entry", "") or "src/gameplay.mojo")
            gp_src_linux = proj / gp_entry_rel
            if gp_src_linux.is_file() and sys.platform.startswith("linux"):
                try:
                    mojo_bin_gp, mojo_env_gp = _resolve_mojo_env(root)
                except FileNotFoundError:
                    mojo_bin_gp, mojo_env_gp = shutil.which("mojo") or "mojo", dict(os.environ)
                gp_cmd_linux = [
                    mojo_bin_gp,
                    "build",
                    "--emit",
                    "shared-lib",
                    str(gp_src_linux),
                    "-I",
                    str(root / "src"),
                ]
                if (proj / "src").is_dir():
                    gp_cmd_linux.extend(["-I", str(proj / "src")])
                for kit_inc in _collect_kit_include_paths(proj, root=root):
                    gp_cmd_linux.extend(["-I", str(kit_inc)])
                gp_cmd_linux.extend(["-O3", "--fp-mode", "contract=off", "--Werror", "-o", str(gp_dst_linux)])
                commands.append(gp_cmd_linux)
                if not dry_run:
                    gp_res = subprocess.run(gp_cmd_linux, cwd=str(proj), env=mojo_env_gp, capture_output=True, text=True, check=False)
                    executed.append({"cmd": gp_cmd_linux, "returncode": gp_res.returncode, "stderr": gp_res.stderr.strip()})
                    if gp_res.returncode != 0:
                        detail = (gp_res.stderr or gp_res.stdout or "").strip()
                        raise RuntimeError(f"Native linux gameplay.so build failed (exit {gp_res.returncode}): {detail}")
                    os.chmod(gp_dst_linux, 0o755)
                    gameplay_bundled = gp_dst_linux.is_file()
                    if gameplay_bundled and "gameplay.so" not in bundled_libs:
                        bundled_libs.append("gameplay.so")

    if not dry_run and not staged_bin:
        raise RuntimeError(
            f"Native release binary failed to stage for '{slug}' (project={proj}); refusing to emit incomplete bundle."
        )

    return {
        "binary_staged": staged_bin,
        "binary_path": str(dst_bin) if staged_bin else "",
        "libs_bundled": bundled_libs,
        "gameplay_bundled": gameplay_bundled,
        "rpath_hardened": rpath_hardened,
        "flpk_staged": flpk_staged,
        "assets_staged": assets_staged,
    }


def _write_sha256sums(dest: Path, paths: Sequence[Path]) -> Path:
    lines: List[str] = []
    seen: Set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        try:
            rel = p.resolve().relative_to(dest.resolve()).as_posix()
        except ValueError:
            rel = p.name
        if rel in seen:
            continue
        seen.add(rel)
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")
    sha_path = dest / "SHA256SUMS.txt"
    _write_text_file(sha_path, ("\n".join(sorted(lines)) + "\n") if lines else "")
    return sha_path


def _host_appimage_arch() -> str:
    """Maps host `platform.machine()` to canonical AppImage architecture naming (`x86_64` / `aarch64`, #036)."""
    mach = platform.machine().strip().lower()
    if mach in ("aarch64", "arm64"):
        return "aarch64"
    if mach in ("x86_64", "amd64", "x64"):
        return "x86_64"
    return mach or "x86_64"


def _is_excluded_itch_archive(file_path: Path, channel_dir: Path) -> bool:
    """Excludes pre-existing distributor archives (`*-win64.zip`, `*-notary.zip`, `*.dmg`, etc.)
    when zipping itch.io channel bundles so archives never recursively embed another `.zip` (#036)."""
    name_l = file_path.name.lower()
    if name_l.endswith(("-win64.zip", "-notary.zip", "-macos.dmg")):
        return True
    try:
        if file_path.parent.resolve() == channel_dir.resolve() and file_path.suffix.lower() in (
            ".zip",
            ".dmg",
            ".appimage",
            ".flatpak",
        ):
            return True
    except OSError:
        pass
    return False


def publish_project(
    target: str,
    *,
    project_dir: Path,
    out_dir: Optional[Path] = None,
    name: str = "",
    app_id: str = "",
    version: str = "",
    dry_run: bool = False,
    dir_only: bool = False,
    hosted: bool = True,
    pwa: bool = False,
    scene_bin: Optional[Path] = None,
    entry_file: Optional[Path] = None,
    og_image: str = "",
    og_description: str = "",
    og_url: str = "",
    ghost: str = "",
    audio_wasm: Optional[Path] = None,
    world_wasm: Optional[Path] = None,
    pcg_wasm: Optional[Path] = None,
    unified_world_pcg: bool = False,
    simd_world_wasm: Optional[Path] = None,
    simd_pcg_wasm: Optional[Path] = None,
    wasm_assets: bool = False,
    direct_wasm32: bool = False,
    pinned_wasm32: bool = False,
    custom_wgsl: Optional[Path] = None,
    room: str = "",
    relay: str = "",
    deploy: str = "none",
    ssh_target: str = "",
    remote_dir: str = "",
    resolution: str = "1280x800",
    itch_user: str = "",
    itch_game: str = "",
    itch_channel: str = "both",
    symbols_dir: Optional[Path] = None,
    root: Path = ROOT,
) -> Dict[str, Any]:
    """Generates validated multi-target publish artifacts & manifests."""
    if target not in PUBLISH_TARGETS:
        raise ValueError(f"Unknown publish target '{target}'. Expected one of: {', '.join(PUBLISH_TARGETS)}")
    if direct_wasm32 and pinned_wasm32:
        raise ValueError("Choose one callback compiler")
    backend_flag = "--direct-wasm32" if direct_wasm32 else "--pinned-wasm32" if pinned_wasm32 else ""
    if backend_flag and (target not in ("web", "pwa") or scene_bin is not None):
        raise ValueError(f"{backend_flag} requires a web sketch source with a callback")
    proj = project_dir.resolve()
    toml = _parse_simple_toml(proj / "flint.toml")
    proj_sec = toml.get("project", {})
    web_sec = toml.get("publish.web", {})
    deck_sec = toml.get("publish.steamdeck", {})
    linux_sec = toml.get("publish.linux", {})

    raw_name = name.strip() or proj_sec.get("name") or proj.name
    slug = _slugify(raw_name)
    kebab = _kebabify(raw_name)
    title = proj_sec.get("title") or _titleize(raw_name)
    app_ver = version.strip() or proj_sec.get("version") or "0.1.0"
    resolved_app_id = app_id.strip() or linux_sec.get("app_id") or f"org.flintengine.{slug}"
    dest = (out_dir if out_dir is not None else (proj / "dist" / target)).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    artifacts: List[str] = []
    commands: List[List[str]] = []
    executed: List[Dict[str, Any]] = []

    if target in ("web", "pwa"):
        enable_pwa = pwa or (target == "pwa")
        tools_dir = str(root / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from sketch_hosted import build_embed_snippet, encode_ghost_hash

        og_path = dest / "og-preview.png"
        if og_image and Path(og_image).is_file():
            shutil.copy2(Path(og_image), og_path)
            og_ref = "og-preview.png"
        elif og_image.startswith(("http://", "https://")):
            og_ref = og_image
            _generate_card_png(og_path, 1200, 630)
        else:
            _generate_card_png(og_path, 1200, 630)
            og_ref = "og-preview.png"
        artifacts.append(str(og_path))

        viewer_src = root / "tools" / "flint-viewer.mjs"
        viewer_dst = dest / "flint-viewer.mjs"
        if viewer_src.is_file():
            shutil.copy2(viewer_src, viewer_dst)
            artifacts.append(str(viewer_dst))

        resolved_ghost = ""
        if ghost.strip():
            gp = Path(ghost.strip())
            if gp.is_file():
                resolved_ghost = encode_ghost_hash(gp.read_bytes())
            else:
                resolved_ghost = ghost.strip().lstrip("#")
                if resolved_ghost.startswith("ghost="):
                    resolved_ghost = resolved_ghost[len("ghost="):]

        if entry_file is not None:
            resolved_entry = entry_file
        elif proj_sec.get("entry") and (proj / proj_sec["entry"]).is_file():
            resolved_entry = proj / proj_sec["entry"]
        elif (proj / "main.mojo").is_file():
            resolved_entry = proj / "main.mojo"
        elif (proj / "src" / "main.mojo").is_file():
            resolved_entry = proj / "src" / "main.mojo"
        else:
            resolved_entry = proj / "main.mojo"

        if wasm_assets and not hosted:
            raise ValueError("--wasm-assets requires a hosted export")
        if (simd_world_wasm or simd_pcg_wasm) and not wasm_assets:
            raise ValueError("SIMD alternatives require --wasm-assets")
        module_args = ["--wasm-assets"] if wasm_assets else []
        for flag, path in (("--audio-wasm",audio_wasm),("--world-wasm",world_wasm),("--pcg-wasm",pcg_wasm),
                           ("--simd-pcg-wasm",simd_pcg_wasm),("--simd-world-wasm",simd_world_wasm)):
            if path is not None:
                if not path.is_file():
                    raise ValueError(f"{flag} requires an existing Wasm file: {path}")
                module_args.extend([flag, str(path.resolve())])

        entry_html = dest / "index.html"
        effective_scene = scene_bin if (scene_bin is not None and scene_bin.is_file()) else None
        temp_scene_path: Optional[Path] = None

        if effective_scene is None:
            is_stage_sketch = False
            if resolved_entry.is_file():
                try:
                    is_stage_sketch = "Stage3D" in resolved_entry.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    is_stage_sketch = False
            flint_sh = root / "tools" / "flint.sh"
            if is_stage_sketch and flint_sh.is_file():
                sketch_cmd = [
                    "bash",
                    str(flint_sh),
                    "sketch",
                    str(resolved_entry),
                    "--release",
                    "--web-hosted" if hosted else "--web",
                    "--out",
                    str(entry_html),
                ]
                if backend_flag:
                    sketch_cmd.append(backend_flag)
                sketch_cmd.extend(module_args)
                beh = resolved_entry.parent / "behavior.mojo"
                if beh.is_file():
                    sketch_cmd.extend(["--web-runtime", str(beh)])
                commands.append(sketch_cmd)
                if not dry_run:
                    res = subprocess.run(sketch_cmd, cwd=str(proj), capture_output=True, text=True, check=False)
                    executed.append({"cmd": sketch_cmd, "returncode": res.returncode})
                    if res.returncode != 0:
                        detail = (res.stderr or res.stdout or "").strip()
                        raise RuntimeError(
                            f"flint sketch web build failed (exit {res.returncode}): {detail}"
                            if detail
                            else f"flint sketch web build failed (exit {res.returncode}): {' '.join(sketch_cmd)}"
                        )
                    for line in (res.stderr or "").splitlines():
                        if line.startswith("[Flint Web Runtime]"):
                            print(line, file=sys.stderr)
                    if not entry_html.is_file():
                        raise RuntimeError(
                            f"flint sketch web build succeeded (exit 0) but did not produce {entry_html}"
                        )
                    artifacts.append(str(entry_html))
            elif backend_flag:
                raise ValueError(f"{backend_flag} requires a Stage3D sketch source with a callback")
            elif not entry_html.is_file() and not dry_run:
                # Non-Stage3D projects without a pre-baked scene.bin get a minimal WebGPU/WebGL2 Scene v7 preview bundle.
                minimal_v7 = bytearray()
                minimal_v7.extend(struct.pack("<III", 7, 24, 1))
                minimal_v7.extend(struct.pack("<8f", 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 55.0, 0.0))
                minimal_v7.extend(struct.pack("<III", 0, 0, 0))
                minimal_v7.extend(struct.pack("<8f4I", -0.5, 0.9, 0.7, 3.0, 3.0, 3.0, 1.0, 1.0, 0x102030, 0x081018, 0, 0))
                minimal_v7.extend(struct.pack("<I", 0))
                minimal_v7.extend(struct.pack("<II", 0, 0))
                temp_scene_path = dest / ".flint-preview-scene.bin"
                temp_scene_path.write_bytes(bytes(minimal_v7))
                effective_scene = temp_scene_path

        try:
            if effective_scene is not None and effective_scene.is_file():
                web_cmd = [
                    sys.executable,
                    str(root / "tools" / "sketch_web.py"),
                    str(effective_scene),
                    str(entry_html),
                    str(resolved_entry),
                    "--og-image",
                    og_ref,
                    "--og-description",
                    og_description or web_sec.get("og_description", ""),
                    "--write-manifest",
                ]
                if og_url:
                    web_cmd.extend(["--og-url", og_url])
                web_cmd.extend(module_args)
                if unified_world_pcg:
                    web_cmd.append("--unified-world-pcg")
                if pcg_wasm or unified_world_pcg:
                    web_cmd.append("--worker")
                if custom_wgsl is not None and custom_wgsl.is_file():
                    web_cmd.extend(["--custom-wgsl", str(custom_wgsl)])
                if room.strip():
                    web_cmd.extend(["--room", room.strip()])
                if relay.strip():
                    web_cmd.extend(["--relay", relay.strip()])
                if hosted:
                    web_cmd.append("--hosted")
                commands.append(web_cmd)
                if not dry_run:
                    res = subprocess.run(web_cmd, capture_output=True, text=True, check=False)
                    executed.append({"cmd": web_cmd, "returncode": res.returncode})
                    if res.returncode != 0:
                        raise RuntimeError(f"sketch_web.py failed: {res.stderr or res.stdout}")
                    artifacts.append(str(entry_html))
        finally:
            if temp_scene_path is not None:
                temp_scene_path.unlink(missing_ok=True)

        snippet = build_embed_snippet(
            "./index.html",
            viewer_script="./flint-viewer.mjs",
            poster=og_ref,
            aspect="16/9",
            title=title,
            remix=True,
            pause_offscreen=True,
            ghost=resolved_ghost or None,
        )
        snippet_path = dest / "embed-snippet.html"
        _write_text_file(snippet_path, snippet + "\n")
        artifacts.append(str(snippet_path))

        pwa_files: List[str] = []
        if enable_pwa:
            pwa_files = _emit_pwa_bundle(dest, title, kebab, app_ver, entry_html)
            artifacts.extend(pwa_files)

        if deploy == "gh-pages":
            commands.append(["gh", "pages", "deploy", str(dest)])
        elif deploy == "cloudflare":
            commands.append(["wrangler", "pages", "deploy", str(dest), "--project-name", kebab])

        manifest = {
            "target": target,
            "name": kebab,
            "title": title,
            "version": app_ver,
            "hosted": hosted,
            "pwa": enable_pwa,
            "pwa_manifest": "manifest.webmanifest" if enable_pwa else "",
            "service_worker": "sw.js" if enable_pwa else "",
            "idb_save_bridge": "flint-idb-save.js" if enable_pwa else "",
            "og_image": og_ref,
            "og_description": og_description or web_sec.get("og_description", ""),
            "ghost": resolved_ghost,
            "audio_wasm": str(audio_wasm) if (audio_wasm is not None and audio_wasm.is_file()) else "",
            "embed_snippet": snippet,
            "deploy": deploy,
            "dry_run": dry_run,
            "commands": commands,
            "artifacts": [Path(a).name for a in artifacts],
        }
        mpath = dest / "publish-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        return {"ok": True, "target": target, "out_dir": str(dest), "artifacts": artifacts, "commands": commands, "executed": executed, "manifest": manifest}

    if target == "steamdeck":
        payload = _stage_native_release_payload(
            proj, slug, kebab, proj_sec, entry_file,
            dest / "bin", dest / "lib", dest, root, dry_run, commands, executed,
            symbols_dir=symbols_dir,
        )
        res_str = resolution or deck_sec.get("resolution", "1280x800")
        m_res = re.match(r"^(\d+)x(\d+)$", res_str)
        res_w, res_h = (m_res.group(1), m_res.group(2)) if m_res else ("1280", "800")
        launch_script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'export LD_LIBRARY_PATH="$HERE/lib:${LD_LIBRARY_PATH:-}"\n'
            "export FLINT_STEAMDECK=1\n"
            f'BIN="$HERE/bin/{slug}"\n'
            'if command -v gamescope >/dev/null 2>&1; then\n'
            f'    exec gamescope -w {res_w} -h {res_h} -f -r 60 -- "$BIN" "$@"\n'
            "else\n"
            '    exec "$BIN" "$@"\n'
            "fi\n"
        )
        launch_path = dest / "launch-steamdeck.sh"
        _write_text_file(launch_path, launch_script, executable=True)
        artifacts.append(str(launch_path))

        vdf_path = dest / f"steam_input_{slug}.vdf"
        _write_text_file(vdf_path, _build_steam_input_vdf(title, slug))
        artifacts.append(str(vdf_path))

        dest_remote = remote_dir or f"/home/deck/Games/Flint/{kebab}"
        if ssh_target:
            mkdir_cmd = ["ssh", ssh_target, f"mkdir -p {dest_remote}"]
            rsync_cmd = ["rsync", "-avz", f"{dest}/", f"{ssh_target}:{dest_remote}/"]
            commands.extend([mkdir_cmd, rsync_cmd])
            if not dry_run:
                for c in (mkdir_cmd, rsync_cmd):
                    res = subprocess.run(c, capture_output=True, text=True, check=False)
                    executed.append({"cmd": c, "returncode": res.returncode, "stderr": res.stderr.strip()})
                    if res.returncode != 0:
                        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(c)}: {res.stderr.strip()}")

        manifest = {
            "target": "steamdeck",
            "name": kebab,
            "title": title,
            "version": app_ver,
            "resolution": f"{res_w}x{res_h}",
            "launch_script": launch_path.name,
            "steam_input_vdf": vdf_path.name,
            "ssh_target": ssh_target,
            "remote_dir": dest_remote if ssh_target else "",
            "profile_capture_hint": f"flint studio --capture --ssh {ssh_target}" if ssh_target else "",
            "binary_staged": payload["binary_staged"],
            "libs_bundled": payload["libs_bundled"],
            "flpk_staged": payload["flpk_staged"],
            "dry_run": dry_run,
            "commands": commands,
        }
        mpath = dest / "steamdeck-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        return {"ok": True, "target": target, "out_dir": str(dest), "artifacts": artifacts, "commands": commands, "executed": executed, "manifest": manifest}

    if target == "appimage":
        appdir = dest / f"{slug}.AppDir"
        payload = _stage_native_release_payload(
            proj, slug, kebab, proj_sec, entry_file,
            appdir / "usr" / "bin", appdir / "usr" / "lib", appdir / "usr" / "share" / "flint",
            root, dry_run, commands, executed,
            symbols_dir=symbols_dir,
        )

        apprun = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'export LD_LIBRARY_PATH="$HERE/usr/lib:${LD_LIBRARY_PATH:-}"\n'
            f'exec "$HERE/usr/bin/{slug}" "$@"\n'
        )
        apprun_path = appdir / "AppRun"
        _write_text_file(apprun_path, apprun, executable=True)
        artifacts.append(str(apprun_path))

        desktop = (
            "[Desktop Entry]\n"
            "Type=Application\n"
            f"Name={title}\n"
            f"Exec={slug}\n"
            f"Icon={slug}\n"
            "Categories=Game;Graphics;\n"
            "Terminal=false\n"
        )
        desktop_path = appdir / f"{slug}.desktop"
        _write_text_file(desktop_path, desktop)
        artifacts.append(str(desktop_path))

        icon_path = appdir / f"{slug}.png"
        _generate_card_png(icon_path, 256, 256)
        artifacts.append(str(icon_path))

        appimage_arch = _host_appimage_arch()
        out_appimage = dest / f"{kebab}-{app_ver}-{appimage_arch}.AppImage"
        appimage_cmd = ["appimagetool", str(appdir), str(out_appimage)]
        commands.append(appimage_cmd)
        bundle_built = False
        bundle_error = ""
        if not dry_run and not dir_only:
            ai_bin = shutil.which("appimagetool")
            if not ai_bin:
                bundle_error = (
                    "appimagetool not found on PATH; cannot build .AppImage bundle "
                    "(install appimagetool or pass --dir-only / --dry-run to stage AppDir only)."
                )
            else:
                exec_ai_cmd = [ai_bin, str(appdir), str(out_appimage)]
                res = subprocess.run(exec_ai_cmd, capture_output=True, text=True, check=False)
                executed.append({"cmd": appimage_cmd, "returncode": res.returncode, "stderr": res.stderr.strip()})
                if res.returncode != 0 or not out_appimage.is_file():
                    detail = (res.stderr or res.stdout or "").strip()
                    bundle_error = (
                        f"appimagetool failed (exit {res.returncode}): {detail}"
                        if detail
                        else f"appimagetool failed (exit {res.returncode}) and did not produce {out_appimage}"
                    )
                else:
                    bundle_built = True
                    artifacts.append(str(out_appimage))
                    sha_ai = _write_sha256sums(dest, [out_appimage])
                    artifacts.append(str(sha_ai))

        manifest = {
            "target": "appimage",
            "name": kebab,
            "title": title,
            "version": app_ver,
            "arch": appimage_arch,
            "appdir": str(appdir),
            "output_appimage": str(out_appimage),
            "bundle_built": bundle_built,
            "dir_only": dir_only,
            "binary_staged": payload["binary_staged"],
            "libs_bundled": payload["libs_bundled"],
            "flpk_staged": payload["flpk_staged"],
            "dry_run": dry_run,
            "commands": commands,
        }
        if bundle_error:
            manifest["error"] = bundle_error
        mpath = dest / "appimage-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        ok = (not bundle_error)
        out_rep: Dict[str, Any] = {
            "ok": ok,
            "target": target,
            "out_dir": str(dest),
            "bundle_built": bundle_built,
            "artifacts": artifacts,
            "commands": commands,
            "executed": executed,
            "manifest": manifest,
        }
        if bundle_error:
            out_rep["error"] = bundle_error
        return out_rep

    if target == "flatpak":
        payload = _stage_native_release_payload(
            proj, slug, kebab, proj_sec, entry_file,
            dest / "bin", dest / "lib", dest / "share",
            root, dry_run, commands, executed,
            symbols_dir=symbols_dir,
        )
        yml_text = (
            f"app-id: {resolved_app_id}\n"
            "runtime: org.freedesktop.Platform\n"
            "runtime-version: '24.08'\n"
            "sdk: org.freedesktop.Sdk\n"
            f"command: {slug}\n"
            "finish-args:\n"
            "  - --share=ipc\n"
            "  - --socket=wayland\n"
            "  - --socket=fallback-x11\n"
            "  - --device=dri\n"
            "  - --socket=pulseaudio\n"
            "  - --device=all\n"
            "modules:\n"
            f"  - name: {kebab}\n"
            "    buildsystem: simple\n"
            "    build-commands:\n"
            f"      - install -Dm755 bin/{slug} /app/bin/{slug}\n"
            "      - if [ -d lib ] && [ \"$(ls -A lib 2>/dev/null)\" ]; then mkdir -p /app/lib && cp -a lib/* /app/lib/; fi\n"
            "      - if [ -d share ] && [ \"$(ls -A share 2>/dev/null)\" ]; then mkdir -p /app/share/flint && cp -a share/* /app/share/flint/; fi\n"
            f"      - install -Dm644 {resolved_app_id}.desktop /app/share/applications/{resolved_app_id}.desktop\n"
            f"      - install -Dm644 {resolved_app_id}.metainfo.xml /app/share/metainfo/{resolved_app_id}.metainfo.xml\n"
            "    sources:\n"
            "      - type: dir\n"
            "        path: .\n"
        )
        yml_path = dest / f"{resolved_app_id}.yml"
        _write_text_file(yml_path, yml_text)
        artifacts.append(str(yml_path))

        desktop_path = dest / f"{resolved_app_id}.desktop"
        _write_text_file(
            desktop_path,
            (
                "[Desktop Entry]\n"
                "Type=Application\n"
                f"Name={title}\n"
                f"Exec={slug}\n"
                f"Icon={resolved_app_id}\n"
                "Categories=Game;Graphics;\n"
            ),
        )
        artifacts.append(str(desktop_path))

        metainfo_path = dest / f"{resolved_app_id}.metainfo.xml"
        _write_text_file(
            metainfo_path,
            (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<component type="desktop-application">\n'
                f"  <id>{resolved_app_id}</id>\n"
                f"  <name>{title}</name>\n"
                "  <summary>Built with Flint Engine v5</summary>\n"
                "  <metadata_license>CC0-1.0</metadata_license>\n"
                "  <project_license>Apache-2.0</project_license>\n"
                "</component>\n"
            ),
        )
        artifacts.append(str(metainfo_path))

        repo_dir = dest / "repo"
        out_flatpak = dest / f"{kebab}-{app_ver}.flatpak"
        fp_cmd = ["flatpak-builder", "--force-clean", f"--repo={repo_dir}", str(dest / "build-dir"), str(yml_path)]
        bundle_cmd = ["flatpak", "build-bundle", str(repo_dir), str(out_flatpak), resolved_app_id]
        commands.extend([fp_cmd, bundle_cmd])
        bundle_built = False
        bundle_error = ""
        if not dry_run and not dir_only:
            fpb_bin = shutil.which("flatpak-builder")
            if not fpb_bin:
                bundle_error = (
                    "flatpak-builder not found on PATH; cannot build Flatpak bundle "
                    "(install flatpak-builder or pass --dir-only / --dry-run to stage manifest only)."
                )
            else:
                exec_fp_cmd = [fpb_bin, "--force-clean", f"--repo={repo_dir}", str(dest / "build-dir"), str(yml_path)]
                res = subprocess.run(exec_fp_cmd, cwd=str(dest), capture_output=True, text=True, check=False)
                executed.append({"cmd": fp_cmd, "returncode": res.returncode, "stderr": res.stderr.strip()})
                if res.returncode != 0:
                    detail = (res.stderr or res.stdout or "").strip()
                    bundle_error = (
                        f"flatpak-builder failed (exit {res.returncode}): {detail}"
                        if detail
                        else f"flatpak-builder failed (exit {res.returncode})"
                    )
                else:
                    fp_bin = shutil.which("flatpak")
                    if not fp_bin:
                        bundle_error = (
                            "flatpak CLI not found on PATH; cannot export single-file .flatpak bundle "
                            "via `flatpak build-bundle`."
                        )
                    else:
                        exec_bundle_cmd = [fp_bin, "build-bundle", str(repo_dir), str(out_flatpak), resolved_app_id]
                        bres = subprocess.run(exec_bundle_cmd, cwd=str(dest), capture_output=True, text=True, check=False)
                        executed.append({"cmd": bundle_cmd, "returncode": bres.returncode, "stderr": bres.stderr.strip()})
                        if bres.returncode != 0 or not out_flatpak.is_file():
                            detail = (bres.stderr or bres.stdout or "").strip()
                            bundle_error = (
                                f"flatpak build-bundle failed (exit {bres.returncode}): {detail}"
                                if detail
                                else f"flatpak build-bundle failed (exit {bres.returncode}) and did not produce {out_flatpak}"
                            )
                        else:
                            bundle_built = True
                            artifacts.append(str(out_flatpak))
                            sha_fp = _write_sha256sums(dest, [out_flatpak])
                            artifacts.append(str(sha_fp))
        manifest = {
            "target": "flatpak",
            "app_id": resolved_app_id,
            "manifest_yml": yml_path.name,
            "output_flatpak": str(out_flatpak),
            "bundle_built": bundle_built,
            "dir_only": dir_only,
            "version": app_ver,
            "binary_staged": payload["binary_staged"],
            "libs_bundled": payload["libs_bundled"],
            "flpk_staged": payload["flpk_staged"],
            "dry_run": dry_run,
            "commands": commands,
        }
        if bundle_error:
            manifest["error"] = bundle_error
        mpath = dest / "flatpak-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        ok = (not bundle_error)
        fp_rep: Dict[str, Any] = {
            "ok": ok,
            "target": target,
            "out_dir": str(dest),
            "bundle_built": bundle_built,
            "artifacts": artifacts,
            "commands": commands,
            "executed": executed,
            "manifest": manifest,
        }
        if bundle_error:
            fp_rep["error"] = bundle_error
        return fp_rep

    if target == "windows":
        win_bin_dir = dest / "bin"
        exe_name = f"{slug}.exe"
        payload = _stage_native_release_payload(
            proj=proj,
            slug=slug,
            kebab=kebab,
            proj_sec=proj_sec,
            entry_file=entry_file,
            bin_dir=win_bin_dir,
            lib_dir=win_bin_dir,
            assets_dir=dest,
            root=root,
            dry_run=dry_run,
            commands=commands,
            executed=executed,
            symbols_dir=symbols_dir,
            target_os="windows",
            title=title,
        )
        run_bat = f'@echo off\r\nsetlocal\r\n"%~dp0bin\\{exe_name}" %*\r\n'
        bat_path = dest / "run.bat"
        _write_text_file(bat_path, run_bat)
        artifacts.append(str(bat_path))
        vdf_steam = (
            '"AppBuild"\n{\n'
            f'  "Desc" "{title} {app_ver} (Windows)"\n'
            f'  "ContentRoot" "{dest}"\n'
            '  "BuildOutput" "./steam_out"\n}\n'
        )
        vdf_path = dest / f"steampipe_{slug}_windows.vdf"
        _write_text_file(vdf_path, vdf_steam)
        artifacts.append(str(vdf_path))
        nsis_path = dest / f"{kebab}-{app_ver}-installer.nsi"
        nsis_script = (
            f'!define APP_NAME "{title}"\r\n'
            f'!define APP_VERSION "{app_ver}"\r\n'
            f'!define APP_EXE "bin\\{exe_name}"\r\n'
            f'OutFile "{kebab}-{app_ver}-setup.exe"\r\n'
            f'InstallDir "$PROGRAMFILES64\\{title}"\r\n'
            'Section "Install"\r\n'
            '  SetOutPath "$INSTDIR"\r\n'
            '  File /r "bin"\r\n'
            '  File "run.bat"\r\n'
            '  File /nonfatal "flint.toml"\r\n'
            '  File /nonfatal "assets.flpk"\r\n'
            '  File /nonfatal /r "assets"\r\n'
            '  WriteUninstaller "$INSTDIR\\Uninstall.exe"\r\n'
            'SectionEnd\r\n'
        )
        _write_text_file(nsis_path, nsis_script)
        artifacts.append(str(nsis_path))
        win_cert = os.environ.get("WINDOWS_SIGN_CERT", "").strip()
        win_pwd = os.environ.get("WINDOWS_SIGN_PASSWORD", "").strip()
        win_ts = os.environ.get("WINDOWS_TIMESTAMP_URL", "http://timestamp.digicert.com").strip()
        sign_targets = [str(win_bin_dir / exe_name)]
        if (win_bin_dir / "gameplay.dll").is_file() or payload.get("gameplay_bundled"):
            sign_targets.append(str(win_bin_dir / "gameplay.dll"))
        sign_cmd_exec: List[str] = ["signtool", "sign", "/fd", "SHA256", "/tr", win_ts, "/td", "SHA256"]
        sign_cmd_log: List[str] = ["signtool", "sign", "/fd", "SHA256", "/tr", win_ts, "/td", "SHA256"]
        if win_cert:
            sign_cmd_exec.extend(["/f", win_cert])
            sign_cmd_log.extend(["/f", win_cert])
            if win_pwd:
                sign_cmd_exec.extend(["/p", win_pwd])
                sign_cmd_log.extend(["/p", "***"])
        else:
            sign_cmd_log.extend(["/f", "<WINDOWS_SIGN_CERT>"])
        sign_cmd_exec.extend(sign_targets)
        sign_cmd_log.extend(sign_targets)
        commands.append(sign_cmd_log)
        win_signed = False
        if not dry_run and os.environ.get("FLINT_SIGN_RELEASE") == "1":
            if not win_cert:
                raise RuntimeError(
                    "FLINT_SIGN_RELEASE=1 on Windows requires WINDOWS_SIGN_CERT (PFX/PKCS#12 certificate path); "
                    "refusing unsigned/ad-hoc Windows release."
                )
            if sys.platform.startswith("win"):
                if not shutil.which("signtool"):
                    raise RuntimeError("FLINT_SIGN_RELEASE=1 requires `signtool` on PATH.")
                subprocess.run(sign_cmd_exec, check=True)
                executed.append({"cmd": sign_cmd_log, "returncode": 0, "stderr": ""})
                win_signed = True
        out_zip = dest / f"{kebab}-{app_ver}-win64.zip"
        bundle_built = False
        sha_path: Optional[Path] = None
        if not dry_run and not dir_only:
            with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for root_dp, _dirs, fnames in os.walk(dest):
                    for fn in sorted(fnames):
                        fp = Path(root_dp) / fn
                        if fp.resolve() == out_zip.resolve() or fn in ("SHA256SUMS.txt", "windows-manifest.json"):
                            continue
                        rel = fp.resolve().relative_to(dest.resolve()).as_posix()
                        zf.write(fp, arcname=f"{kebab}-{app_ver}/{rel}")
            bundle_built = out_zip.is_file()
            if bundle_built:
                artifacts.append(str(out_zip))
            hash_targets = [out_zip, win_bin_dir / exe_name, bat_path, nsis_path]
            if (win_bin_dir / "gameplay.dll").is_file():
                hash_targets.append(win_bin_dir / "gameplay.dll")
            sha_path = _write_sha256sums(dest, hash_targets)
            artifacts.append(str(sha_path))
        manifest = {
            "target": "windows",
            "name": kebab,
            "title": title,
            "version": app_ver,
            "executable": f"bin/{exe_name}",
            "portable_zip": str(out_zip),
            "sha256sums": str(sha_path) if sha_path is not None else str(dest / "SHA256SUMS.txt"),
            "nsis_script": str(nsis_path),
            "bundle_built": bundle_built,
            "dir_only": dir_only,
            "binary_staged": payload["binary_staged"],
            "libs_bundled": payload["libs_bundled"],
            "gameplay_bundled": payload["gameplay_bundled"],
            "flpk_staged": payload["flpk_staged"],
            "assets_staged": payload["assets_staged"],
            "signing_configured": bool(win_cert),
            "signed": win_signed,
            "steampipe_vdf": vdf_path.name,
            "dry_run": dry_run,
            "commands": commands,
        }
        mpath = dest / "windows-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        return {
            "ok": True,
            "target": target,
            "out_dir": str(dest),
            "bundle_built": bundle_built,
            "artifacts": artifacts,
            "commands": commands,
            "executed": executed,
            "manifest": manifest,
        }

    if target == "macos":
        app_bundle = dest / f"{title}.app"
        contents = app_bundle / "Contents"
        macos_bin_dir = contents / "MacOS"
        macos_fw_dir = contents / "Frameworks"
        macos_res_dir = contents / "Resources"
        payload = _stage_native_release_payload(
            proj=proj,
            slug=slug,
            kebab=kebab,
            proj_sec=proj_sec,
            entry_file=entry_file,
            bin_dir=macos_bin_dir,
            lib_dir=macos_fw_dir,
            assets_dir=macos_res_dir,
            root=root,
            dry_run=dry_run,
            commands=commands,
            executed=executed,
            symbols_dir=symbols_dir,
            target_os="macos",
            title=title,
        )
        info_plist = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
            '<plist version="1.0"><dict>\n'
            f"  <key>CFBundleName</key><string>{title}</string>\n"
            f"  <key>CFBundleIdentifier</key><string>{resolved_app_id}</string>\n"
            f"  <key>CFBundleVersion</key><string>{app_ver}</string>\n"
            f"  <key>CFBundleExecutable</key><string>{slug}</string>\n"
            "  <key>CFBundlePackageType</key><string>APPL</string>\n"
            "  <key>NSHighResolutionCapable</key><true/>\n"
            "</dict></plist>\n"
        )
        plist_path = contents / "Info.plist"
        _write_text_file(plist_path, info_plist)
        artifacts.append(str(plist_path))
        apple_identity = os.environ.get("APPLE_SIGNING_IDENTITY", "").strip()
        notary_profile = os.environ.get("APPLE_NOTARY_PROFILE", "").strip()
        allow_adhoc = os.environ.get("FLINT_ALLOW_ADHOC_SIGN", "") == "1"
        if apple_identity:
            sign_identity_arg = apple_identity
            sign_cmd = ["codesign", "--deep", "--force", "--timestamp", "--options", "runtime", "--sign", sign_identity_arg, str(app_bundle)]
        elif allow_adhoc:
            sign_identity_arg = "-"
            sign_cmd = ["codesign", "--deep", "--force", "--options", "runtime", "--sign", "-", str(app_bundle)]
        else:
            sign_identity_arg = ""
            sign_cmd = ["codesign", "--deep", "--force", "--timestamp", "--options", "runtime", "--sign", "<APPLE_SIGNING_IDENTITY>", str(app_bundle)]
        commands.append(sign_cmd)
        notary_zip = dest / f"{slug}-notary.zip"
        if notary_profile:
            commands.append(["ditto", "-c", "-k", "--keepParent", str(app_bundle), str(notary_zip)])
            commands.append(["xcrun", "notarytool", "submit", str(notary_zip), "--keychain-profile", notary_profile, "--wait"])
            commands.append(["xcrun", "stapler", "staple", str(app_bundle)])
        mac_signed = False
        mac_notarized = False
        if not dry_run and os.environ.get("FLINT_SIGN_RELEASE") == "1":
            if not sign_identity_arg:
                raise RuntimeError(
                    "FLINT_SIGN_RELEASE=1 on macOS requires APPLE_SIGNING_IDENTITY (Developer ID Application) "
                    "to avoid silent ad-hoc signing (set FLINT_ALLOW_ADHOC_SIGN=1 only for local dev testing)."
                )
            if sys.platform == "darwin":
                if not shutil.which("codesign"):
                    raise RuntimeError("FLINT_SIGN_RELEASE=1 requires `codesign` on PATH.")
                subprocess.run(sign_cmd, check=True)
                executed.append({"cmd": sign_cmd, "returncode": 0, "stderr": ""})
                mac_signed = True
                if notary_profile:
                    if not shutil.which("xcrun"):
                        raise RuntimeError("APPLE_NOTARY_PROFILE requires `xcrun` on PATH.")
                    ditto_cmd = ["ditto", "-c", "-k", "--keepParent", str(app_bundle), str(notary_zip)]
                    submit_cmd = ["xcrun", "notarytool", "submit", str(notary_zip), "--keychain-profile", notary_profile, "--wait"]
                    staple_cmd = ["xcrun", "stapler", "staple", str(app_bundle)]
                    for ncmd in (ditto_cmd, submit_cmd, staple_cmd):
                        subprocess.run(ncmd, check=True)
                        executed.append({"cmd": ncmd, "returncode": 0, "stderr": ""})
                    mac_notarized = True
        out_dmg = dest / f"{kebab}-{app_ver}-macos.dmg"
        dmg_cmd = ["hdiutil", "create", "-volname", title, "-srcfolder", str(app_bundle), "-ov", "-format", "UDZO", str(out_dmg)]
        commands.append(dmg_cmd)
        if apple_identity:
            dmg_sign_cmd = ["codesign", "--force", "--timestamp", "--sign", sign_identity_arg, str(out_dmg)]
        elif allow_adhoc:
            dmg_sign_cmd = ["codesign", "--force", "--sign", "-", str(out_dmg)]
        else:
            dmg_sign_cmd = ["codesign", "--force", "--timestamp", "--sign", "<APPLE_SIGNING_IDENTITY>", str(out_dmg)]
        commands.append(dmg_sign_cmd)
        dmg_submit_cmd = ["xcrun", "notarytool", "submit", str(out_dmg), "--keychain-profile", notary_profile, "--wait"] if notary_profile else []
        dmg_staple_cmd = ["xcrun", "stapler", "staple", str(out_dmg)] if notary_profile else []
        if notary_profile:
            commands.append(dmg_submit_cmd)
            commands.append(dmg_staple_cmd)
        bundle_built = False
        dmg_signed = False
        dmg_notarized = False
        dmg_error = ""
        dmg_note = ""
        if not dry_run and not dir_only:
            if sys.platform == "darwin":
                if not shutil.which("hdiutil"):
                    dmg_error = "hdiutil not found on PATH on macOS; cannot create .dmg distributor."
                else:
                    dres = subprocess.run(dmg_cmd, capture_output=True, text=True, check=False)
                    executed.append({"cmd": dmg_cmd, "returncode": dres.returncode, "stderr": dres.stderr.strip()})
                    if dres.returncode != 0 or not out_dmg.is_file():
                        detail = (dres.stderr or dres.stdout or "").strip()
                        dmg_error = (
                            f"hdiutil create failed (exit {dres.returncode}): {detail}"
                            if detail
                            else f"hdiutil create failed (exit {dres.returncode}) and did not produce {out_dmg}"
                        )
                    else:
                        bundle_built = True
                        if os.environ.get("FLINT_SIGN_RELEASE") == "1" and sign_identity_arg:
                            if not shutil.which("codesign"):
                                raise RuntimeError("FLINT_SIGN_RELEASE=1 requires `codesign` on PATH for outer .dmg signing.")
                            subprocess.run(dmg_sign_cmd, check=True)
                            executed.append({"cmd": dmg_sign_cmd, "returncode": 0, "stderr": ""})
                            dmg_signed = True
                            if notary_profile:
                                if not shutil.which("xcrun"):
                                    raise RuntimeError("APPLE_NOTARY_PROFILE requires `xcrun` on PATH for outer .dmg notarization.")
                                for ncmd in (dmg_submit_cmd, dmg_staple_cmd):
                                    subprocess.run(ncmd, check=True)
                                    executed.append({"cmd": ncmd, "returncode": 0, "stderr": ""})
                                dmg_notarized = True
                        artifacts.append(str(out_dmg))
            else:
                dmg_note = "hdiutil requires macOS host; .app bundle staged (run on macOS to emit .dmg)"
        sha_path_mac: Optional[Path] = None
        if not dry_run:
            mac_hash_targets = [macos_bin_dir / slug, plist_path]
            if out_dmg.is_file():
                mac_hash_targets.append(out_dmg)
            sha_path_mac = _write_sha256sums(dest, mac_hash_targets)
            artifacts.append(str(sha_path_mac))
        manifest = {
            "target": "macos",
            "name": kebab,
            "title": title,
            "app_id": resolved_app_id,
            "version": app_ver,
            "app_bundle": str(app_bundle),
            "output_dmg": str(out_dmg),
            "sha256sums": str(sha_path_mac) if sha_path_mac is not None else str(dest / "SHA256SUMS.txt"),
            "bundle_built": bundle_built,
            "dir_only": dir_only,
            "binary_staged": payload["binary_staged"],
            "libs_bundled": payload["libs_bundled"],
            "gameplay_bundled": payload["gameplay_bundled"],
            "rpath_hardened": payload["rpath_hardened"],
            "flpk_staged": payload["flpk_staged"],
            "assets_staged": payload["assets_staged"],
            "signing_identity_set": bool(apple_identity),
            "notarization_configured": bool(notary_profile),
            "signed": mac_signed,
            "notarized": mac_notarized,
            "dmg_signed": dmg_signed,
            "dmg_notarized": dmg_notarized,
            "dry_run": dry_run,
            "commands": commands,
        }
        if dmg_note:
            manifest["dmg_note"] = dmg_note
        if dmg_error:
            manifest["error"] = dmg_error
        mpath = dest / "macos-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        ok = (not dmg_error)
        mac_rep: Dict[str, Any] = {
            "ok": ok,
            "target": target,
            "out_dir": str(dest),
            "bundle_built": bundle_built,
            "dmg_signed": dmg_signed,
            "dmg_notarized": dmg_notarized,
            "artifacts": artifacts,
            "commands": commands,
            "executed": executed,
            "manifest": manifest,
        }
        if dmg_error:
            mac_rep["error"] = dmg_error
        return mac_rep

    if target == "server":
        srv_bin_dir = dest / "bin"
        srv_lib_dir = dest / "lib"
        srv_bin_dir.mkdir(parents=True, exist_ok=True)
        srv_lib_dir.mkdir(parents=True, exist_ok=True)
        payload = _stage_native_release_payload(
            proj, slug, kebab, proj_sec, entry_file,
            srv_bin_dir, srv_lib_dir, dest,
            root, dry_run, commands, executed,
            symbols_dir=symbols_dir,
        )
        server_toml = (
            "[server]\n"
            f'name = "{kebab}"\n'
            f'version = "{app_ver}"\n'
            "headless = true\n"
            "udp_port = 7777\n"
            "max_clients = 64\n"
            "tick_hz = 60\n"
            "disable_gpu = true\n"
            "disable_audio = true\n"
        )
        srv_cfg_path = dest / "server.toml"
        _write_text_file(srv_cfg_path, server_toml)
        artifacts.append(str(srv_cfg_path))
        start_sh = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'export LD_LIBRARY_PATH="$HERE/lib:${LD_LIBRARY_PATH:-}"\n'
            "export FLINT_HEADLESS=1\n"
            "export FLINT_NO_GPU=1\n"
            "export FLINT_NO_AUDIO=1\n"
            f'exec "$HERE/bin/{slug}" --headless --config "$HERE/server.toml" "$@"\n'
        )
        start_sh_path = dest / "start-server.sh"
        _write_text_file(start_sh_path, start_sh, executable=True)
        artifacts.append(str(start_sh_path))
        bin_sha256 = ""
        staged_bin_path = srv_bin_dir / slug
        if staged_bin_path.is_file():
            bin_sha256 = hashlib.sha256(staged_bin_path.read_bytes()).hexdigest()
        manifest = {
            "target": "server",
            "name": kebab,
            "version": app_ver,
            "headless": True,
            "executable": f"bin/{slug}",
            "binary_staged": payload["binary_staged"],
            "binary_sha256": bin_sha256,
            "libs_bundled": len(payload["libs_bundled"]),
            "flpk_staged": payload["flpk_staged"],
            "config": srv_cfg_path.name,
            "launcher": start_sh_path.name,
            "dry_run": dry_run,
            "commands": commands,
        }
        mpath = dest / "server-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        return {"ok": True, "target": target, "out_dir": str(dest), "artifacts": artifacts, "commands": commands, "executed": executed, "manifest": manifest}

    # itch — builds HTML5 (WebGPU+WASM+PWA), Linux, Windows, and/or macOS bundles & zips them for itch.io / butler (#108)
    if itch_channel == "both":
        channels = ["html5", "linux"]
    elif itch_channel == "all":
        channels = ["html5", "linux", "windows", "macos"]
    elif itch_channel in ("html5", "linux", "windows", "macos"):
        channels = [itch_channel]
    else:
        raise ValueError(
            f"Unknown itch channel '{itch_channel}'. Expected one of: html5, linux, windows, macos, both, all"
        )

    itch_actions: List[str] = []
    if "linux" in channels:
        itch_actions.append('[[actions]]\nname = "play"\npath = "run.sh"\nplatform = "linux"\n')
    if "windows" in channels:
        itch_actions.append('[[actions]]\nname = "play"\npath = "run.bat"\nplatform = "windows"\n')
    if "macos" in channels:
        itch_actions.append(f'[[actions]]\nname = "play"\npath = "{title}.app"\nplatform = "osx"\n')
    if "html5" in channels:
        itch_actions.append('[[actions]]\nname = "web"\npath = "web/index.html"\nscope = "profile:me"\n')
    itch_toml = "\n".join(itch_actions)
    itch_path = dest / ".itch.toml"
    _write_text_file(itch_path, itch_toml)
    artifacts.append(str(itch_path))

    butler_target = f"{itch_user}/{itch_game}" if (itch_user and itch_game) else f"<user>/{kebab}"

    html5_dir = dest / "web"
    html5_zip = dest / f"{kebab}-{app_ver}-html5.zip"
    html5_zip_built = False
    if "html5" in channels:
        web_rep = publish_project(
            "web",
            project_dir=proj,
            out_dir=html5_dir,
            name=raw_name,
            app_id=resolved_app_id,
            version=app_ver,
            dry_run=dry_run,
            hosted=hosted,
            pwa=True,
            scene_bin=scene_bin,
            entry_file=entry_file,
            og_image=og_image,
            og_description=og_description,
            og_url=og_url,
            ghost=ghost,
            audio_wasm=audio_wasm,
            world_wasm=world_wasm,
            pcg_wasm=pcg_wasm, unified_world_pcg=unified_world_pcg, wasm_assets=wasm_assets,
            simd_world_wasm=simd_world_wasm, simd_pcg_wasm=simd_pcg_wasm,
            custom_wgsl=custom_wgsl,
            room=room,
            relay=relay,
            root=root,
        )
        commands.extend(web_rep.get("commands", []))
        executed.extend(web_rep.get("executed", []))
        if not dry_run and (html5_dir / "index.html").is_file():
            with zipfile.ZipFile(html5_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for file_path in sorted(html5_dir.rglob("*")):
                    if file_path.is_file() and not _is_excluded_itch_archive(file_path, html5_dir):
                        zf.write(file_path, arcname=file_path.relative_to(html5_dir).as_posix())
            html5_zip_built = True
            artifacts.append(str(html5_zip))
        artifacts.append(str(html5_dir / "index.html"))

    linux_dir = dest / "linux"
    linux_zip = dest / f"{kebab}-{app_ver}-linux.zip"
    linux_zip_built = False
    if "linux" in channels:
        (linux_dir / "bin").mkdir(parents=True, exist_ok=True)
        (linux_dir / "lib").mkdir(parents=True, exist_ok=True)
        linux_itch_toml = (
            "[[actions]]\n"
            'name = "play"\n'
            'path = "run.sh"\n'
            'platform = "linux"\n'
        )
        _write_text_file(linux_dir / ".itch.toml", linux_itch_toml)
        run_sh = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'export LD_LIBRARY_PATH="$HERE/lib:${LD_LIBRARY_PATH:-}"\n'
            f'exec "$HERE/bin/{slug}" "$@"\n'
        )
        run_sh_path = linux_dir / "run.sh"
        _write_text_file(run_sh_path, run_sh, executable=True)
        payload = _stage_native_release_payload(
            proj, slug, kebab, proj_sec, entry_file,
            linux_dir / "bin", linux_dir / "lib", linux_dir,
            root, dry_run, commands, executed,
            symbols_dir=symbols_dir,
        )
        staged_bin = payload["binary_staged"]
        linux_manifest_txt = (
            f"name={kebab}\n"
            f"version={app_ver}\n"
            f"platform=linux\n"
            f"entrypoint=bin/{slug}\n"
            f"binary_staged={'true' if staged_bin else 'false'}\n"
            f"libs_bundled={len(payload['libs_bundled'])}\n"
            f"flpk_staged={'true' if payload['flpk_staged'] else 'false'}\n"
        )
        _write_text_file(linux_dir / "MANIFEST.txt", linux_manifest_txt)
        artifacts.append(str(run_sh_path))
        if not dry_run:
            with zipfile.ZipFile(linux_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for file_path in sorted(linux_dir.rglob("*")):
                    if file_path.is_file() and not _is_excluded_itch_archive(file_path, linux_dir):
                        zf.write(file_path, arcname=file_path.relative_to(linux_dir).as_posix())
            linux_zip_built = True
            artifacts.append(str(linux_zip))

    windows_dir = dest / "windows"
    windows_zip = dest / f"{kebab}-{app_ver}-windows.zip"
    windows_zip_built = False
    if "windows" in channels:
        win_rep = publish_project(
            "windows",
            project_dir=proj,
            out_dir=windows_dir,
            name=raw_name,
            app_id=resolved_app_id,
            version=app_ver,
            dry_run=dry_run,
            entry_file=entry_file,
            symbols_dir=symbols_dir,
            root=root,
        )
        commands.extend(win_rep.get("commands", []))
        executed.extend(win_rep.get("executed", []))
        win_itch_toml = (
            "[[actions]]\n"
            'name = "play"\n'
            'path = "run.bat"\n'
            'platform = "windows"\n'
        )
        _write_text_file(windows_dir / ".itch.toml", win_itch_toml)
        artifacts.append(str(windows_dir / "run.bat"))
        if not dry_run:
            with zipfile.ZipFile(windows_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for file_path in sorted(windows_dir.rglob("*")):
                    if file_path.is_file() and not _is_excluded_itch_archive(file_path, windows_dir):
                        zf.write(file_path, arcname=file_path.relative_to(windows_dir).as_posix())
            windows_zip_built = True
            artifacts.append(str(windows_zip))

    macos_dir = dest / "macos"
    macos_zip = dest / f"{kebab}-{app_ver}-macos.zip"
    macos_zip_built = False
    if "macos" in channels:
        mac_rep = publish_project(
            "macos",
            project_dir=proj,
            out_dir=macos_dir,
            name=raw_name,
            app_id=resolved_app_id,
            version=app_ver,
            dry_run=dry_run,
            entry_file=entry_file,
            symbols_dir=symbols_dir,
            root=root,
        )
        commands.extend(mac_rep.get("commands", []))
        executed.extend(mac_rep.get("executed", []))
        mac_itch_toml = (
            "[[actions]]\n"
            'name = "play"\n'
            f'path = "{title}.app"\n'
            'platform = "osx"\n'
        )
        _write_text_file(macos_dir / ".itch.toml", mac_itch_toml)
        artifacts.append(str(macos_dir / f"{title}.app" / "Contents" / "Info.plist"))
        if not dry_run:
            with zipfile.ZipFile(macos_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for file_path in sorted(macos_dir.rglob("*")):
                    if file_path.is_file() and not _is_excluded_itch_archive(file_path, macos_dir):
                        zf.write(file_path, arcname=file_path.relative_to(macos_dir).as_posix())
            macos_zip_built = True
            artifacts.append(str(macos_zip))

    butler_cmds: List[List[str]] = []
    for ch in channels:
        if ch == "html5":
            push_src = str(html5_zip if html5_zip_built else html5_dir)
        elif ch == "linux":
            push_src = str(linux_zip if linux_zip_built else linux_dir)
        elif ch == "windows":
            push_src = str(windows_zip if windows_zip_built else windows_dir)
        elif ch == "macos":
            push_src = str(macos_zip if macos_zip_built else macos_dir)
        else:
            push_src = str(dest)
        cmd = ["butler", "push", push_src, f"{butler_target}:{ch}", "--userversion", app_ver]
        butler_cmds.append(cmd)
        commands.append(cmd)

    if not dry_run and itch_user and itch_game and shutil.which("butler"):
        for c in butler_cmds:
            res = subprocess.run(c, capture_output=True, text=True, check=False)
            executed.append({"cmd": c, "returncode": res.returncode})

    manifest = {
        "target": "itch",
        "name": kebab,
        "title": title,
        "version": app_ver,
        "itch_toml": itch_path.name,
        "channels": channels,
        "butler_target": butler_target,
        "html5_dir": "web" if "html5" in channels else "",
        "html5_zip": html5_zip.name if html5_zip_built else "",
        "linux_dir": "linux" if "linux" in channels else "",
        "linux_zip": linux_zip.name if linux_zip_built else "",
        "windows_dir": "windows" if "windows" in channels else "",
        "windows_zip": windows_zip.name if windows_zip_built else "",
        "macos_dir": "macos" if "macos" in channels else "",
        "macos_zip": macos_zip.name if macos_zip_built else "",
        "dry_run": dry_run,
        "commands": commands,
    }
    mpath = dest / "itch-manifest.json"
    _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
    artifacts.append(str(mpath))
    return {"ok": True, "target": target, "out_dir": str(dest), "artifacts": artifacts, "commands": commands, "executed": executed, "manifest": manifest}


COMMERCIAL_SAFE_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "ISC", "Unlicense"})

BUILTIN_MODEL_REGISTRY: List[Dict[str, Any]] = [
    {
        "id": "motionbricks-soma-v6",
        "filename": "mmm_v6_soma_fp32.onnx",
        "license": "Apache-2.0",
        "commercial_safe": True,
        "subsystem": "flint.ml.motionbricks",
        "sha256": "",
    },
    {
        "id": "rgbmocap-pose-v1",
        "filename": "rgbmocap_pose.onnx",
        "license": "MIT",
        "commercial_safe": True,
        "subsystem": "flint.ml.rgbmocap",
        "sha256": "",
    },
    {
        "id": "gemx-monocular-v1",
        "filename": "gemx_soma.onnx",
        "license": "Non-Commercial-Research",
        "commercial_safe": False,
        "subsystem": "flint.ml.gemx",
        "sha256": "",
    },
]


def inspect_models_registry(
    models_dir: Optional[Path] = None,
    *,
    require_commercial: bool = False,
    root: Path = ROOT,
) -> Dict[str, Any]:
    """Lists ML models, computes SHA-256 digests for present weights, and validates commercial licenses."""
    mdir = (models_dir if models_dir is not None else (root / "models")).resolve()
    entries: List[Dict[str, Any]] = []
    violations: List[str] = []
    seen_files: set[str] = set()
    for spec in BUILTIN_MODEL_REGISTRY:
        fpath = mdir / spec["filename"]
        present = fpath.is_file()
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest() if present else ""
        expected = spec.get("sha256", "")
        sha_ok = (not expected) or (digest == expected)
        lic = spec["license"]
        commercial_ok = lic in COMMERCIAL_SAFE_LICENSES
        if require_commercial and present and not commercial_ok:
            violations.append(f"{spec['id']} ({lic})")
        entries.append({
            "id": spec["id"],
            "filename": spec["filename"],
            "present": present,
            "sha256": digest,
            "sha256_ok": sha_ok,
            "license": lic,
            "commercial_safe": commercial_ok,
            "subsystem": spec["subsystem"],
        })
        seen_files.add(spec["filename"])

    # Also inspect any custom models/*.json manifests in `models_dir`
    if mdir.is_dir():
        for mf in sorted(mdir.glob("*.model.json")):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            fname = str(data.get("filename", ""))
            if not fname or fname in seen_files:
                continue
            fpath = mdir / fname
            present = fpath.is_file()
            digest = hashlib.sha256(fpath.read_bytes()).hexdigest() if present else ""
            expected = str(data.get("sha256", ""))
            sha_ok = (not expected) or (digest == expected)
            lic = str(data.get("license", "UNKNOWN"))
            commercial_ok = lic in COMMERCIAL_SAFE_LICENSES
            if require_commercial and (not commercial_ok or not sha_ok):
                violations.append(f"{data.get('id', fname)} (license={lic}, sha_ok={sha_ok})")
            entries.append({
                "id": str(data.get("id", mf.stem)),
                "filename": fname,
                "present": present,
                "sha256": digest,
                "sha256_ok": sha_ok,
                "license": lic,
                "commercial_safe": commercial_ok,
                "subsystem": str(data.get("subsystem", "custom")),
            })
            seen_files.add(fname)

    ok = (len(violations) == 0) and all(e["sha256_ok"] for e in entries)
    return {
        "ok": ok,
        "models_dir": str(mdir),
        "require_commercial": require_commercial,
        "models": entries,
        "violations": violations,
    }


_MOJO_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+(flint(?:\.[A-Za-z0-9_]+)*)", re.MULTILINE)
_MOJO_REL_IMPORT_RE = re.compile(r"^\s*from\s+(\.+)([A-Za-z0-9_.]*)", re.MULTILINE)
_MOJO_FROM_IMPORT_RE = re.compile(
    r"^[ \t]*from[ \t]+(\.+[A-Za-z0-9_.]*|flint(?:\.[A-Za-z0-9_]+)*)[ \t]+import[ \t]+"
    r"(?:\(([^)]*)\)|([^\n#;]+))",
    re.MULTILINE,
)


def _extract_imported_names(raw_names: str) -> List[str]:
    names: List[str] = []
    cleaned_lines = [line.split("#", 1)[0] for line in raw_names.splitlines()]
    joined = " ".join(cleaned_lines)
    for item in joined.split(","):
        tok = item.strip()
        if not tok:
            continue
        if " as " in tok:
            tok = tok.split(" as ", 1)[0].strip()
        if re.fullmatch(r"[A-Za-z0-9_]+", tok):
            names.append(tok)
    return names


def _collect_transitive_flint_deps(entry: Path, src_root: Path) -> List[Path]:
    seen: set[Path] = set()
    stack: List[Path] = [entry]
    deps: List[Path] = []
    while stack:
        cur = stack.pop()
        if cur in seen or not cur.is_file():
            continue
        seen.add(cur)
        deps.append(cur)
        try:
            txt = cur.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        clean_txt = "\n".join(line.split("#", 1)[0] for line in txt.splitlines())
        for m in _MOJO_IMPORT_RE.finditer(clean_txt):
            parts = m.group(1).split(".")
            cands = [
                src_root.joinpath(*parts).with_suffix(".mojo"),
                src_root.joinpath(*parts, "__init__.mojo"),
            ]
            if len(parts) > 1:
                cands.extend([
                    src_root.joinpath(*parts[:-1]).with_suffix(".mojo"),
                    src_root.joinpath(*parts[:-1], "__init__.mojo"),
                ])
            for cand in cands:
                if cand.is_file() and cand not in seen:
                    stack.append(cand)
        for m in _MOJO_REL_IMPORT_RE.finditer(clean_txt):
            dots = len(m.group(1))
            base = cur.parent
            for _ in range(dots - 1):
                base = base.parent
            rel_mod = m.group(2)
            parts = [p for p in rel_mod.split(".") if p] if rel_mod else []
            for cand in (
                base.joinpath(*parts).with_suffix(".mojo") if parts else base / "__init__.mojo",
                base.joinpath(*parts, "__init__.mojo"),
            ):
                if cand.is_file() and cand not in seen:
                    stack.append(cand)
        for m in _MOJO_FROM_IMPORT_RE.finditer(clean_txt):
            mod = m.group(1)
            raw_names = m.group(2) if m.group(2) is not None else (m.group(3) or "")
            names = _extract_imported_names(raw_names)
            if not names:
                continue
            if mod.startswith("."):
                dots = len(mod) - len(mod.lstrip("."))
                rel_mod = mod[dots:]
                base = cur.parent
                for _ in range(dots - 1):
                    base = base.parent
                parts = [p for p in rel_mod.split(".") if p] if rel_mod else []
                pkg_dir = base.joinpath(*parts) if parts else base
            else:
                pkg_dir = src_root.joinpath(*mod.split("."))
            for name in names:
                for cand in (
                    pkg_dir / f"{name}.mojo",
                    pkg_dir / name / "__init__.mojo",
                ):
                    if cand.is_file() and cand not in seen:
                        stack.append(cand)
    return deps


def _run_mojo_tool(
    argv: Sequence[str],
    *,
    name: str,
    description: str,
    actions: Sequence[str],
    tool_src_name: str,
    bin_name: str,
    dep_sources: Sequence[Path] = (),
    require_path: bool = False,
    path_help: str = "Target input file.",
) -> int:
    """Shared incremental builder & runner for Pure-Mojo CLI tools (`charpipe`..`video`)."""
    p = argparse.ArgumentParser(
        prog=f"flint {name}",
        description=description,
        allow_abbrev=False,
    )
    p.add_argument("action", choices=tuple(actions))
    if require_path:
        p.add_argument("path", help=path_help)
    p.add_argument("--dry-run", action="store_true", help="Print build & invocation commands without running.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    args, extra = p.parse_known_args(argv)

    tool_src = ROOT / "tools" / tool_src_name
    tool_bin = ROOT / "build" / bin_name
    mojo_bin, _mojo_env = _resolve_mojo_env(ROOT)
    build_cmd = [
        mojo_bin, "build", str(tool_src), "-o", str(tool_bin),
        "-I", str(ROOT / "src"), "-I", str(ROOT / "tests"),
        "-O3", "--fp-mode", "contract=off", "--Werror",
    ]
    run_args = [args.action, args.path, *extra] if require_path else [args.action, *extra]
    run_cmd = [str(tool_bin), *run_args]
    if args.dry_run:
        payload = {"ok": True, "action": args.action, "build_cmd": build_cmd, "run_cmd": run_cmd}
        print(json.dumps(payload, indent=2) if args.json else f"[flint {name}] dry-run: {' '.join(run_cmd)}")
        return 0
    needs_rebuild = True
    ig = _load_import_graph_module(ROOT)
    inc_dirs = [ROOT / "src", ROOT / "tests"]
    if tool_bin.is_file() and ig is not None and _mojo_env.get("FLINT_NAIVE_FRESHNESS", "0") != "1":
        manifest_path = Path(f"{tool_bin}.deps.sha256")
        if manifest_path.is_file():
            try:
                fresh, _deps, _trigger = ig.check_binary_fresh(
                    tool_src, tool_bin, inc_dirs, exclude_build_stamp=True, root=ROOT
                )
                needs_rebuild = not bool(fresh)
            except Exception:
                needs_rebuild = True
    if needs_rebuild and tool_bin.is_file() and not Path(f"{tool_bin}.deps.sha256").is_file():
        transitive_deps = _collect_transitive_flint_deps(tool_src, ROOT / "src")
        watched = [tool_src, *dep_sources, *transitive_deps]
        newest_mtime = max((s.stat().st_mtime for s in watched if s.is_file()), default=0.0)
        needs_rebuild = tool_bin.stat().st_mtime < newest_mtime
    if needs_rebuild:
        tool_bin.parent.mkdir(parents=True, exist_ok=True)
        bres = subprocess.run(build_cmd, env=_mojo_env, check=False)
        if bres.returncode != 0:
            return bres.returncode
        if ig is not None:
            try:
                ig.write_hash_manifest(tool_src, tool_bin, inc_dirs, exclude_build_stamp=True, root=ROOT)
            except Exception:
                pass
    rres = subprocess.run(run_cmd, env=_mojo_env, check=False)
    return rres.returncode


def _cmd_charpipe(argv: Sequence[str]) -> int:
    """Zero-Blender Pure-Mojo 3D character pipeline CLI (`check`, `align`, `weights`, `socket`, `handle-check`, `repair`)."""
    if argv and argv[0] == "auto-rig":
        from asset_authoring.rig import main as auto_rig
        return auto_rig(argv[1:])
    return _run_mojo_tool(
        argv,
        name="charpipe",
        description="Character refinement and QA. Use flint charpipe auto-rig --help for UniRig and geodesic weight comparison.",
        actions=("check", "align", "weights", "socket", "handle-check", "repair"),
        tool_src_name="charpipe_tool.mojo",
        bin_name="flint-charpipe",
        require_path=True,
        path_help="Target .glb character, weapon, or animation file.",
    )


def _cmd_vfx(argv: Sequence[str]) -> int:
    """Pure-Mojo executable `.flvfx` Effect-Tree CLI (`presets`, `export`, `validate`, `recombine`, `eval`, `bench`)."""
    return _run_mojo_tool(
        argv,
        name="vfx",
        description="Pure-Mojo `.flvfx` executable Effect-Tree presets, validation, recombination, compilation & VFX-Bench QA.",
        actions=("presets", "export", "validate", "recombine", "eval", "bench"),
        tool_src_name="vfx_tool.mojo",
        bin_name="flint-vfx",
        dep_sources=list((ROOT / "src" / "flint" / "vfx").glob("*.mojo")),
    )


def _cmd_studies(argv: Sequence[str]) -> int:
    """Pure-Mojo procedural graphics studies CLI (`list`, `bake`, `qa`, `wind-check`, `export-glsl`)."""
    return _run_mojo_tool(
        argv,
        name="studies",
        description="Pure-Mojo microstructure PBR baking, SDF sculpt Lipschitz QA & exact-Jacobian wind checks.",
        actions=("list", "bake", "qa", "wind-check", "export-glsl"),
        tool_src_name="studies_tool.mojo",
        bin_name="flint-studies",
        dep_sources=(
            ROOT / "src" / "flint" / "procedural" / "wind_deform.mojo",
            ROOT / "src" / "flint" / "procedural" / "sdf_sculpt.mojo",
            ROOT / "src" / "flint" / "procedural" / "sdf_qa.mojo",
            ROOT / "src" / "flint" / "procedural" / "micro_materials.mojo",
            ROOT / "src" / "flint" / "procedural" / "sdf.mojo",
        ),
    )


def _cmd_visualize(argv: Sequence[str]) -> int:
    """Pure-Mojo interactive 3D CAD cutaway & tactile explainer CLI (`presets`, `route`, `qa`, `export-html`)."""
    return _run_mojo_tool(
        argv,
        name="visualize",
        description="Pure-Mojo 3D CAD cutaways, Dim & Illuminate Director, QA gate & offline HTML5 explainer exporter.",
        actions=("presets", "route", "qa", "export-html"),
        tool_src_name="visualize_tool.mojo",
        bin_name="flint-visualize",
        dep_sources=(
            ROOT / "src" / "flint" / "procedural" / "cad_kit.mojo",
            ROOT / "src" / "flint" / "studio" / "explainer.mojo",
            ROOT / "src" / "flint" / "studio" / "explainer_html.mojo",
            ROOT / "src" / "flint" / "studio" / "explainer_qa.mojo",
        ),
    )


_CAD_V6_ACTIONS: Tuple[str, ...] = (
    "info",
    "gcs-demo",
    "fillet-demo",
    "ap242-demo",
    "gpu-bench",
    "boolean-demo",
    "feature-tree-demo",
    "hlr-demo",
    "shapefix-demo",
    "step-import",
    "sweep-demo",
    "fillet-solid-demo",
    "shell-solid-demo",
    "shells-demo",
    "step-assembly",
    "curved-hlr",
    "cells-demo",
    "var-fillet-demo",
    "plate-fill-demo",
    "iges-pmi-demo",
    "sheet-metal-demo",
    "export-3mf-demo",
    "joints-pdf-demo",
    "polybrush-demo",
    "hair-groom-demo",
    "sculpt-clay-demo",
    "print-prep-demo",
    "taper-inspect",
    "taper-deliver",
    "saturn-draft",
    "saturn-oqa",
    "orbitscan-metrology",
    "orbitscan-printkit",
    "map-pmtiles-demo",
    "map-frame-plan",
    "mojo-wgsl",
    "threert-hybrid",
    "cad-agent",
    "neko-anim",
    "uspace-stream",
    "vibe-qa",
    "luxcore-pt",
    "mitsuba-diff",
    "appleseed-vfx",
    "ospray-scivis",
    "depth-pro2",
    "open3d-geom",
    "sections-sdf",
    "joe-higan",
    "char-studio",
    "merita-cleanup",
    "sotai-body",
    "cv-qa",
    "char-foundry",
    "anime-pilot",
    "gis-terrain",
    "step-three-view",
)

_CAD_V6_DEP_SOURCES: Tuple[Path, ...] = (
    ROOT / "src" / "flint" / "procedural" / "cad_v6_cli.mojo",
    ROOT / "src" / "flint" / "procedural" / "brep_predicates.mojo",
    ROOT / "src" / "flint" / "procedural" / "brep_topo.mojo",
    ROOT / "src" / "flint" / "procedural" / "geom_kernel.mojo",
    ROOT / "src" / "flint" / "procedural" / "ssi_solver.mojo",
    ROOT / "src" / "flint" / "procedural" / "fillet_rolling_ball.mojo",
    ROOT / "src" / "flint" / "procedural" / "gregory_blend.mojo",
    ROOT / "src" / "flint" / "procedural" / "gcs_solver.mojo",
    ROOT / "src" / "flint" / "procedural" / "step_ap242.mojo",
    ROOT / "src" / "flint" / "procedural" / "cad_nurbs_gpu.mojo",
    ROOT / "src" / "flint" / "procedural" / "cad_dsl_gpu.mojo",
    ROOT / "src" / "flint" / "procedural" / "brep_boolean_v6.mojo",
    ROOT / "src" / "flint" / "procedural" / "feature_tree.mojo",
    ROOT / "src" / "flint" / "procedural" / "hlr_shapefix.mojo",
    ROOT / "src" / "flint" / "procedural" / "step_import.mojo",
    ROOT / "src" / "flint" / "procedural" / "cad_agent_session.mojo",
    ROOT / "src" / "flint" / "anim" / "neko_animator.mojo",
    ROOT / "src" / "flint" / "render" / "threert_hybrid_bridge.mojo",
    ROOT / "src" / "flint" / "render" / "mojo_to_wgsl.mojo",
    ROOT / "src" / "flint" / "ml" / "uspace_stream.mojo",
    ROOT / "src" / "flint" / "procedural" / "vibe_model_qa.mojo",
    ROOT / "src" / "flint" / "render" / "luxcore_transport.mojo",
    ROOT / "src" / "flint" / "render" / "mitsuba_diff.mojo",
    ROOT / "src" / "flint" / "render" / "appleseed_vfx.mojo",
    ROOT / "src" / "flint" / "render" / "ospray_scivis.mojo",
    ROOT / "src" / "flint" / "ml" / "depth_stream_pro.mojo",
    ROOT / "src" / "flint" / "procedural" / "open3d_geom.mojo",
    ROOT / "src" / "flint" / "procedural" / "sections_sdf.mojo",
    ROOT / "src" / "flint" / "procedural" / "joe_higan_bust.mojo",
    ROOT / "src" / "flint" / "anim" / "character_studio.mojo",
    ROOT / "src" / "flint" / "anim" / "merita_rig_cleanup.mojo",
    ROOT / "src" / "flint" / "anim" / "shared_base_body.mojo",
    ROOT / "src" / "flint" / "render" / "cv_visual_qa.mojo",
    ROOT / "src" / "flint" / "anim" / "character_foundry.mojo",
    ROOT / "src" / "flint" / "anim" / "anime_pilot.mojo",
    ROOT / "src" / "flint" / "assets" / "gis_terrain.mojo",
    ROOT / "src" / "flint" / "procedural" / "step_three_view.mojo",
)


def _run_cad_v6_tool(v6_argv: Sequence[str], *, name: str = "cad v6", description: str = "") -> int:
    return _run_mojo_tool(
        list(v6_argv),
        name=name,
        description=description or "Flint v6 Native 57-op Pure-Mojo CAD, Rendering, Shader, Animation, QA, SciVis, Depth, Open3D, Sections, Character & GIS CLI.",
        actions=_CAD_V6_ACTIONS,
        tool_src_name="cad_v6_tool.mojo",
        bin_name="flint-cad-v6",
        dep_sources=_CAD_V6_DEP_SOURCES,
    )


def _cmd_cad(argv: Sequence[str]) -> int:
    """Pure-Mojo B-Rep CAD kernel, v6 MAX-GPU CAD CLI, MCP server & ISO 10303-21 STEP CLI."""
    if argv and argv[0] == "v6":
        v6_argv = list(argv[1:]) if len(argv) > 1 else ["info"]
        return _run_cad_v6_tool(v6_argv)
    if argv and argv[0] == "mcp":
        mcp_script = ROOT / "tools" / "flint_cad_mcp.py"
        rres = subprocess.run([sys.executable, str(mcp_script), *argv[1:]], check=False)
        return rres.returncode
    return _run_mojo_tool(
        argv,
        name="cad",
        description="Pure-Mojo exact B-Rep solids, planar BSP booleans, queries & ISO 10303-21 STEP AP214 export.",
        actions=("presets", "measure", "validate", "boolean", "export-step"),
        tool_src_name="cad_tool.mojo",
        bin_name="flint-cad",
        dep_sources=(
            ROOT / "src" / "flint" / "procedural" / "brep.mojo",
            ROOT / "src" / "flint" / "procedural" / "brep_query.mojo",
            ROOT / "src" / "flint" / "procedural" / "step_export.mojo",
            ROOT / "src" / "flint" / "procedural" / "brep_assembly.mojo",
        ),
    )


def _cmd_cad_agent(argv: Sequence[str]) -> int:
    """CADIO-parity Pure-Mojo Co-Edit CAD Agent, Motor-Plate Fit Test & E1-E4 Evidence CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint cad-agent [demo|fit-test|e1-e4|tools|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["cad-agent", *list(argv)], name="cad-agent")


def _cmd_anim(argv: Sequence[str]) -> int:
    """Neko-Animator-parity Pure-Mojo 6-Ecosystem Auto-Rig, 2-Bone IK, Timeline Pins, GLB & MCP CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint anim [demo|presets|agent|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["neko-anim", *list(argv)], name="anim")


def _cmd_threert(argv: Sequence[str]) -> int:
    """ThreeRT-parity Pure-Mojo Scene-Packet Bridge, CIE D65 CIELAB dE76 & Hybrid RT Vulkan CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint threert [porcelain_gallery|solar_orrery|neon_circuit|kaleido_orbs|all] [--merged] [--verify-vulkan]")
        return 0
    return _run_cad_v6_tool(["threert-hybrid", *list(argv)], name="threert")


def _cmd_wgsl(argv: Sequence[str]) -> int:
    """Pure-Mojo 1.3 -> WebGPU WGSL + Full-Body SPIR-V 1.5 Compiler & GB10 Vulkan Verifier CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint wgsl [raymarch|compute|texture_pbr|workgroup_reduce|--list-presets] [--opt 0..3] [--check-spirv] [--verify-vulkan]")
        return 0
    return _run_cad_v6_tool(["mojo-wgsl", *list(argv)], name="wgsl")


def _cmd_uspace(argv: Sequence[str]) -> int:
    """Uspace-parity Pure-Mojo StreamLink, Dual-Stream Mask, Causal Voxel Fusion & 3-State Spatial QA CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint uspace [demo|streamlink|qa|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["uspace-stream", *list(argv)], name="uspace")


def _cmd_vibe(argv: Sequence[str]) -> int:
    """OpenVibeModel-parity Pure-Mojo Quad-Mesh QA, Rear-Profile, Pose Rigidity & NDC Camera Lock CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint vibe [quad|rear|pose|studio|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["vibe-qa", *list(argv)], name="vibe")


def _cmd_luxcore(argv: Sequence[str]) -> int:
    """LuxCore-parity Pure-Mojo Spectral Dispersion, Thin-Film, PSSMLT, BIDIRVM/PhotonGI, Volumes & Light Groups CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint luxcore [spectral|bidir|volumes|pipeline|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["luxcore-pt", *list(argv)], name="luxcore")


def _cmd_mitsuba(argv: Sequence[str]) -> int:
    """Mitsuba 3-parity Pure-Mojo PRB, Projective Silhouettes, LargeSteps, Mueller Polarized & Spectral Upsampling CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint mitsuba [prb|projective|largesteps|polarized|spectral|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["mitsuba-diff", *list(argv)], name="mitsuba")


def _cmd_appleseed(argv: Sequence[str]) -> int:
    """Appleseed-parity Pure-Mojo LightTree, Kulla-Conty GGX/Hair, BSSRDF, Adaptive/Cryptomatte & MultiLens CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint appleseed [lighttree|ggx|bssrdf|adaptive|lens|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["appleseed-vfx", *list(argv)], name="appleseed")


def _cmd_ospray(argv: Sequence[str]) -> int:
    """OSPRay-parity Pure-Mojo SIMD-8 Packets, SciVis Volumes/Isosurfaces/Clipping, SphericalQuad & Sort-Last CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint ospray [simd8|isosurface|squad|sortlast|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["ospray-scivis", *list(argv)], name="ospray")


def _cmd_depthpro(argv: Sequence[str]) -> int:
    """Depth Pro 2-parity Pure-Mojo Metric Video Depth, Median FOV Lock, Dual-Mode DepthStream & 16-Bit/PLY CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint depthpro [fov|streaming|quant16|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["depth-pro2", *list(argv)], name="depthpro")


def _cmd_open3d(argv: Sequence[str]) -> int:
    """Open3D-parity Pure-Mojo FPFH/Symmetric-ICP, PoseGraph, TSDF Mesh Extraction & Point-Cloud/Mesh Filters CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint open3d [icp|posegraph|tsdf|filters|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["open3d-geom", *list(argv)], name="open3d")


def _cmd_sections(argv: Sequence[str]) -> int:
    """Sections-parity Pure-Mojo Dual-Distance SDF Cutaways, Metrology, Slice Map & NRRD0005 CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint sections [bearing|filter|baseball|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["sections-sdf", *list(argv)], name="sections")


def _cmd_joehigan(argv: Sequence[str]) -> int:
    """Pure-Mojo 7-part Joe Higan stylized 3D character bust builder, QA & GLB/OBJ/PPM exporter."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint joehigan [bust|export|qa|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["joe-higan", *list(argv)], name="joehigan")


def _cmd_charstudio(argv: Sequence[str]) -> int:
    """Pure-Mojo 7-Pillar Character Studio (ECON, Gaussian Haircut, DECA, HaMeR, WHAM, Keemap & Vesper GLB)."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint charstudio [econ|haircut|deca|hamer|wham|keemap|export|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["char-studio", *list(argv)], name="charstudio")


def _cmd_merita(argv: Sequence[str]) -> int:
    """Clean-room Pure-Mojo MeRiTA-parity rig-cleanup, monocular motion repair & living-head synthesis."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint merita [garment|motion|head|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["merita-cleanup", *list(argv)], name="merita")


def _cmd_sotai(argv: Sequence[str]) -> int:
    """Dual-LOD (16,704 PC / 3,500 Mobile) Universal Shared Base Body, 93 sparse glTF morphs & outfit QA."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint sotai [pc|mobile|qa|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["sotai-body", *list(argv)], name="sotai")


def _cmd_cvqa(argv: Sequence[str]) -> int:
    """Pure-Mojo OpenCV-parity 4-view autonomous visual QA, anomaly localization & non-regression rollback."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint cvqa [checkup|repair|holdout|peek|sheet|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["cv-qa", *list(argv)], name="cvqa")


def _cmd_foundry(argv: Sequence[str]) -> int:
    """Pure-Mojo Unified Character Foundry (GarmentCode + Handcraft-64 + Kimodo + Mira GLB)."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint foundry [garment|handcraft|kimodo|mira|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["char-foundry", *list(argv)], name="foundry")


def _cmd_animepilot(argv: Sequence[str]) -> int:
    """Pure-Mojo Anime Pilot (Curve Face + Tinted Toon + 6-Pace Gait + Knees + Coupled Springs + GLB)."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint animepilot [face|gait|knees|springs|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["anime-pilot", *list(argv)], name="animepilot")


def _cmd_gis(argv: Sequence[str]) -> int:
    """Clean-room Pure-Mojo GIS Terrain, SRTM/GeoTIFF DEM, SHP/OSM Drop-to-Terrain, Delaunay TIN & Georender."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint gis [crs|dem|osm|delaunay|georender|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["gis-terrain", *list(argv)], name="gis")


def _cmd_threeview(argv: Sequence[str]) -> int:
    """Pure-Mojo STEP-to-Three-View GB/T 4458.4 First-Angle & Quote Engineering Drafting CLI."""
    if argv and argv[0] in ("-h", "--help", "help"):
        print("Usage: flint threeview [quote|professional|all] [--dir DIR]")
        return 0
    return _run_cad_v6_tool(["step-three-view", *list(argv)], name="threeview")


def _cmd_scan(argv: Sequence[str]) -> int:
    """Pure-Mojo Scan-to-CAD Drone Harness CLI (`demos`, `inspect`, `reconstruct`)."""
    return _run_mojo_tool(
        argv,
        name="scan",
        description="Pure-Mojo Scan-to-CAD Drone Harness: PLY/PCD/GLB point-cloud inspection, fitting & STEP/GLB/DXF export.",
        actions=("demos", "inspect", "reconstruct"),
        tool_src_name="scan_tool.mojo",
        bin_name="flint-scan",
        dep_sources=(
            ROOT / "src" / "flint" / "assets" / "point_cloud.mojo",
            ROOT / "src" / "flint" / "procedural" / "scan_cad.mojo",
            ROOT / "src" / "flint" / "procedural" / "brep.mojo",
            ROOT / "src" / "flint" / "procedural" / "brep_assembly.mojo",
            ROOT / "src" / "flint" / "procedural" / "step_export.mojo",
            ROOT / "src" / "flint" / "procedural" / "dxf.mojo",
        ),
    )


def _cmd_figure(argv: Sequence[str]) -> int:
    """Character recipe CLI (`check`, `build`, `view`, `strip`, `faces`, `film`)."""
    return _run_mojo_tool(
        argv,
        name="figure",
        description="Build a rigged character from a .flfig table recipe, review it from every side and export a GLB.",
        actions=("check", "build", "view", "strip", "faces", "film"),
        tool_src_name="figure_tool.mojo",
        bin_name="flint-figure",
        dep_sources=(
            ROOT / "src" / "flint" / "procedural" / "figure_recipe.mojo",
            ROOT / "src" / "flint" / "render" / "figure_review.mojo",
        ),
        require_path=True,
        path_help="Character recipe (.flfig).",
    )


def _cmd_arch(argv: Sequence[str]) -> int:
    """Pure-Mojo Architectural Studio CLI (`zoning`, `program`, `axon`, `bom`, `verify`)."""
    return _run_mojo_tool(
        argv,
        name="arch",
        description="Pure-Mojo Architectural Suite: 3D zoning envelopes, workplace space programming, HLR axon thinline sheets, 1:1 CSI BOM & code checks.",
        actions=("zoning", "program", "axon", "bom", "verify"),
        tool_src_name="arch_tool.mojo",
        bin_name="flint-arch",
        dep_sources=(
            ROOT / "src" / "flint" / "procedural" / "arch_studio.mojo",
            ROOT / "src" / "flint" / "procedural" / "floorplan.mojo",
            ROOT / "src" / "flint" / "procedural" / "brep.mojo",
            ROOT / "src" / "flint" / "procedural" / "brep_assembly.mojo",
            ROOT / "src" / "flint" / "procedural" / "step_export.mojo",
            ROOT / "src" / "flint" / "procedural" / "dxf.mojo",
        ),
    )


def _cmd_char(argv: Sequence[str]) -> int:
    """Pure-Mojo Character Groom, Wardrobe & GLB Conformance CLI."""
    return _run_mojo_tool(
        argv,
        name="char",
        description="Pure-Mojo Character Studio: .cbhair/.cbbind canonical grooms, Cosserat hair physics, wardrobe conforming, body culling, bone capsules & GLB conformance guard.",
        actions=("groom-presets", "groom-bind", "wardrobe-demo", "fit-capsules", "audit-glb"),
        tool_src_name="char_tool.mojo",
        bin_name="flint-char",
        dep_sources=(
            ROOT / "src" / "flint" / "anim" / "groom_v5.mojo",
            ROOT / "src" / "flint" / "anim" / "wardrobe_fit.mojo",
            ROOT / "src" / "flint" / "physics" / "bvh.mojo",
            ROOT / "src" / "flint" / "assets" / "glb_writer.mojo",
        ),
    )


def _cmd_motion(argv: Sequence[str]) -> int:
    """Pure-Mojo Anime v4 Unified Motion Engine CLI."""
    return _run_mojo_tool(
        argv,
        name="motion",
        description="Pure-Mojo Unified Motion Engine: full easings, cubic-bezier, perceptual springs, 1D/2D grid staggers, additive timelines & polyline morphing.",
        actions=("eases", "spring", "stagger", "timeline", "morph"),
        tool_src_name="motion_tool.mojo",
        bin_name="flint-motion",
        dep_sources=(
            ROOT / "src" / "flint" / "core" / "anime.mojo",
        ),
    )


def _cmd_rig(argv: Sequence[str]) -> int:
    """Pure-Mojo headless rigging, kinematics, exact inertia & 8-frame contact-sheet CLI."""
    return _run_mojo_tool(
        argv,
        name="rig",
        description="Pure-Mojo Rig-Pipe DSL, SDLS/FABRIK IK, Blow & Binstock inertia & zero-GPU 8-frame contact-sheet PNG renderer.",
        actions=("spec", "eval", "inertia", "contact-sheet"),
        tool_src_name="rig_tool.mojo",
        bin_name="flint-rig",
        dep_sources=(
            ROOT / "src" / "flint" / "physics" / "poly_inertia.mojo",
            ROOT / "src" / "flint" / "physics" / "rca_ccd.mojo",
            ROOT / "src" / "flint" / "anim" / "inertialize.mojo",
            ROOT / "src" / "flint" / "anim" / "jacobian_ik.mojo",
            ROOT / "src" / "flint" / "anim" / "rig_pipe.mojo",
        ),
    )


def _cmd_game(argv: Sequence[str]) -> int:
    """Pure-Mojo dual Human/RL AgentEnv verifier & AI Practice Arena CLI (`list`, `verify`, `arena`)."""
    return _run_mojo_tool(
        argv,
        name="game",
        description="Pure-Mojo Game-Anything harness verifier (`controls`/`determinism`/`solvability`) & AI Practice Arena.",
        actions=("list", "verify", "arena"),
        tool_src_name="game_env_tool.mojo",
        bin_name="flint-game",
        dep_sources=(
            ROOT / "src" / "flint" / "ai" / "agent_env.mojo",
            ROOT / "src" / "flint" / "ai" / "learning_envs.mojo",
            ROOT / "src" / "flint" / "ai" / "game_verify.mojo",
            ROOT / "src" / "flint" / "ai" / "arena.mojo",
        ),
    )


def _cmd_meshqa(argv: Sequence[str]) -> int:
    """Pure-Mojo Mesh QA, Auto-Repair, 13 Expert 3D Prompts, Real-World Scale & MCP Auth CLI."""
    return _run_mojo_tool(
        argv,
        name="meshqa",
        description="Pure-Mojo Mesh Quality / 3D-Print Checker, Auto-Repair, Expert 3D Prompts, Scale Registry & HMAC-SHA256 MCP Auth.",
        actions=("analyze", "repair", "prompts", "scale", "auth-test"),
        tool_src_name="meshqa_tool.mojo",
        bin_name="flint-meshqa",
        dep_sources=(
            ROOT / "src" / "flint" / "assets" / "mcp_auth.mojo",
            ROOT / "src" / "flint" / "devtools" / "mcp_auth.mojo",
            ROOT / "src" / "flint" / "procedural" / "mesh_quality.mojo",
            ROOT / "src" / "flint" / "studio" / "expert_prompts.mojo",
        ),
    )


def _cmd_pbr(argv: Sequence[str]) -> int:
    """Pure-Mojo 50-Material Exact-Periodic PBR Atlas, 6-Channel Weathering, HeightLerp Blend & Verifier CLI."""
    return _run_mojo_tool(
        argv,
        name="pbr",
        description="Pure-Mojo Exact-Periodic PBR Atlas (`list`/`search`/`recommend`/`synth`/`blend`/`verify`/`export-llms`).",
        actions=("list", "search", "recommend", "synth", "blend", "verify", "export-llms"),
        tool_src_name="pbr_tool.mojo",
        bin_name="flint-pbr",
        dep_sources=(
            ROOT / "src" / "flint" / "procedural" / "pbr_catalog.mojo",
            ROOT / "src" / "flint" / "procedural" / "pbr_weather.mojo",
            ROOT / "src" / "flint" / "procedural" / "pbr_blend.mojo",
            ROOT / "src" / "flint" / "procedural" / "pbr_atlas.mojo",
        ),
    )


def _cmd_bench3d(argv: Sequence[str]) -> int:
    """Pure-Mojo BLIP-3D Reference 3D Benchmark Scorer (`CD`/`F@0.01`/`F@0.05`/`NC`), Unified 3-in-1 Conditioning & Leak Guard CLI."""
    return _run_mojo_tool(
        argv,
        name="bench3d",
        description="Pure-Mojo 3D Shape Benchmark Scorer (`score`/`cond-demo`/`dedup-check`).",
        actions=("score", "cond-demo", "dedup-check"),
        tool_src_name="bench3d_tool.mojo",
        bin_name="flint-bench3d",
        dep_sources=(
            ROOT / "src" / "flint" / "ml" / "blip3d_cond.mojo",
            ROOT / "src" / "flint" / "procedural" / "mesh_benchmark.mojo",
            ROOT / "src" / "flint" / "assets" / "asset_card.mojo",
        ),
    )


def _cmd_web(argv: Sequence[str]) -> int:
    """Builds a Mojo web project: `app.mojo` to WASM, `shaders/*.mojo` to WGSL, and the module that connects them."""
    import flint_web

    mojo_bin, mojo_env = _resolve_mojo_env(ROOT)
    return flint_web.main(argv, mojo=mojo_bin, env=mojo_env)


def _cmd_dxf(argv: Sequence[str]) -> int:
    """Pure-Mojo ASCII DXF Inspector, Revision Diff + Revision Clouds, B-Rep Extruder, Orthographic Projection & Offline CAD HTML Viewer."""
    return _run_mojo_tool(
        argv,
        name="dxf",
        description="Pure-Mojo MLightCAD-style DXF CLI (`inspect`/`export`/`diff`/`extrude`/`viewer`/`ortho`).",
        actions=("inspect", "export", "diff", "extrude", "viewer", "ortho"),
        tool_src_name="dxf_tool.mojo",
        bin_name="flint-dxf",
        dep_sources=(
            ROOT / "src" / "flint" / "procedural" / "cad_kit.mojo",
            ROOT / "src" / "flint" / "procedural" / "dxf.mojo",
            ROOT / "src" / "flint" / "procedural" / "dxf_diff.mojo",
            ROOT / "src" / "flint" / "studio" / "dxf_html.mojo",
        ),
    )


def _cmd_unrender(argv: Sequence[str]) -> int:
    """Pure-Mojo inverse-rendering CLI (`flint unrender <camera|multiview|reconstruct|residuals|walk-clearance|fit|certify>`) backed by `tools/unrender_tool.mojo`."""
    if argv and argv[0] == "reconstruct":
        if __package__:
            from . import reconstruct
        else:
            import reconstruct
        return reconstruct.run(argv[1:], ROOT, _resolve_mojo_env, _compile_mojo_incremental, _newest_mojo_mtime)
    if argv and argv[0] == "multiview":
        if __package__:
            from . import unrender_views
        else:
            import unrender_views
        return unrender_views.run(argv[1:], ROOT, _resolve_mojo_env, _compile_mojo_incremental, _newest_mojo_mtime)
    p = argparse.ArgumentParser(
        prog="flint unrender",
        epilog="Use flint unrender multiview --help for landmark surveys or flint unrender reconstruct --help for dense surface capture.",
        description="Inverse-rendering camera VP solver, spatial residuals, walk-clearance audit, closed-loop PBR fit & asset certification.",
    )
    p.add_argument(
        "action",
        choices=("camera", "residuals", "walk-clearance", "fit", "certify"),
        help="Unrender pipeline action to run.",
    )
    p.add_argument("--image", default="", help="Input image path (PNG/JPEG/WebP/KTX2) for camera/residuals/fit.")
    p.add_argument("--ref-image", default="", help="Reference image path for residuals comparison.")
    p.add_argument("--glb", default="", help="Input GLB/glTF 3D model path for walk-clearance/fit/certify.")
    p.add_argument("--iters", type=int, default=12, help="Optimization iterations for `fit` (default: 12).")
    p.add_argument("--width", type=int, default=48, help="Raster width for `fit`/`camera`/`residuals` (default: 48).")
    p.add_argument("--height", type=int, default=48, help="Raster height for `fit`/`camera`/`residuals` (default: 48).")
    p.add_argument("--grid-x", type=int, default=4, help="Residual patch grid columns (default: 4).")
    p.add_argument("--grid-y", type=int, default=4, help="Residual patch grid rows (default: 4).")
    p.add_argument("--nbv-budget", type=int, default=6, help="Next-best-view budget for `certify` (default: 6).")
    p.add_argument("--min-coverage", type=float, default=0.85, help="Minimum NBV coverage for `certify` (default: 0.85).")
    p.add_argument("--no-auto-seed", action="store_true", help="Disable image-line camera auto-seeding in `fit`.")
    p.add_argument("--opt", default="-O1", choices=("-O0", "-O1", "-O2", "-O3"), help="Mojo optimization level.")
    p.add_argument("--dry-run", action="store_true", help="Print build/run commands without executing.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = p.parse_args(argv)

    tool_src = ROOT / "tools" / "unrender_tool.mojo"
    tool_bin = ROOT / "build" / "flint-unrender"
    if not tool_src.is_file():
        sys.stderr.write(f"[flint unrender] ERROR: missing {tool_src}\n")
        return 1
    mojo_bin, mojo_env = _resolve_mojo_env(ROOT)
    build_cmd = [
        mojo_bin,
        "build",
        str(tool_src),
        "-I",
        str(ROOT / "src"),
        args.opt,
        "--fp-mode",
        "contract=off",
        "--Werror",
        "-o",
        str(tool_bin),
    ]
    run_cmd = [
        str(tool_bin),
        args.action,
        "--iters",
        str(args.iters),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--grid-x",
        str(args.grid_x),
        "--grid-y",
        str(args.grid_y),
        "--nbv-budget",
        str(args.nbv_budget),
        "--min-coverage",
        str(args.min_coverage),
    ]
    if args.image:
        run_cmd.extend(["--image", args.image])
    if args.ref_image:
        run_cmd.extend(["--ref-image", args.ref_image])
    if args.glb:
        run_cmd.extend(["--glb", args.glb])
    if args.no_auto_seed:
        run_cmd.append("--no-auto-seed")

    if args.dry_run:
        payload = {
            "ok": True,
            "dry_run": True,
            "action": args.action,
            "module": "flint.render.unrender_fit",
            "tool_src": str(tool_src),
            "build_cmd": build_cmd,
            "run_cmd": run_cmd,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("Build:", " ".join(build_cmd))
            print("Run:  ", " ".join(run_cmd))
        return 0

    src_mtime = _newest_mojo_mtime(ROOT / "src")
    tests_mtime = _newest_mojo_mtime(ROOT / "tests")
    ok_build, _cached, build_err, _build_sec = _compile_mojo_incremental(
        mojo_bin=mojo_bin,
        src=tool_src,
        out=tool_bin,
        opt=args.opt,
        env=mojo_env,
        src_tree_mtime=src_mtime,
        tests_tree_mtime=tests_mtime,
        force_build=False,
        root=ROOT,
        cwd=ROOT,
        werror=True,
        deterministic_fp=True,
    )
    if not ok_build:
        sys.stderr.write(build_err + ("\n" if build_err and not build_err.endswith("\n") else ""))
        return 1

    rres = subprocess.run(run_cmd, cwd=str(ROOT), env=mojo_env, capture_output=True, text=True, check=False)
    if rres.stdout:
        sys.stdout.write(rres.stdout)
    if rres.stderr:
        sys.stderr.write(rres.stderr)
    return int(rres.returncode)


def _cmd_video(argv: Sequence[str]) -> int:
    """Pure-Mojo Programmatic Video Renderer CLI (`presets`, `render` -> `.gif`/`.y4m`/`.wav`/`.svg`/preview `.html`)."""
    return _run_mojo_tool(
        argv,
        name="video",
        description="Pure-Mojo FFrames-style programmatic video renderer (`presets`/`render`).",
        actions=("presets", "render"),
        tool_src_name="video_tool.mojo",
        bin_name="flint-video",
        dep_sources=(
            ROOT / "src" / "flint" / "studio" / "video_timeline.mojo",
            ROOT / "src" / "flint" / "studio" / "video_canvas.mojo",
            ROOT / "src" / "flint" / "studio" / "video_render.mojo",
            ROOT / "src" / "flint" / "studio" / "mp4_muxer.mojo",
            ROOT / "src" / "flint" / "sketch" / "stage_capture.mojo",
            ROOT / "src" / "flint" / "assets" / "json_write.mojo",
            ROOT / "src" / "flint" / "assets" / "media_enc.mojo",
            ROOT / "src" / "flint" / "platform" / "os.mojo",
        ),
    )


def _cmd_vmesh(argv: Sequence[str]) -> int:
    """Pure-Mojo Virtual-Mesh Cluster-Group DAG Builder, 3D-Hilbert `.flvm` Packer & Streaming Cut CLI."""
    return _run_mojo_tool(
        argv,
        name="vmesh",
        description="Pure-Mojo Nanite-style virtual-mesh DAG builder, 3D-Hilbert `.flvm` packer & 1-pixel cut simulator (`build`/`inspect`/`cut`).",
        actions=("build", "inspect", "cut"),
        tool_src_name="vmesh_tool.mojo",
        bin_name="flint-vmesh",
        dep_sources=(
            ROOT / "src" / "flint" / "assets" / "virtual_mesh_dag.mojo",
            ROOT / "src" / "flint" / "assets" / "virtual_mesh_pack.mojo",
            ROOT / "src" / "flint" / "render" / "virtual_mesh_stream.mojo",
        ),
    )


def _cmd_reel(argv: Sequence[str]) -> int:
    """Pure-Mojo 3D Product Render-Reel, Staged Exploded View & Edge-Unmixing Motion Prep CLI."""
    return _run_mojo_tool(
        argv,
        name="reel",
        description="Pure-Mojo 3D render-reel generator, beat-sheet analyzer, staged exploded view, chroma alpha keyer & loop checker.",
        actions=("presets", "render", "explode", "analyze-beats", "key-alpha", "loop-check"),
        tool_src_name="reel_tool.mojo",
        bin_name="flint-reel",
        dep_sources=(
            ROOT / "src" / "flint" / "studio" / "render_reel.mojo",
            ROOT / "src" / "flint" / "studio" / "exploded_view.mojo",
            ROOT / "src" / "flint" / "studio" / "motion_prep.mojo",
        ),
    )


def _cmd_sfm(argv: Sequence[str]) -> int:
    """Pure-Mojo COLMAP / TUM SfM Trajectory I/O, Keyframe SLERP & Adaptive Loop Refiner CLI."""
    return _run_mojo_tool(
        argv,
        name="sfm",
        description="Pure-Mojo commercial-safe COLMAP/TUM pose I/O, keyframe SLERP interpolation & adaptive bundle refinement.",
        actions=("inspect-tum", "inspect-colmap", "interp", "refine-demo"),
        tool_src_name="sfm_tool.mojo",
        bin_name="flint-sfm",
        dep_sources=(
            ROOT / "src" / "flint" / "assets" / "sfm_io.mojo",
            ROOT / "src" / "flint" / "procedural" / "loop_bundle.mojo",
        ),
    )


def _cmd_plan(argv: Sequence[str]) -> int:
    """Pure-Mojo Parametric Floorplan, 3-Tier Spatial Audit, DXF Readback & 3D Greybox CLI."""
    return _run_mojo_tool(
        argv,
        name="plan",
        description="Pure-Mojo commercial-safe floorplan area-balance audit, layered DXF readback, SVG/HTML reports & 3D greybox extrusion.",
        actions=("presets", "validate", "export", "extrude-3d"),
        tool_src_name="plan_tool.mojo",
        bin_name="flint-plan",
        dep_sources=(
            ROOT / "src" / "flint" / "procedural" / "floorplan.mojo",
            ROOT / "src" / "flint" / "procedural" / "dxf.mojo",
        ),
    )


def _cmd_impostor(argv: Sequence[str]) -> int:
    """Pure-Mojo Hemi-Octahedral Parallax Impostor, Fluvial Erosion & 8-Biome Forest CLI."""
    return _run_mojo_tool(
        argv,
        name="impostor",
        description="Pure-Mojo hemi-octahedral impostor baker/ray-marcher, Braun-Willett fluvial erosion & 8-biome forest succession.",
        actions=("bake", "eval", "erode", "grow-forest", "export-glsl"),
        tool_src_name="impostor_tool.mojo",
        bin_name="flint-impostor",
        dep_sources=(
            ROOT / "src" / "flint" / "render" / "octa_impostor.mojo",
            ROOT / "src" / "flint" / "procedural" / "fluvial_erosion.mojo",
            ROOT / "src" / "flint" / "procedural" / "forest_succession.mojo",
        ),
    )


def _cmd_city(argv: Sequence[str]) -> int:
    """Pure-Mojo GIS/PLATEAU City World, Twilight Skyline, Spline Flyover & Sunset Clouds CLI."""
    if argv and argv[0] in ("reconstruct", "evolve", "evaluate", "pack"):
        from city_reconstruction.runner import main as reconstruct
        return reconstruct(argv)
    return _run_mojo_tool(
        argv,
        name="city",
        description="Pure-Mojo GeoJSON/CityGML PLATEAU city importer, twilight facades, drone spline flyover, sunset cloud renderer & WebGL2 web exporter.",
        actions=("import-gis", "build-demo", "flyover", "facade-atlas", "export-clouds-glsl", "web-export", "reconstruct", "evolve", "evaluate", "pack"),
        tool_src_name="city_tool.mojo",
        bin_name="flint-city",
        dep_sources=(
            ROOT / "src" / "flint" / "assets" / "city_gis.mojo",
            ROOT / "src" / "flint" / "assets" / "glb_native.mojo",
            ROOT / "src" / "flint" / "assets" / "gltf_resources.mojo",
            ROOT / "src" / "flint" / "assets" / "gltf_uv.mojo",
            ROOT / "src" / "flint" / "assets" / "draco.mojo",
            ROOT / "src" / "flint" / "assets" / "webp.mojo",
            ROOT / "src" / "flint" / "assets" / "jpeg.mojo",
            ROOT / "src" / "flint" / "assets" / "image.mojo",
            ROOT / "src" / "flint" / "assets" / "ktx2.mojo",
            ROOT / "src" / "flint" / "assets" / "glb_writer.mojo",
            ROOT / "src" / "flint" / "assets" / "json.mojo",
            ROOT / "src" / "flint" / "assets" / "json_write.mojo",
            ROOT / "src" / "flint" / "assets" / "mesh_builder.mojo",
            ROOT / "src" / "flint" / "assets" / "model.mojo",
            ROOT / "src" / "flint" / "assets" / "manifest.mojo",
            ROOT / "src" / "flint" / "assets" / "media_enc.mojo",
            ROOT / "src" / "flint" / "core" / "safe_fs.mojo",
            ROOT / "src" / "flint" / "devtools" / "safe_fs.mojo",
            ROOT / "src" / "flint" / "platform" / "os.mojo",
            ROOT / "src" / "flint" / "procedural" / "urban_twilight.mojo",
            ROOT / "src" / "flint" / "camera" / "spline_sequencer.mojo",
            ROOT / "src" / "flint" / "render" / "sunset_clouds.mojo",
            ROOT / "src" / "flint" / "render" / "city_web_export.mojo",
            ROOT / "src" / "flint" / "sketch" / "stage_capture.mojo",
            ROOT / "src" / "flint" / "studio" / "video_render.mojo",
            ROOT / "src" / "flint" / "studio" / "mp4_muxer.mojo",
        ),
    )


def _cmd_models(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="flint models", description="List, SHA-256 verify, and license-audit Flint ML models.")
    p.add_argument("action", nargs="?", default="list", choices=("list", "verify", "check-license"))
    p.add_argument("--models-dir", type=Path, default=None, help="Directory containing model weights & *.model.json manifests.")
    p.add_argument("--commercial-only", action="store_true", help="Fail if any present model has a non-commercial license.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = p.parse_args(argv)
    req_comm = args.commercial_only or (args.action == "check-license")
    report = inspect_models_registry(args.models_dir, require_commercial=req_comm, root=ROOT)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"[flint models:{args.action}] dir={report['models_dir']} ok={report['ok']}")
        for m in report["models"]:
            st = "PRESENT" if m["present"] else "absent "
            comm = "commercial-safe" if m["commercial_safe"] else "NON-COMMERCIAL"
            print(f"  - {m['id']:<24} [{st}] {m['license']:<24} ({comm})")
        if report["violations"]:
            print("  VIOLATIONS: " + ", ".join(report["violations"]))
    return 0 if report["ok"] else 1


def _cmd_publish(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(
        prog="flint publish",
        description="Multi-target publisher for WebGL2/WASM, Steam Deck, AppImage, Flatpak, and itch.io.",
    )
    p.add_argument("target", choices=PUBLISH_TARGETS, help="Target platform to publish.")
    p.add_argument("--project", "-p", type=Path, default=Path("."), help="Project directory (default: .).")
    p.add_argument("--out", "-o", type=Path, default=None, help="Output artifact directory.")
    p.add_argument("--name", default="", help="Override application name.")
    p.add_argument("--app-id", default="", help="Reverse-DNS application ID (e.g. org.flintengine.myapp).")
    p.add_argument("--version", default="", help="Override application version.")
    p.add_argument("--dry-run", action="store_true", help="Emit manifests/scripts and print commands without pushing.")
    p.add_argument("--dir-only", action="store_true", help="Stage release directory / AppDir / .app without running external packager (appimagetool / flatpak-builder / hdiutil / zip).")
    p.add_argument("--single-file", action="store_true", help="For web: single offline HTML instead of hosted streaming.")
    p.add_argument("--pwa", action="store_true", help="For web: also emit PWA manifest.webmanifest, offline sw.js, and IndexedDB inventory_save bridge.")
    p.add_argument("--scene", type=Path, default=None, help="For web: pre-baked scene.bin to bundle.")
    p.add_argument("--entry", type=Path, default=None, help="For web: sketch entry .mojo file.")
    p.add_argument("--og-image", default="", help="For web: OpenGraph preview PNG path or URL.")
    p.add_argument("--og-description", default="", help="For web: OpenGraph description.")
    p.add_argument("--og-url", default="", help="For web: canonical OpenGraph URL.")
    p.add_argument("--ghost", default="", help="For web: optional .flrp file or #ghost= token for embed snippet.")
    p.add_argument("--audio-wasm", type=Path, default=None, help="For web: optional compiled wasm32 AudioWorklet .wasm module.")
    backend = p.add_mutually_exclusive_group()
    backend.add_argument("--pinned-wasm32", action="store_true", help="Force the pinned Mojo/LLVM callback compiler.")
    backend.add_argument("--direct-wasm32", action="store_true", help="Compile the sketch callback with the direct wasm32 SDK.")
    p.add_argument("--wasm-assets", action="store_true", help="For hosted web exports: serve immutable Wasm files.")
    p.add_argument("--pcg-wasm", type=Path, help="For web: terrain worker module.")
    p.add_argument("--unified-world-pcg", action="store_true", help="For web: compile & bundle unified shared-memory world_runtime.wasm + pcg_runtime.wasm.")
    p.add_argument("--simd-world-wasm", type=Path, help="For hosted Wasm: alternative SIMD world module.")
    p.add_argument("--simd-pcg-wasm", type=Path, help="For hosted Wasm: alternative SIMD terrain module.")
    p.add_argument("--world-wasm", type=Path, default=None, help="For web: optional compiled wasm32 6-DOF WorldRuntime .wasm module.")
    p.add_argument("--custom-wgsl", type=Path, default=None, help="For web: optional WGSL custom surface shader snippet.")
    p.add_argument("--room", default="", help="For web: optional 6-char crossplay room code.")
    p.add_argument("--relay", default="", help="For web: optional WebSocket relay URL.")
    p.add_argument("--deploy", default="none", choices=("none", "gh-pages", "cloudflare"), help="Optional web deploy target.")
    p.add_argument("--ssh", default="", help="For steamdeck: SSH destination (e.g. deck@steamdeck).")
    p.add_argument("--remote-dir", default="", help="For steamdeck: remote deployment directory.")
    p.add_argument("--resolution", default="1280x800", help="For steamdeck: Gamescope resolution (default 1280x800).")
    p.add_argument("--itch-user", default="", help="For itch: itch.io username.")
    p.add_argument("--itch-game", default="", help="For itch: itch.io game slug.")
    p.add_argument(
        "--channel",
        default="both",
        choices=("html5", "linux", "windows", "macos", "both", "all"),
        help="For itch: publish channel(s).",
    )
    p.add_argument("--symbols", type=Path, default=None, help="Private symbol archive dir passed to flint.sh package --symbols.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    args = p.parse_args(argv)
    try:
        report = publish_project(
            args.target,
            project_dir=args.project,
            out_dir=args.out,
            name=args.name,
            app_id=args.app_id,
            version=args.version,
            dry_run=args.dry_run,
            dir_only=args.dir_only,
            hosted=not args.single_file,
            pwa=args.pwa or (args.target == "pwa"),
            scene_bin=args.scene,
            entry_file=args.entry,
            og_image=args.og_image,
            og_description=args.og_description,
            og_url=args.og_url,
            ghost=args.ghost,
            audio_wasm=args.audio_wasm,
            world_wasm=args.world_wasm,
            pcg_wasm=args.pcg_wasm, unified_world_pcg=args.unified_world_pcg, wasm_assets=args.wasm_assets, direct_wasm32=args.direct_wasm32, pinned_wasm32=args.pinned_wasm32,
            simd_world_wasm=args.simd_world_wasm, simd_pcg_wasm=args.simd_pcg_wasm,
            custom_wgsl=args.custom_wgsl,
            room=args.room,
            relay=args.relay,
            deploy=args.deploy,
            ssh_target=args.ssh,
            remote_dir=args.remote_dir,
            resolution=args.resolution,
            itch_user=args.itch_user,
            itch_game=args.itch_game,
            itch_channel=args.channel,
            symbols_dir=args.symbols,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        sys.stderr.write(f"[flint publish] ERROR: {exc}\n")
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"[flint publish:{args.target}] Artifacts written to {report['out_dir']}:")
        for a in report["artifacts"]:
            print(f"  + {a}")
        if report["commands"]:
            mode = "Planned commands (dry-run)" if args.dry_run else "Commands"
            print(f"[flint publish:{args.target}] {mode}:")
            for cmd in report["commands"]:
                print(f"  $ {' '.join(cmd)}")
        if not report.get("ok", True) and report.get("error"):
            sys.stderr.write(f"[flint publish:{args.target}] ERROR: {report['error']}\n")
    return 0 if report.get("ok", True) else 1


def _detect_linux_distro() -> str:
    os_release = Path("/etc/os-release")
    if not os_release.is_file():
        return "generic"
    txt = os_release.read_text(encoding="utf-8", errors="ignore").lower()
    if any(k in txt for k in ("id=ubuntu", "id=debian", "id_like=debian", "id_like=ubuntu")):
        return "debian"
    if any(k in txt for k in ("id=fedora", "id=rhel", "id=centos")):
        return "fedora"
    if any(k in txt for k in ("id=arch", "id=steamos", "id=manjaro", "id_like=arch")):
        return "arch"
    if "suse" in txt:
        return "opensuse"
    return "generic"


def _distro_fix_commands(distro: str) -> Dict[str, List[str]]:
    if distro == "debian":
        vk = "sudo apt-get update && sudo apt-get install -y mesa-vulkan-drivers libvulkan1 vulkan-tools"
        chrpath_cmd = "sudo apt-get install -y chrpath patchelf"
    elif distro == "fedora":
        vk = "sudo dnf install -y mesa-vulkan-drivers vulkan-loader vulkan-tools"
        chrpath_cmd = "sudo dnf install -y chrpath patchelf"
    elif distro == "arch":
        vk = "sudo pacman -S --needed vulkan-icd-loader mesa vulkan-radeon vulkan-intel vulkan-tools"
        chrpath_cmd = "sudo pacman -S --needed chrpath patchelf"
    elif distro == "opensuse":
        vk = "sudo zypper install -y libvulkan1 Mesa-vulkan-device-select vulkan-tools"
        chrpath_cmd = "sudo zypper install -y chrpath patchelf"
    else:
        vk = "Install Mesa Vulkan ICD drivers and libvulkan1 via your system package manager."
        chrpath_cmd = "Install chrpath (or patchelf) via your system package manager."

    inotify_cmd = (
        "echo fs.inotify.max_user_watches=524288 | sudo tee /etc/sysctl.d/99-flint-inotify.conf "
        "&& sudo sysctl -p /etc/sysctl.d/99-flint-inotify.conf"
    )
    acp_cmds = [
        "npm install -g @zed-industries/claude-agent-acp   # Claude ACP agent",
        "npm install -g @google/gemini-cli                 # Run via: gemini --experimental-acp",
        "npm install -g @zed-industries/codex-acp          # Codex ACP agent",
    ]
    return {
        "vulkan_icd": [vk],
        "inotify": [inotify_cmd],
        "chrpath": [chrpath_cmd],
        "acp_agents": acp_cmds,
        "disk_and_cache": [
            "bash tools/flint.sh clean --cache        # Clear .mojo_cache & crashdb",
            "bash tools/flint.sh clean --prune-cache  # LRU-prune .mojo_cache to FLINT_MOJO_CACHE_MAX_GB (default 16 GiB)",
            "bash tools/flint.sh clean --tmp          # Remove stale >24h /tmp/flint-* temp directories",
        ],
    }


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root_dir, _dirs, files in os.walk(path, followlinks=False):
        for fname in files:
            fpath = Path(root_dir) / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                continue
    return total


def prune_mojo_cache(
    root: Path = ROOT,
    max_gb: float = 16.0,
    target_ratio: float = 0.75,
    dry_run: bool = False,
    clear_all: bool = False,
    clear_crashdb: bool = True,
    cache_dir_override: Optional[Path] = None,
    crashdb_dir_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """LRU-prunes or clears `.pixi/envs/default/share/max/cache/.mojo_cache` and `crashdb` dumps."""
    max_share = root / ".pixi" / "envs" / "default" / "share" / "max"
    cache_dir = cache_dir_override if cache_dir_override is not None else (max_share / "cache" / ".mojo_cache")
    crashdb_dir = crashdb_dir_override if crashdb_dir_override is not None else (max_share / "crashdb")

    entries: List[Tuple[float, int, Path]] = []
    before_bytes = 0
    if cache_dir.is_dir():
        for rdir, _dirs, files in os.walk(cache_dir, followlinks=False):
            for fname in files:
                fp = Path(rdir) / fname
                try:
                    if fp.is_symlink():
                        continue
                    st = fp.stat()
                    before_bytes += st.st_size
                    entries.append((st.st_mtime, st.st_size, fp))
                except OSError:
                    continue

    max_bytes = int(max(0.0, max_gb) * (1024 ** 3))
    target_bytes = int(max_bytes * max(0.1, min(1.0, target_ratio))) if max_bytes > 0 else 0
    removed_files = 0
    reclaimed_bytes = 0
    pruned = False

    if clear_all and cache_dir.is_dir():
        pruned = len(entries) > 0
        for _mtime, sz, fp in entries:
            reclaimed_bytes += sz
            removed_files += 1
            if not dry_run:
                try:
                    fp.unlink()
                except OSError:
                    pass
    elif max_bytes > 0 and before_bytes > max_bytes:
        pruned = True
        entries.sort(key=lambda item: item[0])  # oldest mtime first
        remaining = before_bytes
        for _mtime, sz, fp in entries:
            if remaining <= target_bytes:
                break
            remaining -= sz
            reclaimed_bytes += sz
            removed_files += 1
            if not dry_run:
                try:
                    fp.unlink()
                except OSError:
                    pass

    if not dry_run and pruned and cache_dir.is_dir():
        for rdir, dirs, _files in os.walk(cache_dir, topdown=False, followlinks=False):
            for dname in dirs:
                dp = Path(rdir) / dname
                try:
                    dp.rmdir()
                except OSError:
                    pass

    crashdb_reclaimed = 0
    crashdb_removed = 0
    if clear_crashdb and crashdb_dir.is_dir():
        for sub in ("completed", "new", "pending", "attachments"):
            sub_dir = crashdb_dir / sub
            if not sub_dir.is_dir():
                continue
            for rdir, dirs, files in os.walk(sub_dir, topdown=False, followlinks=False):
                for fname in files:
                    fp = Path(rdir) / fname
                    try:
                        if fp.is_symlink():
                            continue
                        sz = fp.stat().st_size
                        crashdb_reclaimed += sz
                        crashdb_removed += 1
                        if not dry_run:
                            fp.unlink()
                    except OSError:
                        continue
                if not dry_run:
                    for dname in dirs:
                        try:
                            (Path(rdir) / dname).rmdir()
                        except OSError:
                            pass

    after_bytes = max(0, before_bytes - reclaimed_bytes)
    return {
        "ok": True,
        "cache_dir": str(cache_dir),
        "crashdb_dir": str(crashdb_dir),
        "dry_run": dry_run,
        "clear_all": clear_all,
        "max_gb": max_gb,
        "pruned": pruned or (crashdb_removed > 0),
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "reclaimed_bytes": reclaimed_bytes,
        "removed_files": removed_files,
        "crashdb_reclaimed_bytes": crashdb_reclaimed,
        "crashdb_removed_files": crashdb_removed,
    }


def clean_stale_tmp(
    max_age_hours: float = 24.0,
    dry_run: bool = False,
    tmp_root: Path = Path("/tmp"),
) -> Dict[str, Any]:
    """Removes stale `flint-*` / `flint_*` temp entries in `/tmp` owned by the current user."""
    now = time.time()
    cutoff = now - max(0.0, max_age_hours) * 3600.0
    my_uid = os.getuid() if hasattr(os, "getuid") else -1
    removed_paths: List[str] = []
    reclaimed_bytes = 0
    if tmp_root.is_dir():
        for entry in sorted(tmp_root.iterdir()):
            name = entry.name
            if not (name.startswith("flint-") or name.startswith("flint_")):
                continue
            try:
                if entry.is_symlink() or os.path.ismount(entry):
                    continue
                st = entry.stat()
                if my_uid >= 0 and st.st_uid != my_uid:
                    continue
                if st.st_mtime > cutoff:
                    continue
                sz = _dir_size_bytes(entry) if entry.is_dir() else st.st_size
                reclaimed_bytes += sz
                removed_paths.append(str(entry))
                if not dry_run:
                    if entry.is_dir():
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        entry.unlink(missing_ok=True)
            except OSError:
                continue
    return {
        "ok": True,
        "tmp_root": str(tmp_root),
        "dry_run": dry_run,
        "max_age_hours": max_age_hours,
        "removed_count": len(removed_paths),
        "reclaimed_bytes": reclaimed_bytes,
        "removed_paths": removed_paths,
    }


def _cmd_cache_prune(argv: Sequence[str]) -> int:
    """Prunes or clears `.mojo_cache`, `crashdb`, and stale `/tmp/flint-*` temporary artifacts."""
    p = argparse.ArgumentParser(
        prog="flint cache-prune",
        description="LRU-prune or clear .mojo_cache, crashdb dumps, and stale /tmp/flint-* directories.",
    )
    p.add_argument("--max-gb", type=float, default=float(os.environ.get("FLINT_MOJO_CACHE_MAX_GB", "16")), help="Max .mojo_cache size in GiB before LRU pruning (default: 16; 0 disables auto-prune).")
    p.add_argument("--clear-all", action="store_true", help="Clear all entries in .mojo_cache and crashdb.")
    p.add_argument("--tmp", action="store_true", help="Also prune stale /tmp/flint-* directories older than --tmp-age-hours.")
    p.add_argument("--tmp-only", action="store_true", help="Only prune stale /tmp/flint-* directories.")
    p.add_argument("--tmp-age-hours", type=float, default=24.0, help="Minimum age in hours for /tmp/flint-* cleanup (default: 24).")
    p.add_argument("--dry-run", action="store_true", help="Report what would be reclaimed without deleting.")
    p.add_argument("--quiet", action="store_true", help="Only print when space is actually reclaimed.")
    p.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = p.parse_args(argv)

    result: Dict[str, Any] = {"ok": True}
    if not args.tmp_only:
        result["cache"] = prune_mojo_cache(
            root=ROOT,
            max_gb=args.max_gb,
            dry_run=args.dry_run,
            clear_all=args.clear_all,
            clear_crashdb=True,
        )
    if args.tmp or args.tmp_only:
        result["tmp"] = clean_stale_tmp(
            max_age_hours=args.tmp_age_hours,
            dry_run=args.dry_run,
        )

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    prefix = "[Flint Cache] (dry-run)" if args.dry_run else "[Flint Cache]"
    c = result.get("cache")
    if c is not None:
        total_rec = c["reclaimed_bytes"] + c["crashdb_reclaimed_bytes"]
        if total_rec > 0 or not args.quiet:
            rec_mib = total_rec / (1024 ** 2)
            after_gib = c["after_bytes"] / (1024 ** 3)
            action = "Would reclaim" if args.dry_run else "Reclaimed"
            print(
                f"{prefix} {action} {rec_mib:.1f} MiB "
                f"(.mojo_cache files={c['removed_files']}, crashdb files={c['crashdb_removed_files']}, "
                f"remaining .mojo_cache={after_gib:.2f} GiB)."
            )
    t = result.get("tmp")
    if t is not None:
        if t["removed_count"] > 0 or not args.quiet:
            rec_mib = t["reclaimed_bytes"] / (1024 ** 2)
            action = "Would remove" if args.dry_run else "Removed"
            print(f"{prefix} {action} {t['removed_count']} stale /tmp/flint-* item(s) ({rec_mib:.1f} MiB).")
    return 0


def run_doctor(root: Path = ROOT, include_fixes: bool = False) -> Dict[str, Any]:
    """Probes Mojo 1.3, Vulkan ICD, inotify, chrpath, display/audio, and ACP agents."""
    distro = _detect_linux_distro()
    checks: Dict[str, Dict[str, Any]] = {}

    # 1. Mojo 1.3
    try:
        mojo_bin, mojo_env = _resolve_mojo_env(root)
        probe = subprocess.run(
            [mojo_bin, "--version"], env=mojo_env, capture_output=True, text=True, timeout=10
        )
        version = (probe.stdout or probe.stderr).strip()
        checks["mojo"] = {
            "ok": probe.returncode == 0 and re.match(r"^Mojo 1\.3(?:\.|\s|$)", version) is not None,
            "detail": f"{mojo_bin} ({version or 'unknown version'})",
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        checks["mojo"] = {"ok": False, "detail": str(exc)}

    # 2. Vulkan ICD
    icd_files: List[str] = []
    for d in (Path("/usr/share/vulkan/icd.d"), Path("/etc/vulkan/icd.d")):
        if d.is_dir():
            icd_files.extend(sorted(str(p) for p in d.glob("*.json")))
    checks["vulkan_icd"] = {
        "ok": len(icd_files) > 0,
        "detail": f"{len(icd_files)} ICD manifest(s)" if icd_files else "No Vulkan ICD manifests found",
        "icds": icd_files,
    }

    # 3. inotify max_user_watches
    inotify_path = Path("/proc/sys/fs/inotify/max_user_watches")
    watches = 0
    if inotify_path.is_file():
        try:
            watches = int(inotify_path.read_text(encoding="utf-8").strip())
        except ValueError:
            watches = 0
    checks["inotify"] = {
        "ok": watches >= 65536,
        "detail": f"max_user_watches={watches}" if watches else "unavailable",
        "max_user_watches": watches,
    }

    # 4. chrpath / patchelf
    chrpath_bin = shutil.which("chrpath") or shutil.which("patchelf")
    checks["chrpath"] = {
        "ok": bool(chrpath_bin),
        "detail": chrpath_bin or "neither chrpath nor patchelf found on PATH",
    }

    # 5. ACP agents
    found_agents: List[str] = []
    if os.environ.get("FLINT_AGENT"):
        found_agents.append(f"FLINT_AGENT={os.environ['FLINT_AGENT']}")
    for binary in ("claude-agent-acp", "gemini", "codex-acp"):
        hit = shutil.which(binary)
        if hit:
            found_agents.append(f"{binary} ({hit})")
    checks["acp_agents"] = {
        "ok": len(found_agents) > 0,
        "detail": ", ".join(found_agents) if found_agents else "none detected on PATH",
        "detected": found_agents,
    }

    # 6. Disk headroom & .mojo_cache / crashdb bloat check
    try:
        du = shutil.disk_usage(root)
        free_gib = du.free / (1024 ** 3)
    except OSError:
        free_gib = -1.0
    max_share = root / ".pixi" / "envs" / "default" / "share" / "max"
    mojo_cache_bytes = _dir_size_bytes(max_share / "cache" / ".mojo_cache")
    crashdb_bytes = _dir_size_bytes(max_share / "crashdb")
    mojo_cache_gib = mojo_cache_bytes / (1024 ** 3)
    crashdb_mib = crashdb_bytes / (1024 ** 2)
    cache_limit_gb = float(os.environ.get("FLINT_MOJO_CACHE_MAX_GB", "16") or "16")
    disk_ok = (free_gib < 0 or free_gib >= 15.0) and (cache_limit_gb <= 0 or mojo_cache_gib <= cache_limit_gb)
    checks["disk_and_cache"] = {
        "ok": disk_ok,
        "detail": (
            f"free={free_gib:.1f} GiB, .mojo_cache={mojo_cache_gib:.2f} GiB (limit {cache_limit_gb:.0f} GiB), "
            f"crashdb={crashdb_mib:.1f} MiB"
        ),
        "free_gib": round(free_gib, 2),
        "mojo_cache_gib": round(mojo_cache_gib, 3),
        "crashdb_mib": round(crashdb_mib, 2),
        "cache_limit_gib": cache_limit_gb,
    }

    fix_catalog = _distro_fix_commands(distro)
    recommended_fixes: Dict[str, List[str]] = {}
    if include_fixes:
        for key, cmds in fix_catalog.items():
            recommended_fixes[key] = cmds

    return {
        "ok": all(checks[k]["ok"] for k in ("mojo", "vulkan_icd")),
        "distro": distro,
        "checks": checks,
        "fixes": recommended_fixes,
    }


def _cmd_relay(argv: Sequence[str]) -> int:
    """Builds and runs Flint's pure-Mojo UDP RoomDirectoryRelay + optional RFC 6455 WebBridgeGateway."""
    p = argparse.ArgumentParser(
        prog="flint relay",
        description="Run Flint's pure-Mojo multiplayer room relay & browser WebSocket crossplay bridge.",
    )
    p.add_argument("--udp-port", type=int, default=7777, help="UDP port for RoomDirectoryRelay (default: 7777).")
    p.add_argument("--ws-port", type=int, default=7778, help="TCP/WS port for WebBridgeGateway (default: 7778).")
    p.add_argument("--ws-bridge", action="store_true", help="Enable RFC 6455 WebSocket <-> UDP crossplay bridge.")
    p.add_argument("--max-ticks", type=int, default=0, help="Stop after N poll ticks (0 = run forever).")
    p.add_argument("--dry-run", action="store_true", help="Print build/run commands without launching.")
    p.add_argument("--json", action="store_true", help="Emit JSON output (for --dry-run).")
    args = p.parse_args(argv)

    relay_src = ROOT / "examples" / "relay" / "main.mojo"
    relay_bin = ROOT / "build" / "flint-relay"
    if not relay_src.is_file():
        sys.stderr.write(f"[flint relay] ERROR: Missing {relay_src}\n")
        return 1

    mojo_bin, mojo_env = _resolve_mojo_env(ROOT)
    build_cmd = [
        mojo_bin,
        "build",
        str(relay_src),
        "-o",
        str(relay_bin),
        "-I",
        str(ROOT / "src"),
        "-I",
        str(ROOT / "tests"),
        "-O3",
        "--fp-mode",
        "contract=off",
        "--Werror",
    ]
    run_cmd = [str(relay_bin), "--udp-port", str(args.udp_port), "--ws-port", str(args.ws_port)]
    if args.ws_bridge:
        run_cmd.append("--ws-bridge")
    if args.max_ticks > 0:
        run_cmd.extend(["--max-ticks", str(args.max_ticks)])

    if args.dry_run:
        payload = {"ok": True, "build_cmd": build_cmd, "run_cmd": run_cmd, "ws_bridge": args.ws_bridge}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("Build:", " ".join(build_cmd))
            print("Run:  ", " ".join(run_cmd))
        return 0

    relay_bin.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(build_cmd, env=mojo_env, check=False)
    if res.returncode != 0:
        return int(res.returncode)
    run_res = subprocess.run(run_cmd, env=mojo_env, check=False)
    return int(run_res.returncode)


def _cmd_doctor(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(
        prog="flint doctor",
        description="Inspect Flint Engine v5 host prerequisites and print actionable --fix commands.",
    )
    p.add_argument("--fix", action="store_true", help="Print exact copy-pasteable distro install commands.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    args = p.parse_args(argv)
    report = run_doctor(ROOT, include_fixes=args.fix)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print("============================================================")
    print(f" FLINT ENGINE ENVIRONMENT DOCTOR (v{FLINT_CLI_VERSION}, distro={report['distro']})")
    print("============================================================")
    mojo_info = report["checks"].get("mojo", {})
    if mojo_info.get("ok"):
        print(f"  [OK]   Mojo 1.3 toolchain: {mojo_info.get('detail', '')}")
    else:
        print(f"  [WARN] Mojo 1.3 toolchain: {mojo_info.get('detail', 'missing')}")
    for name, info in report["checks"].items():
        if name == "mojo":
            continue
        tag = "OK  " if info["ok"] else "WARN"
        print(f"  [{tag}] {name:<12} {info['detail']}")
    if args.fix:
        print("\nActionable Fix Commands:")
        for key, cmds in report["fixes"].items():
            status = "installed" if report["checks"].get(key, {}).get("ok") else "recommended"
            print(f"  # {key} ({status})")
            for cmd in cmds:
                print(f"  {cmd}")
    return 0


def _cmd_ci_plan(argv: Sequence[str]) -> int:
    """Computes the minimal impacted test/build plan using `tools/flint_import_graph.py`."""
    p = argparse.ArgumentParser(
        prog="flint ci-plan",
        description="Compute minimal impacted PR CI test/build set using the transitive Mojo import graph.",
    )
    p.add_argument("--base", default="HEAD~1", help="Base git ref to diff against (default: HEAD~1).")
    p.add_argument("--changed", nargs="*", default=None, help="Explicit changed file list (overrides git diff).")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON plan.")
    args = p.parse_args(argv)
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import flint_import_graph

    plan = flint_import_graph.compute_ci_plan(root=ROOT, changed_files=args.changed, base_ref=args.base)
    if args.json:
        print(json.dumps(plan, indent=2))
    else:
        print(
            f"[flint ci-plan] base={plan['base_ref']} changed={len(plan['changed_files'])} "
            f"full_rebuild={plan['full_rebuild']} est={plan['estimated_minutes']}m "
            f"within_15m={plan['within_15m_budget']}"
        )
        print(f"  core_suites:   {', '.join(plan['impacted_core_suites']) or '(none)'}")
        print(f"  v5_suites:     {', '.join(plan['impacted_v5_suites']) or '(none)'}")
        print(f"  studio_suites: {', '.join(plan['impacted_studio_suites']) or '(none)'}")
        print(f"  labs:          {', '.join(plan['impacted_labs']) or '(none)'}")
        print(f"  python_tests:  {', '.join(plan['impacted_python_tests']) or '(none)'}")
        print(
            f"  gates: bridge={plan['run_bridge_check']} fuzz={plan['run_fuzz']} "
            f"templates={plan['run_template_smoke']} perf={plan['run_perf_gate']} live_mcp={plan['run_live_mcp']}"
        )
    return 0


def _cmd_fuzz(argv: Sequence[str]) -> int:
    """Builds and runs the Pure-Mojo 1.3 deterministic decoder fuzzer (`tools/fuzz_tool.mojo`)."""
    p = argparse.ArgumentParser(
        prog="flint fuzz",
        description="Run the Pure-Mojo deterministic corpus/mutation fuzzer across binary & network decoders.",
    )
    p.add_argument("--iters", type=int, default=128, help="Iterations per target (default: 128).")
    p.add_argument("--seed", type=int, default=0xF11A7006, help="Deterministic SplitMix64 seed.")
    p.add_argument(
        "--target",
        default="all",
        choices=("all", "flpk", "b3dm", "webp", "mp4", "dxf", "net", "exr", "glb", "usd", "wasm"),
        help="Decoder target to fuzz (default: all).",
    )
    p.add_argument("--opt", default="-O3", choices=("-O0", "-O1", "-O2", "-O3"), help="Mojo optimization level.")
    p.add_argument("--dry-run", action="store_true", help="Print build/run commands without executing.")
    p.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = p.parse_args(argv)

    fuzz_src = ROOT / "tools" / "fuzz_tool.mojo"
    fuzz_bin = ROOT / "build" / "fuzz_tool"
    if not fuzz_src.is_file():
        sys.stderr.write(f"[flint fuzz] ERROR: Missing {fuzz_src}\n")
        return 1

    mojo_bin, mojo_env = _resolve_mojo_env(ROOT)
    build_cmd = [
        mojo_bin,
        "build",
        str(fuzz_src),
        "-I",
        str(ROOT / "src"),
        "-I",
        str(ROOT / "tools"),
        args.opt,
        "--fp-mode",
        "contract=off",
        "--Werror",
        "-o",
        str(fuzz_bin),
    ]
    run_cmd = [str(fuzz_bin), "--iters", str(args.iters), "--seed", str(args.seed), "--target", args.target]
    if args.dry_run:
        payload = {"ok": True, "dry_run": True, "build_cmd": build_cmd, "run_cmd": run_cmd}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("Build:", " ".join(build_cmd))
            print("Run:  ", " ".join(run_cmd))
        return 0

    src_mtime = _newest_mojo_mtime(ROOT / "src")
    tests_mtime = _newest_mojo_mtime(ROOT / "tests")
    ok_build, _cached, build_err, _build_sec = _compile_mojo_incremental(
        mojo_bin=mojo_bin,
        src=fuzz_src,
        out=fuzz_bin,
        opt=args.opt,
        env=mojo_env,
        src_tree_mtime=src_mtime,
        tests_tree_mtime=tests_mtime,
        force_build=False,
        root=ROOT,
        extra_inc_dirs=[ROOT / "tools"],
        cwd=ROOT,
        werror=True,
        deterministic_fp=True,
    )
    if not ok_build:
        sys.stderr.write(build_err + ("\n" if build_err and not build_err.endswith("\n") else ""))
        return 1

    rres = subprocess.run(run_cmd, cwd=str(ROOT), env=mojo_env, capture_output=True, text=True, check=False)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": rres.returncode == 0,
                    "returncode": rres.returncode,
                    "target": args.target,
                    "iters": args.iters,
                    "seed": args.seed,
                    "output": rres.stdout.splitlines(),
                    "stderr": rres.stderr.strip(),
                },
                indent=2,
            )
        )
    else:
        if rres.stdout:
            sys.stdout.write(rres.stdout)
        if rres.stderr:
            sys.stderr.write(rres.stderr)
    return int(rres.returncode)


def _cmd_toml_get(argv: Sequence[str]) -> int:
    """Single-source-of-truth `flint.toml` lookup helper shared by `tools/flint.sh`."""
    p = argparse.ArgumentParser(prog="flint toml-get", description="Read a section/key value from flint.toml.")
    p.add_argument("file", type=Path)
    p.add_argument("section")
    p.add_argument("key")
    p.add_argument("--skip-empty", action="store_true")
    args = p.parse_args(argv)
    if not args.file.is_file():
        return 1
    data = _parse_simple_toml(args.file)
    sec = data.get(args.section)
    if not isinstance(sec, dict) or args.key not in sec:
        return 1
    val = str(sec[args.key])
    if args.skip_empty and val == "":
        return 1
    print(val)
    return 0


def _delegate_flint_sh(subcommand: str, rest: Sequence[str], root: Path = ROOT) -> int:
    """Delegates engine lifecycle commands (`sketch`, `studio`, `mcp`, `lab`, `gate`, etc.) to `tools/flint.sh`."""
    flint_sh = root / "tools" / "flint.sh"
    if not flint_sh.is_file():
        sys.stderr.write(f"[flint] ERROR: Missing {flint_sh}; cannot run '{subcommand}'.\n")
        return 1
    cmd = ["bash", str(flint_sh), subcommand, *rest]
    res = subprocess.run(cmd, check=False)
    return int(res.returncode)


def _cmd_pkg(argv: Sequence[str]) -> int:
    """Delegates `flint pkg <add|remove|update|search|verify>` to `tools/flint_pkg.py`."""
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import flint_pkg
    return int(flint_pkg.main(argv))


def _cmd_vsix(argv: Sequence[str]) -> int:
    """Packages `tools/ide_companion/` into a zero-npm `.vsix` VS Code / Open VSX extension archive."""
    p = argparse.ArgumentParser(
        prog="flint vsix",
        description="Package tools/ide_companion/ into a verified .vsix archive (stdlib-only, zero npm).",
    )
    p.add_argument("--source", type=Path, default=ROOT / "tools" / "ide_companion", help="IDE companion directory.")
    p.add_argument("--out", "-o", type=Path, default=None, help="Output .vsix file path.")
    p.add_argument("--version", default="", help="Optional SemVer override for extension manifest.")
    p.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = p.parse_args(argv)

    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import flint_pkg

    ver_tag = args.version.strip() or FLINT_CLI_VERSION
    out_path = args.out if args.out is not None else (ROOT / "dist" / f"flint-engine-companion-{ver_tag}.vsix")
    try:
        rep = flint_pkg.package_vsix(args.source, out_path, version_override=args.version)
    except Exception as exc:
        sys.stderr.write(f"[flint vsix] ERROR: {exc}\n")
        return 1
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"[flint vsix] Packaged {rep['vsix_path']} ({rep['size_bytes']} bytes, sha256={rep['sha256'][:16]}...)")
    return 0


_ENGINE_TEST_SUBCOMMANDS = frozenset({
    "unit",
    "e2e",
    "v5",
    "cad-v6",
    "studio",
    "e2e-studio",
    "e2e-creative-3d",
    "--check-orphans",
    "--list-studio-suites",
    "all",
})


def _cmd_run(argv: Sequence[str], *, root: Path = ROOT) -> int:
    """Builds and runs a Flint project (`flint run [--fast|-O1|--debug|-O0|--release|-O3] [-- <args>]`)."""
    p = argparse.ArgumentParser(
        prog="flint run",
        description="Build and run a Flint project defined by flint.toml.",
    )
    p.add_argument("--fast", "-O1", action="store_true", help="Compile at -O1 for fast dev iteration.")
    p.add_argument("--debug", "-O0", action="store_true", help="Compile at -O0 for fastest compile.")
    p.add_argument("--release", "-O3", action="store_true", help="Compile at -O3 (default).")
    p.add_argument("--project", type=Path, default=None, help="Project directory containing flint.toml (default: cwd).")
    p.add_argument("--dry-run", action="store_true", help="Print build/run plan without compiling or executing.")
    p.add_argument("--json", action="store_true", help="Emit JSON output (with --dry-run).")
    args, passthrough = p.parse_known_args(argv)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    opt = "-O1" if args.fast else ("-O0" if args.debug else "-O3")
    proj_dir = (args.project if args.project is not None else Path.cwd()).resolve()
    toml_path = proj_dir / "flint.toml"
    if not toml_path.is_file():
        sys.stderr.write(f"[flint run] ERROR: No flint.toml found in {proj_dir}.\n")
        return 1

    parsed_toml = _parse_simple_toml(toml_path)
    proj_sec = parsed_toml.get("project", {})
    proj_name = proj_sec.get("name") or proj_dir.name
    proj_entry = proj_sec.get("entry") or "src/main.mojo"
    cmd = ["bash", str(root / "tools" / "flint.sh"), "run", opt]
    if passthrough:
        cmd.append("--")
        cmd.extend(passthrough)

    if args.dry_run:
        payload = {
            "ok": True,
            "command": "run",
            "project_dir": str(proj_dir),
            "name": proj_name,
            "entry": proj_entry,
            "opt": opt,
            "fast": args.fast,
            "cmd": cmd,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"[flint run] dry-run: {proj_name} ({proj_entry}, {opt})")
        return 0

    proc = subprocess.run(cmd, cwd=str(proj_dir), check=False)
    return int(proc.returncode)


def _cmd_test(argv: Sequence[str], *, root: Path = ROOT) -> int:
    """Runs project-local `tests/test_*.mojo` suites or delegates engine test suites to `tools/flint.sh test`."""
    raw = list(argv)
    if raw and raw[0] in _ENGINE_TEST_SUBCOMMANDS:
        return _delegate_flint_sh("test", raw, root=root)

    p = argparse.ArgumentParser(
        prog="flint test",
        description="Compile and run project tests (`tests/test_*.mojo`), or engine suites (`unit|e2e|v5|cad-v6|studio`).",
    )
    p.add_argument("--project", type=Path, default=None, help="Project directory containing flint.toml (default: cwd).")
    p.add_argument("--fast", "-O1", action="store_true", help="Compile tests at -O1 (default for project tests).")
    p.add_argument("--debug", "-O0", action="store_true", help="Compile tests at -O0.")
    p.add_argument("--release", "-O3", action="store_true", help="Compile tests at -O3.")
    p.add_argument("--filter", default="", help="Only run test files whose stem contains this substring.")
    p.add_argument("--dry-run", action="store_true", help="List discovered project tests and compile commands without executing.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    args, extra = p.parse_known_args(raw)

    proj_dir = (args.project if args.project is not None else Path.cwd()).resolve()
    resolved_root = root.resolve()
    is_project = (args.project is not None) or (proj_dir != resolved_root and (proj_dir / "flint.toml").is_file())
    if not is_project:
        return _delegate_flint_sh("test", raw, root=root)

    toml_path = proj_dir / "flint.toml"
    if not toml_path.is_file():
        sys.stderr.write(f"[flint test] ERROR: No flint.toml found in {proj_dir}.\n")
        return 1

    tests_dir = proj_dir / "tests"
    discovered = sorted(tests_dir.glob("test_*.mojo")) if tests_dir.is_dir() else []
    if args.filter:
        discovered = [t for t in discovered if args.filter in t.stem]
    if not discovered:
        msg = f"[flint test] No matching tests/test_*.mojo found in {proj_dir}."
        if args.json:
            print(json.dumps({"ok": False, "command": "test", "project_dir": str(proj_dir), "tests": [], "error": msg}, indent=2))
        else:
            sys.stderr.write(msg + "\n")
        return 1

    opt = "-O3" if args.release else ("-O0" if args.debug else "-O1")
    parsed_toml = _parse_simple_toml(toml_path)
    eng_sec = parsed_toml.get("engine", {})
    werror_val = eng_sec.get("werror", "true").lower()
    det_fp_val = eng_sec.get("deterministic_fp", "true").lower()

    build_dir = proj_dir / "build" / "tests"
    kit_inc_paths = _collect_kit_include_paths(proj_dir, root=resolved_root)
    plan_items: List[Dict[str, Any]] = []
    for test_src in discovered:
        out_bin = build_dir / test_src.stem
        inc_flags = ["-I", str(resolved_root / "src")]
        if (proj_dir / "src").is_dir():
            inc_flags.extend(["-I", str(proj_dir / "src")])
        if tests_dir.is_dir():
            inc_flags.extend(["-I", str(tests_dir)])
        for kit_inc in kit_inc_paths:
            inc_flags.extend(["-I", str(kit_inc)])
        cmd = ["mojo", "build", str(test_src), *inc_flags, opt]
        if det_fp_val != "false":
            cmd.extend(["--fp-mode", "contract=off"])
        if werror_val != "false":
            cmd.append("--Werror")
        cmd.extend(["-o", str(out_bin)])
        plan_items.append({
            "name": test_src.stem,
            "source": str(test_src),
            "binary": str(out_bin),
            "build_cmd": cmd,
        })

    if args.dry_run:
        payload = {
            "ok": True,
            "command": "test",
            "project_dir": str(proj_dir),
            "opt": opt,
            "tests": plan_items,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"[flint test] dry-run ({opt}): {len(plan_items)} test(s) in {proj_dir}")
            for it in plan_items:
                print(f"  - {it['name']}: {' '.join(it['build_cmd'])}")
        return 0

    try:
        mojo_bin, mojo_env = _resolve_mojo_env(resolved_root)
    except FileNotFoundError as exc:
        sys.stderr.write(f"[flint test] ERROR: {exc}\n")
        return 1
    build_dir.mkdir(parents=True, exist_ok=True)
    src_mtime = max(
        _newest_mojo_mtime(resolved_root / "src"),
        _newest_mojo_mtime(proj_dir / "src"),
        _newest_mojo_mtime(proj_dir / ".flint" / "packages"),
    )
    tests_mtime = _newest_mojo_mtime(tests_dir)
    extra_inc: List[Path] = []
    if (proj_dir / "src").is_dir():
        extra_inc.append(proj_dir / "src")
    if tests_dir.is_dir():
        extra_inc.append(tests_dir)
    for kit_inc in kit_inc_paths:
        if kit_inc not in extra_inc:
            extra_inc.append(kit_inc)

    results: List[Dict[str, Any]] = []
    failed = 0
    for it in plan_items:
        ok_b, cached_b, err_b, _sec_b = _compile_mojo_incremental(
            mojo_bin=mojo_bin,
            src=Path(it["source"]),
            out=Path(it["binary"]),
            opt=opt,
            env=mojo_env,
            src_tree_mtime=src_mtime,
            tests_tree_mtime=tests_mtime,
            force_build=False,
            root=resolved_root,
            extra_inc_dirs=extra_inc,
            cwd=proj_dir,
            werror=(werror_val != "false"),
            deterministic_fp=(det_fp_val != "false"),
        )
        if not ok_b:
            failed += 1
            if not args.json and err_b:
                sys.stderr.write(err_b + "\n")
            results.append({"name": it["name"], "status": "build_failed", "rc": 1, "cached": cached_b})
            continue
        rproc = subprocess.run([it["binary"], *extra], cwd=str(proj_dir), env=mojo_env, capture_output=args.json, text=True, check=False)
        if rproc.returncode != 0:
            failed += 1
            results.append({"name": it["name"], "status": "failed", "rc": rproc.returncode, "cached": cached_b})
        else:
            results.append({"name": it["name"], "status": "passed", "rc": 0, "cached": cached_b})

    if args.json:
        print(json.dumps({"ok": failed == 0, "command": "test", "project_dir": str(proj_dir), "opt": opt, "results": results}, indent=2))
    else:
        print(f"[flint test] {len(results) - failed}/{len(results)} passed ({opt})")
    return 0 if failed == 0 else 1


def _elf_build_id(elf_path: Path) -> Optional[str]:
    readelf = shutil.which("readelf")
    if not readelf or not elf_path.is_file():
        return None
    res = subprocess.run([readelf, "-nW", str(elf_path)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None
    m = re.search(r"Build ID:\s*([0-9a-fA-F]+)", res.stdout)
    return m.group(1).lower() if m else None


def _elf_executable_segments(elf_path: Path) -> List[Tuple[int, int, int]]:
    readelf = shutil.which("readelf")
    if not readelf or not elf_path.is_file():
        return []
    res = subprocess.run([readelf, "-lW", str(elf_path)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return []
    segments: List[Tuple[int, int, int]] = []
    for line in res.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] == "LOAD" and "E" in "".join(fields[6:-1]):
            try:
                offset, vaddr, filesz = int(fields[1], 16), int(fields[2], 16), int(fields[4], 16)
                segments.append((offset, vaddr, filesz))
            except (ValueError, IndexError):
                continue
    return segments


def _symbolize_address(symbol_file: Path, vaddr_hex: str) -> str:
    llvm_sym = shutil.which("llvm-symbolizer")
    if llvm_sym:
        res = subprocess.run(
            [llvm_sym, "--output-style=GNU", "--inlines", "-e", str(symbol_file), vaddr_hex],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            lines = [ln.strip() for ln in res.stdout.strip().splitlines() if ln.strip()]
            if len(lines) >= 2:
                return f"{lines[0]} at {lines[1]}"
            return lines[0]
    addr2line = shutil.which("addr2line")
    if addr2line:
        res = subprocess.run(
            [addr2line, "-f", "-i", "-p", "-e", str(symbol_file), vaddr_hex],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    return f"?? at ??:0 ({vaddr_hex})"


def _cmd_crash(argv: Sequence[str]) -> int:
    """Crash report utilities (`flint crash symbolize <crash_log> [--binary PATH] [--symbols-dir PATH] [--json]`)."""
    parser = argparse.ArgumentParser(
        prog="flint crash",
        description="Symbolize Flint crash reports against an ELF binary or split-symbol archive.",
    )
    sub = parser.add_subparsers(dest="action")
    p_sym = sub.add_parser("symbolize", help="Resolve stack frames in a Flint crash log to function/file:line")
    p_sym.add_argument("crash_log", type=Path, help="Path to crash.txt / crash log")
    p_sym.add_argument("--binary", type=Path, default=None, help="ELF binary or shared library (defaults to executable: in crash log)")
    p_sym.add_argument("--symbols-dir", type=Path, default=None, help="Optional split-symbol archive dir containing <sha256>.debug")
    p_sym.add_argument("--mapped-path", default="", help="Override mapped path filter in /proc/self/maps section")
    p_sym.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    args = parser.parse_args(list(argv))
    if args.action != "symbolize":
        parser.print_help()
        return 2

    crash_path: Path = args.crash_log
    if not crash_path.is_file():
        sys.stderr.write(f"[flint crash] ERROR: crash log not found: {crash_path}\n")
        return 1
    report = crash_path.read_text(encoding="utf-8", errors="replace")

    exe_match = re.search(r"^executable:\s*(.+)$", report, re.M)
    saved_bid_match = re.search(r"^build_id:\s*([0-9a-fA-F]+)$", report, re.M)
    saved_bid = saved_bid_match.group(1).lower() if saved_bid_match else ""
    bin_path: Optional[Path] = args.binary
    if bin_path is None and exe_match:
        bin_path = Path(exe_match.group(1).strip())
    if bin_path is None or not bin_path.is_file():
        sys.stderr.write(f"[flint crash] ERROR: binary not found (pass --binary PATH): {bin_path}\n")
        return 1

    symbol_file = bin_path
    if args.symbols_dir is not None:
        digest = hashlib.sha256(bin_path.read_bytes()).hexdigest()
        cand_sym = args.symbols_dir / f"{digest}.debug"
        if not cand_sym.is_file():
            sys.stderr.write(f"[flint crash] ERROR: no split symbols '{cand_sym.name}' in {args.symbols_dir}\n")
            return 1
        bin_bid = _elf_build_id(bin_path)
        sym_bid = _elf_build_id(cand_sym)
        if bin_bid and sym_bid and bin_bid != sym_bid:
            sys.stderr.write("[flint crash] ERROR: ELF and split symbol GNU Build IDs do not match\n")
            return 1
        symbol_file = cand_sym

    bin_bid = _elf_build_id(bin_path)
    if saved_bid and bin_bid and saved_bid != bin_bid and not args.mapped_path:
        sys.stderr.write(
            f"[flint crash] ERROR: crash log build_id ({saved_bid}) does not match binary ({bin_bid})\n"
        )
        return 1

    mapped_target = args.mapped_path or (exe_match.group(1).strip() if exe_match else str(bin_path))
    mappings: List[Tuple[int, int, int]] = []
    for line in report.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        mpath = fields[-1].removesuffix(" (deleted)")
        if mpath != mapped_target and Path(mpath).name != bin_path.name:
            continue
        if "x" in fields[1] and re.fullmatch(r"[0-9a-fA-F]+-[0-9a-fA-F]+", fields[0]):
            start_s, end_s = fields[0].split("-")
            mappings.append((int(start_s, 16), int(end_s, 16), int(fields[2], 16)))

    segments = _elf_executable_segments(bin_path)
    raw_frames = re.findall(r"^\s*(#\d+|pc)\s+(0x[0-9a-fA-F]+)", report, re.M)
    if not raw_frames:
        sys.stderr.write("[flint crash] ERROR: no stack frames (`#N 0x...` or `pc 0x...`) found in crash log.\n")
        return 1

    symbolized: List[Dict[str, Any]] = []
    for frame_label, addr_str in raw_frames:
        pc = int(addr_str, 16) - (0 if frame_label == "pc" else 1)
        resolved_vaddr: Optional[int] = None
        if mappings and segments:
            for low, high, file_base in mappings:
                if low <= pc < high:
                    file_off = pc - low + file_base
                    for seg_off, seg_vaddr, seg_size in segments:
                        if seg_off <= file_off < seg_off + seg_size:
                            resolved_vaddr = seg_vaddr + (file_off - seg_off)
                            break
                    if resolved_vaddr is not None:
                        break
        elif segments:
            # Direct static / non-PIE virtual address fallback when /proc/self/maps is omitted
            for _seg_off, seg_vaddr, seg_size in segments:
                if seg_vaddr <= pc < seg_vaddr + seg_size:
                    resolved_vaddr = pc
                    break
        if resolved_vaddr is None:
            resolved_vaddr = pc
        vaddr_hex = hex(resolved_vaddr)
        sym_text = _symbolize_address(symbol_file, vaddr_hex)
        symbolized.append(
            {
                "frame": frame_label,
                "address": addr_str,
                "vaddr": vaddr_hex,
                "symbol": sym_text,
            }
        )

    payload = {
        "ok": True,
        "crash_log": str(crash_path),
        "binary": str(bin_path),
        "symbols": str(symbol_file),
        "build_id": bin_bid or saved_bid,
        "frames": symbolized,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for fr in symbolized:
            print(f"{fr['frame']} {fr['address']} ({fr['vaddr']}): {fr['symbol']}")
    return 0


# ---------------------------------------------------------------------------
# Sandboxed Wasm 2.0 Mod Authoring SDK (`flint mod <new|inspect|sign|verify>`)
# Wire-compatible with `src/flint/app/mod_sandbox.mojo` (`FLMD` v1 + `flmod.v2`)
# ---------------------------------------------------------------------------

_FLMOD_MAGIC = 0x444D4C46  # "FLMD" little-endian
_FLMOD_VERSION = 1

_MOD_CAP_MAP: Dict[str, int] = {
    "none": 0,
    "ecs_read": 1 << 0,
    "events": 1 << 1,
    "ecs_write": 1 << 2,
    "ui": 1 << 3,
    "log": 1 << 4,
    "all": 0x1F,
}

_MOD_HOST_REQUIRED_CAP: Dict[str, str] = {
    "flint_get_time": "ecs_read",
    "flint_ecs_entity_count": "ecs_read",
    "flint_ecs_entity_handle": "ecs_read",
    "flint_ecs_read_f32": "ecs_read",
    "flint_ecs_read_i32": "ecs_read",
    "flint_ecs_write_f32": "ecs_write",
    "flint_ecs_write_i32": "ecs_write",
    "flint_ecs_spawn": "ecs_write",
    "flint_ecs_despawn": "ecs_write",
    "flint_emit_event": "events",
    "flint_ui_draw_label": "ui",
    "flint_log": "log",
}

_WASM_VALTYPE_NAMES: Dict[int, str] = {
    0x7F: "i32",
    0x7E: "i64",
    0x7D: "f32",
    0x7C: "f64",
    0x7B: "v128",
    0x70: "funcref",
    0x6F: "externref",
}

_WASM_KIND_NAMES: Dict[int, str] = {
    0x00: "func",
    0x01: "table",
    0x02: "memory",
    0x03: "global",
}


def _wasm_uleb_encode(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _wasm_uleb_decode(buf: bytes, off: int) -> Tuple[int, int]:
    res = 0
    shift = 0
    n = len(buf)
    while off < n and shift < 35:
        b = buf[off]
        off += 1
        res |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return res, off
        shift += 7
    raise ValueError("Truncated or malformed Wasm ULEB128 integer")


def _wasm_read_name(buf: bytes, off: int) -> Tuple[str, int]:
    length, off = _wasm_uleb_decode(buf, off)
    if off + length > len(buf):
        raise ValueError("Truncated Wasm UTF-8 name")
    return buf[off : off + length].decode("utf-8", errors="replace"), off + length


def _build_starter_mod_wasm() -> bytes:
    """Builds a minimal valid Wasm 2.0 binary exporting `memory`, `on_init() -> i32`, and `on_tick(i32) -> i32`."""
    def sec(sec_id: int, payload: bytes) -> bytes:
        return bytes([sec_id]) + _wasm_uleb_encode(len(payload)) + payload

    def enc_name(s: str) -> bytes:
        raw = s.encode("utf-8")
        return _wasm_uleb_encode(len(raw)) + raw

    # Type section: [0]: () -> i32, [1]: (i32) -> i32
    tsec = bytes([2, 0x60, 0, 1, 0x7F, 0x60, 1, 0x7F, 1, 0x7F])
    # Import section: env.flint_ecs_entity_count : func type 0
    isec = bytes([1]) + enc_name("env") + enc_name("flint_ecs_entity_count") + bytes([0x00, 0x00])
    # Function section: 2 defined functions (types 0, 1)
    fsec = bytes([2, 0x00, 0x01])
    # Memory section: min=1, max=4 pages
    msec = bytes([1, 0x01, 0x01, 0x04])
    # Export section: memory (0), on_init (func 1), on_tick (func 2)
    esec = (
        bytes([3])
        + enc_name("memory") + bytes([0x02, 0x00])
        + enc_name("on_init") + bytes([0x00, 0x01])
        + enc_name("on_tick") + bytes([0x00, 0x02])
    )
    # Code section: body0 = call 0; end; body1 = local.get 0; i32.const 1; i32.add; end
    body0 = bytes([0x00, 0x10, 0x00, 0x0B])
    body1 = bytes([0x00, 0x20, 0x00, 0x41, 0x01, 0x6A, 0x0B])
    csec = bytes([2]) + _wasm_uleb_encode(len(body0)) + body0 + _wasm_uleb_encode(len(body1)) + body1

    return (
        b"\x00asm\x01\x00\x00\x00"
        + sec(1, tsec)
        + sec(2, isec)
        + sec(3, fsec)
        + sec(5, msec)
        + sec(7, esec)
        + sec(10, csec)
    )


def inspect_wasm_binary(wasm_bytes: bytes) -> Dict[str, Any]:
    """Pure-Python Wasm 2.0 binary inspector (types, imports, exports, memory, required Flint caps)."""
    if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
        raise ValueError("Invalid Wasm binary magic (expected \\0asm)")
    version = struct.unpack("<I", wasm_bytes[4:8])[0]
    if version != 1:
        raise ValueError(f"Unsupported Wasm binary version: {version}")

    off = 8
    n = len(wasm_bytes)
    types: List[Dict[str, Any]] = []
    imports: List[Dict[str, Any]] = []
    func_type_indices: List[int] = []
    import_func_types: List[int] = []
    exports: List[Dict[str, Any]] = []
    memories: List[Dict[str, Any]] = []
    sections_seen: List[int] = []
    code_bodies = 0

    def _fmt_sig(tidx: int) -> str:
        if 0 <= tidx < len(types):
            t = types[tidx]
            return f"({', '.join(t['params'])}) -> ({', '.join(t['results'])})"
        return f"type[{tidx}]"

    while off < n:
        sec_id = wasm_bytes[off]
        off += 1
        sec_len, off = _wasm_uleb_decode(wasm_bytes, off)
        sec_end = off + sec_len
        if sec_end > n:
            raise ValueError(f"Truncated Wasm section {sec_id}")
        sections_seen.append(sec_id)
        cur = off
        if sec_id == 1:  # Type
            count, cur = _wasm_uleb_decode(wasm_bytes, cur)
            for _ in range(count):
                if cur >= sec_end or wasm_bytes[cur] != 0x60:
                    raise ValueError("Expected 0x60 functype tag in Type section")
                cur += 1
                np, cur = _wasm_uleb_decode(wasm_bytes, cur)
                params = [_WASM_VALTYPE_NAMES.get(wasm_bytes[cur + i], f"0x{wasm_bytes[cur + i]:02x}") for i in range(np)]
                cur += np
                nr, cur = _wasm_uleb_decode(wasm_bytes, cur)
                results = [_WASM_VALTYPE_NAMES.get(wasm_bytes[cur + i], f"0x{wasm_bytes[cur + i]:02x}") for i in range(nr)]
                cur += nr
                types.append({"params": params, "results": results})
        elif sec_id == 2:  # Import
            count, cur = _wasm_uleb_decode(wasm_bytes, cur)
            for _ in range(count):
                mod_name, cur = _wasm_read_name(wasm_bytes, cur)
                field_name, cur = _wasm_read_name(wasm_bytes, cur)
                kind = wasm_bytes[cur]
                cur += 1
                rec: Dict[str, Any] = {
                    "module": mod_name,
                    "name": field_name,
                    "kind": _WASM_KIND_NAMES.get(kind, f"0x{kind:02x}"),
                }
                if kind == 0x00:
                    tidx, cur = _wasm_uleb_decode(wasm_bytes, cur)
                    import_func_types.append(tidx)
                    rec["type_idx"] = tidx
                    rec["signature"] = _fmt_sig(tidx)
                elif kind == 0x01:  # table
                    cur += 1  # elemtype
                    fl = wasm_bytes[cur]; cur += 1
                    _, cur = _wasm_uleb_decode(wasm_bytes, cur)
                    if fl & 1:
                        _, cur = _wasm_uleb_decode(wasm_bytes, cur)
                elif kind == 0x02:  # memory
                    fl = wasm_bytes[cur]; cur += 1
                    mn, cur = _wasm_uleb_decode(wasm_bytes, cur)
                    mx = None
                    if fl & 1:
                        mx, cur = _wasm_uleb_decode(wasm_bytes, cur)
                    rec["min_pages"] = mn
                    rec["max_pages"] = mx
                elif kind == 0x03:  # global
                    cur += 2
                if field_name in _MOD_HOST_REQUIRED_CAP:
                    rec["required_cap"] = _MOD_HOST_REQUIRED_CAP[field_name]
                imports.append(rec)
        elif sec_id == 3:  # Function
            count, cur = _wasm_uleb_decode(wasm_bytes, cur)
            for _ in range(count):
                tidx, cur = _wasm_uleb_decode(wasm_bytes, cur)
                func_type_indices.append(tidx)
        elif sec_id == 5:  # Memory
            count, cur = _wasm_uleb_decode(wasm_bytes, cur)
            for _ in range(count):
                fl = wasm_bytes[cur]; cur += 1
                mn, cur = _wasm_uleb_decode(wasm_bytes, cur)
                mx = None
                if fl & 1:
                    mx, cur = _wasm_uleb_decode(wasm_bytes, cur)
                memories.append({"min_pages": mn, "max_pages": mx})
        elif sec_id == 7:  # Export
            count, cur = _wasm_uleb_decode(wasm_bytes, cur)
            all_func_types = import_func_types + func_type_indices
            for _ in range(count):
                ename, cur = _wasm_read_name(wasm_bytes, cur)
                kind = wasm_bytes[cur]; cur += 1
                idx, cur = _wasm_uleb_decode(wasm_bytes, cur)
                rec = {
                    "name": ename,
                    "kind": _WASM_KIND_NAMES.get(kind, f"0x{kind:02x}"),
                    "index": idx,
                }
                if kind == 0x00 and 0 <= idx < len(all_func_types):
                    rec["signature"] = _fmt_sig(all_func_types[idx])
                exports.append(rec)
        elif sec_id == 10:  # Code
            code_bodies, cur = _wasm_uleb_decode(wasm_bytes, cur)
        off = sec_end

    req_caps = sorted({imp["required_cap"] for imp in imports if "required_cap" in imp})
    return {
        "valid_wasm": True,
        "wasm_version": version,
        "byte_length": len(wasm_bytes),
        "sha256": hashlib.sha256(wasm_bytes).hexdigest(),
        "sections": sections_seen,
        "type_count": len(types),
        "defined_func_count": len(func_type_indices),
        "code_body_count": code_bodies,
        "memories": memories,
        "imports": imports,
        "exports": exports,
        "required_capabilities": req_caps,
    }


# Pure-Python RFC 8032 Ed25519 (stdlib-only, bit-identical to `flint.net.kex.ed25519_*`)
_ED_P = (1 << 255) - 19
_ED_L = (1 << 252) + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_I = pow(2, (_ED_P - 1) // 4, _ED_P)


def _ed_xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_ED_D * y * y + 1, _ED_P - 2, _ED_P) % _ED_P
    x = pow(xx, (_ED_P + 3) // 8, _ED_P)
    if (x * x - xx) % _ED_P != 0:
        x = (x * _ED_I) % _ED_P
    if x % 2 != 0:
        x = _ED_P - x
    return x


_ED_BY = 4 * pow(5, _ED_P - 2, _ED_P) % _ED_P
_ED_BX = _ed_xrecover(_ED_BY)
_ED_B = (_ED_BX % _ED_P, _ED_BY % _ED_P, 1, (_ED_BX * _ED_BY) % _ED_P)


def _ed_point_add(p1: Tuple[int, int, int, int], p2: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _ED_P
    b = ((y1 + x1) * (y2 + x2)) % _ED_P
    c = (2 * t1 * t2 * _ED_D) % _ED_P
    d = (2 * z1 * z2) % _ED_P
    e, f, g, h = (b - a) % _ED_P, (d - c) % _ED_P, (d + c) % _ED_P, (b + a) % _ED_P
    return (e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P


def _ed_scalar_mul(pt: Tuple[int, int, int, int], s: int) -> Tuple[int, int, int, int]:
    q = (0, 1, 1, 0)
    cur = pt
    k = s % _ED_L
    while k > 0:
        if k & 1:
            q = _ed_point_add(q, cur)
        cur = _ed_point_add(cur, cur)
        k >>= 1
    return q


def _ed_encode_point(pt: Tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    zi = pow(z, _ED_P - 2, _ED_P)
    rx = (x * zi) % _ED_P
    ry = (y * zi) % _ED_P
    return (ry | ((rx & 1) << 255)).to_bytes(32, "little")


def _ed_decode_point(enc: bytes) -> Optional[Tuple[int, int, int, int]]:
    if len(enc) != 32:
        return None
    v = int.from_bytes(enc, "little")
    y = v & ((1 << 255) - 1)
    sign = (v >> 255) & 1
    if y >= _ED_P:
        return None
    u = (y * y - 1) % _ED_P
    vv = (_ED_D * y * y + 1) % _ED_P
    x = pow((u * pow(vv, _ED_P - 2, _ED_P)) % _ED_P, (_ED_P + 3) // 8, _ED_P)
    if (vv * x * x - u) % _ED_P != 0:
        x = (x * _ED_I) % _ED_P
        if (vv * x * x - u) % _ED_P != 0:
            return None
    if x == 0 and sign == 1:
        return None
    if (x & 1) != sign:
        x = _ED_P - x
    return (x, y, 1, (x * y) % _ED_P)


def _ed25519_public_key(seed32: bytes) -> bytes:
    h = hashlib.sha512(seed32).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return _ed_encode_point(_ed_scalar_mul(_ED_B, a))


def _ed25519_sign(seed32: bytes, msg: bytes) -> bytes:
    h = hashlib.sha512(seed32).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    prefix = h[32:]
    pub = _ed_encode_point(_ed_scalar_mul(_ED_B, a))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % _ED_L
    r_enc = _ed_encode_point(_ed_scalar_mul(_ED_B, r))
    k = int.from_bytes(hashlib.sha512(r_enc + pub + msg).digest(), "little") % _ED_L
    s = (r + k * a) % _ED_L
    return r_enc + s.to_bytes(32, "little")


def _ed25519_verify(pub32: bytes, msg: bytes, sig64: bytes) -> bool:
    if len(pub32) != 32 or len(sig64) != 64:
        return False
    a_pt = _ed_decode_point(pub32)
    r_pt = _ed_decode_point(sig64[:32])
    s = int.from_bytes(sig64[32:], "little")
    if a_pt is None or r_pt is None or s >= _ED_L:
        return False
    k = int.from_bytes(hashlib.sha512(sig64[:32] + pub32 + msg).digest(), "little") % _ED_L
    lhs = _ed_scalar_mul(_ED_B, s)
    rhs = _ed_point_add(r_pt, _ed_scalar_mul(a_pt, k))
    return _ed_encode_point(lhs) == _ed_encode_point(rhs)


def _caps_mask_from_value(val: Any) -> int:
    if isinstance(val, int):
        return val & 0x1F
    if isinstance(val, str):
        parts = [p.strip().lower() for p in val.split(",") if p.strip()]
    elif isinstance(val, (list, tuple)):
        parts = [str(p).strip().lower() for p in val if str(p).strip()]
    else:
        return 0
    mask = 0
    for p in parts:
        if p.isdigit():
            mask |= int(p)
        elif p in _MOD_CAP_MAP:
            mask |= _MOD_CAP_MAP[p]
        else:
            raise ValueError(f"Unknown mod capability '{p}'")
    return mask & 0x1F


def _caps_names_from_mask(mask: int) -> List[str]:
    names: List[str] = []
    for cap_name in ("ecs_read", "events", "ecs_write", "ui", "log"):
        if mask & _MOD_CAP_MAP[cap_name]:
            names.append(cap_name)
    return names


def _parse_flint_mod_toml(toml_path: Path) -> Dict[str, Any]:
    text = toml_path.read_text(encoding="utf-8")
    in_mod = False
    raw: Dict[str, str] = {}
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            in_mod = s == "[mod]"
            continue
        if in_mod and "=" in s:
            k, v = s.split("=", 1)
            raw[k.strip()] = v.strip()

    def _unquote(v: str, default: str = "") -> str:
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            return v[1:-1]
        return v or default

    caps_raw = raw.get("capabilities", '["ecs_read"]')
    if caps_raw.startswith("[") and caps_raw.endswith("]"):
        caps_items = [_unquote(tok.strip()) for tok in caps_raw[1:-1].split(",") if tok.strip()]
        granted_caps = _caps_mask_from_value(caps_items)
    elif caps_raw.isdigit():
        granted_caps = int(caps_raw) & 0x1F
    else:
        granted_caps = _caps_mask_from_value(_unquote(caps_raw))

    return _clamp_flmod_manifest({
        "mod_id": _unquote(raw.get("mod_id", '"mod"'), "mod"),
        "version": _unquote(raw.get("version", '"0.1.0"'), "0.1.0"),
        "granted_caps": granted_caps,
        "fuel_limit": int(raw.get("fuel_limit", "50000")),
        "max_events": int(raw.get("max_events", "64")),
        "max_spawns": int(raw.get("max_spawns", "16")),
        "max_memory_pages": int(raw.get("max_memory_pages", "16")),
        "wasm_path": _unquote(raw.get("wasm_path", '"build/mod.wasm"'), "build/mod.wasm"),
        "signature_hex": _unquote(raw.get("signature", '""'), ""),
    })


_MOD_CAP_ALL_MASK = 0x1F
_MOD_MAX_FUEL_LIMIT = 10_000_000
_MOD_MAX_EVENTS = 1024
_MOD_MAX_SPAWNS = 256
_MOD_MAX_MEMORY_PAGES = 64
_FLMOD_FORBIDDEN_FIELD_BYTES = (0x7C, 0x00, 0x0A, 0x0D)  # '|', '\0', '\n', '\r'


def _flmod_field_safe(s: str) -> bool:
    """Rejects `|`, `\\0`, `\\n`, `\\r` byte-for-byte matching `_flmod_field_safe` in `mod_sandbox.mojo`."""
    raw = str(s).encode("utf-8")
    return not any(b in _FLMOD_FORBIDDEN_FIELD_BYTES for b in raw)


def _validate_flmod_fields(manifest: Dict[str, Any]) -> None:
    if not _flmod_field_safe(str(manifest.get("mod_id", ""))) or not _flmod_field_safe(str(manifest.get("version", ""))):
        raise ValueError("flmod: mod_id and version must not contain '|', NUL, CR, or LF")


def _clamp_flmod_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Clamps capability mask & quotas identically to `ModManifest.__init__` in `mod_sandbox.mojo`."""
    clamped = dict(manifest)
    clamped["granted_caps"] = int(clamped.get("granted_caps", 0)) & _MOD_CAP_ALL_MASK
    clamped["fuel_limit"] = min(max(1, int(clamped.get("fuel_limit", 50000))), _MOD_MAX_FUEL_LIMIT)
    clamped["max_events"] = min(max(0, int(clamped.get("max_events", 64))), _MOD_MAX_EVENTS)
    clamped["max_spawns"] = min(max(0, int(clamped.get("max_spawns", 16))), _MOD_MAX_SPAWNS)
    clamped["max_memory_pages"] = min(max(1, int(clamped.get("max_memory_pages", 16))), _MOD_MAX_MEMORY_PAGES)
    return clamped


def _flmod_signing_payload(manifest: Dict[str, Any], wasm_bytes: bytes) -> str:
    """Exact canonical `flmod.v2` signing payload matching `src/flint/app/mod_sandbox.mojo`."""
    _validate_flmod_fields(manifest)
    m = _clamp_flmod_manifest(manifest)
    wasm_sha256 = hashlib.sha256(wasm_bytes).hexdigest()
    return (
        f"flmod.v2|{m['mod_id']}|{m['version']}|{int(m['granted_caps'])}"
        f"|{int(m['fuel_limit'])}|{int(m['max_events'])}|{int(m['max_spawns'])}"
        f"|{int(m['max_memory_pages'])}|{len(wasm_bytes)}|{wasm_sha256}"
    )


def _encode_flmod_package(manifest: Dict[str, Any], wasm_bytes: bytes) -> bytes:
    """Exact binary `.flmod` v1 container matching `encode_flmod_package` in `mod_sandbox.mojo`."""
    _validate_flmod_fields(manifest)
    m = _clamp_flmod_manifest(manifest)

    def put_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    return (
        struct.pack("<IHH", _FLMOD_MAGIC, _FLMOD_VERSION, 0)
        + put_str(str(m["mod_id"]))
        + put_str(str(m["version"]))
        + struct.pack(
            "<IIIII",
            int(m["granted_caps"]) & 0xFFFFFFFF,
            int(m["fuel_limit"]) & 0xFFFFFFFF,
            int(m["max_events"]) & 0xFFFFFFFF,
            int(m["max_spawns"]) & 0xFFFFFFFF,
            int(m["max_memory_pages"]) & 0xFFFFFFFF,
        )
        + put_str(str(m.get("signature_hex", "")))
        + struct.pack("<I", len(wasm_bytes))
        + wasm_bytes
    )


def _decode_flmod_package(pkg: bytes) -> Tuple[Dict[str, Any], bytes]:
    """Exact binary `.flmod` v1 decoder matching `decode_flmod_package` in `mod_sandbox.mojo`."""
    if len(pkg) < 8:
        raise ValueError("flmod: truncated header")
    magic, ver, _flags = struct.unpack("<IHH", pkg[:8])
    if magic != _FLMOD_MAGIC or ver != _FLMOD_VERSION:
        raise ValueError(f"flmod: bad magic/version (0x{magic:08x}, v{ver})")
    off = 8

    def get_str() -> str:
        nonlocal off
        if off + 4 > len(pkg):
            raise ValueError("flmod: truncated string length")
        slen = struct.unpack("<I", pkg[off : off + 4])[0]
        off += 4
        if off + slen > len(pkg):
            raise ValueError("flmod: truncated string payload")
        s = pkg[off : off + slen].decode("utf-8", errors="replace")
        off += slen
        return s

    mod_id = get_str()
    version = get_str()
    if off + 20 > len(pkg):
        raise ValueError("flmod: truncated manifest numeric fields")
    caps, fuel, max_ev, max_sp, max_pg = struct.unpack("<IIIII", pkg[off : off + 20])
    off += 20
    sig = get_str()
    if off + 4 > len(pkg):
        raise ValueError("flmod: truncated wasm length")
    wlen = struct.unpack("<I", pkg[off : off + 4])[0]
    off += 4
    if off + wlen > len(pkg):
        raise ValueError("flmod: truncated wasm bytecode")
    wasm_bytes = pkg[off : off + wlen]
    manifest = _clamp_flmod_manifest({
        "mod_id": mod_id,
        "version": version,
        "granted_caps": caps,
        "fuel_limit": fuel,
        "max_events": max_ev,
        "max_spawns": max_sp,
        "max_memory_pages": max_pg,
        "signature_hex": sig,
    })
    return manifest, wasm_bytes


def _load_mod_target(target: Path, wasm_override: Optional[Path] = None) -> Tuple[Optional[Dict[str, Any]], bytes, str]:
    """Loads either a `.flmod` archive, a `flint_mod.toml` (or project dir), or a raw `.wasm` binary."""
    p = target.resolve()
    if p.is_dir():
        cand = p / "flint_mod.toml"
        if not cand.is_file():
            raise FileNotFoundError(f"No flint_mod.toml found in directory: {p}")
        p = cand
    if not p.is_file():
        raise FileNotFoundError(f"Mod path not found: {p}")
    raw = p.read_bytes()
    if p.suffix == ".flmod" or (len(raw) >= 4 and struct.unpack("<I", raw[:4])[0] == _FLMOD_MAGIC):
        manifest, wasm_bytes = _decode_flmod_package(raw)
        return manifest, wasm_bytes, "flmod"
    if p.suffix == ".toml" or p.name == "flint_mod.toml":
        manifest = _parse_flint_mod_toml(p)
        wpath = wasm_override.resolve() if wasm_override else (p.parent / manifest["wasm_path"]).resolve()
        if not wpath.is_file():
            raise FileNotFoundError(f"Wasm binary referenced by {p} not found: {wpath}")
        return manifest, wpath.read_bytes(), "manifest"
    return None, raw, "wasm"


def _cmd_mod(argv: Sequence[str]) -> int:
    """Sandboxed Wasm 2.0 Mod Authoring SDK (`flint mod <new|inspect|sign|verify>`)."""
    p = argparse.ArgumentParser(
        prog="flint mod",
        description="Scaffold, inspect, sign, and verify sandboxed Wasm 2.0 .flmod mods.",
    )
    sub = p.add_subparsers(dest="mod_action", required=True)

    p_new = sub.add_parser("new", help="Scaffold a new Wasm 2.0 mod project (`mod-wasm` template).")
    p_new.add_argument("directory", type=Path, help="Target directory for the new mod project.")
    p_new.add_argument("--name", default="", help="Override mod display/package name.")
    p_new.add_argument("--force", action="store_true", help="Allow scaffolding into a non-empty directory.")
    p_new.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_ins = sub.add_parser("inspect", help="Inspect Wasm 2.0 exports, imports, memory & required Flint capabilities.")
    p_ins.add_argument("target", type=Path, help="Path to .wasm, .flmod, flint_mod.toml, or mod directory.")
    p_ins.add_argument("--wasm", type=Path, default=None, help="Override Wasm file when inspecting flint_mod.toml.")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_sign = sub.add_parser("sign", help="Sign a Wasm mod manifest (Ed25519 or HMAC-SHA256) and optionally pack .flmod.")
    p_sign.add_argument("target", type=Path, help="Path to flint_mod.toml, mod directory, or .wasm.")
    p_sign.add_argument("--wasm", type=Path, default=None, help="Override .wasm path.")
    p_sign.add_argument("--key", default="", help="HMAC-SHA256 signing secret key.")
    p_sign.add_argument("--key-env", default="", help="Environment variable holding HMAC-SHA256 secret key.")
    p_sign.add_argument("--ed25519-seed-hex", default="", help="64-hex (32-byte) RFC 8032 Ed25519 signing seed.")
    p_sign.add_argument("--out", type=Path, default=None, help="Write packed signed .flmod binary package.")
    p_sign.add_argument("--update-manifest", action="store_true", help="Write computed signature back into flint_mod.toml.")
    p_sign.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_ver = sub.add_parser("verify", help="Verify .flmod or flint_mod.toml + .wasm signature, structure & capabilities.")
    p_ver.add_argument("target", type=Path, help="Path to .flmod, flint_mod.toml, or mod directory.")
    p_ver.add_argument("--wasm", type=Path, default=None, help="Override .wasm path when verifying flint_mod.toml.")
    p_ver.add_argument("--key", default="", help="HMAC-SHA256 verification key.")
    p_ver.add_argument("--key-env", default="", help="Environment variable holding HMAC-SHA256 verification key.")
    p_ver.add_argument("--ed25519-pubkey-hex", default="", help="64-hex (32-byte) RFC 8032 Ed25519 public key.")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON output.")

    args = p.parse_args(argv)

    if args.mod_action == "new":
        try:
            rep = scaffold_project(
                args.directory,
                template="mod-wasm",
                name=args.name,
                force=args.force,
            )
            rep["command"] = "mod new"
        except (ValueError, FileExistsError, OSError) as exc:
            sys.stderr.write(f"[flint mod new] ERROR: {exc}\n")
            return 1
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(f"[flint mod new] Scaffolded Wasm 2.0 mod '{rep['name']}' at {rep['project_dir']}")
            for rel in rep["created_files"]:
                print(f"  + {rel}")
        return 0

    if args.mod_action == "inspect":
        try:
            manifest, wasm_bytes, kind = _load_mod_target(args.target, args.wasm)
            info = inspect_wasm_binary(wasm_bytes)
        except Exception as exc:
            sys.stderr.write(f"[flint mod inspect] ERROR: {exc}\n")
            return 1
        payload: Dict[str, Any] = {"ok": True, "source_kind": kind, "target": str(args.target), "wasm": info}
        if manifest is not None:
            sig = manifest.get("signature_hex", "")
            scheme = "ed25519" if sig.startswith("ed25519:") else ("hmac-sha256" if len(sig) == 64 else "unsigned")
            payload["manifest"] = {
                **manifest,
                "capabilities": _caps_names_from_mask(int(manifest["granted_caps"])),
                "signature_scheme": scheme,
            }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"[flint mod inspect] {args.target} ({kind}, {info['byte_length']} B, sha256={info['sha256'][:16]}...)")
            if manifest is not None:
                print(
                    f"  manifest: {manifest['mod_id']}@{manifest['version']} "
                    f"caps={payload['manifest']['capabilities']} fuel={manifest['fuel_limit']} "
                    f"mem_pages<={manifest['max_memory_pages']} sig={payload['manifest']['signature_scheme']}"
                )
            print(f"  imports ({len(info['imports'])}):")
            for imp in info["imports"]:
                cap_note = f" [requires {imp['required_cap']}]" if "required_cap" in imp else ""
                print(f"    - {imp['module']}.{imp['name']} ({imp['kind']} {imp.get('signature', '')}){cap_note}")
            print(f"  exports ({len(info['exports'])}):")
            for exp in info["exports"]:
                print(f"    - {exp['name']} ({exp['kind']} #{exp['index']} {exp.get('signature', '')})")
        return 0

    if args.mod_action == "sign":
        try:
            manifest, wasm_bytes, kind = _load_mod_target(args.target, args.wasm)
            if manifest is None:
                manifest = {
                    "mod_id": f"com.flint.{_kebabify(args.target.stem)}",
                    "version": "0.1.0",
                    "granted_caps": _MOD_CAP_MAP["ecs_read"],
                    "fuel_limit": 50000,
                    "max_events": 64,
                    "max_spawns": 16,
                    "max_memory_pages": 16,
                    "signature_hex": "",
                }
            _validate_flmod_fields(manifest)
            manifest = _clamp_flmod_manifest(manifest)
            _ = inspect_wasm_binary(wasm_bytes)
            signing_payload = _flmod_signing_payload(manifest, wasm_bytes)
            pub_hex = ""
            if args.ed25519_seed_hex:
                seed_bytes = bytes.fromhex(args.ed25519_seed_hex.strip())
                if len(seed_bytes) != 32:
                    raise ValueError("--ed25519-seed-hex must decode to exactly 32 bytes (64 hex chars)")
                sig_bytes = _ed25519_sign(seed_bytes, signing_payload.encode("utf-8"))
                pub_hex = _ed25519_public_key(seed_bytes).hex()
                sig_hex = "ed25519:" + sig_bytes.hex()
                scheme = "ed25519"
            else:
                secret = args.key or (os.environ.get(args.key_env, "") if args.key_env else "")
                if not secret:
                    raise ValueError("Provide --ed25519-seed-hex, --key <secret>, or --key-env <VAR>")
                sig_hex = hmac.new(secret.encode("utf-8"), signing_payload.encode("utf-8"), hashlib.sha256).hexdigest()
                scheme = "hmac-sha256"

            manifest["signature_hex"] = sig_hex
            if args.update_manifest:
                mpath = args.target / "flint_mod.toml" if args.target.is_dir() else args.target
                if mpath.is_file() and mpath.suffix == ".toml":
                    lines = mpath.read_text(encoding="utf-8").splitlines()
                    replaced = False
                    for idx_l, ln in enumerate(lines):
                        if ln.strip().startswith("signature") and "=" in ln:
                            lines[idx_l] = f'signature = "{sig_hex}"'
                            replaced = True
                            break
                    if not replaced:
                        lines.append(f'signature = "{sig_hex}"')
                    mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

            out_flmod = ""
            if args.out is not None:
                pkg = _encode_flmod_package(manifest, wasm_bytes)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_bytes(pkg)
                out_flmod = str(args.out.resolve())
        except Exception as exc:
            sys.stderr.write(f"[flint mod sign] ERROR: {exc}\n")
            return 1

        res: Dict[str, Any] = {
            "ok": True,
            "scheme": scheme,
            "mod_id": manifest["mod_id"],
            "version": manifest["version"],
            "signature": sig_hex,
            "wasm_sha256": hashlib.sha256(wasm_bytes).hexdigest(),
        }
        if pub_hex:
            res["ed25519_public_key_hex"] = pub_hex
        if out_flmod:
            res["flmod_path"] = out_flmod
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"[flint mod sign] Signed {manifest['mod_id']}@{manifest['version']} ({scheme})")
            print(f"  signature: {sig_hex}")
            if pub_hex:
                print(f"  ed25519_public_key_hex: {pub_hex}")
            if out_flmod:
                print(f"  packed: {out_flmod}")
        return 0

    # verify
    try:
        manifest, wasm_bytes, kind = _load_mod_target(args.target, args.wasm)
        if manifest is None:
            raise ValueError("Verification requires a .flmod package or flint_mod.toml manifest")
        manifest = _clamp_flmod_manifest(manifest)
        info = inspect_wasm_binary(wasm_bytes)
        sig_hex = str(manifest.get("signature_hex", ""))
        sig_ok = False
        scheme = "ed25519" if sig_hex.startswith("ed25519:") else ("hmac-sha256" if len(sig_hex) == 64 else "unsigned")
        reason = ""
        if not _flmod_field_safe(str(manifest.get("mod_id", ""))) or not _flmod_field_safe(str(manifest.get("version", ""))):
            reason = "mod_id/version contains forbidden delimiter or control character ('|', NUL, CR, LF)"
        elif sig_hex.startswith("ed25519:"):
            signing_payload = _flmod_signing_payload(manifest, wasm_bytes)
            if not args.ed25519_pubkey_hex:
                reason = "missing --ed25519-pubkey-hex for Ed25519-signed mod"
            else:
                pub = bytes.fromhex(args.ed25519_pubkey_hex.strip())
                sig_raw = bytes.fromhex(sig_hex[8:])
                sig_ok = _ed25519_verify(pub, signing_payload.encode("utf-8"), sig_raw)
                if not sig_ok:
                    reason = "Ed25519 signature verification failed"
        elif len(sig_hex) == 64:
            signing_payload = _flmod_signing_payload(manifest, wasm_bytes)
            secret = args.key or (os.environ.get(args.key_env, "") if args.key_env else "")
            if not secret:
                reason = "missing --key or --key-env for HMAC-SHA256-signed mod"
            else:
                expected = hmac.new(secret.encode("utf-8"), signing_payload.encode("utf-8"), hashlib.sha256).hexdigest()
                sig_ok = hmac.compare_digest(sig_hex.lower(), expected.lower())
                if not sig_ok:
                    reason = "HMAC-SHA256 signature mismatch"
        else:
            reason = "mod manifest is unsigned (fail-closed)"

        granted_caps = int(manifest["granted_caps"])
        missing_caps = [c for c in info["required_capabilities"] if (granted_caps & _MOD_CAP_MAP[c]) == 0]
        caps_ok = len(missing_caps) == 0
        ok = sig_ok and caps_ok
        if sig_ok and not caps_ok:
            reason = f"Wasm imports require ungranted capabilities: {', '.join(missing_caps)}"
    except Exception as exc:
        sys.stderr.write(f"[flint mod verify] ERROR: {exc}\n")
        return 1

    out_obj = {
        "ok": ok,
        "source_kind": kind,
        "mod_id": manifest["mod_id"],
        "version": manifest["version"],
        "scheme": scheme,
        "signature_valid": sig_ok,
        "capabilities_valid": caps_ok,
        "missing_capabilities": missing_caps,
        "wasm_sha256": info["sha256"],
        "reason": reason,
    }
    if args.json:
        print(json.dumps(out_obj, indent=2))
    elif ok:
        print(f"[flint mod verify] PASS {manifest['mod_id']}@{manifest['version']} ({scheme}, caps={_caps_names_from_mask(granted_caps)})")
    else:
        sys.stderr.write(f"[flint mod verify] FAIL {manifest['mod_id']}@{manifest['version']}: {reason}\n")
    return 0 if ok else 1


def _cmd_doc(argv: Sequence[str]) -> int:
    """API reference generator & docstring coverage check (`flint doc`)."""
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import gen_api_docs

    return int(gen_api_docs.main(list(argv)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in CLI_SUBCOMMANDS:
        sub = raw_argv[0]
        rest = raw_argv[1:]
        if sub == "furnish":
            from furnish import main as furnish_main
            return furnish_main(rest)
        if sub == "acvd":
            from acvd import main as acvd_main
            return acvd_main(rest)
        if sub == "picture-world":
            from picture_world_build import main as build_picture_world
            return build_picture_world(rest)
        if sub == "new":
            return _cmd_new(rest)
        if sub == "run":
            return _cmd_run(rest)
        if sub == "test":
            return _cmd_test(rest)
        if sub == "pkg":
            return _cmd_pkg(rest)
        if sub == "mod":
            return _cmd_mod(rest)
        if sub == "publish":
            return _cmd_publish(rest)
        if sub == "ci-plan":
            return _cmd_ci_plan(rest)
        if sub == "fuzz":
            return _cmd_fuzz(rest)
        if sub == "cache-prune":
            return _cmd_cache_prune(rest)
        if sub == "crash":
            return _cmd_crash(rest)
        if sub == "toml-get":
            return _cmd_toml_get(rest)
        if sub == "models":
            return _cmd_models(rest)
        if sub == "charpipe":
            return _cmd_charpipe(rest)
        if sub == "vfx":
            return _cmd_vfx(rest)
        if sub == "studies":
            return _cmd_studies(rest)
        if sub == "visualize":
            return _cmd_visualize(rest)
        if sub == "cad":
            return _cmd_cad(rest)
        if sub == "cad-agent":
            return _cmd_cad_agent(rest)
        if sub == "anim":
            return _cmd_anim(rest)
        if sub == "threert":
            return _cmd_threert(rest)
        if sub == "wgsl":
            return _cmd_wgsl(rest)
        if sub == "uspace":
            return _cmd_uspace(rest)
        if sub == "vibe":
            return _cmd_vibe(rest)
        if sub == "luxcore":
            return _cmd_luxcore(rest)
        if sub == "mitsuba":
            return _cmd_mitsuba(rest)
        if sub == "appleseed":
            return _cmd_appleseed(rest)
        if sub == "ospray":
            return _cmd_ospray(rest)
        if sub == "depthpro":
            return _cmd_depthpro(rest)
        if sub == "open3d":
            return _cmd_open3d(rest)
        if sub == "sections":
            return _cmd_sections(rest)
        if sub == "joehigan":
            return _cmd_joehigan(rest)
        if sub == "charstudio":
            return _cmd_charstudio(rest)
        if sub == "merita":
            return _cmd_merita(rest)
        if sub == "sotai":
            return _cmd_sotai(rest)
        if sub == "cvqa":
            return _cmd_cvqa(rest)
        if sub == "foundry":
            return _cmd_foundry(rest)
        if sub == "animepilot":
            return _cmd_animepilot(rest)
        if sub == "gis":
            return _cmd_gis(rest)
        if sub == "threeview":
            return _cmd_threeview(rest)
        if sub == "scan":
            return _cmd_scan(rest)
        if sub == "arch":
            return _cmd_arch(rest)
        if sub == "char":
            return _cmd_char(rest)
        if sub == "motion":
            return _cmd_motion(rest)
        if sub == "figure":
            return _cmd_figure(rest)
        if sub == "rig":
            return _cmd_rig(rest)
        if sub == "game":
            return _cmd_game(rest)
        if sub == "meshqa":
            return _cmd_meshqa(rest)
        if sub == "pbr":
            return _cmd_pbr(rest)
        if sub == "bench3d":
            return _cmd_bench3d(rest)
        if sub == "dxf":
            return _cmd_dxf(rest)
        if sub == "web":
            return _cmd_web(rest)
        if sub == "unrender":
            return _cmd_unrender(rest)
        if sub == "video":
            return _cmd_video(rest)
        if sub == "vmesh":
            return _cmd_vmesh(rest)
        if sub == "reel":
            return _cmd_reel(rest)
        if sub == "sfm":
            return _cmd_sfm(rest)
        if sub == "plan":
            return _cmd_plan(rest)
        if sub == "impostor":
            return _cmd_impostor(rest)
        if sub == "city":
            return _cmd_city(rest)
        if sub == "vsix":
            return _cmd_vsix(rest)
        if sub == "relay":
            return _cmd_relay(rest)
        if sub == "doctor":
            return _cmd_doctor(rest)
        if sub == "doc":
            return _cmd_doc(rest)
        if sub == "sdk-root":
            print(str(ROOT))
            return 0
        if sub == "version":
            print(f"flint {FLINT_CLI_VERSION}")
            return 0
    if raw_argv and raw_argv[0] in DELEGATED_FLINT_SH_COMMANDS:
        return _delegate_flint_sh(raw_argv[0], raw_argv[1:], root=ROOT)
    if not raw_argv or raw_argv[0] in ("help", "--help", "-h"):
        fmt = "cli"
        rest_help = raw_argv[1:] if raw_argv else []
        if "--json" in rest_help:
            fmt = "json"
        elif "--format" in rest_help:
            idx = rest_help.index("--format")
            if idx + 1 < len(rest_help):
                fmt = rest_help[idx + 1]
        print(render_unified_help(fmt=fmt))
        return 0

    parser = build_parser()
    args = parser.parse_args(_normalize_argv(raw_argv))

    if args.jobs < 1:
        sys.stderr.write("Error: --jobs must be >= 1\n")
        return 2

    try:
        suites = _normalize_suites(args.suite)
        tier_label, tiers = _parse_tiers(args.tier)
    except ValueError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    # 1. --check-orphans mode
    if args.check_orphans:
        report = check_orphans(ROOT, e2e_only=args.e2e_only)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            if report["ok"]:
                summary = ", ".join(f"{k}={v}" for k, v in report["counts"].items())
                print(f"[flint-cli] Orphan check passed ({summary}).")
            else:
                if report["top_level_orphans"]:
                    sys.stderr.write("[flint-cli] ERROR: Unregistered top-level tests:\n")
                    for p in report["top_level_orphans"]:
                        sys.stderr.write(f"  - {p}\n")
                if report["e2e_orphans"]:
                    sys.stderr.write("[flint-cli] ERROR: Orphaned E2E files not matched by runners:\n")
                    for p in report["e2e_orphans"]:
                        sys.stderr.write(f"  - {p}\n")
                if report["non_executable_scripts"]:
                    sys.stderr.write("[flint-cli] ERROR: Non-executable E2E shell test scripts (chmod +x):\n")
                    for p in report["non_executable_scripts"]:
                        sys.stderr.write(f"  - {p}\n")
        return 0 if report["ok"] else 1

    # 2. --list mode
    if args.list:
        by_suite: Dict[str, List[Dict[str, Any]]] = {}
        total = 0
        for s in suites:
            found = discover_suite_tests(s, tiers, flt=args.filter, include_gated=True, root=ROOT)
            by_suite[s] = found
            total += len(found)
        if args.json:
            payload = {
                "mode": "list",
                "tier": tier_label,
                "filter": args.filter,
                "total_tests": total,
                "suites": {
                    s: {"count": len(items), "tests": items} for s, items in by_suite.items()
                },
            }
            print(json.dumps(payload, indent=2))
        else:
            print(f"Flint Engine E2E Discovery (tier={tier_label}, suites={','.join(suites)})")
            for s in suites:
                items = by_suite[s]
                print(f"\n[{s}] ({len(items)} test(s))")
                for it in items:
                    flags: List[str] = []
                    if it["gated"]:
                        flags.append("gated")
                    elif it["tier"] > 0:
                        flags.append(f"tier{it['tier']}")
                    if not it["executable"]:
                        flags.append("NOT EXECUTABLE")
                    suffix = f"  ({', '.join(flags)})" if flags else ""
                    print(f"  {it['path']}{suffix}")
            print(f"\nTotal discovered E2E tests: {total}")
        return 0

    # 3. Execution mode
    t_total_start = time.monotonic()
    try:
        mojo_bin, env = _resolve_mojo_env(ROOT)
    except FileNotFoundError as exc:
        sys.stderr.write(f"[flint-cli] ERROR: {exc}\n")
        return 1

    src_mtime = _newest_mojo_mtime(ROOT / "src")
    tests_mtime = _newest_mojo_mtime(ROOT / "tests")

    results: List[Dict[str, Any]] = []
    any_failed = False

    for s in suites:
        if s == "e2e":
            res = _run_suite_e2e(
                mojo_bin, env, tiers, args.filter, args.opt, args.force_build, src_mtime, tests_mtime, args.json, ROOT
            )
        elif s == "e2e_opaque":
            res = _run_suite_e2e_opaque(
                mojo_bin,
                env,
                tiers,
                args.filter,
                args.opt,
                args.jobs,
                args.strict,
                args.force_build,
                src_mtime,
                tests_mtime,
                args.json,
                ROOT,
            )
        elif s == "e2e_creative_3d":
            extra: List[str] = []
            if args.phase:
                extra.extend(["--phase", args.phase])
            if args.keep_tmp:
                extra.append("--keep-tmp")
            res = _run_delegated_tier_runner(
                "e2e_creative_3d",
                "tests/e2e_creative_3d/run_all.sh",
                env,
                tiers,
                args.filter,
                args.opt,
                args.jobs,
                extra,
                args.json,
                ROOT,
            )
        elif s == "e2e_studio":
            extra = []
            if args.area:
                extra.extend(["--area", args.area])
            if args.keep_tmp:
                extra.append("--keep-tmp")
            res = _run_delegated_tier_runner(
                "e2e_studio",
                "tests/e2e_studio/run_studio_e2e.sh",
                env,
                tiers,
                args.filter,
                args.opt,
                args.jobs,
                extra,
                args.json,
                ROOT,
            )
        else:
            raise AssertionError(f"Unexpected suite: {s}")

        results.append(res)
        if res["status"] == "failed":
            any_failed = True
            if args.fail_fast:
                break

    total_duration = round(time.monotonic() - t_total_start, 3)
    exit_code = 1 if any_failed else 0
    summary_payload = {
        "mode": "run",
        "ok": not any_failed,
        "exit_code": exit_code,
        "tier": tier_label,
        "jobs": args.jobs,
        "opt": args.opt,
        "filter": args.filter,
        "total_duration_sec": total_duration,
        "suites": results,
    }

    if args.json:
        print(json.dumps(summary_payload, indent=2))
    else:
        print("\n============================================================")
        print(" FLINT ENGINE UNIFIED E2E SUMMARY")
        print("============================================================")
        for r in results:
            print(
                f"  {r['suite']:<18} status={r['status']:<8} "
                f"discovered={r['discovered']:<3} passed={r['passed']:<3} "
                f"failed={r['failed']:<3} pending={r['pending']:<3} "
                f"time={r['duration_sec']:.2f}s"
            )
        print(f"------------------------------------------------------------")
        print(f"  TOTAL: {'PASS' if not any_failed else 'FAIL'} in {total_duration:.2f}s (jobs={args.jobs}, tier={tier_label})")
        print("============================================================")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
