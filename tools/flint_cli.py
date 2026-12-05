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
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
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
    """Resolves Mojo 1.2 binary and returns `(mojo_bin, env_dict)`."""
    env = os.environ.copy()

    def _apply_prefix(prefix: Path) -> Tuple[str, Dict[str, str]]:
        mojo_path = prefix / "bin" / "mojo"
        env["MOJO"] = str(mojo_path)
        env["MOJO_PREFIX"] = str(prefix)
        env["MODULAR_HOME"] = str(prefix / "share" / "max")
        lib_dir = str(prefix / "lib")
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir
        prev_path = env.get("PATH", "")
        bin_dir = str(prefix / "bin")
        env["PATH"] = f"{bin_dir}:{prev_path}" if prev_path else bin_dir
        return (str(mojo_path), env)

    explicit = env.get("MOJO", "")
    if explicit and os.path.isfile(explicit) and os.access(explicit, os.X_OK):
        p = Path(explicit).resolve()
        if p.parent.name == "bin" and (p.parent.parent / "lib").is_dir():
            return _apply_prefix(p.parent.parent)
        return (str(p), env)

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
        mojo_cand = prefix / "bin" / "mojo"
        if mojo_cand.is_file() and os.access(mojo_cand, os.X_OK):
            return _apply_prefix(prefix)

    which_mojo = shutil.which("mojo")
    if which_mojo:
        env["MOJO"] = which_mojo
        return (which_mojo, env)

    raise FileNotFoundError(
        "Mojo 1.2 compiler not found. Run 'pixi install' or set MOJO=/path/to/mojo."
    )


def _ensure_build_stamp(mojo_bin: str, env: Dict[str, str], root: Path = ROOT) -> None:
    stamp_file = root / "src" / "flint" / "core" / "build_stamp.mojo"
    if stamp_file.is_file():
        return
    commit = "dev"
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            commit = r.stdout.strip()
    except OSError:
        pass
    mojo_ver = "1.2.0"
    try:
        r = subprocess.run(
            [mojo_bin, "--version"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = r.stdout.strip().split()
            if len(parts) >= 2:
                mojo_ver = parts[1]
    except OSError:
        pass
    content = (
        '"""Generated by tools/flint_cli.py — build provenance stamp."""\n'
        f'comptime BUILD_COMMIT: String = "{commit}"\n'
        "comptime BUILD_DIRTY: Bool = False\n"
        f'comptime BUILD_MOJO: String = "{mojo_ver}"\n'
    )
    (root / "build").mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".flint-stamp-", dir=str(root / "build"))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, stamp_file)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _compute_opt_tag(opt: str, env: Dict[str, str], root: Path = ROOT) -> str:
    stamp_file = root / "src" / "flint" / "core" / "build_stamp.mojo"
    stamp_sig = "missing"
    if stamp_file.is_file():
        stamp_sig = hashlib.sha256(stamp_file.read_bytes()).hexdigest()[:16]
    werror = env.get("FLINT_WERROR", "1")
    det_fp = env.get("FLINT_DETERMINISTIC_FP", "1")
    strip = env.get("FLINT_STRIP_SOURCE_PATHS", "0")
    tag = f"{opt}|relinc_v1|werror={werror}|fp={det_fp}|strip={strip}"
    if env.get("FLINT_PACKAGE_LINE_TABLES", "0") == "1":
        tag += "|lines=1"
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


def _is_binary_fresh(
    src: Path,
    out: Path,
    opt: str,
    env: Dict[str, str],
    src_tree_mtime: float,
    tests_tree_mtime: float,
    force_build: bool = False,
    root: Path = ROOT,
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
    try:
        out_mtime = out.stat().st_mtime
        if src.stat().st_mtime > out_mtime:
            return False
    except OSError:
        return False
    if src_tree_mtime > out_mtime:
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
) -> Tuple[bool, bool, str, float]:
    """Incrementally compiles `src` -> `out`.

    Returns `(ok, skipped_cached, stderr_or_stdout, elapsed_sec)`.
    """
    t0 = time.monotonic()
    if _is_binary_fresh(src, out, opt, env, src_tree_mtime, tests_tree_mtime, force_build, root):
        return (True, True, "", time.monotonic() - t0)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".flint-cli-link-{out.name}-", dir=str(out.parent)))
    tmp_bin = stage_dir / out.name
    try:
        rel_src = str(src.relative_to(root)) if root in src.parents else str(src)
        cmd = [mojo_bin, "build", rel_src, "-o", str(tmp_bin), "-I", "src", "-I", "tests", opt]
        if env.get("FLINT_DETERMINISTIC_FP", "1") != "0":
            cmd.extend(["--fp-mode", "contract=off"])
        if env.get("FLINT_WERROR", "1") != "0":
            cmd.append("--Werror")
        res = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            combined = (res.stdout or "") + (res.stderr or "")
            return (False, False, combined.strip(), time.monotonic() - t0)
        os.chmod(tmp_bin, os.stat(tmp_bin).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        opt_tmp = stage_dir / f"{out.name}.opt"
        opt_tmp.write_text(_compute_opt_tag(opt, env, root) + "\n", encoding="utf-8")
        os.replace(tmp_bin, out)
        os.replace(opt_tmp, Path(f"{out}.opt"))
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
PROJECT_TEMPLATES = (
    "sketch",
    "web-interactive",
    "studio-game",
    "multiplayer-sandbox",
    "plugin-kit",
)
PUBLISH_TARGETS = ("web", "steamdeck", "appimage", "flatpak", "itch")
CLI_SUBCOMMANDS = ("new", "publish", "doctor", "version")


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "flint_app"


def _kebabify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "flint-app"


def _titleize(name: str) -> str:
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", name.strip()) if p]
    return " ".join(p.capitalize() for p in parts) if parts else "Flint Project"


def _parse_simple_toml(path: Path) -> Dict[str, Dict[str, str]]:
    """Minimal stdlib-only TOML section/key parser for `flint.toml`."""
    sections: Dict[str, Dict[str, str]] = {"": {}}
    if not path.is_file():
        return sections
    cur = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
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


def _template_files(
    template: str,
    project_name: str,
    flint_version: str,
) -> Dict[str, str]:
    slug = _slugify(project_name)
    kebab = _kebabify(project_name)
    title = _titleize(project_name)
    base_toml = (
        f"[project]\n"
        f'name = "{kebab}"\n'
        f'title = "{title}"\n'
        f'version = "0.1.0"\n'
        f'template = "{template}"\n\n'
        f"[engine]\n"
        f'flint_version = "{flint_version}"\n\n'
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
        return {
            "flint.toml": base_toml,
            "main.mojo": (
                f'"""{title} — Flint v5 Creative 3D Sketch (`sketch` template)."""\n'
                "from flint.sketch.stage import Stage3D\n"
                "from flint.core.math import Vec3\n\n\n"
                "def main():\n"
                f'    var stage = Stage3D("{title}")\n'
                '    stage.tweak_float("lighting.exposure", "Exposure", 1.0, 0.25, 3.0)\n'
                '    stage.tweak_float("lookdev.bloom", "Bloom", 0.18, 0.0, 1.0)\n'
                "    _ = stage.add_sphere(Vec3(0.0, 1.0, 0.0), 0.9)\n"
                "    _ = stage.add_ground(24.0)\n"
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
        return {
            "flint.toml": base_toml,
            "behavior.mojo": (
                f'"""{title} — Target-portable Native + WASM32 SketchBehavior."""\n'
                "from flint.core.math import Vec3\n\n\n"
                "@fieldwise_init\n"
                "struct OrbitState(Copyable, Movable):\n"
                "    var phase: Float32\n"
                "    var speed: Float32\n\n"
                "    @staticmethod\n"
                "    def initial() -> OrbitState:\n"
                "        return OrbitState(Float32(0.0), Float32(1.2))\n\n"
                "    def step(mut self, dt: Float32) -> Vec3:\n"
                "        self.phase += dt * self.speed\n"
                "        return Vec3(self.phase, Float32(1.0), Float32(0.0))\n"
            ),
            "main.mojo": (
                f'"""{title} — Dual-Target Native Vulkan + Browser WebGL2/WASM Interactive Sketch."""\n'
                "from behavior import OrbitState\n"
                "from flint.sketch.stage import Stage3D\n"
                "from flint.core.math import Vec3\n\n\n"
                "def main():\n"
                f'    var stage = Stage3D("{title}")\n'
                "    var state = OrbitState.initial()\n"
                "    _ = state.step(Float32(0.016))\n"
                '    stage.tweak_float("orbit.speed", "Orbit Speed", 1.2, 0.0, 5.0)\n'
                "    _ = stage.add_sphere(Vec3(0.0, 1.0, 0.0), 0.8)\n"
                "    stage.run()\n"
            ),
            "README.md": (
                f"# {title}\n\n"
                "Created with `flint new --template web-interactive`.\n\n"
                "Supports zero-npm offline & hosted WebGL2 + freestanding WASM publishing.\n"
            ),
        }

    if template == "studio-game":
        scene_json = json.dumps(
            {
                "version": 1,
                "name": title,
                "entities": [
                    {"name": "MainCamera", "position": [0.0, 3.0, 8.0], "target": [0.0, 1.0, 0.0]},
                    {"name": "SunLight", "direction": [-0.4, -0.8, -0.4], "intensity": 3.0},
                    {"name": "HeroProp", "position": [0.0, 0.5, 0.0], "scale": [1.0, 1.0, 1.0]},
                ],
            },
            indent=2,
        ) + "\n"
        return {
            "flint.toml": base_toml,
            "assets/main.flscn": scene_json,
            "src/gameplay.mojo": (
                f'"""{title} — Hot-Reloadable Studio Gameplay Module (`FlintPluginApiV2`)."""\n'
                "from flint.core.math import Vec3\n\n\n"
                "@fieldwise_init\n"
                "struct GameplayState(Copyable, Movable):\n"
                "    var tick: Int\n"
                "    var player_pos: Vec3\n\n"
                "    def update(mut self, dt: Float32):\n"
                "        self.tick += 1\n"
                "        self.player_pos.y = Float32(0.5) + dt * Float32(0.0)\n"
            ),
            "README.md": (
                f"# {title}\n\n"
                "Created with `flint new --template studio-game`.\n\n"
                "Open in Flint Studio (`flint studio`) or attach an ACP agent via `.mcp.json`.\n"
            ),
        }

    if template == "multiplayer-sandbox":
        return {
            "flint.toml": base_toml,
            "src/main.mojo": (
                f'"""{title} — Deterministic Rollback Multiplayer Sandbox."""\n'
                "from flint.net.rollback import RollbackSession\n\n\n"
                "def main():\n"
                "    var session = RollbackSession(2, 0, 8)\n"
                '    print("Flint multiplayer sandbox initialized; peers=2, max_rollback=8")\n'
                "    _ = session\n"
            ),
            "README.md": (
                f"# {title}\n\n"
                "Created with `flint new --template multiplayer-sandbox`.\n"
            ),
        }

    # plugin-kit
    pkg_toml = (
        "[package]\n"
        f'name = "{kebab}"\n'
        'version = "0.1.0"\n'
        'license = "Apache-2.0"\n'
        f'flint_version = "{flint_version}"\n'
        'targets = ["native", "wasm", "studio"]\n'
        "zero_c_deps = true\n"
    )
    return {
        "flint-pkg.toml": pkg_toml,
        "flint.toml": base_toml,
        f"src/{slug}/__init__.mojo": f'"""Pure-Mojo Flint plugin kit: {title}."""\n',
        f"src/{slug}/plugin.mojo": (
            f'"""{title} — Reusable Pure-Mojo Flint Engine Plugin Kit."""\n'
            "from flint.app.engine_app import EngineApp, EnginePlugin\n\n\n"
            "@fieldwise_init\n"
            "struct KitPlugin(Copyable, Movable, EnginePlugin):\n"
            "    var enabled: Bool\n\n"
            "    def name(self) -> String:\n"
            f'        return "{kebab}"\n\n'
            "    def build(mut self, mut app: EngineApp):\n"
            "        _ = app\n"
        ),
        "tests/test_plugin.mojo": (
            f'"""Smoke test for {kebab} plugin kit."""\n'
            f"from {slug}.plugin import KitPlugin\n"
            "from std.testing import assert_equal\n\n\n"
            "def main() raises:\n"
            "    var p = KitPlugin(True)\n"
            f'    assert_equal(p.name(), "{kebab}")\n'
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

    vscode_tasks = json.dumps(
        {
            "version": "2.0.0",
            "tasks": [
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
            ],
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


def scaffold_project(
    target_dir: Path,
    *,
    template: str = "sketch",
    name: str = "",
    flint_version: str = "^5.0",
    sdk_root: Path = ROOT,
    force: bool = False,
) -> Dict[str, Any]:
    """Scaffolds a new Flint Engine v5 project + IDE/MCP workspace configs."""
    if template not in PROJECT_TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Expected one of: {', '.join(PROJECT_TEMPLATES)}")
    resolved_dir = target_dir.resolve()
    if resolved_dir.exists() and any(resolved_dir.iterdir()) and not force:
        raise FileExistsError(f"Directory is not empty: {resolved_dir} (pass --force to overwrite)")
    resolved_dir.mkdir(parents=True, exist_ok=True)
    proj_name = name.strip() or resolved_dir.name

    files = {}
    files.update(_template_files(template, proj_name, flint_version))
    files.update(_ide_and_mcp_files(proj_name, template, sdk_root, flint_version))

    created: List[str] = []
    for rel_path, content in sorted(files.items()):
        _write_text_file(resolved_dir / rel_path, content)
        created.append(rel_path)

    return {
        "ok": True,
        "command": "new",
        "project_dir": str(resolved_dir),
        "name": _kebabify(proj_name),
        "template": template,
        "flint_version": flint_version,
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
        default="sketch",
        choices=PROJECT_TEMPLATES,
        help="Project template (default: sketch).",
    )
    p.add_argument("--name", default="", help="Override project display/package name.")
    p.add_argument("--flint-version", default="^5.0", help="Flint version constraint for flint.toml.")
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


def publish_project(
    target: str,
    *,
    project_dir: Path,
    out_dir: Optional[Path] = None,
    name: str = "",
    app_id: str = "",
    version: str = "",
    dry_run: bool = False,
    hosted: bool = True,
    scene_bin: Optional[Path] = None,
    entry_file: Optional[Path] = None,
    og_image: str = "",
    og_description: str = "",
    og_url: str = "",
    deploy: str = "none",
    ssh_target: str = "",
    remote_dir: str = "",
    resolution: str = "1280x800",
    itch_user: str = "",
    itch_game: str = "",
    itch_channel: str = "both",
    root: Path = ROOT,
) -> Dict[str, Any]:
    """Generates validated multi-target publish artifacts & manifests."""
    if target not in PUBLISH_TARGETS:
        raise ValueError(f"Unknown publish target '{target}'. Expected one of: {', '.join(PUBLISH_TARGETS)}")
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

    if target == "web":
        tools_dir = str(root / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from sketch_hosted import build_embed_snippet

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

        entry_html = dest / "index.html"
        if scene_bin is not None and scene_bin.is_file():
            resolved_entry = entry_file if entry_file is not None else (proj / "main.mojo")
            web_cmd = [
                sys.executable,
                str(root / "tools" / "sketch_web.py"),
                str(scene_bin),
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
            if hosted:
                web_cmd.append("--hosted")
            commands.append(web_cmd)
            if not dry_run:
                res = subprocess.run(web_cmd, capture_output=True, text=True, check=False)
                executed.append({"cmd": web_cmd, "returncode": res.returncode})
                if res.returncode != 0:
                    raise RuntimeError(f"sketch_web.py failed: {res.stderr or res.stdout}")
                artifacts.append(str(entry_html))

        snippet = build_embed_snippet(
            "./index.html",
            viewer_script="./flint-viewer.mjs",
            poster=og_ref,
            aspect="16/9",
            title=title,
            remix=True,
            pause_offscreen=True,
        )
        snippet_path = dest / "embed-snippet.html"
        _write_text_file(snippet_path, snippet + "\n")
        artifacts.append(str(snippet_path))

        if deploy == "gh-pages":
            commands.append(["gh", "pages", "deploy", str(dest)])
        elif deploy == "cloudflare":
            commands.append(["wrangler", "pages", "deploy", str(dest), "--project-name", kebab])

        manifest = {
            "target": "web",
            "name": kebab,
            "title": title,
            "version": app_ver,
            "hosted": hosted,
            "og_image": og_ref,
            "og_description": og_description or web_sec.get("og_description", ""),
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
            "dry_run": dry_run,
            "commands": commands,
        }
        mpath = dest / "steamdeck-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        return {"ok": True, "target": target, "out_dir": str(dest), "artifacts": artifacts, "commands": commands, "executed": executed, "manifest": manifest}

    if target == "appimage":
        appdir = dest / f"{slug}.AppDir"
        (appdir / "usr" / "bin").mkdir(parents=True, exist_ok=True)
        (appdir / "usr" / "lib").mkdir(parents=True, exist_ok=True)
        (appdir / "usr" / "share" / "flint").mkdir(parents=True, exist_ok=True)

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

        out_appimage = dest / f"{kebab}-{app_ver}-x86_64.AppImage"
        appimage_cmd = ["appimagetool", str(appdir), str(out_appimage)]
        commands.append(appimage_cmd)
        if not dry_run and shutil.which("appimagetool"):
            res = subprocess.run(appimage_cmd, capture_output=True, text=True, check=False)
            executed.append({"cmd": appimage_cmd, "returncode": res.returncode})

        manifest = {
            "target": "appimage",
            "name": kebab,
            "title": title,
            "version": app_ver,
            "appdir": str(appdir),
            "output_appimage": str(out_appimage),
            "dry_run": dry_run,
            "commands": commands,
        }
        mpath = dest / "appimage-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        return {"ok": True, "target": target, "out_dir": str(dest), "artifacts": artifacts, "commands": commands, "executed": executed, "manifest": manifest}

    if target == "flatpak":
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

        fp_cmd = ["flatpak-builder", "--force-clean", str(dest / "build-dir"), str(yml_path)]
        commands.append(fp_cmd)
        manifest = {
            "target": "flatpak",
            "app_id": resolved_app_id,
            "manifest_yml": yml_path.name,
            "version": app_ver,
            "dry_run": dry_run,
            "commands": commands,
        }
        mpath = dest / "flatpak-manifest.json"
        _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
        artifacts.append(str(mpath))
        return {"ok": True, "target": target, "out_dir": str(dest), "artifacts": artifacts, "commands": commands, "executed": executed, "manifest": manifest}

    # itch
    itch_toml = (
        "[[actions]]\n"
        f'name = "play"\n'
        f'path = "bin/{slug}"\n'
        'platform = "linux"\n\n'
        "[[actions]]\n"
        'name = "web"\n'
        'path = "web/index.html"\n'
        'scope = "profile:me"\n'
    )
    itch_path = dest / ".itch.toml"
    _write_text_file(itch_path, itch_toml)
    artifacts.append(str(itch_path))

    butler_target = f"{itch_user}/{itch_game}" if (itch_user and itch_game) else f"<user>/{kebab}"
    channels = ["html5", "linux"] if itch_channel == "both" else [itch_channel]
    for ch in channels:
        commands.append(["butler", "push", str(dest), f"{butler_target}:{ch}", "--userversion", app_ver])

    if not dry_run and itch_user and itch_game and shutil.which("butler"):
        for c in commands:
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
        "dry_run": dry_run,
        "commands": commands,
    }
    mpath = dest / "itch-manifest.json"
    _write_text_file(mpath, json.dumps(manifest, indent=2) + "\n")
    artifacts.append(str(mpath))
    return {"ok": True, "target": target, "out_dir": str(dest), "artifacts": artifacts, "commands": commands, "executed": executed, "manifest": manifest}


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
    p.add_argument("--single-file", action="store_true", help="For web: single offline HTML instead of hosted streaming.")
    p.add_argument("--scene", type=Path, default=None, help="For web: pre-baked scene.bin to bundle.")
    p.add_argument("--entry", type=Path, default=None, help="For web: sketch entry .mojo file.")
    p.add_argument("--og-image", default="", help="For web: OpenGraph preview PNG path or URL.")
    p.add_argument("--og-description", default="", help="For web: OpenGraph description.")
    p.add_argument("--og-url", default="", help="For web: canonical OpenGraph URL.")
    p.add_argument("--deploy", default="none", choices=("none", "gh-pages", "cloudflare"), help="Optional web deploy target.")
    p.add_argument("--ssh", default="", help="For steamdeck: SSH destination (e.g. deck@steamdeck).")
    p.add_argument("--remote-dir", default="", help="For steamdeck: remote deployment directory.")
    p.add_argument("--resolution", default="1280x800", help="For steamdeck: Gamescope resolution (default 1280x800).")
    p.add_argument("--itch-user", default="", help="For itch: itch.io username.")
    p.add_argument("--itch-game", default="", help="For itch: itch.io game slug.")
    p.add_argument("--channel", default="both", choices=("html5", "linux", "both"), help="For itch: publish channel(s).")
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
            hosted=not args.single_file,
            scene_bin=args.scene,
            entry_file=args.entry,
            og_image=args.og_image,
            og_description=args.og_description,
            og_url=args.og_url,
            deploy=args.deploy,
            ssh_target=args.ssh,
            remote_dir=args.remote_dir,
            resolution=args.resolution,
            itch_user=args.itch_user,
            itch_game=args.itch_game,
            itch_channel=args.channel,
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
    return 0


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
    }


def run_doctor(root: Path = ROOT, include_fixes: bool = False) -> Dict[str, Any]:
    """Probes Mojo 1.2, Vulkan ICD, inotify, chrpath, display/audio, and ACP agents."""
    distro = _detect_linux_distro()
    checks: Dict[str, Dict[str, Any]] = {}

    # 1. Mojo 1.2
    try:
        mojo_bin, _env = _resolve_mojo_env(root)
        checks["mojo"] = {"ok": True, "detail": mojo_bin}
    except FileNotFoundError as exc:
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
    print(f"Flint Engine v{FLINT_CLI_VERSION} Doctor (distro={report['distro']})")
    for name, info in report["checks"].items():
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in CLI_SUBCOMMANDS:
        sub = raw_argv[0]
        rest = raw_argv[1:]
        if sub == "new":
            return _cmd_new(rest)
        if sub == "publish":
            return _cmd_publish(rest)
        if sub == "doctor":
            return _cmd_doctor(rest)
        if sub == "version":
            print(f"flint {FLINT_CLI_VERSION}")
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

    _ensure_build_stamp(mojo_bin, env, ROOT)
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
