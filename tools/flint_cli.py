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
import subprocess
import sys
import tempfile
import time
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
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
