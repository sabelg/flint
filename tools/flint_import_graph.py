#!/usr/bin/env python3
"""Transitive Mojo 1.3 import-graph freshness cache & CI impact planner (`tools/flint_import_graph.py`).

Replaces coarse `find src/` timestamp invalidation in `tools/flint.sh` with exact transitive
`.mojo` dependency resolution, and powers `flint ci-plan` for <15-minute PR CI.

Exit codes for `is-fresh`:
  0 = binary is fresh (all transitive `.mojo` inputs are older than `--out`)
  1 = binary is stale (at least one transitive input is newer or missing)
  2 = unexpected parse / resolution error (caller should fall back safely)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent

_FROM_IMPORT_RE = re.compile(
    r"^[ \t]*from[ \t]+(\.+[A-Za-z0-9_.]*|[A-Za-z_][A-Za-z0-9_.]*)[ \t]+import[ \t]+(.+)$"
)
_IMPORT_RE = re.compile(r"^[ \t]*import[ \t]+(.+)$")
_TRIPLE_DQ = '"""'
_TRIPLE_SQ = "'''"

# Non-engine top-level stdlib/builtin module roots that never resolve inside workspace `-I` paths.
_STDLIB_ROOTS = frozenset({
    "std",
    "builtin",
    "collections",
    "memory",
    "sys",
    "math",
    "os",
    "testing",
    "algorithm",
    "benchmark",
    "bit",
    "compile",
    "complex",
    "ffi",
    "gpu",
    "hashlib",
    "io",
    "itertools",
    "max",
    "pathlib",
    "python",
    "random",
    "reflection",
    "runtime",
    "simd",
    "subprocess",
    "tempfile",
    "time",
    "utils",
})


_STRIP_TOKEN_RE = re.compile(
    r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|#[^\n]*'
)


def _strip_comments_and_docstrings(text: str) -> List[str]:
    """Returns logical source lines with triple-quoted strings and `#` comments removed (C-speed regex)."""
    def _repl(match: re.Match[str]) -> str:
        s = match.group(0)
        if "\n" in s:
            return "\n" * s.count("\n")
        return ""

    return _STRIP_TOKEN_RE.sub(_repl, text).splitlines()


def parse_mojo_imports(path: Path) -> List[Tuple[str, List[str]]]:
    """Parses a `.mojo` file and returns `(module_spec, imported_names)` tuples.

    `module_spec` may start with leading dots for relative imports (e.g. `.sub` or `..core`).
    For plain `import a.b, c.d`, `imported_names` is empty.
    """
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    lines = _strip_comments_and_docstrings(raw)
    results: List[Tuple[str, List[str]]] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or (not stripped.startswith("from ") and not stripped.startswith("import ")):
            i += 1
            continue

        # Join parenthesized multi-line imports and backslash continuations.
        stmt = line
        open_parens = stmt.count("(") - stmt.count(")")
        while (open_parens > 0 or stmt.rstrip().endswith("\\")) and i + 1 < n:
            if stmt.rstrip().endswith("\\"):
                stmt = stmt.rstrip()[:-1] + " "
            i += 1
            stmt += " " + lines[i].strip()
            open_parens = stmt.count("(") - stmt.count(")")

        m_from = _FROM_IMPORT_RE.match(stmt)
        if m_from:
            mod = m_from.group(1).strip()
            rhs = m_from.group(2).strip().strip("()")
            names: List[str] = []
            for part in rhs.split(","):
                tok = part.strip()
                if not tok:
                    continue
                if " as " in tok:
                    tok = tok.split(" as ", 1)[0].strip()
                if tok and tok != "*":
                    names.append(tok)
            results.append((mod, names))
            i += 1
            continue

        m_imp = _IMPORT_RE.match(stmt)
        if m_imp:
            rhs = m_imp.group(1).strip()
            for part in rhs.split(","):
                tok = part.strip()
                if not tok:
                    continue
                if " as " in tok:
                    tok = tok.split(" as ", 1)[0].strip()
                if tok:
                    results.append((tok, []))
        i += 1
    return results


def _resolve_module_parts(
    parts: Sequence[str],
    include_dirs: Sequence[Path],
    base_dir: Optional[Path] = None,
) -> Tuple[List[Path], Optional[Path]]:
    """Resolves module path components against include_dirs (or base_dir for relative imports).

    Returns `(ancestor_inits, resolved_file)`.
    """
    if not parts:
        return [], None
    search_roots: Sequence[Path] = [base_dir] if base_dir is not None else include_dirs
    for root in search_roots:
        if root is None:
            continue
        cur = root
        ancestors: List[Path] = []
        valid_prefix = True
        for comp in parts[:-1]:
            cur = cur / comp
            if not cur.is_dir():
                valid_prefix = False
                break
            init_f = cur / "__init__.mojo"
            if init_f.is_file():
                ancestors.append(init_f.resolve())
        if not valid_prefix:
            continue
        leaf = parts[-1]
        cand_file = cur / f"{leaf}.mojo"
        if cand_file.is_file():
            return ancestors, cand_file.resolve()
        cand_pkg = cur / leaf / "__init__.mojo"
        if cand_pkg.is_file():
            return ancestors, cand_pkg.resolve()
        # Namespace directory (e.g. `src/flint/core` has no `__init__.mojo`).
        if (cur / leaf).is_dir():
            return ancestors, None
    return [], None


class ImportGraphResolver:
    """Caches parsed imports and module resolutions across many entrypoints."""

    def __init__(self, include_dirs: Sequence[Path], *, exclude_build_stamp: bool = False):
        self.include_dirs: List[Path] = [p.resolve() for p in include_dirs if p.exists()]
        self.exclude_build_stamp = exclude_build_stamp
        self._parse_cache: Dict[Path, List[Tuple[str, List[str]]]] = {}
        self._direct_cache: Dict[Tuple[Path, Optional[Path]], List[Path]] = {}
        self._build_stamp_path = (ROOT / "src" / "flint" / "core" / "build_stamp.mojo").resolve()

    def _imports_of(self, path: Path) -> List[Tuple[str, List[str]]]:
        rp = path.resolve()
        cached = self._parse_cache.get(rp)
        if cached is None:
            cached = parse_mojo_imports(rp)
            self._parse_cache[rp] = cached
        return cached

    def resolve_direct_deps(self, file_path: Path, entry_dir: Optional[Path] = None) -> List[Path]:
        """Returns all directly imported local `.mojo` files from `file_path`."""
        rp = file_path.resolve()
        ed = entry_dir.resolve() if entry_dir is not None else None
        cache_key = (rp, ed)
        cached = self._direct_cache.get(cache_key)
        if cached is not None:
            return cached
        search_dirs = list(self.include_dirs)
        if ed is not None and ed not in search_dirs:
            search_dirs.append(ed)
        parent_dir = rp.parent
        if parent_dir not in search_dirs:
            search_dirs.append(parent_dir)

        deps: List[Path] = []
        seen: Set[Path] = set()

        def _add(p: Optional[Path]) -> None:
            if p is None:
                return
            if self.exclude_build_stamp and p == self._build_stamp_path:
                return
            if p not in seen:
                seen.add(p)
                deps.append(p)

        for mod_spec, imported_names in self._imports_of(rp):
            if mod_spec.startswith("."):
                dots = 0
                while dots < len(mod_spec) and mod_spec[dots] == ".":
                    dots += 1
                rel_rest = mod_spec[dots:]
                base = parent_dir
                for _ in range(max(0, dots - 1)):
                    base = base.parent
                parts = [p for p in rel_rest.split(".") if p]
                if parts:
                    ancestors, target = _resolve_module_parts(parts, search_dirs, base_dir=base)
                    for a in ancestors:
                        _add(a)
                    _add(target)
                    for name in imported_names:
                        sub_anc, sub_target = _resolve_module_parts([*parts, name], search_dirs, base_dir=base)
                        for a in sub_anc:
                            _add(a)
                        _add(sub_target)
                else:
                    for name in imported_names:
                        sub_anc, sub_target = _resolve_module_parts([name], search_dirs, base_dir=base)
                        for a in sub_anc:
                            _add(a)
                        _add(sub_target)
                continue

            parts = [p for p in mod_spec.split(".") if p]
            if not parts or parts[0] in _STDLIB_ROOTS:
                continue
            ancestors, target = _resolve_module_parts(parts, search_dirs)
            for a in ancestors:
                _add(a)
            _add(target)
            # Also check if any imported symbol is itself a submodule (e.g. `from flint.core import math`).
            for name in imported_names:
                sub_anc, sub_target = _resolve_module_parts([*parts, name], search_dirs)
                for a in sub_anc:
                    _add(a)
                _add(sub_target)
        self._direct_cache[cache_key] = deps
        return deps

    def transitive_deps(self, entry_path: Path) -> List[Path]:
        """Returns sorted list of `entry_path` plus every transitively imported `.mojo` file."""
        start = entry_path.resolve()
        if not start.is_file():
            return []
        entry_dir = start.parent
        visited: Set[Path] = {start}
        queue: List[Path] = [start]
        while queue:
            cur = queue.pop()
            for dep in self.resolve_direct_deps(cur, entry_dir=entry_dir):
                if dep not in visited:
                    visited.add(dep)
                    queue.append(dep)
        return sorted(visited)


def _sha256_file(path: Path) -> Optional[str]:
    """Returns hex SHA-256 digest of `path`, or None if unreadable."""
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _hash_manifest_path(out_bin: Path) -> Path:
    return Path(str(out_bin) + ".deps.sha256")


def _normalize_dep_key(dep: Path, root: Path = ROOT) -> str:
    """Stable relative path key for CI cache portability across checkout directories."""
    rp = dep.resolve()
    try:
        return rp.relative_to(root.resolve()).as_posix()
    except ValueError:
        return rp.as_posix()


def _studio_revision(root: Path) -> str:
    # Studio compares its linked build stamp with the project's engine pin.
    # An identical import closure on another commit cannot satisfy that check.
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=False,
        )
    except OSError:
        return "dev"
    return proc.stdout.strip() if proc.returncode == 0 else "dev"


def write_hash_manifest(
    entry: Path,
    out_bin: Path,
    include_dirs: Sequence[Path],
    *,
    exclude_build_stamp: bool = True,
    root: Path = ROOT,
    linked_commit: Optional[str] = None,
) -> Path:
    """Writes a content SHA-256 manifest (`<out_bin>.deps.sha256`) for `entry` and its transitive deps."""
    resolver = ImportGraphResolver(include_dirs, exclude_build_stamp=exclude_build_stamp)
    deps = resolver.transitive_deps(entry)
    entries: Dict[str, str] = {}
    for dep in deps:
        digest = _sha256_file(dep)
        if digest is not None:
            entries[_normalize_dep_key(dep, root)] = digest
    payload = {
        "schema": "flint-deps-sha256-v1",
        "entry": _normalize_dep_key(entry, root),
        "exclude_build_stamp": exclude_build_stamp,
        "files": entries,
    }
    if payload["entry"] == "examples/studio/main.mojo" and linked_commit:
        payload["studio_commit"] = linked_commit
    manifest = _hash_manifest_path(out_bin)
    manifest.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def check_binary_fresh(
    entry: Path,
    out_bin: Path,
    include_dirs: Sequence[Path],
    *,
    exclude_build_stamp: bool = True,
    write_manifest: bool = False,
    root: Path = ROOT,
) -> Tuple[bool, List[Path], Optional[Path]]:
    """Checks whether `out_bin` is fresh relative to `entry` and all transitive `.mojo` imports.

    Prefers content SHA-256 manifests (`<out_bin>.deps.sha256`) so CI caches restored across
    `actions/checkout` (where mtimes reset) remain valid; falls back to `st_mtime_ns` when no
    content manifest has been written yet.

    Returns `(is_fresh, deps, stale_trigger)`.
    """
    if not out_bin.is_file() or not entry.is_file():
        return False, [], entry if not out_bin.is_file() else None
    resolver = ImportGraphResolver(include_dirs, exclude_build_stamp=exclude_build_stamp)
    deps = resolver.transitive_deps(entry)
    if not deps:
        return False, [], entry

    if write_manifest:
        try:
            manifest_path = Path(str(out_bin) + ".deps")
            manifest_path.write_text("\n".join(str(p) for p in deps) + "\n", encoding="utf-8")
        except OSError:
            pass

    studio = _normalize_dep_key(entry, root) == "examples/studio/main.mojo"
    hash_manifest = _hash_manifest_path(out_bin)
    if hash_manifest.is_file():
        try:
            saved = json.loads(hash_manifest.read_text(encoding="utf-8"))
            saved_files = saved.get("files") if isinstance(saved, dict) else None
        except (OSError, ValueError):
            saved_files = None
        if isinstance(saved_files, dict):
            if studio and saved.get("studio_commit") != _studio_revision(root):
                return False, deps, entry.resolve()
            current_keys: Set[str] = set()
            for dep in deps:
                key = _normalize_dep_key(dep, root)
                current_keys.add(key)
                expected_hash = saved_files.get(key)
                if not isinstance(expected_hash, str):
                    return False, deps, dep
                actual_hash = _sha256_file(dep)
                if actual_hash is None or actual_hash != expected_hash:
                    return False, deps, dep
            if set(saved_files.keys()) != current_keys:
                return False, deps, entry.resolve()
            return True, deps, None

    if studio:
        # No verified Studio provenance in a missing or invalid manifest.
        return False, deps, entry.resolve()
    out_mtime = out_bin.stat().st_mtime_ns
    for dep in deps:
        try:
            dep_mtime = dep.stat().st_mtime_ns
        except OSError:
            return False, deps, dep
        if dep_mtime > out_mtime:
            return False, deps, dep
    return True, deps, None


def _parse_studio_suites(root: Path) -> List[str]:
    flint_sh = root / "tools" / "flint.sh"
    if not flint_sh.is_file():
        return []
    text = flint_sh.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"STUDIO_TEST_SUITES=\((.*?)\)", text, re.S)
    if not m:
        return []
    return [tok.strip().strip('"').strip("'") for tok in m.group(1).split() if tok.strip() and not tok.strip().startswith("#")]


def _parse_core_suites(root: Path) -> List[str]:
    flint_sh = root / "tools" / "flint.sh"
    if not flint_sh.is_file():
        return []
    text = flint_sh.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"CORE_TEST_SUITES=\((.*?)\)", text, re.S)
    if not m:
        return []
    return [tok.strip().strip('"').strip("'") for tok in m.group(1).split() if tok.strip() and not tok.strip().startswith("#")]


def _git_changed_files(root: Path, base_ref: str) -> List[str]:
    changed: Set[str] = set()
    cmds = [
        ["git", "-C", str(root), "diff", "--name-only", f"{base_ref}...HEAD"],
        ["git", "-C", str(root), "diff", "--name-only"],
        ["git", "-C", str(root), "diff", "--cached", "--name-only"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line:
                    changed.add(line)
    return sorted(changed)


def compute_ci_plan(
    root: Path = ROOT,
    changed_files: Optional[Sequence[str]] = None,
    base_ref: str = "HEAD~1",
) -> Dict[str, object]:
    """Computes the minimal impacted test/build plan for `<15m` PR CI."""
    resolved_root = root.resolve()
    if changed_files is None:
        raw_changed = _git_changed_files(resolved_root, base_ref)
    else:
        raw_changed = [str(Path(c)).lstrip("./") for c in changed_files if str(c).strip()]

    norm_changed: List[str] = []
    changed_abs: Set[Path] = set()
    for c in raw_changed:
        p = Path(c)
        abs_p = p.resolve() if p.is_absolute() else (resolved_root / p).resolve()
        try:
            rel = abs_p.relative_to(resolved_root).as_posix()
        except ValueError:
            rel = c
        norm_changed.append(rel)
        changed_abs.add(abs_p)
    norm_changed = sorted(set(norm_changed))

    include_dirs = [resolved_root / "src", resolved_root / "tests", resolved_root / "tools", resolved_root / "labs"]
    resolver = ImportGraphResolver(include_dirs, exclude_build_stamp=True)

    core_suite_names = _parse_core_suites(resolved_root)
    core_suite_set = set(core_suite_names)
    studio_suite_names = _parse_studio_suites(resolved_root)
    v5_files = [
        f
        for f in sorted((resolved_root / "tests").glob("test_flint_v*_*.mojo"))
        if f.stem not in core_suite_set
        and not f.stem.startswith("test_flint_v6_")
        and not f.stem.startswith("test_flint_v11g_")
    ]
    lab_files = sorted((resolved_root / "labs").glob("lab_*.mojo"))

    full_rebuild_triggers = (
        "pixi.toml",
        "pixi.lock",
        ".github/workflows/ci.yml",
        "tools/ci.sh",
    )
    full_rebuild = any(c in full_rebuild_triggers for c in norm_changed)

    impacted_core: Set[str] = set()
    impacted_v5: Set[str] = set()
    impacted_studio: Set[str] = set()
    impacted_labs: Set[str] = set()
    impacted_python: Set[str] = set()

    # Always check tools/test_*.py if any Python/JS/workflow/build script changed.
    for rel in norm_changed:
        if rel.startswith("tools/") and (rel.endswith(".py") or rel.endswith(".js") or rel.endswith(".mjs") or rel.endswith(".sh")):
            for py_test in sorted((resolved_root / "tools").glob("test_*.py")):
                impacted_python.add(py_test.relative_to(resolved_root).as_posix())
        if rel.startswith("tools/flint_import_graph.py") or rel.startswith("tools/flint_cli.py") or rel.startswith("tools/flint.sh"):
            impacted_python.add("tools/test_flint_v6_cli_ci.py")
            impacted_python.add("tools/test_web_dx_publish.py")
            impacted_core.add("test_flint_v6_build_dx_ci")
        if rel.startswith("tools/gen_sketch_bridge.py") or rel.startswith("src/flint/sketch/"):
            impacted_python.add("tools/test_flint_v6_cli_ci.py")
            impacted_core.add("test_flint_v6_build_dx_ci")

    # Compute transitive impact for every Mojo test binary & lab.
    if full_rebuild:
        impacted_core.update(core_suite_names)
        impacted_v5.update(f.stem for f in v5_files)
        impacted_studio.update(studio_suite_names)
        impacted_labs.update(f.stem.removeprefix("lab_") for f in lab_files)
        for py_test in sorted((resolved_root / "tools").glob("test_*.py")):
            impacted_python.add(py_test.relative_to(resolved_root).as_posix())
    elif changed_abs:
        for name in core_suite_names:
            src = resolved_root / "tests" / f"{name}.mojo"
            if src.is_file():
                deps = set(resolver.transitive_deps(src))
                if deps & changed_abs:
                    impacted_core.add(name)
        for src in v5_files:
            deps = set(resolver.transitive_deps(src))
            if deps & changed_abs:
                impacted_v5.add(src.stem)
        for name in studio_suite_names:
            src = resolved_root / "tests" / f"{name}.mojo"
            if src.is_file():
                deps = set(resolver.transitive_deps(src))
                if deps & changed_abs:
                    impacted_studio.add(name)
        for src in lab_files:
            deps = set(resolver.transitive_deps(src))
            if deps & changed_abs:
                impacted_labs.add(src.stem.removeprefix("lab_"))

    run_bridge_check = full_rebuild or any(
        c.startswith("src/flint/sketch/") or c == "tools/gen_sketch_bridge.py" for c in norm_changed
    )
    run_fuzz = full_rebuild or any(
        c.startswith("src/flint/assets/")
        or c.startswith("src/flint/net/")
        or c.startswith("src/flint/procedural/dxf")
        or c.startswith("src/flint/studio/mp4")
        or c.startswith("src/flint/wasm_jit/")
        or c == "src/flint/app/mod_sandbox.mojo"
        or c.startswith("tests/fuzz_corpus/")
        or c.startswith("tests/fuzz_seeds/")
        or c == "tools/fuzz_tool.mojo"
        for c in norm_changed
    )
    run_template_smoke = full_rebuild or any(
        c in ("tools/flint_cli.py", "tools/flint.sh") or c.startswith("src/flint/app/") for c in norm_changed
    )
    run_perf_gate = full_rebuild or bool(impacted_labs) or any(
        c in ("src/flint/core/perf_history.mojo", "src/flint/lab/bench_suite.mojo", "tools/qualify_graphics.sh")
        for c in norm_changed
    )
    run_live_mcp = full_rebuild or any(
        c.startswith("src/flint/studio/")
        or c.startswith("src/flint/devtools/")
        or c == "src/flint/assets/mcp_auth.mojo"
        or c == "tools/flint_bench.py"
        for c in norm_changed
    )
    run_cad_v6 = full_rebuild or any(
        c == "tools/cad_v6_tool.mojo"
        or c == "tools/flint_cad_mcp.py"
        or c.startswith("src/flint/procedural/")
        or c.startswith("examples/flint_forma123/")
        for c in norm_changed
    )
    if run_cad_v6 and not full_rebuild:
        if (resolved_root / "tests" / "test_flint_v6_cli_mcp.mojo").is_file():
            impacted_core.add("test_flint_v6_cli_mcp")

    # Estimate wall-clock minutes with 4-way parallel incremental builds (budget < 15m).
    est_min = 0.5
    est_min += min(4.0, len(impacted_v5) * 0.15)
    est_min += min(3.0, len(impacted_core) * 0.4)
    est_min += min(4.5, len(impacted_studio) * 0.5)
    est_min += min(1.5, len(impacted_labs) * 0.25)
    if run_fuzz:
        est_min += 0.5
    if run_live_mcp:
        est_min += 1.0
    if run_cad_v6:
        est_min += 0.5
    if run_template_smoke:
        est_min += 1.0
    est_min = round(est_min, 2)

    # Map impacted suites into `FLINT_CI_SUITES` short names matching `tools/ci.sh` (zero silent omissions, #107).
    ci_suite_tokens: List[str] = []
    core_to_ci = {
        "test_embedded_ide": "embedded_ide",
        "test_hygiene_and_cooker": "hygiene_cooker",
        "test_cycles": "cycles",
        "test_flint": "unit_vulkan",
        "test_e2e": "e2e",
        "test_flint_v6_build_dx_ci": "v6_build_dx_ci",
        "test_flint_v11g_studio_hardening": "v11g_studio_hardening",
        "test_flint_v11g_media_and_ui": "v11g_media_and_ui",
    }
    for c in sorted(impacted_core):
        if c in core_to_ci:
            ci_suite_tokens.append(core_to_ci[c])
        elif c.startswith("test_flint_"):
            ci_suite_tokens.append(c.removeprefix("test_flint_"))
        else:
            ci_suite_tokens.append(c.removeprefix("test_"))
    for v in sorted(impacted_v5):
        if v == "test_flint_v6_build_dx_ci":
            ci_suite_tokens.append("v6_build_dx_ci")
        elif v.startswith("test_flint_"):
            ci_suite_tokens.append(v.removeprefix("test_flint_"))
    for s in sorted(impacted_studio):
        ci_suite_tokens.append(s.removeprefix("test_"))

    return {
        "ok": True,
        "base_ref": base_ref,
        "changed_files": norm_changed,
        "full_rebuild": full_rebuild,
        "impacted_core_suites": sorted(impacted_core),
        "impacted_v5_suites": sorted(impacted_v5),
        "impacted_studio_suites": sorted(impacted_studio),
        "impacted_labs": sorted(impacted_labs),
        "impacted_python_tests": sorted(impacted_python),
        "ci_suite_tokens": sorted(set(ci_suite_tokens)),
        "run_bridge_check": run_bridge_check,
        "run_fuzz": run_fuzz,
        "run_template_smoke": run_template_smoke,
        "run_perf_gate": run_perf_gate,
        "run_live_mcp": run_live_mcp,
        "run_cad_v6": run_cad_v6,
        "estimated_minutes": est_min,
        "within_15m_budget": est_min <= 15.0,
    }


def compute_layer_closure(
    root: Path,
    layer: str,
    *,
    resolver: Optional[ImportGraphResolver] = None,
    exclude_build_stamp: bool = True,
) -> List[str]:
    """Computes all `src/flint/<subpkg>` directories required transitively by `layer`."""
    flint_root = (root / "src" / "flint").resolve()
    layer_dir = flint_root / layer
    if not layer_dir.is_dir():
        return []
    res = resolver if resolver is not None else ImportGraphResolver(
        [root / "src"], exclude_build_stamp=exclude_build_stamp
    )
    visited_subpkgs: Set[str] = {layer}
    queue_subpkgs: List[str] = [layer]
    while queue_subpkgs:
        cur_pkg = queue_subpkgs.pop()
        pkg_dir = flint_root / cur_pkg
        if not pkg_dir.is_dir():
            continue
        for mojo_f in sorted(pkg_dir.rglob("*.mojo")):
            if exclude_build_stamp and mojo_f.name == "build_stamp.mojo":
                continue
            for dep in res.resolve_direct_deps(mojo_f):
                try:
                    rel = dep.relative_to(flint_root)
                except ValueError:
                    continue
                if len(rel.parts) >= 2:
                    sub = rel.parts[0]
                    if sub not in visited_subpkgs and (flint_root / sub).is_dir():
                        visited_subpkgs.add(sub)
                        queue_subpkgs.append(sub)
    return sorted(visited_subpkgs)


def compute_layer_closures_batch(
    root: Path,
    layers: Sequence[str],
    *,
    exclude_build_stamp: bool = True,
) -> Dict[str, Dict[str, object]]:
    """Computes closure subpackages and content SHA-256 digests for all `layers` in ONE shared
    `ImportGraphResolver` pass and ONE shared file-byte cache (#027, #107)."""
    resolved_root = root.resolve()
    flint_root = (resolved_root / "src" / "flint").resolve()
    shared_resolver = ImportGraphResolver(
        [resolved_root / "src"], exclude_build_stamp=exclude_build_stamp
    )
    subpkg_files_cache: Dict[str, List[Tuple[str, bytes]]] = {}

    def _subpkg_file_records(sp: str) -> List[Tuple[str, bytes]]:
        cached = subpkg_files_cache.get(sp)
        if cached is not None:
            return cached
        sp_dir = flint_root / sp
        recs: List[Tuple[str, bytes]] = []
        if sp_dir.is_dir():
            files = sorted(
                p for p in sp_dir.rglob("*.mojo")
                if not exclude_build_stamp or p.name != "build_stamp.mojo"
            )
            for p in files:
                rel = p.relative_to(flint_root).as_posix()
                try:
                    data = p.read_bytes()
                except OSError:
                    continue
                recs.append((rel, data))
        subpkg_files_cache[sp] = recs
        return recs

    exact_file_bytes_cache: Dict[Path, Tuple[str, bytes]] = {}

    def _file_record(p: Path) -> Optional[Tuple[str, bytes]]:
        rp = p.resolve()
        cached = exact_file_bytes_cache.get(rp)
        if cached is not None:
            return cached
        try:
            rel = rp.relative_to(flint_root).as_posix()
            data = rp.read_bytes()
        except (ValueError, OSError):
            return None
        rec = (rel, data)
        exact_file_bytes_cache[rp] = rec
        return rec

    out: Dict[str, Dict[str, object]] = {}
    for layer in layers:
        subpkgs = compute_layer_closure(
            resolved_root,
            layer,
            resolver=shared_resolver,
            exclude_build_stamp=exclude_build_stamp,
        )
        h = hashlib.sha256()
        file_count = 0
        for sp in sorted(subpkgs):
            for rel, data in _subpkg_file_records(sp):
                h.update(rel.encode("utf-8"))
                h.update(b"\x00")
                h.update(data)
                h.update(b"\x00")
                file_count += 1

        # Exact file-level transitive closure across all .mojo entrypoints in src/flint/<layer>.
        # Distinct from subpackage-level closure so unrelated files in sibling subpackages never
        # cause false cache invalidations across layers (e.g., physics vs audio vs assets vs render).
        exact_files: Set[Path] = set()
        layer_dir = flint_root / layer
        if layer_dir.is_dir():
            for mojo_f in sorted(layer_dir.rglob("*.mojo")):
                if exclude_build_stamp and mojo_f.name == "build_stamp.mojo":
                    continue
                for dep in shared_resolver.transitive_deps(mojo_f):
                    try:
                        dep.resolve().relative_to(flint_root)
                    except ValueError:
                        continue
                    exact_files.add(dep.resolve())
        eh = hashlib.sha256()
        exact_subpkgs: Set[str] = set()
        exact_count = 0
        for p in sorted(exact_files):
            rec = _file_record(p)
            if rec is None:
                continue
            rel, data = rec
            parts = rel.split("/")
            if len(parts) >= 2:
                exact_subpkgs.add(parts[0])
            eh.update(rel.encode("utf-8"))
            eh.update(b"\x00")
            eh.update(data)
            eh.update(b"\x00")
            exact_count += 1

        out[layer] = {
            "layer": layer,
            "subpackages": subpkgs,
            "source_sha256": h.hexdigest(),
            "file_count": file_count,
            "exact_subpackages": sorted(exact_subpkgs),
            "exact_source_sha256": eh.hexdigest(),
            "exact_file_count": exact_count,
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_deps = sub.add_parser("deps", help="List transitive .mojo dependencies of an entrypoint.")
    p_deps.add_argument("--entry", required=True, type=Path)
    p_deps.add_argument("-I", "--include", action="append", default=[], type=Path)
    p_deps.add_argument("--exclude-build-stamp", action="store_true")
    p_deps.add_argument("--json", action="store_true")

    p_fresh = sub.add_parser("is-fresh", help="Exit 0 if --out matches SHA-256 manifest (or mtimes) of all transitive deps, 1 if stale.")
    p_fresh.add_argument("--entry", required=True, type=Path)
    p_fresh.add_argument("--out", required=True, type=Path)
    p_fresh.add_argument("-I", "--include", action="append", default=[], type=Path)
    p_fresh.add_argument("--exclude-build-stamp", action="store_true")
    p_fresh.add_argument("--write-manifest", action="store_true")
    p_fresh.add_argument("--verbose", action="store_true")

    p_wm = sub.add_parser("write-manifest", help="Write content SHA-256 dependency manifest (<out>.deps.sha256).")
    p_wm.add_argument("--entry", required=True, type=Path)
    p_wm.add_argument("--out", required=True, type=Path)
    p_wm.add_argument("-I", "--include", action="append", default=[], type=Path)
    p_wm.add_argument("--exclude-build-stamp", action="store_true")
    p_wm.add_argument("--linked-commit", help="Studio revision captured before compilation")

    p_impact = sub.add_parser("impact", help="Compute minimal impacted CI test/build plan.")
    p_impact.add_argument("--base", default="HEAD~1")
    p_impact.add_argument("--changed", nargs="*", default=None)
    p_impact.add_argument("--root", type=Path, default=ROOT)
    p_impact.add_argument("--json", action="store_true")

    p_layer = sub.add_parser("layer-closure", help="List transitive src/flint/* subpackages for a layer.")
    p_layer.add_argument("--layer", required=True)
    p_layer.add_argument("--root", type=Path, default=ROOT)
    p_layer.add_argument("--json", action="store_true")

    p_batch = sub.add_parser(
        "layer-closures-sha256",
        help="Compute closure subpackages & SHA-256 digests for multiple layers in one shared ImportGraphResolver pass.",
    )
    p_batch.add_argument("--layers", nargs="+", default=["core", "assets", "physics", "audio", "render", "studio"])
    p_batch.add_argument("--root", type=Path, default=ROOT)
    p_batch.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "deps":
            incs = args.include or [ROOT / "src", ROOT / "tests"]
            resolver = ImportGraphResolver(incs, exclude_build_stamp=args.exclude_build_stamp)
            deps = [str(p) for p in resolver.transitive_deps(args.entry)]
            if args.json:
                print(json.dumps({"entry": str(args.entry.resolve()), "count": len(deps), "deps": deps}, indent=2))
            else:
                for d in deps:
                    print(d)
            return 0

        if args.cmd == "is-fresh":
            incs = args.include or [ROOT / "src", ROOT / "tests"]
            fresh, deps, trigger = check_binary_fresh(
                args.entry,
                args.out,
                incs,
                exclude_build_stamp=args.exclude_build_stamp,
                write_manifest=args.write_manifest,
            )
            if args.verbose:
                if fresh:
                    print(f"fresh ({len(deps)} transitive deps)")
                else:
                    print(f"stale (trigger={trigger}, deps={len(deps)})")
            return 0 if fresh else 1

        if args.cmd == "write-manifest":
            incs = args.include or [ROOT / "src", ROOT / "tests"]
            mpath = write_hash_manifest(
                args.entry,
                args.out,
                incs,
                exclude_build_stamp=args.exclude_build_stamp,
                linked_commit=args.linked_commit,
            )
            print(str(mpath))
            return 0

        if args.cmd == "impact":
            plan = compute_ci_plan(root=args.root, changed_files=args.changed, base_ref=args.base)
            if args.json:
                print(json.dumps(plan, indent=2))
            else:
                print(f"[Flint CI Plan] base={plan['base_ref']} changed={len(plan['changed_files'])} full_rebuild={plan['full_rebuild']} est={plan['estimated_minutes']}m")
                print(f"  core_suites:   {', '.join(plan['impacted_core_suites']) or '(none)'}")
                print(f"  v5_suites:     {', '.join(plan['impacted_v5_suites']) or '(none)'}")
                print(f"  studio_suites: {', '.join(plan['impacted_studio_suites']) or '(none)'}")
                print(f"  labs:          {', '.join(plan['impacted_labs']) or '(none)'}")
                print(f"  python_tests:  {', '.join(plan['impacted_python_tests']) or '(none)'}")
                print(
                    f"  gates: bridge={plan['run_bridge_check']} fuzz={plan['run_fuzz']} "
                    f"templates={plan['run_template_smoke']} perf={plan['run_perf_gate']} "
                    f"live_mcp={plan['run_live_mcp']} cad_v6={plan['run_cad_v6']}"
                )
            return 0

        if args.cmd == "layer-closure":
            closure = compute_layer_closure(args.root, args.layer)
            if args.json:
                print(json.dumps({"layer": args.layer, "subpackages": closure}, indent=2))
            else:
                print(" ".join(closure))
            return 0

        if args.cmd == "layer-closures-sha256":
            batch = compute_layer_closures_batch(args.root, args.layers, exclude_build_stamp=True)
            if args.json:
                print(json.dumps({"ok": True, "layers": batch}, indent=2, sort_keys=True))
            else:
                for lname in args.layers:
                    rec = batch.get(lname, {})
                    print(f"{lname} {rec.get('source_sha256', '')} {' '.join(rec.get('subpackages', []))}")
            return 0
    except Exception as exc:
        sys.stderr.write(f"[flint_import_graph] ERROR: {exc}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
