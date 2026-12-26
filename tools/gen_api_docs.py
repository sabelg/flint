#!/usr/bin/env python3
"""Flint Engine Pure-Mojo 1.3 API Reference Generator (`tools/gen_api_docs.py`).

Stdlib-only Python 3.8+ documentation pipeline that scans all 31 subpackages under
`src/flint/`, extracts module docstrings and public top-level `struct`, `trait`,
`def`, and `comptime` APIs (plus public struct/trait methods), optionally integrates
`mojo doc --diagnose-missing-doc-strings` when Mojo 1.3 is installed, and emits:
  - Searchable Markdown API index (`docs/API_REFERENCE.md`)
  - Optional JSON summary (`--json`) and per-package JSON (`--json-dir <dir>`)
  - Optional offline searchable per-package HTML (`--html-dir <dir>`)
  - Coverage & freshness gate (`--check-coverage`) for CI.

Usage:
  python3 tools/gen_api_docs.py --out docs/API_REFERENCE.md
  python3 tools/gen_api_docs.py --check-coverage
  python3 tools/gen_api_docs.py --json
  python3 tools/gen_api_docs.py --html-dir build/api_docs_html --json-dir build/api_docs_json
  python3 tools/gen_api_docs.py --mojo-doc --package camera
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent.parent
SRC_FLINT = ROOT / "src" / "flint"
DEFAULT_OUT_MD = Path("docs/API_REFERENCE.md")
MIN_EXPECTED_SUBPACKAGES = 31
DEFAULT_MIN_MODULE_DOC_PCT = 95.0

_RE_STRUCT = re.compile(r"^struct\s+([A-Za-z][A-Za-z0-9_]*)\b")
_RE_TRAIT = re.compile(r"^trait\s+([A-Za-z][A-Za-z0-9_]*)\b")
_RE_DEF = re.compile(r"^def\s+([A-Za-z][A-Za-z0-9_]*)\b")
_RE_COMPTIME = re.compile(r"^comptime\s+([A-Za-z][A-Za-z0-9_]*)\b")
_RE_METHOD = re.compile(r"^ {4}def\s+([A-Za-z][A-Za-z0-9_]*)\b")
_RE_MOJO_WARN = re.compile(r"^(.+?):(\d+):(\d+):\s+warning:\s+(.*)$")


def _first_summary_line(doc: str) -> str:
    """Returns a concise single-line summary from a Mojo docstring."""
    if not doc:
        return ""
    for raw in doc.splitlines():
        line = raw.strip()
        if line:
            line = re.sub(r"\s+", " ", line)
            return line
    return ""


def _read_triple_quoted(lines: List[str], start_idx: int) -> Tuple[str, int]:
    """Reads a triple-quoted string starting at `lines[start_idx]`.

    Returns `(content, next_line_index)`.
    """
    first = lines[start_idx].lstrip()
    quote = '"""' if first.startswith('"""') else "'''"
    rest = first[3:]
    # Single-line docstring: """..."""
    end_pos = rest.find(quote)
    if end_pos != -1:
        return (rest[:end_pos].strip(), start_idx + 1)
    buf: List[str] = [rest]
    idx = start_idx + 1
    while idx < len(lines):
        ln = lines[idx]
        pos = ln.find(quote)
        if pos != -1:
            buf.append(ln[:pos])
            return ("\n".join(buf).strip(), idx + 1)
        buf.append(ln)
        idx += 1
    return ("\n".join(buf).strip(), len(lines))


def _collect_signature(lines: List[str], start_idx: int) -> Tuple[str, int]:
    """Collects a possibly multi-line Mojo declaration header up to its trailing `:`."""
    parts: List[str] = []
    idx = start_idx
    depth = 0
    while idx < len(lines):
        raw = lines[idx]
        # Strip trailing line comment outside quotes (best-effort for signatures).
        code = raw
        in_sq = False
        in_dq = False
        esc = False
        for ci, ch in enumerate(raw):
            if esc:
                esc = False
                continue
            if ch == "\\" and (in_sq or in_dq):
                esc = True
                continue
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "#" and not in_sq and not in_dq:
                code = raw[:ci]
                break
        stripped = code.strip()
        if stripped:
            parts.append(stripped)
            for ch in stripped:
                if ch in "([":
                    depth += 1
                elif ch in ")]":
                    depth = max(0, depth - 1)
            if depth == 0 and stripped.endswith(":"):
                idx += 1
                break
        idx += 1
        if idx - start_idx > 40:
            break
    sig = " ".join(parts)
    sig = re.sub(r"\s+", " ", sig)
    sig = re.sub(r"\(\s+", "(", sig)
    sig = re.sub(r"\s+\)", ")", sig)
    sig = re.sub(r"\s+,", ",", sig)
    if sig.endswith(":"):
        sig = sig[:-1].rstrip()
    return (sig, idx)


def _extract_body_docstring(lines: List[str], body_start: int, min_indent: int = 1) -> Tuple[str, int]:
    """Extracts an immediate indented docstring after a `struct`/`trait`/`def` header."""
    idx = body_start
    while idx < len(lines):
        ln = lines[idx]
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        indent = len(ln) - len(ln.lstrip(" "))
        if indent < min_indent:
            return ("", body_start)
        if stripped.startswith('"""') or stripped.startswith("'''"):
            return _read_triple_quoted(lines, idx)
        return ("", body_start)
    return ("", body_start)


def _update_triple_quote_state(line: str, active_quote: Optional[str]) -> Optional[str]:
    """Tracks unclosed triple-quoted string state across lines so comments/strings aren't parsed."""
    i = 0
    n = len(line)
    in_sq = False
    in_dq = False
    while i < n:
        if active_quote is not None:
            pos = line.find(active_quote, i)
            if pos == -1:
                return active_quote
            active_quote = None
            i = pos + 3
            continue
        ch = line[i]
        if ch == "#" and not in_sq and not in_dq:
            break
        if ch == "\\" and (in_sq or in_dq):
            i += 2
            continue
        if not in_sq and not in_dq:
            if line.startswith('"""', i):
                active_quote = '"""'
                i += 3
                continue
            if line.startswith("'''", i):
                active_quote = "'''"
                i += 3
                continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        i += 1
    return active_quote


def parse_mojo_module(file_path: Path, root: Path = ROOT) -> Dict[str, Any]:
    """Parses a single `.mojo` file and extracts module docstring and public APIs."""
    text = file_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    rel_path = file_path.relative_to(root).as_posix()

    # Derive dotted module path relative to src/
    src_dir = root / "src"
    try:
        mod_rel = file_path.relative_to(src_dir)
        parts = list(mod_rel.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        module_name = ".".join(parts)
    except ValueError:
        module_name = file_path.stem

    # 1. Extract leading module docstring
    idx = 0
    while idx < len(lines):
        s = lines[idx].strip()
        if not s or s.startswith("#"):
            idx += 1
            continue
        break

    mod_doc = ""
    if idx < len(lines) and (
        lines[idx].lstrip().startswith('"""') or lines[idx].lstrip().startswith("'''")
    ):
        mod_doc, idx = _read_triple_quoted(lines, idx)

    structs: List[Dict[str, Any]] = []
    traits: List[Dict[str, Any]] = []
    defs: List[Dict[str, Any]] = []
    comptimes: List[Dict[str, Any]] = []

    active_quote: Optional[str] = None
    current_type_entry: Optional[Dict[str, Any]] = None

    while idx < len(lines):
        line = lines[idx]
        if active_quote is not None:
            active_quote = _update_triple_quote_state(line, active_quote)
            idx += 1
            continue

        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue

        # Reset active struct/trait container when encountering any col-0 non-decorator line.
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0 and not stripped.startswith("@"):
            current_type_entry = None

        m_struct = _RE_STRUCT.match(line)
        if m_struct:
            name = m_struct.group(1)
            line_no = idx + 1
            sig, next_idx = _collect_signature(lines, idx)
            doc, after_doc = _extract_body_docstring(lines, next_idx)
            entry: Dict[str, Any] = {
                "name": name,
                "line": line_no,
                "signature": sig,
                "docstring": doc,
                "summary": _first_summary_line(doc),
                "methods": [],
            }
            structs.append(entry)
            current_type_entry = entry
            idx = after_doc if doc else next_idx
            continue

        m_trait = _RE_TRAIT.match(line)
        if m_trait:
            name = m_trait.group(1)
            line_no = idx + 1
            sig, next_idx = _collect_signature(lines, idx)
            doc, after_doc = _extract_body_docstring(lines, next_idx)
            entry = {
                "name": name,
                "line": line_no,
                "signature": sig,
                "docstring": doc,
                "summary": _first_summary_line(doc),
                "methods": [],
            }
            traits.append(entry)
            current_type_entry = entry
            idx = after_doc if doc else next_idx
            continue

        m_def = _RE_DEF.match(line)
        if m_def:
            name = m_def.group(1)
            line_no = idx + 1
            sig, next_idx = _collect_signature(lines, idx)
            doc, after_doc = _extract_body_docstring(lines, next_idx)
            defs.append(
                {
                    "name": name,
                    "line": line_no,
                    "signature": sig,
                    "docstring": doc,
                    "summary": _first_summary_line(doc),
                }
            )
            idx = after_doc if doc else next_idx
            continue

        m_ct = _RE_COMPTIME.match(line)
        if m_ct:
            name = m_ct.group(1)
            line_no = idx + 1
            decl = line.split("#", 1)[0].strip()
            # Keep build_stamp deterministic without volatile git/timestamp values
            if file_path.name == "build_stamp.mojo" and "=" in decl:
                decl = decl.split("=", 1)[0].strip() + " = <generated>"
            comptimes.append(
                {
                    "name": name,
                    "line": line_no,
                    "declaration": decl,
                }
            )
            active_quote = _update_triple_quote_state(line, active_quote)
            idx += 1
            continue

        if current_type_entry is not None:
            m_meth = _RE_METHOD.match(line)
            if m_meth:
                mname = m_meth.group(1)
                if not mname.startswith("_"):
                    if mname not in current_type_entry["methods"]:
                        current_type_entry["methods"].append(mname)
                sig_m, next_idx = _collect_signature(lines, idx)
                _ = sig_m
                idx = next_idx
                continue

        active_quote = _update_triple_quote_state(line, active_quote)
        idx += 1

    return {
        "module": module_name,
        "rel_path": rel_path,
        "has_docstring": bool(mod_doc),
        "docstring": mod_doc,
        "summary": _first_summary_line(mod_doc),
        "structs": structs,
        "traits": traits,
        "defs": defs,
        "comptimes": comptimes,
    }


def scan_flint_packages(
    root: Path = ROOT,
    package_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Scans all subpackages under `src/flint/` and returns a complete structured index."""
    flint_dir = root / "src" / "flint"
    if not flint_dir.is_dir():
        raise FileNotFoundError(f"Flint source directory not found: {flint_dir}")

    allowed = set(p.strip() for p in package_filter if p.strip()) if package_filter else None
    pkg_dirs = sorted(
        d for d in flint_dir.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name != "__pycache__"
    )
    if allowed is not None:
        pkg_dirs = [d for d in pkg_dirs if d.name in allowed]

    packages: List[Dict[str, Any]] = []
    tot_modules = 0
    tot_mod_docs = 0
    tot_structs = 0
    tot_struct_docs = 0
    tot_traits = 0
    tot_trait_docs = 0
    tot_defs = 0
    tot_def_docs = 0
    tot_comptimes = 0
    tot_methods = 0
    undocumented_modules: List[str] = []

    for pkg_dir in pkg_dirs:
        pkg_name = pkg_dir.name
        mojo_files = sorted(
            (p for p in pkg_dir.rglob("*.mojo") if p.name != "build_stamp.mojo"),
            key=lambda p: p.relative_to(pkg_dir).as_posix(),
        )
        modules: List[Dict[str, Any]] = []
        p_mod_docs = 0
        p_structs = 0
        p_traits = 0
        p_defs = 0
        p_comptimes = 0
        p_methods = 0
        pkg_summary = ""

        for mf in mojo_files:
            info = parse_mojo_module(mf, root=root)
            modules.append(info)
            if info["has_docstring"]:
                p_mod_docs += 1
            else:
                undocumented_modules.append(info["rel_path"])
            if mf.name == "__init__.mojo" and info["summary"] and not pkg_summary:
                pkg_summary = info["summary"]
            p_structs += len(info["structs"])
            p_traits += len(info["traits"])
            p_defs += len(info["defs"])
            p_comptimes += len(info["comptimes"])
            for st in info["structs"]:
                if st["docstring"]:
                    tot_struct_docs += 1
                p_methods += len(st["methods"])
            for tr in info["traits"]:
                if tr["docstring"]:
                    tot_trait_docs += 1
                p_methods += len(tr["methods"])
            for fn in info["defs"]:
                if fn["docstring"]:
                    tot_def_docs += 1

        if not pkg_summary:
            for m in modules:
                if m["summary"]:
                    pkg_summary = m["summary"]
                    break

        mod_count = len(modules)
        doc_pct = round(100.0 * p_mod_docs / mod_count, 1) if mod_count else 0.0

        packages.append(
            {
                "name": pkg_name,
                "qualified_name": f"flint.{pkg_name}",
                "summary": pkg_summary,
                "module_count": mod_count,
                "documented_modules": p_mod_docs,
                "module_doc_pct": doc_pct,
                "struct_count": p_structs,
                "trait_count": p_traits,
                "def_count": p_defs,
                "comptime_count": p_comptimes,
                "method_count": p_methods,
                "modules": modules,
            }
        )

        tot_modules += mod_count
        tot_mod_docs += p_mod_docs
        tot_structs += p_structs
        tot_traits += p_traits
        tot_defs += p_defs
        tot_comptimes += p_comptimes
        tot_methods += p_methods

    # Also capture any top-level src/flint/*.mojo files (e.g. __init__.mojo)
    top_files = sorted(p for p in flint_dir.glob("*.mojo") if p.name != "build_stamp.mojo")
    top_modules = [parse_mojo_module(mf, root=root) for mf in top_files] if allowed is None else []

    mod_doc_pct = round(100.0 * tot_mod_docs / tot_modules, 2) if tot_modules else 0.0
    api_symbols_doc_eligible = tot_structs + tot_traits + tot_defs
    api_symbols_documented = tot_struct_docs + tot_trait_docs + tot_def_docs
    api_doc_pct = (
        round(100.0 * api_symbols_documented / api_symbols_doc_eligible, 2)
        if api_symbols_doc_eligible
        else 0.0
    )

    return {
        "schema_version": 1,
        "package_count": len(packages),
        "module_count": tot_modules,
        "documented_modules": tot_mod_docs,
        "module_doc_pct": mod_doc_pct,
        "undocumented_modules": undocumented_modules,
        "struct_count": tot_structs,
        "documented_structs": tot_struct_docs,
        "trait_count": tot_traits,
        "documented_traits": tot_trait_docs,
        "def_count": tot_defs,
        "documented_defs": tot_def_docs,
        "comptime_count": tot_comptimes,
        "method_count": tot_methods,
        "api_symbol_doc_pct": api_doc_pct,
        "top_level_modules": top_modules,
        "packages": packages,
    }


def _resolve_mojo_bin(root: Path = ROOT) -> Optional[Tuple[str, Dict[str, str]]]:
    """Resolves Mojo 1.3 binary without failing when Mojo is unavailable."""
    env = os.environ.copy()
    for key in ("FLINT_MOJO_BIN", "MOJO"):
        val = env.get(key, "").strip()
        if val and Path(val).is_file():
            return (val, env)

    candidates: List[Path] = [
        root / ".pixi" / "envs" / "default" / "bin" / "mojo",
        root.parent / ".pixi" / "envs" / "default" / "bin" / "mojo",
    ]
    try:
        res = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            common = Path(res.stdout.strip())
            if not common.is_absolute():
                common = (root / common).resolve()
            candidates.append(common.parent / ".pixi" / "envs" / "default" / "bin" / "mojo")
    except OSError:
        pass

    for cand in candidates:
        if cand.is_file() and os.access(str(cand), os.X_OK):
            prefix = cand.parent.parent
            env["MOJO"] = str(cand)
            env["MOJO_PREFIX"] = str(prefix)
            env["MODULAR_HOME"] = str(prefix / "share" / "max")
            lib_dir = str(prefix / "lib")
            env["LD_LIBRARY_PATH"] = f"{lib_dir}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}".rstrip(os.pathsep)
            env["PATH"] = f"{cand.parent}{os.pathsep}{env.get('PATH', '')}".rstrip(os.pathsep)
            return (str(cand), env)

    which_mojo = shutil.which("mojo")
    if which_mojo:
        return (which_mojo, env)
    return None


def run_mojo_doc_diagnostics(
    root: Path = ROOT,
    packages: Optional[Sequence[str]] = None,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    """Optionally runs `mojo doc --diagnose-missing-doc-strings` when Mojo 1.3 is available."""
    resolved = _resolve_mojo_bin(root)
    if resolved is None:
        return {
            "ok": True,
            "available": False,
            "mojo_bin": "",
            "packages_checked": [],
            "warning_count": 0,
            "missing_doc_warnings": 0,
            "arg_doc_warnings": 0,
            "samples": [],
            "errors": [],
            "note": "Mojo 1.3 binary not found; skipped compiler docstring diagnostics.",
        }

    mojo_bin, env = resolved
    resolved_root = root.resolve()
    flint_root = (resolved_root / "src" / "flint").resolve()
    errors: List[str] = []
    if packages:
        targets: List[Path] = []
        seen_targets: set[Path] = set()
        for raw_p in packages:
            p = raw_p.strip()
            if not p:
                continue
            cand = (flint_root / p).resolve()
            if cand.parent == flint_root and cand.is_dir():
                if cand not in seen_targets:
                    seen_targets.add(cand)
                    targets.append(cand)
            else:
                errors.append(f"invalid or out-of-bounds package target: {p}")
    else:
        targets = [flint_root]

    warnings_total = 0
    missing_doc = 0
    arg_doc = 0
    samples: List[str] = []
    checked: List[str] = []

    with tempfile.TemporaryDirectory(prefix="flint-mojo-doc-") as tmp:
        for idx_t, target in enumerate(targets):
            checked.append(target.relative_to(resolved_root).as_posix())
            out_json = Path(tmp) / f"doc_{idx_t}.json"
            cmd = [
                mojo_bin,
                "doc",
                "--diagnose-missing-doc-strings",
                "-I",
                str(resolved_root / "src"),
                str(target),
                "-o",
                str(out_json),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(resolved_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                msg = f"timeout running mojo doc on {target.name}"
                errors.append(msg)
                samples.append(msg)
                continue
            if proc.returncode != 0:
                err_lines = [ln.strip() for ln in ((proc.stderr or "") + "\n" + (proc.stdout or "")).splitlines() if ln.strip()]
                detail = err_lines[-1] if err_lines else f"exit code {proc.returncode}"
                msg = f"mojo doc failed on {target.name} (rc={proc.returncode}): {detail}"
                errors.append(msg)
                if len(samples) < 25:
                    samples.append(msg)
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            for line in combined.splitlines():
                m = _RE_MOJO_WARN.match(line.strip())
                if not m:
                    continue
                msg = m.group(4)
                warnings_total += 1
                if "missing a doc string" in msg:
                    missing_doc += 1
                elif "no 'Args' in doc string" in msg or "no 'Returns' in doc string" in msg:
                    arg_doc += 1
                if len(samples) < 25:
                    fpath = m.group(1)
                    try:
                        fpath = Path(fpath).resolve().relative_to(resolved_root).as_posix()
                    except Exception:
                        pass
                    samples.append(f"{fpath}:{m.group(2)}: {msg}")

    return {
        "ok": len(errors) == 0,
        "available": True,
        "mojo_bin": mojo_bin,
        "packages_checked": checked,
        "warning_count": warnings_total,
        "missing_doc_warnings": missing_doc,
        "arg_doc_warnings": arg_doc,
        "samples": samples,
        "errors": errors,
    }


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _anchor_for_pkg(pkg_name: str) -> str:
    return f"flint{pkg_name}".replace("_", "")


def render_markdown(
    index: Dict[str, Any],
    mojo_diag: Optional[Dict[str, Any]] = None,
) -> str:
    """Renders a clean, searchable Markdown API Reference index."""
    lines: List[str] = []
    lines.append("# Flint Engine — Pure-Mojo 1.3 API Reference")
    lines.append("")
    lines.append(
        "> Generated by `flint doc` (`tools/gen_api_docs.py`). "
        "Covers all pure-Mojo 1.3 subpackages under `src/flint/` with module summaries and "
        "public `trait`, `struct`, `def`, and `comptime` declarations."
    )
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append("| Metric | Count |")
    lines.append("| --- | ---: |")
    lines.append(f"| Subpackages (`src/flint/*`) | {index['package_count']} |")
    lines.append(f"| Mojo Modules (`.mojo`) | {index['module_count']} |")
    lines.append(
        f"| Documented Modules | {index['documented_modules']} / {index['module_count']} "
        f"({index['module_doc_pct']:.1f}%) |"
    )
    lines.append(f"| Public `struct` Types | {index['struct_count']} |")
    lines.append(f"| Public `trait` Interfaces | {index['trait_count']} |")
    lines.append(f"| Public Top-Level `def` Functions | {index['def_count']} |")
    lines.append(f"| Public Struct/Trait Methods | {index['method_count']} |")
    lines.append(f"| Public `comptime` Constants | {index['comptime_count']} |")
    lines.append("")

    if mojo_diag is not None:
        lines.append("## Compiler Docstring Diagnostics (`mojo doc --diagnose-missing-doc-strings`)")
        lines.append("")
        if mojo_diag.get("available"):
            lines.append(
                f"- Checked: `{', '.join(mojo_diag['packages_checked'])}` — "
                f"**{mojo_diag['warning_count']}** warnings "
                f"(`missing_doc={mojo_diag['missing_doc_warnings']}`, "
                f"`arg_or_return_doc={mojo_diag['arg_doc_warnings']}`)."
            )
            for s in mojo_diag.get("samples", [])[:10]:
                lines.append(f"  - `{s}`")
        else:
            lines.append(f"- {mojo_diag.get('note', 'Skipped.')}")
        lines.append("")

    lines.append("## Subpackage Index")
    lines.append("")
    lines.append("| Subpackage | Modules | Doc % | Structs | Traits | Functions | Comptimes | Summary |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for pkg in index["packages"]:
        qname = pkg["qualified_name"]
        anchor = f"package-flint{pkg['name'].replace('_', '')}"
        summary = _md_escape(pkg["summary"])
        if len(summary) > 110:
            summary = summary[:107] + "..."
        lines.append(
            f"| [`{qname}`](#{anchor}) | {pkg['module_count']} | {pkg['module_doc_pct']:.1f}% | "
            f"{pkg['struct_count']} | {pkg['trait_count']} | {pkg['def_count']} | "
            f"{pkg['comptime_count']} | {summary} |"
        )
    lines.append("")

    for pkg in index["packages"]:
        qname = pkg["qualified_name"]
        anchor = f"package-flint{pkg['name'].replace('_', '')}"
        lines.append(f'<a id="{anchor}"></a>')
        lines.append(f"## Package: `{qname}`")
        lines.append("")
        if pkg["summary"]:
            lines.append(f"{pkg['summary']}")
            lines.append("")
        lines.append(
            f"**Stats:** {pkg['module_count']} modules ({pkg['module_doc_pct']:.1f}% documented), "
            f"{pkg['struct_count']} structs, {pkg['trait_count']} traits, "
            f"{pkg['def_count']} functions, {pkg['comptime_count']} comptimes."
        )
        lines.append("")

        for mod in pkg["modules"]:
            mname = mod["module"]
            rel = mod["rel_path"]
            lines.append(f"### `{mname}` ([`{rel}`](../{rel}))")
            if mod["summary"]:
                lines.append(f"{mod['summary']}")
            if mod["traits"]:
                t_list = ", ".join(f"`{t['name']}`" for t in mod["traits"])
                lines.append(f"- **Traits ({len(mod['traits'])}):** {t_list}")
            if mod["structs"]:
                st_items: List[str] = []
                for st in mod["structs"]:
                    nm = st["name"]
                    mc = len(st["methods"])
                    st_items.append(f"`{nm}` ({mc}m)" if mc > 0 else f"`{nm}`")
                lines.append(f"- **Structs ({len(mod['structs'])}):** {', '.join(st_items)}")
            if mod["defs"]:
                d_list = ", ".join(f"`{d['name']}`" for d in mod["defs"])
                lines.append(f"- **Functions ({len(mod['defs'])}):** {d_list}")
            if mod["comptimes"]:
                c_list = ", ".join(f"`{c['name']}`" for c in mod["comptimes"])
                lines.append(f"- **Comptimes ({len(mod['comptimes'])}):** {c_list}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_json_docs(index: Dict[str, Any], out_dir: Path) -> List[str]:
    """Writes `index.json` plus one `<package>.json` file per subpackage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    summary = {k: v for k, v in index.items() if k != "packages"}
    summary["packages"] = [
        {k: v for k, v in pkg.items() if k != "modules"} for pkg in index["packages"]
    ]
    idx_path = out_dir / "index.json"
    idx_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    written.append(str(idx_path))

    for pkg in index["packages"]:
        p_path = out_dir / f"{pkg['name']}.json"
        p_path.write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")
        written.append(str(p_path))
    return written


_HTML_CSS = """
:root { color-scheme: dark light; --bg: #0f1117; --card: #161b26; --fg: #e6edf3; --muted: #8b949e; --accent: #58a6ff; --border: #2a3140; }
@media (prefers-color-scheme: light) { :root { --bg: #f6f8fa; --card: #ffffff; --fg: #1f2328; --muted: #59636e; --accent: #0969da; --border: #d0d7de; } }
body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 24px; line-height: 1.5; }
main { max-width: 1120px; margin: 0 auto; }
h1, h2, h3 { margin-top: 1.2em; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.search { width: 100%; box-sizing: border-box; padding: 10px 14px; font-size: 15px; border-radius: 8px; border: 1px solid var(--border); background: var(--card); color: var(--fg); margin: 12px 0 20px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 18px; margin-bottom: 14px; }
.muted { color: var(--muted); font-size: 0.92em; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9em; background: rgba(128,128,128,0.14); padding: 1px 5px; border-radius: 4px; }
table { width: 100%; border-collapse: collapse; margin: 12px 0; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
""".strip()


def write_html_docs(index: Dict[str, Any], out_dir: Path) -> List[str]:
    """Writes offline searchable `index.html` plus per-package `<pkg>.html` pages."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    rows: List[str] = []
    for pkg in index["packages"]:
        pname = html.escape(pkg["name"])
        qname = html.escape(pkg["qualified_name"])
        summ = html.escape(pkg["summary"])
        rows.append(
            f'<tr class="filter-row" data-key="{html.escape((pkg["qualified_name"] + " " + pkg["summary"]).lower())}">'
            f'<td><a href="{pname}.html"><code>{qname}</code></a></td>'
            f"<td>{pkg['module_count']}</td>"
            f"<td>{pkg['module_doc_pct']:.1f}%</td>"
            f"<td>{pkg['struct_count']}</td>"
            f"<td>{pkg['trait_count']}</td>"
            f"<td>{pkg['def_count']}</td>"
            f"<td>{pkg['comptime_count']}</td>"
            f'<td class="muted">{summ}</td></tr>'
        )

    index_html = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>Flint Engine API Reference</title>"
        f"<style>{_HTML_CSS}</style></head><body><main>"
        "<h1>Flint Engine — Pure-Mojo 1.3 API Reference</h1>"
        f"<p class=\"muted\">{index['package_count']} subpackages &middot; "
        f"{index['module_count']} modules ({index['module_doc_pct']:.1f}% documented) &middot; "
        f"{index['struct_count']} structs &middot; {index['trait_count']} traits &middot; "
        f"{index['def_count']} functions &middot; {index['comptime_count']} comptimes</p>"
        '<input class="search" id="q" type="search" placeholder="Filter subpackages..." '
        'oninput="const v=this.value.toLowerCase();document.querySelectorAll(\'.filter-row\').forEach(r=>r.style.display=r.dataset.key.includes(v)?\'\':\'none\')">'
        "<table><thead><tr><th>Subpackage</th><th>Modules</th><th>Doc %</th><th>Structs</th>"
        "<th>Traits</th><th>Functions</th><th>Comptimes</th><th>Summary</th></tr></thead><tbody>"
        + "\n".join(rows)
        + "</tbody></table></main></body></html>\n"
    )
    idx_path = out_dir / "index.html"
    idx_path.write_text(index_html, encoding="utf-8")
    written.append(str(idx_path))

    for pkg in index["packages"]:
        cards: List[str] = []
        for mod in pkg["modules"]:
            sym_tokens = [mod["module"], mod["summary"]]
            body_parts: List[str] = []
            if mod["summary"]:
                body_parts.append(f'<p class="muted">{html.escape(mod["summary"])}</p>')
            if mod["traits"]:
                sym_tokens.extend(t["name"] for t in mod["traits"])
                items = ", ".join(f"<code>{html.escape(t['name'])}</code>" for t in mod["traits"])
                body_parts.append(f"<p><strong>Traits:</strong> {items}</p>")
            if mod["structs"]:
                sym_tokens.extend(s["name"] for s in mod["structs"])
                items = ", ".join(f"<code>{html.escape(s['name'])}</code>" for s in mod["structs"])
                body_parts.append(f"<p><strong>Structs:</strong> {items}</p>")
            if mod["defs"]:
                sym_tokens.extend(d["name"] for d in mod["defs"])
                items = ", ".join(f"<code>{html.escape(d['name'])}</code>" for d in mod["defs"])
                body_parts.append(f"<p><strong>Functions:</strong> {items}</p>")
            if mod["comptimes"]:
                sym_tokens.extend(c["name"] for c in mod["comptimes"])
                items = ", ".join(f"<code>{html.escape(c['name'])}</code>" for c in mod["comptimes"])
                body_parts.append(f"<p><strong>Comptimes:</strong> {items}</p>")
            key = html.escape(" ".join(sym_tokens).lower())
            cards.append(
                f'<section class="card filter-row" data-key="{key}">'
                f'<h3><code>{html.escape(mod["module"])}</code> '
                f'<span class="muted">({html.escape(mod["rel_path"])})</span></h3>'
                + "".join(body_parts)
                + "</section>"
            )

        pkg_html = (
            "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(pkg['qualified_name'])} — Flint API Reference</title>"
            f"<style>{_HTML_CSS}</style></head><body><main>"
            '<p><a href="index.html">&larr; All Subpackages</a></p>'
            f"<h1><code>{html.escape(pkg['qualified_name'])}</code></h1>"
            f'<p class="muted">{html.escape(pkg["summary"])}</p>'
            '<input class="search" id="q" type="search" placeholder="Search modules, structs, traits, functions, comptimes..." '
            'oninput="const v=this.value.toLowerCase();document.querySelectorAll(\'.filter-row\').forEach(r=>r.style.display=r.dataset.key.includes(v)?\'\':\'none\')">'
            + "\n".join(cards)
            + "</main></body></html>\n"
        )
        p_path = out_dir / f"{pkg['name']}.html"
        p_path.write_text(pkg_html, encoding="utf-8")
        written.append(str(p_path))

    return written


def check_coverage(
    index: Dict[str, Any],
    out_md: Path,
    min_packages: int = MIN_EXPECTED_SUBPACKAGES,
    min_module_doc_pct: float = DEFAULT_MIN_MODULE_DOC_PCT,
    check_fresh: bool = False,
) -> Dict[str, Any]:
    """Validates subpackage discovery, docstring coverage thresholds, and API_REFERENCE.md presence."""
    errors: List[str] = []

    if index["package_count"] < min_packages:
        errors.append(
            f"Expected at least {min_packages} subpackages under src/flint/, found {index['package_count']}"
        )

    empty_pkgs = [p["qualified_name"] for p in index["packages"] if p["module_count"] == 0]
    if empty_pkgs:
        errors.append(f"Empty subpackages with zero .mojo modules: {', '.join(empty_pkgs)}")

    if index["module_doc_pct"] < min_module_doc_pct:
        errors.append(
            f"Module docstring coverage {index['module_doc_pct']:.2f}% is below threshold {min_module_doc_pct:.2f}%"
        )

    missing_in_md: List[str] = []
    md_exists = out_md.is_file()
    if not md_exists:
        errors.append(f"API reference index missing: {out_md}")
    else:
        md_text = out_md.read_text(encoding="utf-8")
        if len(md_text.strip()) < 200:
            errors.append(f"API reference index is unexpectedly small: {out_md}")
        for pkg in index["packages"]:
            marker = f"## Package: `{pkg['qualified_name']}`"
            if marker not in md_text:
                missing_in_md.append(pkg["qualified_name"])
        if missing_in_md:
            errors.append(
                f"{out_md} is missing subpackage sections: {', '.join(missing_in_md)}"
            )
        if check_fresh:
            expected_md = render_markdown(index)
            if md_text != expected_md:
                errors.append(
                    f"{out_md} is out of date with src/flint/; regenerate with `flint doc --out {out_md}`"
                )

    return {
        "ok": len(errors) == 0,
        "package_count": index["package_count"],
        "min_packages": min_packages,
        "module_count": index["module_count"],
        "documented_modules": index["documented_modules"],
        "module_doc_pct": index["module_doc_pct"],
        "min_module_doc_pct": min_module_doc_pct,
        "api_symbol_doc_pct": index["api_symbol_doc_pct"],
        "struct_count": index["struct_count"],
        "trait_count": index["trait_count"],
        "def_count": index["def_count"],
        "comptime_count": index["comptime_count"],
        "method_count": index["method_count"],
        "out_md": str(out_md),
        "md_exists": md_exists,
        "missing_in_md": missing_in_md,
        "undocumented_modules": index["undocumented_modules"],
        "errors": errors,
    }


def _build_summary_json(
    index: Dict[str, Any],
    out_md: Optional[Path] = None,
    html_files: Sequence[str] = (),
    json_files: Sequence[str] = (),
    mojo_diag: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "ok": mojo_diag.get("ok", True) if mojo_diag is not None else True,
        "package_count": index["package_count"],
        "module_count": index["module_count"],
        "documented_modules": index["documented_modules"],
        "module_doc_pct": index["module_doc_pct"],
        "struct_count": index["struct_count"],
        "trait_count": index["trait_count"],
        "def_count": index["def_count"],
        "method_count": index["method_count"],
        "comptime_count": index["comptime_count"],
        "api_symbol_doc_pct": index["api_symbol_doc_pct"],
        "packages": [
            {
                "name": p["name"],
                "qualified_name": p["qualified_name"],
                "module_count": p["module_count"],
                "module_doc_pct": p["module_doc_pct"],
                "struct_count": p["struct_count"],
                "trait_count": p["trait_count"],
                "def_count": p["def_count"],
                "comptime_count": p["comptime_count"],
                "summary": p["summary"],
            }
            for p in index["packages"]
        ],
    }
    if out_md is not None:
        payload["out_md"] = str(out_md)
    if html_files:
        payload["html_files_count"] = len(html_files)
    if json_files:
        payload["json_files_count"] = len(json_files)
    if mojo_diag is not None:
        payload["mojo_doc"] = mojo_diag
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flint doc",
        description="Generate Flint Engine Pure-Mojo 1.3 API reference docs and verify docstring coverage.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Output Markdown index path (default: {DEFAULT_OUT_MD}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON summary to stdout.",
    )
    parser.add_argument(
        "--json-dir",
        type=Path,
        default=None,
        help="Also emit index.json and per-package <pkg>.json files into this directory.",
    )
    parser.add_argument(
        "--html-dir",
        type=Path,
        default=None,
        help="Also emit searchable offline index.html and per-package <pkg>.html files into this directory.",
    )
    parser.add_argument(
        "--package",
        action="append",
        default=[],
        help="Filter to specific subpackage(s) (repeatable or comma-separated, e.g. --package core,assets).",
    )
    parser.add_argument(
        "--check-coverage",
        action="store_true",
        help="Verify all 31 subpackages, module docstring coverage threshold, and docs/API_REFERENCE.md presence.",
    )
    parser.add_argument(
        "--check-fresh",
        action="store_true",
        help="With --check-coverage, also fail if --out differs from freshly generated Markdown.",
    )
    parser.add_argument(
        "--min-module-doc-pct",
        type=float,
        default=DEFAULT_MIN_MODULE_DOC_PCT,
        help=f"Minimum module docstring coverage percentage for --check-coverage (default: {DEFAULT_MIN_MODULE_DOC_PCT}).",
    )
    parser.add_argument(
        "--mojo-doc",
        action="store_true",
        help="Run optional `mojo doc --diagnose-missing-doc-strings` diagnostics when Mojo 1.3 is present.",
    )
    parser.add_argument(
        "--require-mojo-doc",
        action="store_true",
        help="Fail if --mojo-doc is enabled and Mojo 1.3 is unavailable.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root containing src/flint/ (defaults to Flint repo root).",
    )

    args = parser.parse_args(argv)
    repo_root = args.root.resolve()

    pkg_filter: List[str] = []
    seen_pkgs: set[str] = set()
    for item in args.package:
        for tok in item.split(","):
            tok = tok.strip()
            if tok and tok not in seen_pkgs:
                seen_pkgs.add(tok)
                pkg_filter.append(tok)

    index = scan_flint_packages(root=repo_root, package_filter=pkg_filter or None)

    mojo_diag: Optional[Dict[str, Any]] = None
    if args.mojo_doc:
        mojo_diag = run_mojo_doc_diagnostics(root=repo_root, packages=pkg_filter or None)
        if args.require_mojo_doc and not mojo_diag.get("available"):
            sys.stderr.write("[flint doc] ERROR: --require-mojo-doc set but Mojo 1.3 binary was not found.\n")
            return 1

    resolved_out = (
        args.out
        if args.out is not None
        else (repo_root / DEFAULT_OUT_MD)
    )
    if not resolved_out.is_absolute():
        resolved_out = (repo_root / resolved_out).resolve()

    if args.check_coverage:
        min_pkgs = len(set(pkg_filter)) if pkg_filter else MIN_EXPECTED_SUBPACKAGES
        report = check_coverage(
            index,
            out_md=resolved_out,
            min_packages=min_pkgs,
            min_module_doc_pct=args.min_module_doc_pct,
            check_fresh=args.check_fresh,
        )
        if mojo_diag is not None:
            report["mojo_doc"] = mojo_diag
            if not mojo_diag.get("ok", True):
                report["ok"] = False
                report["errors"].extend(mojo_diag.get("errors", ["mojo doc diagnostics failed"]))
        if args.json:
            print(json.dumps(report, indent=2))
        elif report["ok"]:
            print(
                f"[flint doc] PASS coverage: {report['package_count']} subpackages, "
                f"{report['module_count']} modules ({report['module_doc_pct']:.1f}% documented, "
                f"threshold {report['min_module_doc_pct']:.1f}%), "
                f"{report['struct_count']} structs, {report['trait_count']} traits, "
                f"{report['def_count']} defs, {report['comptime_count']} comptimes."
            )
        else:
            for err in report["errors"]:
                sys.stderr.write(f"[flint doc] ERROR: {err}\n")
        return 0 if report["ok"] else 1

    written_md: Optional[Path] = None
    # Write Markdown unless user passed `--json` without `--out` and without extra output dirs.
    should_write_md = (args.out is not None) or (not args.json and args.html_dir is None and args.json_dir is None)
    if should_write_md:
        md_text = render_markdown(index, mojo_diag=mojo_diag)
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        resolved_out.write_text(md_text, encoding="utf-8")
        written_md = resolved_out

    html_files: List[str] = []
    if args.html_dir is not None:
        hdir = args.html_dir if args.html_dir.is_absolute() else (repo_root / args.html_dir)
        html_files = write_html_docs(index, hdir)

    json_files: List[str] = []
    if args.json_dir is not None:
        jdir = args.json_dir if args.json_dir.is_absolute() else (repo_root / args.json_dir)
        json_files = write_json_docs(index, jdir)

    if args.json:
        print(
            json.dumps(
                _build_summary_json(
                    index,
                    out_md=written_md,
                    html_files=html_files,
                    json_files=json_files,
                    mojo_diag=mojo_diag,
                ),
                indent=2,
            )
        )
    else:
        parts = [
            f"{index['package_count']} subpackages",
            f"{index['module_count']} modules ({index['module_doc_pct']:.1f}% documented)",
            f"{index['struct_count']} structs",
            f"{index['trait_count']} traits",
            f"{index['def_count']} defs",
            f"{index['comptime_count']} comptimes",
        ]
        if written_md is not None:
            print(f"[flint doc] Wrote {written_md} ({', '.join(parts)})")
        else:
            print(f"[flint doc] Generated ({', '.join(parts)})")
        if html_files:
            print(f"[flint doc] Wrote {len(html_files)} HTML files into {args.html_dir}")
        if json_files:
            print(f"[flint doc] Wrote {len(json_files)} JSON files into {args.json_dir}")
    if mojo_diag is not None and not mojo_diag.get("ok", True):
        if not args.json:
            for err in mojo_diag.get("errors", []):
                sys.stderr.write(f"[flint doc] ERROR: {err}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
