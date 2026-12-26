"""`flint web build <project>`: one Mojo web project in, a folder for any static web host out.

    project/app.mojo          functions with @export and abi("C")      -> app.wasm
    project/shaders/*.mojo    shaders for flint.render.mojo_to_wgsl    -> flint_app.js (as WGSL)
    project/*                 index.html, scripts, pictures            -> copied

`flint_app.js` connects them: it loads the module, passes memory and packs uniforms.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import sketch_wasm

ROOT = Path(__file__).resolve().parent.parent
_EXPORT = re.compile(r'^@export\("(\w+)"\)\s*\ndef \w+\((.*?)\)\s*abi\("C"\)(?:\s*->\s*([^:]+))?:', re.M | re.S)
# What WGSL lets a shader call without defining it: https://www.w3.org/TR/WGSL/#builtin-functions
_WGSL_CALLS = frozenset("""
    if for while switch return else case loop
    bool i32 u32 f32 f16 vec2 vec3 vec4 array atomic ptr sampler sampler_comparison
    vec2f vec3f vec4f vec2h vec3h vec4h vec2i vec3i vec4i vec2u vec3u vec4u bitcast all any select arrayLength
    abs acos acosh asin asinh atan atanh atan2 ceil clamp cos cosh countLeadingZeros countOneBits countTrailingZeros
    cross degrees determinant distance dot dot4U8Packed dot4I8Packed exp exp2 extractBits faceForward firstLeadingBit
    firstTrailingBit floor fma fract frexp insertBits inverseSqrt ldexp length log log2 max min mix modf normalize pow
    quantizeToF16 radians reflect refract reverseBits round saturate sign sin sinh smoothstep sqrt step tan tanh
    transpose trunc dpdx dpdxCoarse dpdxFine dpdy dpdyCoarse dpdyFine fwidth fwidthCoarse fwidthFine
    pack4x8snorm pack4x8unorm pack4xI8 pack4xU8 pack4xI8Clamp pack4xU8Clamp pack2x16snorm pack2x16unorm pack2x16float
    unpack4x8snorm unpack4x8unorm unpack4xI8 unpack4xU8 unpack2x16snorm unpack2x16unorm unpack2x16float
    storageBarrier textureBarrier workgroupBarrier workgroupUniformLoad quadBroadcast quadSwapDiagonal quadSwapX quadSwapY
""".split())
_WGSL_CALL_FAMILIES = re.compile(r"(mat[234]x[234][fh]?|texture[A-Z]\w*|atomic[A-Z]\w*|subgroup[A-Z]\w*)$")
_OUTPUTS = ("app.wasm", "flint_app.js")


class BuildError(Exception):
    pass


def _report_tool(mojo: str, env: dict | None) -> Path:
    """Builds the native shader compiler once, and again when its sources change."""
    source = ROOT / "tools/mojo_wgsl_report_tool.mojo"
    binary = ROOT / "build/flint-wgsl-report"
    newest = max(p.stat().st_mtime for p in [source, *(ROOT / "src/flint/render").glob("*.mojo")])
    if not binary.is_file() or binary.stat().st_mtime < newest:
        binary.parent.mkdir(parents=True, exist_ok=True)
        print("[flint web] Building the shader compiler (first time or after a Flint change)")
        fresh = binary.with_name(f"{binary.name}.{os.getpid()}")
        subprocess.run([mojo, "build", str(source), "-I", str(ROOT / "src"), "-O3", "--fp-mode", "contract=off",
                        "-o", str(fresh)], env=env, check=True)
        os.replace(fresh, binary)
    return binary


def unknown_calls(wgsl: str) -> list[str]:
    """Functions that the WGSL calls and nobody defines, such as misspelled names."""
    code = re.sub(r"//[^\n]*|/\*.*?\*/|@\w+\s*(?:\([^)]*\))?|\benable\b[^;]*;", " ", wgsl, flags=re.S)
    known = set(re.findall(r"\b(?:fn|struct|alias)\s+(\w+)", code))
    calls = dict.fromkeys(re.findall(r"\b([A-Za-z_]\w*)\s*\(", code))
    return [c for c in calls if c not in known and c not in _WGSL_CALLS and not _WGSL_CALL_FAMILIES.match(c)]


def _line_of_call(source: str, name: str) -> str:
    for number, line in enumerate(source.splitlines(), 1):
        if re.search(rf"\b{name}\s*\(", line.split("#")[0]):
            return f"Line {number}: "
    return ""


def compile_shader(tool: Path, path: Path, level: int, env: dict | None = None) -> dict:
    run = subprocess.run([str(tool), str(path), str(level)], env=env, capture_output=True, text=True, check=False)
    if run.returncode != 0:
        raise BuildError(f"{path}: the shader compiler stopped: {run.stderr.strip()[-400:]}")
    report = json.loads(run.stdout)
    if not report["ok"]:
        raise BuildError("\n".join(f"{path}: {e}" for e in report["errors"] or ["no shader entry point"]))
    unknown = unknown_calls(report["wgsl"])
    if unknown:
        source = path.read_text(encoding="utf-8")
        raise BuildError("\n".join(f"{path}: {_line_of_call(source, name)}no function is named {name}" for name in unknown))
    entries = {}
    for entry in report["entries"]:
        stage, name = entry.split(":")
        entries.setdefault(stage, name)
    uniforms = {
        b["name"]: {"group": b["group"], "binding": b["binding"], "size": -(-b["struct_size_bytes"] // 16) * 16,
                    "fields": {f["name"]: [f["type"], f["offset"]] for f in b["fields"]}}
        for b in report["layout"]["bindings"] if b["space"] == "uniform"
    }
    bindings = {b["name"]: [b["group"], b["binding"]] for b in report["layout"]["bindings"]}
    return {"wgsl": report["wgsl"], "entries": entries, "bindings": bindings, "uniforms": uniforms}


def find_exports(source: str) -> list[tuple[str, str, str]]:
    """Name, parameters and return type of each `@export` function with `abi("C")`."""
    return [(name, " ".join(params.split()), (result or "").strip()) for name, params, result in _EXPORT.findall(source)]


def connecting_code(exports, shaders: dict, has_app: bool) -> str:
    runtime = Path(__file__).with_name("flint_web_runtime.js").read_text(encoding="utf-8")
    functions = "\n".join(f"//   {name}({params})" + (f" -> {result}" if result else "") for name, params, result in exports)
    return (
        "// Generated by `flint web build`. Changes here are lost at the next build.\n"
        + (f"//\n// Functions of app.mojo, on the object that load() returns:\n{functions}\n" if exports else "")
        + f"\nexport const shaders = {json.dumps(shaders, indent=2, ensure_ascii=False)};\n\n"
        + (runtime if has_app else runtime[: runtime.index("// ── WASM")])
    )


def _copy_page(project: Path, out: Path) -> None:
    for path in sorted(project.rglob("*")):
        relative = path.relative_to(project)
        if (not path.is_file() or path.suffix == ".mojo" or out in path.parents
                or any(part.startswith(".") or part == "dist" for part in relative.parts)):
            continue
        if str(relative) in _OUTPUTS:
            raise BuildError(f"{path}: the build writes a file with this name, please rename yours")
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def build(project: Path, out: Path, *, mojo: str, env: dict | None = None, level: int = 3) -> None:
    project, out = project.resolve(), out.resolve()
    if not project.is_dir():
        raise BuildError(f"{project} is not a folder")
    if out == project or out in project.parents:
        raise BuildError("--out must be another folder than the project")
    app = project / "app.mojo"
    shader_files = sorted((project / "shaders").glob("*.mojo"))
    if not app.is_file() and not shader_files:
        raise BuildError(f"{project} has neither app.mojo nor shaders/*.mojo")

    shaders = {}
    if shader_files:
        tool = _report_tool(mojo, env)
        shaders = {path.stem: compile_shader(tool, path, level, env) for path in shader_files}
    out.mkdir(parents=True, exist_ok=True)
    exports = []
    if app.is_file():
        exports = find_exports(app.read_text(encoding="utf-8"))
        if not exports:
            raise BuildError(f'{app}: no function has @export("name") and abi("C")')
        with tempfile.TemporaryDirectory(prefix=".flint-web-", dir=out) as tmp:
            wasm = sketch_wasm.compile_library(mojo, app, Path(tmp) / "app.wasm", [e[0] for e in exports], host_math=True)
            os.chmod(wasm, 0o644)
            os.replace(wasm, out / "app.wasm")
    (out / "flint_app.js").write_text(connecting_code(exports, shaders, app.is_file()), encoding="utf-8")
    _copy_page(project, out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"[flint web] {out}: {len(exports)} WASM function(s), {len(shaders)} shader(s), {size / 1024:.0f} KiB")


def _stamp(project: Path, out: Path) -> dict:
    return {p: p.stat().st_mtime_ns for p in project.rglob("*") if p.is_file() and out not in p.parents}


def dev(project: Path, out: Path, port: int, **options) -> None:
    """Serves the build on this computer and rebuilds after each change."""
    class Handler(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *args):
            pass

    out.mkdir(parents=True, exist_ok=True)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(out)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[flint web] http://localhost:{server.server_address[1]} (Ctrl+C stops it; reload the page after a rebuild)")
    seen = None
    try:
        while True:
            now = _stamp(project.resolve(), out.resolve())
            if now != seen:
                seen = now
                try:
                    build(project, out, **options)
                except (BuildError, ValueError, subprocess.CalledProcessError) as error:
                    print(f"[flint web] Not rebuilt:\n{error}", file=sys.stderr)
            time.sleep(0.5)
    except KeyboardInterrupt:
        server.shutdown()


def main(argv=None, *, mojo: str | None = None, env: dict | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flint web", description="Build a Mojo web project: WASM, WGSL and connecting code.")
    parser.add_argument("action", choices=("build", "dev"), help="build once, or serve and rebuild after changes")
    parser.add_argument("project", type=Path, help="folder with app.mojo, shaders/*.mojo and index.html")
    parser.add_argument("--out", type=Path, help="output folder (default: <project>/dist)")
    parser.add_argument("--opt", type=int, choices=range(4), default=3, help="shader optimization level (default: 3)")
    parser.add_argument("--port", type=int, default=8000, help="port for dev (default: 8000)")
    args = parser.parse_args(argv)
    mojo = mojo or shutil.which("mojo")
    if not mojo:
        parser.error("mojo was not found")
    out = args.out or args.project / "dist"
    options = {"mojo": mojo, "env": env, "level": args.opt}
    try:
        if args.action == "dev":
            dev(args.project, out, args.port, **options)
        else:
            build(args.project, out, **options)
    except (BuildError, ValueError) as error:
        print(f"[flint web] {error}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        return error.returncode or 1  # the tool has printed its own message
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
