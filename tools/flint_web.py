"""`flint web build <project>`: one Mojo web project in, a folder for any static web host out.
`flint web run <project> ...` runs functions of app.mojo on this computer instead, through Flint's JIT.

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
# Names that WGSL keeps for itself: https://www.w3.org/TR/WGSL/#keyword-summary and #reserved-words
_WGSL_RESERVED = frozenset("""
    alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let
    loop override requires return struct switch true var while
    NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become cast catch class
    co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast consteval
    constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit export
    extends extern external fallthrough filter final finally friend from fxgroup get goto groupshared highp impl
    implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut
    mutable namespace new nil noexcept noinline nointerpolation non_coherent noncoherent noperspective null nullptr of
    operator package packoffset pass patch pixelfragment precise precision premerge priv protected pub public readonly
    ref regardless register reinterpret_cast require resource restrict self set shared sizeof smooth snorm static
    static_assert static_cast std subroutine super target template this thread_local throw trait try type typedef typeid
    typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with writeonly yield
""".split())
_WGSL_CALL_FAMILIES = re.compile(r"(mat[234]x[234][fh]?|texture[A-Z]\w*|atomic[A-Z]\w*|subgroup[A-Z]\w*)$")
_OUTPUTS = ("app.wasm", "flint_app.js")


class BuildError(Exception):
    pass


def _native_tool(mojo: str, env: dict | None, source: str, name: str, folders, *flags) -> Path:
    """Builds one of the native helpers once, and again when its sources change."""
    path = ROOT / "tools" / source
    binary = ROOT / "build" / name
    newest = max(p.stat().st_mtime for p in [path, *(m for f in folders for m in (ROOT / "src/flint" / f).glob("*.mojo"))])
    if not binary.is_file() or binary.stat().st_mtime < newest:
        binary.parent.mkdir(parents=True, exist_ok=True)
        print(f"[flint web] Building {name} (first time or after a Flint change)")
        fresh = binary.with_name(f"{binary.name}.{os.getpid()}")
        subprocess.run([mojo, "build", str(path), "-I", str(ROOT / "src"), "-O3", *flags, "-o", str(fresh)],
                       env=env, check=True)
        os.replace(fresh, binary)
    return binary


def _report_tool(mojo: str, env: dict | None) -> Path:
    return _native_tool(mojo, env, "mojo_wgsl_report_tool.mojo", "flint-wgsl-report", ["render"], "--fp-mode", "contract=off")


def _run_tool(mojo: str, env: dict | None) -> Path:
    return _native_tool(mojo, env, "wasm_run_tool.mojo", "flint-wasm-run", ["wasm_jit", "app", "core"],
                        "-D", "FLINT_OWN_WASM=1")


def unknown_calls(wgsl: str) -> list[str]:
    """Functions that the WGSL calls and nobody defines, such as misspelled names."""
    code = re.sub(r"//[^\n]*|/\*.*?\*/|@\w+\s*(?:\([^)]*\))?|\benable\b[^;]*;", " ", wgsl, flags=re.S)
    known = set(re.findall(r"\b(?:fn|struct|alias)\s+(\w+)", code))
    calls = dict.fromkeys(re.findall(r"\b([A-Za-z_]\w*)\s*\(", code))
    return [c for c in calls if c not in known and c not in _WGSL_CALLS and not _WGSL_CALL_FAMILIES.match(c)]


def reserved_names(wgsl: str) -> list[str]:
    """Names in the WGSL that browsers refuse, such as a variable called `smooth`."""
    code = re.sub(r"//[^\n]*|/\*.*?\*/|@\w+\s*(?:\([^)]*\))?", " ", wgsl, flags=re.S)
    names = re.findall(r"\b(?:let|const|override|fn|struct|alias)\s+(\w+)|\bvar\s*(?:<[^>]*>)?\s*(\w+)|\b(\w+)\s*:", code)
    return [n for n in dict.fromkeys(a or b or c for a, b, c in names) if n in _WGSL_RESERVED - {"default"}]


def _line_of(source: str, pattern: str) -> str:
    for number, line in enumerate(source.splitlines(), 1):
        if re.search(pattern, line.split("#")[0]):
            return f"Line {number}: "
    return ""


def compile_shader(tool: Path, path: Path, level: int, env: dict | None = None) -> dict:
    run = subprocess.run([str(tool), str(path), str(level)], env=env, capture_output=True, text=True, check=False)
    if run.returncode != 0:
        raise BuildError(f"{path}: the shader compiler stopped: {run.stderr.strip()[-400:]}")
    report = json.loads(run.stdout)
    if not report["ok"]:
        raise BuildError("\n".join(f"{path}: {e}" for e in report["errors"] or ["no shader entry point"]))
    source = path.read_text(encoding="utf-8")
    faults = [_line_of(source, rf"\b{n}\s*\(") + f"no function is named {n}" for n in unknown_calls(report["wgsl"])]
    faults += [_line_of(source, rf"\b{n}\b") + f"browsers keep the name {n} for themselves, please choose another"
               for n in reserved_names(report["wgsl"])]
    if faults:
        raise BuildError("\n".join(f"{path}: {fault}" for fault in faults))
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
            wasm = sketch_wasm.compile_library(mojo, app, Path(tmp) / "app.wasm", [e[0] for e in exports], math="host")
            os.chmod(wasm, 0o644)
            os.replace(wasm, out / "app.wasm")
    (out / "flint_app.js").write_text(connecting_code(exports, shaders, app.is_file()), encoding="utf-8")
    _copy_page(project, out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"[flint web] {out}: {len(exports)} WASM function(s), {len(shaders)} shader(s), {size / 1024:.0f} KiB")


_SIZES = {"f32": 4, "i32": 4, "u32": 4, "u8": 1}


def parse_steps(lines) -> list[list[str]]:
    """Turns `p = f32(40)`, `move(p, 10, 0.5) * 100` and `show(p, 8)` into steps for the runner."""
    steps, kinds = [], {}
    for line in lines:
        match = re.fullmatch(r"\s*(?:(\w+)\s*=\s*)?(\w+)\s*\((.*)\)\s*(?:\*\s*(\d+)\s*)?", line)
        if not match:
            raise BuildError(f"cannot read the step: {line}")
        name, call, inside, repeat = match.groups()
        args = [a.strip() for a in inside.split(",")] if inside.strip() else []
        if "\t" in line or (name and call not in (*_SIZES, "file")):
            raise BuildError(f"only blocks such as f32(40) or file(data.bin) can get a name: {line}")
        if name:
            if len(args) != 1 or repeat or (call != "file" and not args[0].isdigit()):
                raise BuildError(f"a block needs one size or file: {line}")
            kinds[name] = "u8" if call == "file" else call
            steps.append(["file", name, args[0].strip("\"'")] if call == "file"
                         else ["alloc", name, str(int(args[0]) * _SIZES[call])])
        elif call == "show":
            if len(args) != 2 or args[0] not in kinds or not args[1].isdigit():
                raise BuildError(f"show needs a block and how many numbers: {line}")
            steps.append(["show", args[0], kinds[args[0]], args[1]])
        else:
            if repeat == "0":
                raise BuildError(f"repeat at least once: {line}")
            steps.append(["call", repeat or "1", call, *args])
    return steps


def run(project: Path, lines, *, mojo: str, env: dict | None = None) -> list[dict]:
    """Runs functions of app.mojo on this computer through Flint's WASM JIT, without a browser."""
    app = project / "app.mojo"
    if not app.is_file():
        raise BuildError(f"{project} has no app.mojo")
    exports = find_exports(app.read_text(encoding="utf-8"))
    if not exports:
        raise BuildError(f'{app}: no function has @export("name") and abi("C")')
    if not lines:
        print("Functions of app.mojo:")
        for name, params, result in exports:
            print(f"  {name}({params})" + (f" -> {result}" if result else ""))
        print('Example: flint web run <project> "p = f32(40)" "my_function(p, 10) * 100" "show(p, 8)"')
        return []
    steps = parse_steps(lines)
    tool = _run_tool(mojo, env)
    with tempfile.TemporaryDirectory(prefix="flint-web-run-") as tmp:
        # The JIT covers part of WASM's SIMD, so this build goes without.
        wasm = sketch_wasm.compile_library(mojo, app, Path(tmp) / "app.wasm", [e[0] for e in exports],
                                           simd128=False, math="linked")
        done = subprocess.run([str(tool), str(wasm), *("\t".join(s) for s in steps)], env=env,
                              capture_output=True, text=True, check=False)
    lines = done.stdout.splitlines()
    if done.returncode:
        failed = lines and lines[-1].startswith("error: ")
        raise BuildError(lines[-1][7:] if failed else f"the runner stopped with code {done.returncode}: {done.stderr[-400:]}")
    return [json.loads(line) for line in lines]


def _print_run(reports: list[dict]) -> None:
    for r in reports:
        if "load_ms" in r:
            rest = f", {r['interpreted']} interpreted" if r["interpreted"] else ""
            print(f"[flint web] JIT for {r['arch']}: {r['compiled']} functions compiled{rest}, ready in {r['load_ms']:.2f} ms")
        elif "show" in r:
            print(f"{r['show']}: " + ", ".join(f"{v:g}" for v in r["values"]))
        else:
            result = "" if r["result"] is None else f" = {r['result']}"
            times = f" (average of {r['repeat']})" if r["repeat"] > 1 else ""
            print(f"{r['call']}{result}: {r['ms']:.4f} ms{times}" + ("" if r["native"] else ", interpreted"))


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
    parser.add_argument("action", choices=("build", "dev", "run"),
                        help="build once, serve and rebuild after changes, or run functions of app.mojo without a browser")
    parser.add_argument("project", type=Path, help="folder with app.mojo, shaders/*.mojo and index.html")
    parser.add_argument("steps", nargs="*", metavar="step",
                        help='for run: "p = f32(40)", "p = file(data.bin)", "my_function(p, 10) * 100" or "show(p, 8)"')
    parser.add_argument("--out", type=Path, help="output folder (default: <project>/dist)")
    parser.add_argument("--opt", type=int, choices=range(4), default=3, help="shader optimization level (default: 3)")
    parser.add_argument("--port", type=int, default=8000, help="port for dev (default: 8000)")
    args = parser.parse_args(argv)
    if args.steps and args.action != "run":
        parser.error("only run takes steps")
    mojo = mojo or shutil.which("mojo")
    if not mojo:
        parser.error("mojo was not found")
    out = args.out or args.project / "dist"
    options = {"mojo": mojo, "env": env, "level": args.opt}
    try:
        if args.action == "dev":
            dev(args.project, out, args.port, **options)
        elif args.action == "run":
            _print_run(run(args.project, args.steps, mojo=mojo, env=env))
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
