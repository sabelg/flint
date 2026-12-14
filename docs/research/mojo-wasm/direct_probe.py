"""Emit a Mojo wasm32 object, link it without libc, and execute its ABI checks in both browsers."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from sketch_wasm import resolve_wasm_linker
from verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Modular checkout with WebAssembly added to LLVM extra_targets")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    upstream = args.upstream.resolve()
    command = [str(upstream/"bazelw"), "run", "//Mojo:mojo", "--", "build", str(HERE/"direct_probe.mojo"),
               "--target-triple", "wasm32-unknown-unknown", "--target-cpu", "generic", "--target-features", "+bulk-memory", "-O3", "--fp-mode", "contract=off"]
    for mode, filename in (("llvm","probe.ll"), ("object","probe.o")):
        subprocess.run([*command, "--emit", mode, "-o", str(out/filename)], cwd=upstream, check=True)
    ir = (out/"probe.ll").read_text()
    if 'target triple = "wasm32-unknown-unknown"' not in ir or "p:32:32" not in ir:
        raise ValueError("Expected wasm32 triple and data layout")
    if not (out/"probe.o").read_bytes().startswith(b"\0asm\1\0\0\0"):
        raise ValueError("Expected a relocatable Wasm object")
    linker = resolve_wasm_linker(ROOT/".pixi/envs/default/bin/mojo")
    exports = ["scale","pointer_size","packet_size","packet_alignment","items_offset","update_packet","checked_item","__heap_base"]
    subprocess.run([*linker,"--no-entry","--export-memory","--fatal-warnings",*["--export="+s for s in exports],
                    str(out/"probe.o"),"-o",str(out/"probe.wasm")],check=True)
    shutil.copyfile(HERE/"direct_probe.html",out/"index.html")
    verify(out)


if __name__ == "__main__":
    main()
