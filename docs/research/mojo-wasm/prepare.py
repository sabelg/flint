"""Build exhaustive scalar/SIMD controls and Flint's shipping kernel for browser comparison."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import flint_cli
import sketch_wasm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-dir", type=Path, help="Use previously exported scalar.wasm and simd.wasm as controls.")
    parser.add_argument("--candidate-wasm", type=Path, help="Verify this linked candidate against the controls.")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    mojo, _ = flint_cli._resolve_mojo_env()
    if not mojo:
        raise SystemExit("Install the pinned Mojo toolchain first")
    source = ROOT / "src/flint/wasm/pcg_runtime.mojo"
    with tempfile.TemporaryDirectory() as temp:
        control = Path(temp) / source.name
        text = source.read_text()
        for name in ("river_radius", "road_radius"):
            prefix = f"        var {name} = "
            lines = text.splitlines(keepends=True)
            assert sum(line.startswith(prefix) for line in lines)==1, "Update exhaustive reference"
            text = "".join(prefix+"steps\n" if line.startswith(prefix) else line for line in lines)
        control.write_text(text)
        for name, src, simd in (("scalar", control, False), ("simd", control, True), ("bounded", source, True)):
            dest = out / (name + ".wasm")
            if name == "bounded" and args.candidate_wasm:
                shutil.copyfile(args.candidate_wasm, dest)
            elif args.reference_dir and src == control:
                shutil.copyfile(args.reference_dir / dest.name, dest)
            else:
                sketch_wasm.compile_pcg_runtime(mojo, src, dest, simd128=simd, import_memory=True, link_arena=True)
    shutil.copyfile(ROOT / "tools/sketch_wasm_math.js", out / "sketch_wasm_math.js")
    shutil.copyfile(HERE / "benchmark.html", out / "index.html")


if __name__ == "__main__":
    main()
