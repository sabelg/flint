"""Build-only adapter to Flint's standard Mojo wasm32 lowering and linker."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import sketch_wasm

EXPORTS = ("unpack", "init", "event", "camera", "schedule", "tour")


def build():
    mojo = os.environ.get("FLINT_MOJO_BIN") or str(ROOT / ".pixi/envs/default/bin/mojo")
    if not Path(mojo).is_file():
        mojo = shutil.which("mojo") or "mojo"
    target = ROOT / "build/prisma/runtime.wasm"
    target.parent.mkdir(exist_ok=True, parents=True)
    source = ROOT / "examples/prisma/web/runtime.mojo"
    backend = sketch_wasm.create_wasm_backend(mojo=mojo)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        directory = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, directory, source, "prisma", EXPORTS)
        imports = directory / "imports"
        imports.write_text("sinf\ncosf\nexpf\nfmaf\nfminf\nfmaxf\nmemcpy\n")
        output = directory / "runtime.wasm"
        subprocess.run([*sketch_wasm.resolve_wasm_linker(mojo), "--no-entry", "--gc-sections",
                        "--export-memory", "--export=__heap_base", "--strip-debug", "--fatal-warnings",
                        f"--allow-undefined-file={imports}", *(f"--export={s}" for s in EXPORTS),
                        str(obj), "-o", str(output)], check=True)
        output.replace(target)


if __name__ == "__main__":
    build()
