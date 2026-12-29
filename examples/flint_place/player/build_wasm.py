#!/usr/bin/env python3
"""Compile `world.mojo` with `flint web build` -> `flint_place.wasm` and the code that loads it, `flint_app.js`.

    python3 build_wasm.py [--out ../PLACE/web/flint_place.wasm]
FLINT_ROOT names another checkout of Flint, FLINT_MOJO_BIN another compiler."""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("FLINT_ROOT") or HERE.parents[2])
sys.path.insert(0, str(ROOT / "tools"))
import flint_web  # noqa: E402


def find_mojo() -> str:
    local = ROOT / ".pixi/envs/default/bin/mojo"
    found = os.environ.get("FLINT_MOJO_BIN") or (str(local) if local.is_file() else shutil.which("mojo"))
    if not found:
        raise FileNotFoundError("Could not locate the `mojo` compiler")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "flint_place.wasm")
    out = parser.parse_args().out.resolve()
    with tempfile.TemporaryDirectory(prefix="flint-place-") as tmp:
        project, built = Path(tmp) / "place", Path(tmp) / "dist"
        project.mkdir()
        shutil.copy(HERE / "world.mojo", project / "app.mojo")
        flint_web.build(project, built, mojo=find_mojo())
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(built / "app.wasm", out)
        shutil.copy(built / "flint_app.js", HERE / "flint_app.js")
    print(f"{out} ({out.stat().st_size / 1024:.1f} KiB) and flint_app.js")


if __name__ == "__main__":
    main()
