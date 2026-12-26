"""Build direct Mojo objects and compare their worker and worklet output in both browsers."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from verify import verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import flint_cli


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compiler", type=Path, default=ROOT / "build/wasm32-sdk/mojo")
    args = parser.parse_args()
    site = args.output.resolve()
    site.mkdir(parents=True, exist_ok=True)
    pinned, _ = flint_cli._resolve_mojo_env()
    for variant, compiler in (("scalar", pinned), ("direct", args.compiler.resolve(strict=True))):
        cmd = [sys.executable, str(ROOT / "tools/sketch_wasm.py")]
        if variant == "direct":
            cmd.append("--direct-wasm32")
        subprocess.run([*cmd, "--unified-world-pcg", compiler, ROOT / "src/flint/wasm/world_runtime.mojo",
                        site / variant], check=True)
        audio = site / ("audio.wasm" if variant == "scalar" else "direct/audio.wasm")
        subprocess.run([*cmd, "--mode", "audio-worklet", compiler, ROOT / "src/flint/audio/wasm_worklet.mojo",
                        audio], check=True)
    for path in (ROOT / "tools/sketch_audio_worklet.js",
                 ROOT / "tests/e2e_creative_3d/common/wasm_exports_check.js"):
        shutil.copyfile(path, site / path.name)
    (site / "index.html").write_text("""<!doctype html><title>Flint direct wasm32 runtime parity</title>
<script src="scalar/unified.worker.js"></script><script src="sketch_audio_worklet.js"></script>
<script src="wasm_exports_check.js"></script>
<script>async function start() {
  return {browser:navigator.userAgent,physics:await compareSdkPhysics(),audio:await compareSdkAudio()};
}</script>""")
    verify(site)
    chrome, firefox = (json.loads((site / name).read_text()) for name in ("chrome.json", "firefox.json"))
    for key in ("audio", "physics"):
        if chrome[key] != firefox[key]:
            raise ValueError(f"Chrome and Firefox disagree on {key}: {chrome[key]} vs {firefox[key]}")


if __name__ == "__main__":
    main()
