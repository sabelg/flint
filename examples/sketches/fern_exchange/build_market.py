"""Bake the market's native plate and its two dressed references and clean plate."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
SCENE = ROOT / "examples/art_gallery/fern-stall"
sys.path.insert(0, str(ROOT / "tools"))
from picture_world_capture import capture


def main():
    subprocess.run(["bash", "tools/flint.sh", "sketch", "examples/sketches/fern_exchange/market_plate.mojo",
                    "--web", "--out", str(SCENE / "market-plate.html")], cwd=ROOT, check=True)
    script = """
        import fs from 'node:fs';
        import {marketProject} from './market.js';
        console.log(JSON.stringify(marketProject(JSON.parse(fs.readFileSync('project.json')))));
    """
    manifest = json.loads(subprocess.check_output(
        ["node", "--experimental-default-type=module", "--input-type=module", "-e", script], cwd=SCENE))
    ref = manifest["reference"]
    for dest, dressed, aisle in [(ref["image"], True, False), (ref["aisle"]["image"], True, True),
                                (ref["cleanPlate"], False, False)]:
        capture(SCENE, manifest, SCENE / dest, dressed, aisle)


if __name__ == "__main__":
    main()
