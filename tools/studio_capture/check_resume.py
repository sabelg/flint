"""Resume a copied export checkpoint from a completed authorized flight in isolation."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def verify(source, root):
    work = root / source.name / "work"
    (work / "odm_dem").mkdir(parents=True)
    for name in ("prepared", "solved", "exported", "terrain.glb", "odm_dem/dtm.tif"):
        shutil.copyfile(source / "work" / name, work / name)
    flight = work.parent
    (flight / "state").write_text("Processing")
    (flight / "capture.lock").touch()
    env = dict(os.environ, FLINT_PROJECT=str(root), FLINT_FLIGHTS=str(root))
    # Simulate an SSH session ending immediately after job submission.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import jobs,sys; from pathlib import Path; p=Path(sys.argv[1]); assert jobs.state(p)=='Interrupted'; jobs.start(p)",
            str(flight),
        ],
        cwd=Path(__file__).resolve().parent,
        env=env,
        check=True,
    )
    for _ in range(120):
        if (flight / "state").read_text() != "Processing":
            break
        time.sleep(0.5)
    log = (flight / "build.log").read_text()
    assert (flight / "state").read_text() == "Ready", log
    assert "Solving cameras" not in log
    assert (work / "contours.geojson").read_bytes() == (
        source / "work/contours.geojson"
    ).read_bytes()
    assert (root / "assets" / (source.name + ".glb")).read_bytes() == (
        source / "work/terrain.glb"
    ).read_bytes()
    print("Detached checkpoint recovery matched the published geometry and contours")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        verify(Path(sys.argv[1]).resolve(), Path(temp))
