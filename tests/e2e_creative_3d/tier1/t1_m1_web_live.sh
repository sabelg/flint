#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_live
cd "$TMPD"
cat > interactive.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D


def interact(mut stage: Stage3D, dt: Float32):
    if stage.pointer_clicked() and stage.pointer_x() > 75 and stage.pointer_y() < 50:
        stage.set_background(Vec3(1, 0, 0))
    if stage.key_pressed(66):
        stage.set_background(Vec3(0, 0, 1))


def main():
    var stage = Stage3D("Input proof", width=160, height=96, mood="overcast_studio")
    stage.set_background(Vec3(0, 1, 0))
    _ = stage.add(box(0.5, 0.5, 0.5), mat_pbr(Vec3(0.5, 0.5, 0.5)))
    stage.set_camera(Vec3(0, 0, 4), Vec3())
    stage.on_frame(interact)
    stage.run()
MOJO
python3 - "$ROOT" <<'PY'
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import zlib

command = ["bash", f"{sys.argv[1]}/tools/flint.sh", "sketch", "interactive.mojo", "--web-live"]
with open("host.log", "w") as log:
    host = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
try:
    deadline = time.monotonic() + 600
    while not (match := re.search(r"Live browser at (http://127\.0\.0\.1:\d+)/", Path("host.log").read_text())):
        if host.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError(Path("host.log").read_text())
        time.sleep(0.25)
    origin = match[1]
    assert b"getContext" in urlopen(origin, timeout=10).read()

    def frame(events=(), source=origin):
        payload = b"".join(struct.pack("<iii", *event) for event in events)
        request = Request(origin + "/frame", data=payload, headers={
            "Origin": source, "Content-Type": "application/octet-stream",
        })
        with urlopen(request, timeout=60) as response:
            raw = zlib.decompress(response.read())
        assert struct.unpack_from("<ii", raw) == (160, 96) and len(raw) == 8 + 160 * 96 * 4
        b, g, r = raw[8 + (10 * 160 + 10) * 4:][:3]
        return [r, g, b]

    def dominant(index, events=()):
        pixel = frame(events)
        for _ in range(3):
            if pixel[index] > max(c for i,c in enumerate(pixel) if i != index) + 25:
                return
            pixel = frame()
        raise AssertionError((index, pixel, Path("host.log").read_text()))

    dominant(1)
    dominant(0, [(1, 100, 24), (2, 0, 1), (2, 0, 0)])
    dominant(2, [(3, 66, 1), (3, 66, 0)])
    source = Path("interactive.mojo")
    source.write_text(source.read_text().replace("set_background(Vec3(0, 1, 0))",
                                                  "set_background(Vec3(1, 1, 0))"))
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        red, green, blue = frame()
        if min(red, green) > blue + 45:
            break
        time.sleep(0.15)
    else:
        raise AssertionError("the open browser did not receive the rebuilt yellow scene")
    try:
        frame(source="http://other.invalid")
    except HTTPError as exc:
        assert exc.code == 403
    else:
        raise AssertionError("foreign page sent input to the sketch")
finally:
    if host.poll() is None:
        os.killpg(host.pid, signal.SIGTERM)
    host.wait(timeout=10)
PY
record_case_pass browser_input_and_hot_reload_drive_native_frames
print_creative_summary
