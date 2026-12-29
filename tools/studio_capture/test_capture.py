"""Exercise interrupted transfers and lost worker leases without starting ODX."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jobs
from exercise import request


def verify(folder):
    lease = jobs.lock(folder / jobs.OWNER)
    with lease:
        jobs.publish(folder / "state", "Processing")
        assert jobs.state(folder) == "Processing"
    assert jobs.state(folder) == "Interrupted"
    jobs.publish(folder / "state", "Uploading")


def run(project):
    sys.argv[1:] = [str(project / "park.sock")]
    env = dict(os.environ, FLINT_PROJECT=str(project), FLINT_FLIGHTS=str(project))

    def launch():
        child = subprocess.Popen(
            [sys.executable, str(jobs.HERE / "bridge.py"), "/dev/null"], env=env
        )
        for _ in range(100):
            try:
                request("/flights")
                return child
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.05)
        child.terminate()
        child.wait()
        raise TimeoutError("Bridge failed to start")

    first = b"x" * (8 * 1024 * 1024)
    child = launch()
    try:
        key = request("/new", b"").decode()
        folder = project / key
        verify(folder)

        def url(offset, data):
            digest = hashlib.sha256(data).hexdigest()
            return f"/upload/{key}?name=clip.mov&offset={offset}&total={len(first) + 1}&digest={digest}"

        request(url(0, first), b"", 202)
        request(url(0, first), first)
        assert json.loads(request("/flights"))[0]["pending"]
        request("/build/" + key, b"", 409)
        child.terminate()
        child.wait(timeout=8)
        child = launch()
        request(url(0, first), b"")
        request(url(0, b"conflict"), b"", 409)
        request(url(len(first), b"y"), b"z", 400)
        request(url(len(first), b"y"), b"y")
        assert (folder / "images/clip.mov").read_bytes() == first + b"y"
        assert not json.loads(request("/flights"))[0]["pending"]
        print(
            "Verified stale lock recovery, partial upload, restart, integrity and publication"
        )
    finally:
        child.terminate()
        child.wait(timeout=8)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(Path(temp))
