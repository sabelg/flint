"""Restore the verified gallery scene into an existing project's private asset store."""

import argparse
import hashlib
import json
import mimetypes
import subprocess
import tempfile
import time
from pathlib import Path

from . import store

REVISION = "54601db581cae91a108ccfc6faf4686876b16c9c"
DIRECTORY = "yokohama-bay/plateau/"
PROFILE = "plateau-twilight-v1"


def restore(project):
    repo = Path(__file__).resolve().parents[2]
    entries = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", REVISION, DIRECTORY],
        cwd=repo,
        text=True,
    ).splitlines()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name in entries:
            target = root / Path(name).name
            with target.open("wb") as output:
                subprocess.run(
                    ["git", "show", f"{REVISION}:{name}"],
                    cwd=repo,
                    stdout=output,
                    check=True,
                )
        m = json.loads((root / "manifest.json").read_text())
        names = {"manifest.json", m["sky"], m["heroBin"], m["heroBrickTex"]}
        for chunk in m["chunks"]:
            names.add(chunk["bin"])
            if chunk["tex"]:
                names.add(chunk["tex"])
        spec = {
            "operation": "reference_scene",
            "profile": PROFILE,
            "revision": REVISION,
        }
        fingerprint = hashlib.sha256(
            json.dumps(spec, sort_keys=True).encode()
        ).hexdigest()
        with store.db(True) as conn:
            if not conn.execute(
                "SELECT 1 FROM projects WHERE id=?", (project,)
            ).fetchone():
                raise ValueError("Unknown project")
            existing = conn.execute(
                "SELECT id FROM jobs WHERE project=? AND fingerprint=?",
                (project, fingerprint),
            ).fetchone()
            if existing:
                return existing["id"]
            files = {}
            for name in sorted(names):
                media = mimetypes.guess_type(name)[0] or "application/octet-stream"
                files[name] = store.register(conn, project, root / name, name, media)
            key = store.digest((project + fingerprint).encode())[:32]
            result = {
                "version": 1,
                "scene_profile": PROFILE,
                "files": files,
                "metrics": {
                    "representation": "Yokohama · Real PLATEAU LOD3",
                    "triangles": m["totalTris"],
                    "chunks": len(m["chunks"]),
                    "attribution": m["attribution"],
                    "source_revision": REVISION,
                },
            }
            conn.execute(
                "INSERT INTO jobs(id,project,fingerprint,spec,state,stage,created,result,attempts) VALUES(?,?,?,?,'done','restored',?,?,1)",
                (
                    key,
                    project,
                    fingerprint,
                    json.dumps(spec),
                    time.time(),
                    json.dumps(result),
                ),
            )
            return key


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("project")
    print(restore(args.parse_args().project))
