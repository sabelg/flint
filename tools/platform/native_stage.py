"""Restore vetted Flint Stage3D browser captures with their original runtime and textures."""

import argparse
import base64
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path

from . import store

# Only these reviewed, operator-installed builds can become an executable scene.
ARCHIVES = {
    "hilux-2005": (
        "8ef7e4e4dc41f224c62ffecd69bd441ff747b0b7a37976c1337e8b173bd18530",
        "Toyota Hilux HL3 Double Cab · 2005",
        "Flint, estudio técnico procedural de la séptima generación, variante UK 2.5 D-4D 4WD. Apache 2.0.",
    ),
    "fern-exchange": (
        "ccb49f917d31e90a7d0bdd09fc4e2a91c4a4d73b3c0f0d8a9a48e82fc56b7f47",
        "Fern Exchange · invernadero urbano",
        "Flint, entorno arquitectónico diseñado. Galería histórica local.",
    ),
}


def install(project, archive, folder):
    expected, title, source = ARCHIVES[archive]
    page = (folder / (archive + ".html")).read_bytes()
    if hashlib.sha256(page).hexdigest() != expected:
        raise ValueError("Unexpected Stage3D build digest")
    html = page.decode()

    def inline(match):
        filename = match[1]
        data = (folder / (archive + ".assets") / (filename + ".deflate")).read_bytes()
        # The historical bundle hashes the compressed or uncompressed payload.
        import zlib

        if filename not in {
            hashlib.sha256(data).hexdigest(),
            hashlib.sha256(zlib.decompress(data)).hexdigest(),
        }:
            raise ValueError("Unexpected refinement digest")
        return (
            '"data:application/octet-stream;base64,'
            + base64.b64encode(data).decode()
            + '"'
        )

    html = re.sub(
        '"' + re.escape(archive) + r'\.assets/([0-9a-f]{64})\.deflate"', inline, html
    )
    ready = "viewerReady = true; publishViewer();"
    if ready not in html:
        raise ValueError("Unsupported Stage3D runtime")
    # The parent passes only validated camera controls into the opaque frame.
    bridge = """
    parent.postMessage({type:"stage-ready"}, "*");
    window.addEventListener("message",e=>{
      if(e.source!==parent)return;
      const {command,value}=e.data||{};
      if(command==="frame")reset();
      if(command==="orbit"&&Number.isFinite(value))orbit(value*Math.PI/180,0);
      if(command==="zoom"&&Number.isFinite(value)&&value>0)zoom(value);
    });
    """
    html = html.replace(ready, ready + bridge, 1)
    policy = """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; connect-src data: blob:; media-src data: blob:; worker-src blob:; form-action 'none'; base-uri 'none'">"""
    html = re.sub(
        r"(<head\b[^>]*>)", lambda m: m[1] + policy, html, count=1, flags=re.IGNORECASE
    )
    if policy not in html:
        raise ValueError("Missing document head")
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "stage.bundle"
        file.write_text(html)
        fingerprint = store.digest(file.read_bytes())
        with store.db(True) as conn:
            if not conn.execute(
                "SELECT id FROM projects WHERE id=?", (project,)
            ).fetchone():
                raise ValueError("Unknown project")
            old = conn.execute(
                "SELECT id FROM jobs WHERE fingerprint=? AND project=?",
                (fingerprint, project),
            ).fetchone()
            if old:
                return old[0]
            asset = store.register(
                conn, project, file, file.name, "application/octet-stream"
            )
            result = {
                "version": 1,
                "scene_profile": "flint-stage-v1",
                "files": {file.name: asset},
                "metrics": {
                    "representation": title,
                    "source": source,
                    "archive_sha256": expected,
                },
            }
            key = store.uid()
            conn.execute(
                "INSERT INTO jobs(id,project,fingerprint,spec,state,stage,created,result,attempts) VALUES(?,?,?,?,'done','restored',?,?,1)",
                (
                    key,
                    project,
                    fingerprint,
                    json.dumps({"operation": "reference_scene", "archive": archive}),
                    time.time(),
                    json.dumps(result),
                ),
            )
            return key


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project")
    p.add_argument("archive", choices=ARCHIVES)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    print(install(a.project, a.archive, a.folder))
