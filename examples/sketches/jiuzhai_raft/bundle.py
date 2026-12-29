"""Build a single offline review file with the camera tracks and editable GLBs."""
import base64
import gzip
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
shots = json.loads((root/"shots.json").read_text())
tracks = json.loads((root/"tracks.json").read_text())
shots.append(dict(id="craft", title="Orbit raft", fov=.78, aspect=1.82, pivot=3.0, depthLimit=20))
embeds = []
for shot in shots:
    key = shot["id"]
    shot["track"] = tracks.get(key,[])
    data = gzip.compress((root/(key+".glb")).read_bytes(), compresslevel=5, mtime=0)
    encoded = base64.b64encode(data).decode("ascii")
    embeds.append(f'<script type="application/octet-stream" id="glb-{key}">{encoded}</script>')
html = (root/"viewer.html").read_text().replace("__CATALOG__",json.dumps(shots,separators=(",",":")))
Path(sys.argv[1]).write_text(html.replace("<!--PACKED-->", "\n".join(embeds)))
