"""Attach photographs from a later capture to one existing entity.

The entity keeps its UUID, code and position; its version number goes up by
one and the new photographs are recorded as manual observations. No other
entity changes, and nothing is reconstructed again here: a later refinement
job reads these observations.

Usage: associate.py <scene.db> <entity code or uuid> <session id> <device> <date> <photo>...
"""

import hashlib
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from model import Scene  # noqa: E402


def main():
    db, ident, session, device, date, *files = sys.argv[1:]
    if not files:
        raise SystemExit("Give at least one photograph")
    scene = Scene(db)
    entity = scene.entity(ident)
    folders = {str(Path(f).resolve().parent) for f in files}
    if len(folders) != 1:
        raise SystemExit("Photographs of one session must sit in one folder")
    scene.add_session(session, device, date, folders.pop(), "", f"attached to {entity['code']}")
    rows = []
    for f in files:
        path = Path(f)
        with Image.open(path) as im:
            width, height = im.size
        rows.append((path.name, hashlib.sha256(path.read_bytes()).hexdigest(), width, height))
    version = scene.attach_photos(entity["uuid"], session, rows, reason=f"{len(rows)} photograph(s) from {session}")
    print(f"{entity['code']} ({entity['uuid']}) is now at version {version} with {len(rows)} new photograph(s); other entities unchanged")
    scene.close()


if __name__ == "__main__":
    main()
