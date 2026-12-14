"""Losslessly repack a trusted single-buffer GLB and optimize embedded PNGs."""

import argparse
import io
import json
import struct
from pathlib import Path

from PIL import Image


def compact(source, target):
    with source.open("rb") as f:
        magic, version, length, n, kind = struct.unpack("<4s4I", f.read(20))
        if (magic, version, length, kind) != (
            b"glTF",
            2,
            source.stat().st_size,
            0x4E4F534A,
        ):
            raise ValueError("Invalid GLB")
        doc = json.loads(f.read(n))
        size, typ = struct.unpack("<II", f.read(8))
        data = f.read(size)
    if len(doc["buffers"]) != 1 or typ != 0x004E4942:
        raise ValueError("Only single-buffer GLB supported")
    pngs = {
        i["bufferView"]
        for i in doc.get("images", [])
        if i.get("mimeType") == "image/png"
    }
    pack = bytearray()
    for index, v in enumerate(doc["bufferViews"]):
        begin = v.get("byteOffset", 0)
        content = data[begin : begin + v["byteLength"]]
        if index in pngs:
            buf = io.BytesIO()
            with Image.open(io.BytesIO(content)) as im:
                im.save(buf, format="PNG", compress_level=6)
            if buf.tell() < len(content):
                content = buf.getvalue()
        pack += b"\0" * (-len(pack) % 4)
        v["byteOffset"] = len(pack)
        v["byteLength"] = len(content)
        pack.extend(content)
    doc["buffers"][0]["byteLength"] = len(pack)
    pack += b"\0" * (-len(pack) % 4)
    meta = json.dumps(doc, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    with target.open("xb") as f:
        f.write(
            struct.pack(
                "<4s4I", b"glTF", 2, 28 + len(meta) + len(pack), len(meta), 0x4E4F534A
            )
        )
        f.write(meta)
        f.write(struct.pack("<II", len(pack), typ))
        f.write(pack)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    compact(args.source, args.output)
