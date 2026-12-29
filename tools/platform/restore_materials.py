"""Recover the author's GLB material definitions on the neutralized concept derivative."""

import argparse
import json
import struct
from pathlib import Path


def read(path):
    with path.open("rb") as stream:
        magic, version, length, size, kind = struct.unpack("<4s4I", stream.read(20))
        if (magic, version, kind) != (
            b"glTF",
            2,
            0x4E4F534A,
        ) or length != path.stat().st_size:
            raise ValueError("Invalid GLB source")
        return json.loads(stream.read(size)), stream.read()


def restore(original, neutral, output):
    source, _ = read(original)
    doc, binary = read(neutral)
    if source.get("textures") != doc.get("textures") or len(source["materials"]) != len(
        doc["materials"]
    ):
        raise ValueError("Neutral derivative uses different texture indices")
    for before, after in zip(source["materials"], doc["materials"], strict=True):
        if before.get("name") != after.get("name"):
            raise ValueError("Material identity mismatch")
        if before.get("name", "").startswith("Paint ") and "normalTexture" in before:
            after["normalTexture"] = before["normalTexture"]
        if before.get("name") == "Glass":
            after.clear()
            after.update(before)
    meta = json.dumps(doc, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    with output.open("xb") as stream:
        stream.write(
            struct.pack(
                "<4s4I", b"glTF", 2, 20 + len(meta) + len(binary), len(meta), 0x4E4F534A
            )
        )
        stream.write(meta)
        stream.write(binary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "neutral", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    restore(args.original, args.neutral, args.output)
