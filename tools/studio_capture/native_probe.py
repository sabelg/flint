"""Capture an isolated native Studio preset at two requested viewport sizes."""

import json
import struct
import subprocess
import sys
from pathlib import Path


def frame(message):
    payload = json.dumps({"jsonrpc": "2.0", **message}).encode()
    return f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload


def call(key, name, **arguments):
    return frame(
        {
            "id": key,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )


def main(binary, folder):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "assets").mkdir()
    data = frame(
        {
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "capture-probe", "version": "1"},
            },
        }
    )
    data += frame({"method": "notifications/initialized"})
    data += call(
        2,
        "procedural.generate_asset",
        preset="material_orb",
        output_glb_path="assets/orb.glb",
        spawn_in_scene=True,
        position=[0, 2, 0],
    )
    for i, w in enumerate([1920, 3840]):
        data += call(
            i + 3,
            "render.capture_viewport",
            output_path=f"native-{w}.png",
            width=w,
            height=w * 9 // 16,
        )
    response = subprocess.run(
        [binary.resolve(), "--mcp-stdio"],
        input=data,
        cwd=folder,
        capture_output=True,
        timeout=120,
        check=True,
    )
    (folder / "response.txt").write_bytes(response.stdout)
    for w in [1920, 3840]:
        with (folder / f"native-{w}.png").open("rb") as png:
            assert png.read(8) == b"\x89PNG\r\n\x1a\n"
            png.seek(16)
            print("Requested", w, "received", struct.unpack(">II", png.read(8)))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
