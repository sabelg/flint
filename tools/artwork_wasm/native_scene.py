"""Package captured draw bounds as independently runnable Wasm visibility passes."""
import argparse
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sketch_wasm import _runtime_object, create_wasm_backend, direct_sdk_compiler, resolve_wasm_linker
from sketch_wasm_abi import Reader, leb, section


def sections(wasm):
    reader = Reader(wasm)
    if reader.take(8) != b"\0asm\1\0\0\0":
        raise ValueError("Invalid template header")
    while reader.pos < len(wasm):
        kind = reader.byte()
        yield kind, bytes(reader.take(reader.uint()))


def build_template(path, source="scene_visibility.mojo", export="visible_count"):
    mojo = direct_sdk_compiler()
    if mojo is None:
        raise RuntimeError("Install Flint's direct wasm32 SDK first")
    with tempfile.TemporaryDirectory() as tmp:
        obj = _runtime_object(mojo, create_wasm_backend(mojo, target="direct"), Path(tmp),
                              HERE / source, "artwork", [export])
        subprocess.run([*resolve_wasm_linker(mojo), "--no-entry", "--strip-all", f"--export={export}",
                        "-z", "stack-size=0", str(obj), "-o", str(path)], check=True)


def pack(template, planes, rows):
    if len(planes) != 24 or any(len(row) != 19 for row in rows):
        raise ValueError("Unexpected camera or draw record")
    data = struct.pack("<I4x24d", len(rows), *planes)
    data += b"".join(struct.pack("<19d", *row) for row in rows)
    return pack_segment(template, data)


def pack_segment(template, data):
    pages = max(1, math.ceil((4096 + len(data)) / 65536))
    module = bytearray(template[:8])
    for kind, body in sections(template):
        if kind in (11, 12):
            raise ValueError("The freestanding template must have no data segments")
        if kind == 5:
            body = b"\x01\x00" + leb(pages)
        module.extend(section(kind, body))
    # One active data segment at byte 4096. The module has no stack or heap allocations.
    module.extend(section(11, b"\x01\x00\x41\x80\x20\x0b" + leb(len(data)) + data))
    return module


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    build_template(cli.parse_args().output)
