"""Validate a complete Brush binary PLY before staging it for recovery."""

import stat
from pathlib import Path


def vertex_count(path: Path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 128 << 20:
        return 0
    with path.open("rb") as stream:
        header, sep, _ = stream.read(8192).partition(b"end_header\n")
    if not sep or not header.startswith(b"ply\nformat binary_little_endian 1.0\n"):
        return 0
    lines = header.splitlines()
    elements = [v.split() for v in lines if v.startswith(b"element ")]
    if (
        len(elements) != 1
        or elements[0][:2] != [b"element", b"vertex"]
        or not elements[0][-1].isdigit()
    ):
        return 0
    fields = [line.split() for line in lines if line.startswith(b"property ")]
    if not fields or any(len(f) != 3 or f[1] != b"float" for f in fields):
        return 0
    names = {f[2] for f in fields}
    if not {b"x", b"y", b"z", b"f_dc_0", b"rot_0", b"scale_0", b"opacity"} <= names:
        return 0
    count = int(elements[0][-1])
    return (
        count if info.st_size == len(header) + len(sep) + count * len(fields) * 4 else 0
    )
