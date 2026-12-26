"""Private capture inbox and bounded, replayable media transfers."""

import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path

INBOX = Path.home() / "FlintCaptureInbox"
IMAGES = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
VIDEOS = {".mp4", ".mov", ".m4v", ".mkv"}
MEDIA = IMAGES | VIDEOS | {".srt", ".gpx"}
CHUNK = 8 * 1024**2
RESERVE = 5 * 1024**3


def supported(name):
    return (
        name in ("gcp_list.txt", "camera.json")
        or bool(re.fullmatch(r"[\w][\w .()-]{0,165}\.[a-zA-Z0-9]+", name))
        and Path(name).suffix.lower() in MEDIA
        and len(name.encode()) <= 255
    )


def datasets():
    if not INBOX.is_dir() or INBOX.is_symlink():
        return {}
    return {
        p.name: p
        for p in INBOX.iterdir()
        if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")
    }


def digest(path, offset=0, length=None):
    h = hashlib.sha256()
    with path.open("rb") as src:
        src.seek(offset)
        while length is None or length > 0:
            block = src.read(min(length, 524288) if length is not None else 524288)
            if not block:
                break
            h.update(block)
            if length is not None:
                length -= len(block)
    return h.hexdigest()


def import_folder(source, folder):
    """Copy from a server-selected root. Repeating after interruption is safe."""
    target = folder / "images"
    skipped = copied = duplicate = 0
    known = {}
    paths = []
    for directory, dirs, files in os.walk(source, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__MACOSX")
        for name in sorted(files):
            p = Path(directory) / name
            if not supported(name) or p.is_symlink() or not p.is_file():
                skipped += 1
                continue
            paths.append(p)
    if not paths:
        raise ValueError("No supported media in this folder.")
    for p in target.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGES | VIDEOS:
            known[digest(p)] = p.name
    for p in paths:
        if not p.resolve().is_relative_to(source) or p.is_symlink():
            raise ValueError("The import folder changed. Check its contents.")
        dest = target / p.name
        photo = p.suffix.lower() in IMAGES | VIDEOS
        fingerprint = digest(p)
        if dest.exists():
            if digest(dest) != fingerprint:
                raise ValueError(
                    f"Different files named {p.name}. Use unique names to keep camera and telemetry links."
                )
            duplicate += 1
            continue
        if photo and fingerprint in known:
            duplicate += 1
            continue
        if p.stat().st_size + RESERVE > shutil.disk_usage(folder).free:
            raise ValueError("Insufficient free disk space. Existing files are safe.")
        with tempfile.NamedTemporaryFile(dir=folder) as temp:
            with p.open("rb") as src:
                shutil.copyfileobj(src, temp, 524288)
            temp.flush()
            os.fsync(temp.fileno())
            if digest(Path(temp.name)) != fingerprint:
                raise ValueError(f"{p.name} changed during import.")
            os.link(temp.name, dest)
        if photo:
            known[fingerprint] = p.name
        copied += 1
    return f"{copied} added · {duplicate} identical · {skipped} system or unsupported"


async def receive(stream, path, offset, size, expected):
    """Never advance the committed offset on a disconnect or failed hash."""
    h = hashlib.sha256()
    with path.open("r+b" if path.exists() else "xb") as dst:
        dst.seek(offset)
        try:
            async for part in stream.iter_chunked(262144):
                if dst.tell() + len(part) > offset + size:
                    raise ValueError("Excess chunk data.")
                h.update(part)
                dst.write(part)
            if dst.tell() != offset + size or h.hexdigest() != expected:
                raise ValueError("Chunk failed verification. Select the file again.")
            dst.flush()
            os.fsync(dst.fileno())
        except BaseException:
            dst.truncate(offset)
            raise
