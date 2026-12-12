"""Losslessly pack a Flint portable district, including its editable downloads."""
import base64
import gzip
import json
import os
from pathlib import Path
import re
import struct
import tempfile

EMBED = re.compile(r'(<script type="application/json" id="embedded">)(.*?)(</script>)', re.S)
FORMAT = "flint-city-gzip-v1"
# Original portable pages use this reader for both fetchOK and downloadable blobs.
LEGACY_READER = "const bytes=url=>Uint8Array.from(atob(embedded[url]),c=>c.charCodeAt(0));"
PACKED_READER = """const bytes = await (async archive => {
    if (archive.format !== "flint-city-gzip-v1") throw Error("Unknown district archive version.");
    if (typeof DecompressionStream !== "function") throw Error("This district needs browser gzip decompression.");
    const text = atob(archive.payload);
    const compressed = new Uint8Array(text.length);
    for (let i=0; i<text.length; i++) compressed[i] = text.charCodeAt(i);
    const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("gzip"));
    const data = new Uint8Array(await new Response(stream).arrayBuffer());
    if (data.length !== archive.length) throw Error("Incomplete district archive.");
    const entries = new Map(archive.files);
    return url => {
      const ranges = entries.get(url);
      if (!ranges) throw Error("Missing district asset "+url);
      const chunks = ranges.map(([start,size]) => {
        if (!Number.isSafeInteger(start) || !Number.isSafeInteger(size) ||
            start < 0 || size < 0 || start + size > data.length) throw Error("Invalid district asset range.");
        return data.subarray(start,start+size);
      });
      if (chunks.length === 1) return chunks[0];
      const file = new Uint8Array(chunks.reduce((n,c) => n + c.length, 0));
      let offset = 0;
      for (const chunk of chunks) { file.set(chunk,offset); offset += chunk.length; }
      return file;
    };
  })(embedded);"""


def serialize(value):
    # Paths are embedded in a script element, which HTML parses before JSON.
    return json.dumps(value, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")


def glb_split(data):
    """Split at a verified GLB JSON chunk boundary, keeping both chunk headers intact."""
    if len(data) < 28:
        return None
    magic, version, length, size, kind = struct.unpack_from("<4s4I", data)
    end = 20 + size
    if (
        magic != b"glTF"
        or version != 2
        or length != len(data)
        or kind != 0x4E4F534A
        or size % 4
        or end + 8 > length
    ):
        return None
    return data[:end], data[end:]


def layout(files, order):
    entries = {path: [] for path in sorted(files)}
    chunks = []
    for path, data in files.items():
        key = (Path(path).suffix.lower(), Path(path).name, path)
        pieces = glb_split(data) if order == "glb_sections" and key[0] == ".glb" else None
        if pieces:
            # Keep binary mesh data together and JSON nodes/animation data together.
            for part, chunk in enumerate(pieces):
                chunks.append((("glb-json" if part == 0 else "glb-bin", *key), path, part, chunk))
        else:
            chunks.append(((path,) if order == "by_path" else key, path, 0, data))
    blob = bytearray()
    spans = {}
    for _, path, part, data in sorted(chunks, key=lambda c: c[0]):
        if data not in spans:
            spans[data] = (len(blob), len(data))
            blob.extend(data)
        entries[path].append((part, spans[data]))
    table = [(path, [bounds for _, bounds in sorted(parts)]) for path, parts in entries.items()]
    return dict(
        format=FORMAT,
        length=len(blob),
        files=table,
        payload=base64.b64encode(gzip.compress(blob, compresslevel=9, mtime=0)).decode("ascii"),
    )


def pack_page(html):
    matches = list(EMBED.finditer(html))
    if len(matches) != 1:
        raise ValueError("expected a single embedded Flint district")
    match = matches[0]
    assets = json.loads(match[2])
    if not isinstance(assets, dict) or "district.json" not in assets:
        raise ValueError("expected an unpacked portable district with district.json")
    trailer = html[match.end() :]
    if trailer.count(LEGACY_READER) != 1:
        raise ValueError("unrecognized Flint district resource reader")
    trailer = trailer.replace(LEGACY_READER, PACKED_READER, 1)
    files = {path: base64.b64decode(data, validate=True) for path, data in assets.items()}
    sizes = {}
    winner = None
    for ordering in ("by_path", "by_type", "glb_sections"):
        archive = layout(files, ordering)
        page = html[: match.start()] + match[1] + serialize(archive) + match[3] + trailer
        raw = page.encode()
        wire = len(gzip.compress(raw, compresslevel=9, mtime=0))
        sizes[ordering] = dict(html_bytes=len(raw), gzip_bytes=wire)
        if winner is None or (wire, len(raw)) < winner[:2]:
            winner = (wire, len(raw), ordering, page)
    wire, raw_size, ordering, page = winner
    original = html.encode()
    return page, dict(
        files=len(files),
        unique_payloads=len(set(files.values())),
        ordering=ordering,
        layouts=sizes,
        source_html_bytes=len(original),
        source_gzip_bytes=len(gzip.compress(original, compresslevel=9, mtime=0)),
        html_bytes=raw_size,
        gzip_bytes=wire,
    )


def pack_file(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("choose a separate output HTML file")
    page, report = pack_page(source.read_text(encoding="utf-8"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "page.html"
        staged.write_text(page, encoding="utf-8")
        os.replace(staged, destination)
    return dict(output=str(destination), **report)
