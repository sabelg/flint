"""Pack an authored instance stream and its Mojo room index without changing the source asset."""
import gzip
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path


def records(path, tag, fmt):
    buf = path.read_bytes()
    if len(buf) < 12 or struct.unpack_from("<III", buf) != (tag, 1, len(buf)-12):
        raise ValueError(f"invalid room index {path}")
    return struct.iter_unpack(fmt, buf[12:])


def pack(source, asset, spans=()):
    """Return a gzip common shell and independently verifiable, grouped detail payloads."""
    geo = bytearray(source.read_bytes())
    groups = defaultdict(lambda: defaultdict(bytearray))
    latest = 0
    for owner, batch, offset in records(Path(str(source)+".pages"), 0x58444D52, "<III"):
        if not owner or offset < latest or offset+60 > len(geo) or offset % 4:
            raise ValueError("overlapping or invalid instance range")
        groups[owner][batch].extend(geo[offset:offset+60])
        # Keep the transform for the static sun pass, placement and stable draw
        # order. Discard the visible material until its validated page arrives.
        geo[offset+36:offset+60] = struct.pack("<6f", owner, 0, 0, -1, 0, 0)
        latest = offset+60
    # Shuffle homogeneous arrays independently. Interleaved meshes, the GI
    # volume and all object transforms stay bit-exact after byte reassembly.
    last = 0
    for offset, count, stride in spans:
        end = offset + count * stride
        if offset < last or end > len(geo) or count < 1 or not 1 <= stride <= 256:
            raise ValueError("invalid instance span")
        block = geo[offset:end]
        geo[offset:end] = b"".join(block[j::stride] for j in range(stride))
        last = end
    manifest = {}
    for room, batches in sorted(groups.items()):
        blob = bytearray(struct.pack("<IIII", 0x4D524C46, 2, room, len(batches)))
        for k, records_ in sorted(batches.items()):
            blob.extend(struct.pack("<II", k, len(records_) // 60))
            for start in range(0, len(records_), 60):
                blob.extend(records_[start+36:start+60])
        compressed = gzip.compress(bytes(blob), compresslevel=7, mtime=0)
        url = asset(f"detail-{room}", "bin", compressed)
        manifest[room] = dict(url=url, bytes=len(compressed), raw=len(blob),
                              sha256=hashlib.sha256(compressed).hexdigest())
    return gzip.compress(bytes(geo), compresslevel=7, mtime=0), manifest


def export_rooms(source, out):
    names = ["footprint", "partition", "built-in", "bed_or_seating", "furniture"]
    result = defaultdict(list)
    for k, (room, tag, *v) in enumerate(records(Path(str(source)+".rooms"), 0x4D4F4F52, "<II6f")):
        result[room].append(dict(id=k, kind=names[tag], center=v[:3], size=v[3:]))
    Path(out).write_text(json.dumps(dict(units="m", source="model collision volumes",
        semantics="geometric proposals", rooms=result), separators=(",", ":"))+"\n")


def stream_html(html, source, asset, spans=()):
    """Change only the common asset and catalog binding of an already verified portable build."""
    import base64
    import re
    match = re.search(r'<script type="application/octet-stream" id="geometry">([^<]+)</script>', html)
    if not match or gzip.decompress(base64.b64decode(match[1], validate=True)) != source.read_bytes():
        raise ValueError("portable geometry and room index must come from the same build")
    geo, catalog = pack(source, asset, spans)
    name = asset("hotel", "bin", geo)
    anchor = "const stream=new Blob([bytes('geometry')]).stream().pipeThrough(new DecompressionStream('gzip'));"
    if html.count(anchor)!=1 or html.count("const roomCatalog=null;")!=1:
        raise ValueError("room loader contract changed")
    html = html.replace(match[0], "").replace(anchor, f"""const geometryResponse=await fetch('{name}');
if (!geometryResponse.ok) fail('Could not load building geometry');
const stream=geometryResponse.body.pipeThrough(new DecompressionStream('gzip'));""")
    html = html.replace("const roomCatalog=null;", "const roomCatalog="+json.dumps(catalog,separators=(",",":"))+";")
    html = html.replace("const instanceSpans=[];", "const instanceSpans="+json.dumps(list(spans))+";")
    return html, name, geo, catalog
