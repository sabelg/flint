"""Split a hosted take into an immediately usable preview and immutable texture levels.

Also provides hosted embed snippet generation, sidecar publish manifests, and
URL-hash `#remix=` / `#ghost=` (`.flrp`) encoding helpers for zero-backend sharing.
"""
import base64
import hashlib
import html
import json
import math
import os
import struct
import tempfile
import zlib
from pathlib import Path
from urllib.parse import quote

MAX_GHOST_BYTES = 16384
FLRP_MAGIC = b"FLRP"
FLRP_VERSION = 1
FLRP_FLAG_QUANTIZED = 1


def has_wasm_imports(module):
    # Any guest with imports may access vertex or triangle IDs on its first frame.
    # Section payload lengths are unsigned LEB128 in the core Wasm format.
    cursor = 8
    def uint():
        nonlocal cursor
        value = 0
        for shift in range(0, 35, 7):
            byte = module[cursor]
            cursor += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise ValueError("Invalid WebAssembly section length")

    while cursor < len(module):
        section = module[cursor]
        cursor += 1
        length = uint()
        if section == 2:
            return uint() > 0
        cursor += length
    return False


def preview_pixels(pixels, width, height, w, h):
    result = bytearray()
    for y in range(h):
        for x in range(w):
            # Stratified samples avoid always choosing a transparent corner on foliage.
            offsets = [
                4 * (min(height - 1, (4*y + v) * height // (4*h)) * width
                     + min(width - 1, (4*x + u) * width // (4*w)))
                for v in (1, 3) for u in (1, 3)
            ]
            result.extend(sum(pixels[p + c] for p in offsets) // 4 for c in range(4))
    return result


def coarse_heightfield(arrays):
    """Decimate only square, axis-aligned heightfields with the standard grid triangles."""
    positions, normals, uvs, colors, indices, *second_uv = arrays
    vertices = len(positions) // 12
    side = math.isqrt(vertices)
    if side < 65 or side * side != vertices or len(indices) != 24*(side-1)**2:
        return None
    strides = [12, 12, 8, 4, 4] + ([8] if second_uv else [])
    if any(raw and len(raw) != vertices*stride for i, (raw, stride) in enumerate(zip(arrays, strides)) if i != 4):
        return None
    xs = [struct.unpack_from("<f", positions, 12*i)[0] for i in range(side)]
    zs = [struct.unpack_from("<f", positions, 12*j*side+8)[0] for j in range(side)]
    if not all(b>a for axis in (xs,zs) for a,b in zip(axis,axis[1:])):
        return None
    for j in range(side):
        for i in range(side):
            a = j*side+i
            x, _, z = struct.unpack_from("<fff", positions, 12*a)
            if x != xs[i] or z != zs[j]:
                return None
            if j+1 < side and i+1 < side:
                tri = struct.unpack_from("<6I", indices, 24*(j*(side-1)+i))
                if tri != (a,a+side,a+1,a+side+1,a+1,a+side):
                    return None
    axis = list(range(0,side-1,4)) + [side-1]
    picked = [j*side+i for j in axis for i in axis]
    result = bytearray()
    span = len(axis)
    for k, (raw, stride) in enumerate(zip(arrays, strides)):
        if k == 4:
            buf = bytearray()
            for j in range(span-1):
                for i in range(span-1):
                    a=j*span+i
                    buf.extend(struct.pack("<6I",a,a+span,a+1,a+span+1,a+1,a+span))
        else:
            buf = b"".join(raw[n*stride:(n+1)*stride] for n in picked) if raw else b""
        result.extend(struct.pack("<I",len(buf) if k==3 else len(buf)//4))
        result.extend(buf)
    return result


def write_payload(source, directory):
    directory.mkdir(parents=True, exist_ok=True)
    payload = zlib.compress(source)
    filename = hashlib.sha256(payload).hexdigest() + ".deflate"
    path = directory / filename
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
            temp = Path(out.name)
            try:
                out.write(payload)
                out.flush()
                temp.chmod(0o644)
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
    return quote(directory.name) + "/" + filename


def split_assets(take, destination, allow_meshes):
    version = struct.unpack_from("<I", take)[0]
    if version == 1:
        return take, []
    if version not in (2, 3, 4, 5, 6):
        raise ValueError(f"Unsupported hosted scene version {version}")
    cursor = 44

    def uint():
        nonlocal cursor
        value = struct.unpack_from("<I", take, cursor)[0]
        cursor += 4
        return value

    mesh_count = uint()
    result = bytearray(take[:cursor])
    assets = []
    directory = destination.with_name(destination.stem + ".assets")
    for slot in range(mesh_count):
        start = cursor
        arrays = []
        for stride in ([4, 4, 4, 1, 4, 4] if version >= 5 else [4, 4, 4, 1, 4]):
            size = uint() * stride
            if cursor + size > len(take):
                raise ValueError("Invalid captured mesh array extent")
            arrays.append(memoryview(take)[cursor:cursor + size])
            cursor += size
        original = memoryview(take)[start:cursor]
        coarse = coarse_heightfield(arrays) if allow_meshes else None
        result.extend(coarse if coarse is not None else original)
        if coarse is not None:
            assets.append({"kind":"mesh", "slot":slot, "size":len(original), "url":write_payload(original,directory)})

    count = uint()
    result.extend(struct.pack("<I",count))
    for slot in range(1, count + 1):
        width, height = uint(), uint()
        size = width * height * 4
        if not width or not height or cursor + size > len(take):
            raise ValueError("Invalid captured texture extent")
        pixels = memoryview(take)[cursor:cursor + size]
        cursor += size
        if max(width, height) <= 64:
            result.extend(struct.pack("<II", width, height))
            result.extend(pixels)
            continue
        longest = max(width, height)
        w, h = max(1, round(64*width/longest)), max(1, round(64*height/longest))
        result.extend(struct.pack("<II", w, h))
        result.extend(preview_pixels(pixels, width, height, w, h))
        assets.append({"kind":"texture", "slot":slot, "w":width, "h":height, "url":write_payload(pixels,directory)})
    result.extend(take[cursor:])
    return result, assets


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(encoded: str) -> bytes:
    cleaned = encoded.strip()
    pad = (-len(cleaned)) % 4
    return base64.urlsafe_b64decode((cleaned + ("=" * pad)).encode("ascii"))


def encode_remix_hash(payload: dict) -> str:
    """Encodes a client-side `#remix=` tweak/camera state dictionary as compact base64url."""
    if not isinstance(payload, dict):
        raise ValueError("Remix payload must be a JSON object")
    canonical = dict(payload)
    canonical.setdefault("v", 1)
    raw = json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return _b64url_encode(raw)


def decode_remix_hash(hash_value: str) -> dict:
    """Decodes a `#remix=` URL hash value (accepts optional `#remix=` or `remix=` prefix)."""
    token = hash_value.strip()
    if token.startswith("#"):
        token = token[1:]
    if "remix=" in token:
        for part in token.split("&"):
            if part.startswith("remix="):
                token = part[len("remix="):]
                break
    data = json.loads(_b64url_decode(token).decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Decoded remix payload is not an object")
    return data


def encode_flrp_ghost(samples, *, fps: int = 10, seed: int = 0, quantized: bool = True) -> bytes:
    """Encodes ghost pose samples `(time_sec, x, y, z, yaw)` into compact binary `.flrp` v1."""
    rows = list(samples)
    if len(rows) > 65535:
        raise ValueError("FLRP v1 supports at most 65535 samples")
    flags = FLRP_FLAG_QUANTIZED if quantized else 0
    out = bytearray()
    out.extend(struct.pack("<4sHHHHI", FLRP_MAGIC, FLRP_VERSION, flags, max(1, int(fps)), len(rows), int(seed) & 0xFFFFFFFF))
    if quantized:
        prev_t_ms = 0
        for idx, row in enumerate(rows):
            t_sec, x, y, z, yaw = (float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]))
            t_ms = max(0, int(round(t_sec * 1000.0)))
            dt_ms = t_ms if idx == 0 else max(0, min(65535, t_ms - prev_t_ms))
            prev_t_ms = t_ms
            qx = max(-32768, min(32767, int(round(x * 256.0))))
            qy = max(-32768, min(32767, int(round(y * 256.0))))
            qz = max(-32768, min(32767, int(round(z * 256.0))))
            qyaw = max(-32768, min(32767, int(round(yaw * 4096.0))))
            out.extend(struct.pack("<Hhhhh", dt_ms, qx, qy, qz, qyaw))
    else:
        for row in rows:
            t_sec, x, y, z, yaw = (float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]))
            out.extend(struct.pack("<5f", t_sec, x, y, z, yaw))
    if len(out) > MAX_GHOST_BYTES:
        raise ValueError(f"FLRP ghost payload exceeds URL cap ({len(out)} > {MAX_GHOST_BYTES} bytes)")
    return bytes(out)


def decode_flrp_ghost(data: bytes) -> dict:
    """Decodes a binary `.flrp` v1 ghost replay payload."""
    if len(data) < 16:
        raise ValueError("FLRP payload too short")
    magic, version, flags, tick_hz, count, seed = struct.unpack_from("<4sHHHHI", data, 0)
    if magic != FLRP_MAGIC or version != FLRP_VERSION:
        raise ValueError(f"Unsupported FLRP header: {magic!r} v{version}")
    cursor = 16
    samples = []
    if flags & FLRP_FLAG_QUANTIZED:
        if cursor + count * 10 > len(data):
            raise ValueError("Truncated quantized FLRP payload")
        cur_ms = 0
        for _ in range(count):
            dt_ms, qx, qy, qz, qyaw = struct.unpack_from("<Hhhhh", data, cursor)
            cursor += 10
            cur_ms += dt_ms
            samples.append([cur_ms / 1000.0, qx / 256.0, qy / 256.0, qz / 256.0, qyaw / 4096.0])
    else:
        if cursor + count * 20 > len(data):
            raise ValueError("Truncated float FLRP payload")
        for _ in range(count):
            samples.append(list(struct.unpack_from("<5f", data, cursor)))
            cursor += 20
    return {
        "format": "flrp",
        "version": version,
        "flags": flags,
        "fps": tick_hz,
        "seed": seed,
        "samples": samples,
    }


def encode_ghost_hash(flrp_bytes: bytes) -> str:
    """Encodes `.flrp` bytes into a compact URL-safe `#ghost=` hash value (<= 16 KB raw)."""
    if len(flrp_bytes) > MAX_GHOST_BYTES:
        raise ValueError(f"FLRP ghost exceeds {MAX_GHOST_BYTES} byte URL limit")
    compressed = zlib.compress(flrp_bytes, level=9)
    # Prefix 'z.' when deflate saves bytes, else 'r.' for raw bytes.
    if len(compressed) < len(flrp_bytes):
        return "z." + _b64url_encode(compressed)
    return "r." + _b64url_encode(flrp_bytes)


def decode_ghost_hash(hash_value: str) -> bytes:
    """Decodes a `#ghost=` URL hash value back into raw `.flrp` bytes."""
    token = hash_value.strip()
    if token.startswith("#"):
        token = token[1:]
    if "ghost=" in token:
        for part in token.split("&"):
            if part.startswith("ghost="):
                token = part[len("ghost="):]
                break
    if token.startswith("z."):
        raw = zlib.decompress(_b64url_decode(token[2:]))
    elif token.startswith("r."):
        raw = _b64url_decode(token[2:])
    else:
        raw = _b64url_decode(token)
    if len(raw) > MAX_GHOST_BYTES:
        raise ValueError(f"Decoded FLRP ghost exceeds {MAX_GHOST_BYTES} byte limit")
    return raw


def build_embed_snippet(
    src_url: str,
    *,
    viewer_script: str = "./flint-viewer.mjs",
    poster: str | None = None,
    aspect: str = "16/9",
    title: str | None = None,
    remix: bool = True,
    pause_offscreen: bool = True,
    ghost: str | None = None,
) -> str:
    """Generates a copy-pasteable zero-npm `<flint-stage>` HTML embed snippet."""
    attrs = [f'src="{html.escape(src_url, quote=True)}"']
    if poster:
        attrs.append(f'poster="{html.escape(poster, quote=True)}"')
    if aspect:
        attrs.append(f'aspect="{html.escape(aspect, quote=True)}"')
    if title:
        attrs.append(f'title="{html.escape(title, quote=True)}"')
    if remix:
        attrs.append("remix")
    if ghost:
        attrs.append(f'ghost="{html.escape(ghost, quote=True)}"')
    if pause_offscreen:
        attrs.append("pause-offscreen")
    attrs.append('loading="lazy"')
    script_src = html.escape(viewer_script, quote=True)
    return f'<script type="module" src="{script_src}"></script>\n<flint-stage {" ".join(attrs)}></flint-stage>'


def write_hosted_manifest(
    destination: Path,
    *,
    assets: list,
    meta: dict,
    title: str = "",
    og_image: str | None = None,
    embed_snippet: str = "",
) -> Path:
    """Writes a sidecar `<stem>.publish.json` manifest describing the hosted web package."""
    manifest_path = destination.with_name(destination.stem + ".publish.json")
    payload = {
        "version": 1,
        "title": title,
        "entry_html": destination.name,
        "og_image": og_image or "",
        "streamed_assets": assets,
        "streamed_asset_count": len(assets),
        "downgrades": meta.get("downgrades") or [],
        "custom_shader_native_webgl2": bool(meta.get("custom_shader_native_webgl2", False)),
        "embed_snippet": embed_snippet,
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path
