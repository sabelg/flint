"""Split a hosted take into an immediately usable preview and immutable texture levels."""
import hashlib
import math
import os
import struct
import tempfile
import zlib
from pathlib import Path
from urllib.parse import quote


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
