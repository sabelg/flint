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
import subprocess
import tempfile
import zlib
from pathlib import Path
from urllib.parse import quote

MAX_GHOST_BYTES = 16384
FLRP_MAGIC = b"FLRP"
FLRP_VERSION = 1
FLRP_VERSION_V4 = 4
FLRP_FLAG_QUANTIZED = 1
FLRP_FLAG_HAS_TRACK_NAMES = 2

SCENE_V7_VERSION = 7
SCENE_V7_CHUNK_MAGIC = b"FLC7"
MESH_FLAG_OCT_NORMALS = 1 << 0
MESH_FLAG_F16_UVS = 1 << 1
MESH_FLAG_U16_INDICES = 1 << 2
MESH_FLAG_DOUBLE_SIDED = 1 << 3
MOBILE_DEFAULT_TEXTURE_CAP = 256
MOBILE_VRAM_BUDGET_MB = 128

KTX2_GPU_FORMAT_NAMES = {
    "bc7": "bc7-rgba-unorm",
    "bc7-srgb": "bc7-rgba-unorm-srgb",
    "bc5": "bc5-rg-unorm",
    "astc4x4": "astc-4x4-unorm",
    "astc4x4-srgb": "astc-4x4-unorm-srgb",
    "etc2": "etc2-rgba8unorm",
    "etc2-srgb": "etc2-rgba8unorm-srgb",
}


def encode_octahedral_normal_i16(nx: float, ny: float, nz: float) -> tuple[int, int]:
    """Encodes a unit 3D normal into 2x int16 octahedral coordinates (4 B vs 12 B)."""
    inv_l1 = abs(nx) + abs(ny) + abs(nz)
    if inv_l1 < 1e-8:
        return (0, 0)
    ox = nx / inv_l1
    oy = ny / inv_l1
    if nz < 0.0:
        sx = 1.0 if ox >= 0.0 else -1.0
        sy = 1.0 if oy >= 0.0 else -1.0
        ox, oy = (1.0 - abs(oy)) * sx, (1.0 - abs(ox)) * sy
    qx = max(-32767, min(32767, int(round(ox * 32767.0))))
    qy = max(-32767, min(32767, int(round(oy * 32767.0))))
    return (qx, qy)


def decode_octahedral_normal_i16(qx: int, qy: int) -> tuple[float, float, float]:
    """Decodes 2x int16 octahedral coordinates back into a normalized 3D normal."""
    ox = max(-1.0, min(1.0, qx / 32767.0))
    oy = max(-1.0, min(1.0, qy / 32767.0))
    nz = 1.0 - abs(ox) - abs(oy)
    if nz < 0.0:
        sx = 1.0 if ox >= 0.0 else -1.0
        sy = 1.0 if oy >= 0.0 else -1.0
        ox, oy = (1.0 - abs(oy)) * sx, (1.0 - abs(ox)) * sy
    ln = math.sqrt(ox * ox + oy * oy + nz * nz)
    if ln < 1e-8:
        return (0.0, 1.0, 0.0)
    return (ox / ln, oy / ln, nz / ln)


def compute_acmr(indices, cache_size: int = 32, *, lru: bool = False) -> float:
    """Computes Average Cache Miss Ratio (misses / triangles) on a GPU post-transform cache."""
    n_tris = len(indices) // 3
    if n_tris <= 0 or cache_size <= 0:
        return 0.0
    misses = 0
    if not lru:
        fifo = [-1] * cache_size
        head = 0
        for ti in range(n_tris):
            base = ti * 3
            for k in range(3):
                v = int(indices[base + k])
                if v not in fifo:
                    misses += 1
                    fifo[head] = v
                    head = 0 if head + 1 == cache_size else head + 1
    else:
        cache: list[int] = []
        for ti in range(n_tris):
            base = ti * 3
            for k in range(3):
                v = int(indices[base + k])
                try:
                    pos = cache.index(v)
                    cache.pop(pos)
                    cache.insert(0, v)
                except ValueError:
                    misses += 1
                    cache.insert(0, v)
                    if len(cache) > cache_size:
                        cache.pop()
    return misses / float(n_tris)


def optimize_vertex_cache_forsyth(
    indices,
    vertex_count: int,
    cache_size: int = 22,
) -> list[int]:
    """Port of Flint's `optimize_vertex_cache_forsyth` (`src/flint/assets/meshlet.mojo:132`).

    Reorders triangle indices in O(V + T) time using live valence + timestamp age +
    dead-end stack so 32-entry GPU post-transform caches hit ACMR <= 0.70 (~0.58-0.62)
    while preserving the exact triangle set and winding order.
    """
    n_tris = len(indices) // 3
    if n_tris <= 2 or vertex_count <= 0:
        return [int(x) for x in indices]

    live_deg = [0] * vertex_count
    valid_tris = [True] * n_tris
    valid_count = 0
    for ti in range(n_tris):
        base = ti * 3
        a = int(indices[base])
        b = int(indices[base + 1])
        c = int(indices[base + 2])
        if a < 0 or b < 0 or c < 0 or a >= vertex_count or b >= vertex_count or c >= vertex_count:
            valid_tris[ti] = False
            continue
        valid_count += 1
        live_deg[a] += 1
        live_deg[b] += 1
        live_deg[c] += 1

    if valid_count == 0:
        return [int(x) for x in indices]

    v_offsets = [0] * (vertex_count + 1)
    for v in range(vertex_count):
        v_offsets[v + 1] = v_offsets[v] + live_deg[v]
    v_adj = [0] * v_offsets[vertex_count]
    v_cursor = list(v_offsets)
    for ti in range(n_tris):
        if not valid_tris[ti]:
            continue
        base = ti * 3
        for k in range(3):
            v = int(indices[base + k])
            v_adj[v_cursor[v]] = ti
            v_cursor[v] += 1

    tri_emitted = [not ok for ok in valid_tris]
    stamp = [0] * vertex_count
    time_s = cache_size + 1
    dead_end: list[int] = []
    out: list[int] = []

    fanning_v = 0
    while fanning_v < vertex_count and live_deg[fanning_v] <= 0:
        fanning_v += 1
    if fanning_v >= vertex_count:
        return [int(x) for x in indices]

    scan_v = 0
    while fanning_v >= 0:
        next_cands: list[int] = []
        seen_cands: set[int] = set()
        for a_i in range(v_offsets[fanning_v], v_offsets[fanning_v + 1]):
            ti = v_adj[a_i]
            if not tri_emitted[ti]:
                tri_emitted[ti] = True
                base = ti * 3
                for k in range(3):
                    v = int(indices[base + k])
                    out.append(v)
                    dead_end.append(v)
                    if v not in seen_cands:
                        seen_cands.add(v)
                        next_cands.append(v)
                    live_deg[v] -= 1
                    if time_s - stamp[v] > cache_size:
                        stamp[v] = time_s
                        time_s += 1

        best_v = -1
        best_prio = -1
        for cv in next_cands:
            deg = live_deg[cv]
            if deg > 0:
                age = time_s - stamp[cv]
                prio = age if (age + 2 * deg <= cache_size) else 0
                if prio > best_prio:
                    best_prio = prio
                    best_v = cv

        if best_v < 0:
            while dead_end:
                dv = dead_end.pop()
                if live_deg[dv] > 0:
                    best_v = dv
                    break

        if best_v < 0:
            while scan_v < vertex_count and live_deg[scan_v] <= 0:
                scan_v += 1
            if scan_v < vertex_count:
                best_v = scan_v

        fanning_v = best_v

    return out


def optimize_vertex_fetch(
    indices,
    vertex_count: int,
    attribute_buffers: list[tuple[bytes, int]] | None = None,
    *,
    keep_unreferenced: bool = True,
) -> tuple[list[int], list[int], list[bytes]]:
    """Remaps vertices into sequential draw order to maximize GPU vertex fetch cache locality."""
    if vertex_count <= 0:
        return ([int(x) for x in indices], [], [buf for buf, _ in (attribute_buffers or [])])
    remap = [-1] * vertex_count
    next_v = 0
    for raw_v in indices:
        v = int(raw_v)
        if 0 <= v < vertex_count and remap[v] < 0:
            remap[v] = next_v
            next_v += 1
    if keep_unreferenced:
        for v in range(vertex_count):
            if remap[v] < 0:
                remap[v] = next_v
                next_v += 1
    out_vcount = next_v
    remapped_indices = [remap[int(v)] if 0 <= int(v) < vertex_count else 0 for v in indices]

    remapped_buffers: list[bytes] = []
    for raw_buf, stride in (attribute_buffers or []):
        if not raw_buf or stride <= 0 or len(raw_buf) != vertex_count * stride:
            remapped_buffers.append(raw_buf)
            continue
        dst = bytearray(out_vcount * stride)
        mv = memoryview(raw_buf)
        for v in range(vertex_count):
            nv = remap[v]
            if nv < 0:
                continue
            dst[nv * stride : (nv + 1) * stride] = mv[v * stride : (v + 1) * stride]
        remapped_buffers.append(bytes(dst))
    return remapped_indices, remap, remapped_buffers


def pack_scene_v7_mesh(
    positions: bytes,
    normals: bytes,
    uvs: bytes,
    colors: bytes,
    indices: bytes,
    uvs1: bytes = b"",
    *,
    quantize: bool = True,
    optimize_cache: bool = True,
    optimize_fetch: bool = False,
    double_sided: bool = False,
) -> bytes:
    """Packs a Scene v7 mesh with optional Forsyth vertex-cache opt, octahedral int16 normals,
    float16 UVs, and uint16 indices."""
    vcount = len(positions) // 12
    icount = len(indices) // 4
    if optimize_cache and icount >= 9 and icount % 3 == 0 and vcount > 0:
        idx_list = list(struct.unpack(f"<{icount}I", indices))
        opt_idx = optimize_vertex_cache_forsyth(idx_list, vcount)
        if len(opt_idx) == icount:
            if optimize_fetch:
                opt_idx, _, remapped = optimize_vertex_fetch(
                    opt_idx,
                    vcount,
                    [(positions, 12), (normals, 12), (uvs, 8), (colors, 4), (uvs1, 8)],
                    keep_unreferenced=True,
                )
                positions, normals, uvs, colors, uvs1 = remapped
            indices = struct.pack(f"<{icount}I", *opt_idx)

    flags = 0
    if quantize and len(normals) == vcount * 12:
        flags |= MESH_FLAG_OCT_NORMALS
    if quantize and len(uvs) == vcount * 8 and vcount > 0:
        flags |= MESH_FLAG_F16_UVS
    if quantize and icount > 0 and vcount <= 65535:
        flags |= MESH_FLAG_U16_INDICES
    if double_sided:
        flags |= MESH_FLAG_DOUBLE_SIDED

    out = bytearray()
    out.extend(struct.pack("<I", flags))
    # Positions: f32 count + raw f32
    out.extend(struct.pack("<I", len(positions) // 4))
    out.extend(positions)
    # Normals
    if flags & MESH_FLAG_OCT_NORMALS:
        out.extend(struct.pack("<I", vcount * 2))
        for i in range(vcount):
            nx, ny, nz = struct.unpack_from("<fff", normals, i * 12)
            qx, qy = encode_octahedral_normal_i16(nx, ny, nz)
            out.extend(struct.pack("<hh", qx, qy))
    else:
        out.extend(struct.pack("<I", len(normals) // 4))
        out.extend(normals)
    # UV0
    if flags & MESH_FLAG_F16_UVS:
        out.extend(struct.pack("<I", vcount * 2))
        for i in range(vcount):
            u, v = struct.unpack_from("<ff", uvs, i * 8)
            out.extend(struct.pack("<ee", u, v))
    else:
        out.extend(struct.pack("<I", len(uvs) // 4))
        out.extend(uvs)
    # Colors (uint8 count)
    out.extend(struct.pack("<I", len(colors)))
    out.extend(colors)
    # Indices (4-byte pad odd uint16 index counts so downstream Float32Array views stay aligned)
    if flags & MESH_FLAG_U16_INDICES:
        out.extend(struct.pack("<I", icount))
        for i in range(icount):
            (idx,) = struct.unpack_from("<I", indices, i * 4)
            out.extend(struct.pack("<H", idx & 0xFFFF))
        if icount & 1:
            out.extend(b"\x00\x00")
    else:
        out.extend(struct.pack("<I", icount))
        out.extend(indices)
    # UV1
    if flags & MESH_FLAG_F16_UVS and len(uvs1) == vcount * 8:
        out.extend(struct.pack("<I", vcount * 2))
        for i in range(vcount):
            u, v = struct.unpack_from("<ff", uvs1, i * 8)
            out.extend(struct.pack("<ee", u, v))
    else:
        out.extend(struct.pack("<I", len(uvs1) // 4))
        out.extend(uvs1)
    return bytes(out)


def unpack_scene_v7_mesh(data: bytes | memoryview, offset: int = 0) -> tuple[dict, int]:
    """Unpacks a compact Scene v7 mesh back into decoded float32/uint32 geometry arrays."""
    cur = offset
    (flags,) = struct.unpack_from("<I", data, cur); cur += 4
    (pos_cnt,) = struct.unpack_from("<I", data, cur); cur += 4
    positions = bytes(data[cur : cur + pos_cnt * 4]); cur += pos_cnt * 4

    (norm_cnt,) = struct.unpack_from("<I", data, cur); cur += 4
    if flags & MESH_FLAG_OCT_NORMALS:
        n_verts = norm_cnt // 2
        norm_buf = bytearray(n_verts * 12)
        for i in range(n_verts):
            qx, qy = struct.unpack_from("<hh", data, cur); cur += 4
            nx, ny, nz = decode_octahedral_normal_i16(qx, qy)
            struct.pack_into("<fff", norm_buf, i * 12, nx, ny, nz)
        normals = bytes(norm_buf)
    else:
        normals = bytes(data[cur : cur + norm_cnt * 4]); cur += norm_cnt * 4

    (uv_cnt,) = struct.unpack_from("<I", data, cur); cur += 4
    if flags & MESH_FLAG_F16_UVS:
        uv_buf = bytearray(uv_cnt * 4)
        for i in range(uv_cnt):
            (val,) = struct.unpack_from("<e", data, cur); cur += 2
            struct.pack_into("<f", uv_buf, i * 4, val)
        uvs = bytes(uv_buf)
    else:
        uvs = bytes(data[cur : cur + uv_cnt * 4]); cur += uv_cnt * 4

    (col_cnt,) = struct.unpack_from("<I", data, cur); cur += 4
    colors = bytes(data[cur : cur + col_cnt]); cur += col_cnt

    (idx_cnt,) = struct.unpack_from("<I", data, cur); cur += 4
    if flags & MESH_FLAG_U16_INDICES:
        idx_buf = bytearray(idx_cnt * 4)
        for i in range(idx_cnt):
            (val,) = struct.unpack_from("<H", data, cur); cur += 2
            struct.pack_into("<I", idx_buf, i * 4, val)
        if idx_cnt & 1:
            cur += 2
        indices = bytes(idx_buf)
    else:
        indices = bytes(data[cur : cur + idx_cnt * 4]); cur += idx_cnt * 4

    (uv1_cnt,) = struct.unpack_from("<I", data, cur); cur += 4
    if flags & MESH_FLAG_F16_UVS and uv1_cnt > 0:
        uv1_buf = bytearray(uv1_cnt * 4)
        for i in range(uv1_cnt):
            (val,) = struct.unpack_from("<e", data, cur); cur += 2
            struct.pack_into("<f", uv1_buf, i * 4, val)
        uvs1 = bytes(uv1_buf)
    else:
        uvs1 = bytes(data[cur : cur + uv1_cnt * 4]); cur += uv1_cnt * 4

    return (
        {
            "flags": flags,
            "positions": positions,
            "normals": normals,
            "uvs": uvs,
            "colors": colors,
            "indices": indices,
            "uvs1": uvs1,
            "double_sided": bool(flags & MESH_FLAG_DOUBLE_SIDED),
        },
        cur,
    )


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


def planar_texture_deltas(pixels, width):
    """Separate RGBA planes, decorrelate red/blue from green, then difference each row."""
    source = memoryview(pixels)
    planes = [bytearray(source[channel::4]) for channel in range(4)]
    green = planes[1]
    for channel in (0, 2):
        plane = planes[channel]
        for i, value in enumerate(green):
            plane[i] = (plane[i] - value) & 255
    for plane in planes:
        for start in range(0, len(plane), width):
            previous = plane[start]
            for i in range(start + 1, start + width):
                current = plane[i]
                plane[i] = (current - previous) & 255
                previous = current
    return b"".join(planes)


def find_ktx2_cooker(cooker_bin: str | Path | None = None) -> Path | None:
    """Locates the compiled pure-Mojo `cook_ktx2_web` binary if available."""
    candidates: list[Path] = []
    if cooker_bin:
        candidates.append(Path(cooker_bin))
    env_bin = os.environ.get("FLINT_KTX2_COOKER")
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.append(Path(__file__).resolve().parent.parent / "build" / "cook_ktx2_web")
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def cook_ktx2_texture_formats(
    pixels: bytes | memoryview,
    width: int,
    height: int,
    directory: Path,
    *,
    cooker_bin: Path,
    formats: tuple[str, ...] = ("bc7", "astc4x4"),
    srgb: bool = False,
    fast: bool = False,
) -> dict:
    """Cooks RGBA8 pixels into native GPU KTX2 mip-chain payloads (`bc7`, `bc5`, `astc4x4`, `etc2`)."""
    cooked: dict = {}
    if not formats or width <= 0 or height <= 0:
        return cooked
    mip_levels = 1 + int(math.floor(math.log2(max(1, width, height))))
    with tempfile.TemporaryDirectory(prefix="flint-ktx2-") as tmp:
        tmp_dir = Path(tmp)
        raw_path = tmp_dir / "src.rgba"
        raw_path.write_bytes(bytes(pixels))
        cmd = [str(cooker_bin), "--in", str(raw_path), "--width", str(width), "--height", str(height)]
        if srgb:
            cmd.append("--srgb")
        if fast:
            cmd.append("--fast")
        out_paths: dict[str, Path] = {}
        flag_map = {"bc7": "--bc7", "bc5": "--bc5", "astc4x4": "--astc4x4", "etc2": "--etc2"}
        for fmt in formats:
            flag = flag_map.get(fmt)
            if flag:
                out_p = tmp_dir / f"tex.{fmt}.ktx2"
                cmd.extend([flag, str(out_p)])
                out_paths[fmt] = out_p
        if not out_paths:
            return cooked
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"cook_ktx2_web failed ({proc.returncode}): {proc.stderr or proc.stdout}")
        for fmt, out_p in out_paths.items():
            if not out_p.is_file():
                continue
            ktx_bytes = out_p.read_bytes()
            gpu_fmt_key = f"{fmt}-srgb" if (srgb and fmt in ("bc7", "astc4x4", "etc2")) else fmt
            cooked[fmt] = {
                "url": write_payload(ktx_bytes, directory),
                "container": "ktx2",
                "codec": "deflate",
                "gpuFormat": KTX2_GPU_FORMAT_NAMES.get(gpu_fmt_key, gpu_fmt_key),
                "bytes": len(ktx_bytes),
                "mipLevels": mip_levels,
            }
    return cooked


def split_assets(
    take,
    destination,
    allow_meshes,
    *,
    mobile_cap: int = MOBILE_DEFAULT_TEXTURE_CAP,
    planar_textures=False,
    compress_textures: bool | None = None,
    cooker_bin: str | Path | None = None,
    texture_formats: tuple[str, ...] = ("bc7", "astc4x4"),
):
    version = struct.unpack_from("<I", take)[0]
    if version == 1:
        return take, []
    if version not in (2, 3, 4, 5, 6, 7):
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
    resolved_cooker: Path | None = None
    if compress_textures is not False:
        if compress_textures or cooker_bin is not None or os.environ.get("FLINT_COMPRESS_TEXTURES") == "1":
            resolved_cooker = find_ktx2_cooker(cooker_bin)
        else:
            resolved_cooker = find_ktx2_cooker(None)
    for slot in range(mesh_count):
        start = cursor
        if version == SCENE_V7_VERSION:
            mesh_flags = uint()
            norm_stride = 2 if (mesh_flags & MESH_FLAG_OCT_NORMALS) else 4
            uv_stride = 2 if (mesh_flags & MESH_FLAG_F16_UVS) else 4
            idx_stride = 2 if (mesh_flags & MESH_FLAG_U16_INDICES) else 4
            strides = [4, norm_stride, uv_stride, 1, idx_stride, uv_stride]
        else:
            mesh_flags = 0
            strides = [4, 4, 4, 1, 4, 4] if version >= 5 else [4, 4, 4, 1, 4]
        arrays = []
        for col_idx, stride in enumerate(strides):
            count_val = uint()
            size = count_val * stride
            if cursor + size > len(take):
                raise ValueError("Invalid captured mesh array extent")
            arrays.append(memoryview(take)[cursor:cursor + size])
            cursor += size
            # Skip 2-byte 4-byte-alignment padding after odd-count uint16 index blocks in Scene v7.
            if version == SCENE_V7_VERSION and col_idx == 4 and stride == 2 and (count_val & 1):
                if cursor + 2 > len(take):
                    raise ValueError("Invalid Scene v7 uint16 index padding")
                cursor += 2
        original = memoryview(take)[start:cursor]
        coarse = None
        if allow_meshes:
            if version < SCENE_V7_VERSION:
                coarse = coarse_heightfield(arrays)
            else:
                decoded_v7, _ = unpack_scene_v7_mesh(original, 0)
                dec_arrays = [
                    decoded_v7["positions"],
                    decoded_v7["normals"],
                    decoded_v7["uvs"],
                    decoded_v7["colors"],
                    decoded_v7["indices"],
                    decoded_v7["uvs1"],
                ]
                coarse_raw = coarse_heightfield(dec_arrays)
                if coarse_raw is not None:
                    # Extract the 6 columns from coarse_raw and re-pack as compact Scene v7
                    cc = 0
                    cols = []
                    for col_stride in (4, 4, 4, 1, 4, 4):
                        cnt = struct.unpack_from("<I", coarse_raw, cc)[0]; cc += 4
                        blen = cnt * col_stride
                        cols.append(bytes(coarse_raw[cc : cc + blen])); cc += blen
                    coarse = pack_scene_v7_mesh(
                        cols[0], cols[1], cols[2], cols[3], cols[4], cols[5],
                        quantize=bool(mesh_flags),
                    )
        result.extend(coarse if coarse is not None else original)
        if coarse is not None:
            assets.append({"kind":"mesh", "slot":slot, "tier":"desktop", "size":len(original), "url":write_payload(original,directory)})

    def add_texture(slot, tier, width, height, pixels):
        raw_pixels = bytes(pixels)
        item = {"kind": "texture", "slot": slot, "tier": tier, "w": width, "h": height}
        rgba_payload = raw_pixels
        if planar_textures:
            rgba_payload = planar_texture_deltas(raw_pixels, width)
            item["filter"] = "planar-green-left"
        rgba_url = write_payload(rgba_payload, directory)
        item["url"] = rgba_url
        if resolved_cooker is not None and texture_formats:
            try:
                cooked = cook_ktx2_texture_formats(
                    raw_pixels,
                    width,
                    height,
                    directory,
                    cooker_bin=resolved_cooker,
                    formats=texture_formats,
                )
                if cooked:
                    mip_levels = 1 + int(math.floor(math.log2(max(1, width, height))))
                    rgba_entry = {
                        "url": rgba_url,
                        "container": "raw",
                        "codec": "deflate",
                        "gpuFormat": "rgba8unorm",
                        "bytes": len(raw_pixels),
                        "mipLevels": 1,
                    }
                    if planar_textures:
                        rgba_entry["filter"] = "planar-green-left"
                    cooked["rgba8"] = rgba_entry
                    item["mipLevels"] = mip_levels
                    item["formats"] = cooked
            except Exception:
                pass
        assets.append(item)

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
        if mobile_cap and longest > mobile_cap:
            mw = max(1, round(mobile_cap * width / longest))
            mh = max(1, round(mobile_cap * height / longest))
            mobile_rgba = preview_pixels(pixels, width, height, mw, mh)
            add_texture(slot, "mobile", mw, mh, mobile_rgba)
        add_texture(slot, "desktop", width, height, pixels)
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


def _encode_flrp_samples(out: bytearray, rows, *, quantized: bool) -> None:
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


def _decode_flrp_samples(data: bytes, cursor: int, count: int, *, quantized: bool) -> tuple[list, int]:
    samples = []
    if quantized:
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
    return samples, cursor


def encode_flrp_ghost(samples, *, fps: int = 10, seed: int = 0, quantized: bool = True) -> bytes:
    """Encodes ghost pose samples `(time_sec, x, y, z, yaw)` into compact binary `.flrp` v1."""
    rows = list(samples)
    if len(rows) > 65535:
        raise ValueError("FLRP v1 supports at most 65535 samples")
    flags = FLRP_FLAG_QUANTIZED if quantized else 0
    out = bytearray()
    out.extend(struct.pack("<4sHHHHI", FLRP_MAGIC, FLRP_VERSION, flags, max(1, int(fps)), len(rows), int(seed) & 0xFFFFFFFF))
    _encode_flrp_samples(out, rows, quantized=quantized)
    if len(out) > MAX_GHOST_BYTES:
        raise ValueError(f"FLRP ghost payload exceeds URL cap ({len(out)} > {MAX_GHOST_BYTES} bytes)")
    return bytes(out)


def encode_flrp_v4(tracks, *, fps: int = 10, seed: int = 0, quantized: bool = True) -> bytes:
    """Encodes 1..4 named ghost pose tracks into unified binary `.flrp` V4."""
    track_list = list(tracks)
    if len(track_list) > 65535:
        raise ValueError("FLRP v4 supports at most 65535 tracks")
    flags = (FLRP_FLAG_QUANTIZED if quantized else 0) | FLRP_FLAG_HAS_TRACK_NAMES
    out = bytearray()
    out.extend(struct.pack("<4sHHHHI", FLRP_MAGIC, FLRP_VERSION_V4, flags, max(1, int(fps)), len(track_list), int(seed) & 0xFFFFFFFF))
    for idx, track in enumerate(track_list):
        if isinstance(track, dict):
            name = str(track.get("name", f"ghost_{idx}"))
            rows = list(track.get("samples") or [])
        else:
            name = f"ghost_{idx}"
            rows = list(track)
        name_bytes = name.encode("utf-8")[:255]
        if len(rows) > 65535:
            raise ValueError("FLRP v4 track exceeds 65535 samples")
        out.extend(struct.pack("<HH", len(name_bytes), len(rows)))
        out.extend(name_bytes)
        _encode_flrp_samples(out, rows, quantized=quantized)
    if len(out) > MAX_GHOST_BYTES:
        raise ValueError(f"FLRP v4 ghost payload exceeds URL cap ({len(out)} > {MAX_GHOST_BYTES} bytes)")
    return bytes(out)


def encode_flrp_json_envelope(tracks, *, fps: int = 10, seed: int = 0) -> bytes:
    """Encodes unified `.flrp` V4 JSON envelope shared with native Mojo & browser viewer."""
    norm_tracks = []
    for idx, track in enumerate(tracks):
        if isinstance(track, dict):
            name = str(track.get("name", f"ghost_{idx}"))
            rows = [[round(float(v), 5) for v in row[:5]] for row in (track.get("samples") or [])]
        else:
            name = f"ghost_{idx}"
            rows = [[round(float(v), 5) for v in row[:5]] for row in track]
        norm_tracks.append({"name": name, "samples": rows})
    payload = {
        "format": "flrp",
        "version": FLRP_VERSION_V4,
        "fps": max(1, int(fps)),
        "seed": int(seed) & 0xFFFFFFFF,
        "tracks": norm_tracks,
        "samples": norm_tracks[0]["samples"] if norm_tracks else [],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_GHOST_BYTES:
        raise ValueError(f"FLRP JSON envelope exceeds URL cap ({len(raw)} > {MAX_GHOST_BYTES} bytes)")
    return raw


def decode_flrp_ghost(data: bytes) -> dict:
    """Decodes binary `.flrp` v1/v4 or `.flrp` JSON-envelope ghost replay payloads."""
    stripped = data.lstrip()
    if stripped.startswith(b"{"):
        obj = json.loads(stripped.decode("utf-8"))
        if not isinstance(obj, dict) or str(obj.get("format", "flrp")).lower() != "flrp":
            raise ValueError("Invalid FLRP JSON envelope")
        tracks = obj.get("tracks")
        if isinstance(tracks, list) and tracks:
            primary = tracks[0].get("samples", []) if isinstance(tracks[0], dict) else []
        else:
            primary = obj.get("samples") or []
            tracks = [{"name": "ghost", "samples": primary}]
        return {
            "format": "flrp",
            "version": int(obj.get("version", FLRP_VERSION_V4)),
            "flags": 0,
            "fps": int(obj.get("fps", 10)),
            "seed": int(obj.get("seed", 0)),
            "samples": primary,
            "tracks": tracks,
        }
    if len(data) < 16:
        raise ValueError("FLRP payload too short")
    magic, version, flags, tick_hz, count, seed = struct.unpack_from("<4sHHHHI", data, 0)
    if magic != FLRP_MAGIC or version not in (FLRP_VERSION, FLRP_VERSION_V4):
        raise ValueError(f"Unsupported FLRP header: {magic!r} v{version}")
    cursor = 16
    quantized = bool(flags & FLRP_FLAG_QUANTIZED)
    if version == FLRP_VERSION:
        samples, cursor = _decode_flrp_samples(data, cursor, count, quantized=quantized)
        return {
            "format": "flrp",
            "version": version,
            "flags": flags,
            "fps": tick_hz,
            "seed": seed,
            "samples": samples,
            "tracks": [{"name": "ghost", "samples": samples}],
        }
    tracks = []
    for _ in range(count):
        if cursor + 4 > len(data):
            raise ValueError("Truncated FLRP v4 track header")
        name_len, sample_count = struct.unpack_from("<HH", data, cursor)
        cursor += 4
        if cursor + name_len > len(data):
            raise ValueError("Truncated FLRP v4 track name")
        name = data[cursor : cursor + name_len].decode("utf-8", errors="replace")
        cursor += name_len
        t_samples, cursor = _decode_flrp_samples(data, cursor, sample_count, quantized=quantized)
        tracks.append({"name": name, "samples": t_samples})
    return {
        "format": "flrp",
        "version": version,
        "flags": flags,
        "fps": tick_hz,
        "seed": seed,
        "samples": tracks[0]["samples"] if tracks else [],
        "tracks": tracks,
    }


def wrap_angle_pi(rad: float) -> float:
    """Wraps an angle delta in radians into [-pi, pi] for shortest-arc interpolation."""
    return math.atan2(math.sin(rad), math.cos(rad))


def sample_ghost_split(samples, time_sec: float, player_pos=None, player_elapsed: float | None = None) -> dict | None:
    """Samples a ghost track with shortest-arc yaw interpolation and `deltaSec = ghostElapsed - playerElapsed`."""
    rows = list(samples or [])
    if not rows:
        return None
    duration = max(0.001, float(rows[-1][0]))
    t = float(time_sec) % duration
    lo, hi = 0, len(rows) - 1
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if float(rows[mid][0]) <= t:
            lo = mid
        else:
            hi = mid
    a = rows[lo]
    b = rows[min(len(rows) - 1, lo + 1)]
    span = max(1e-5, float(b[0]) - float(a[0]))
    u = max(0.0, min(1.0, (t - float(a[0])) / span))
    yaw = float(a[4]) + wrap_angle_pi(float(b[4]) - float(a[4])) * u
    ghost_elapsed = t
    if player_pos is not None and len(rows) >= 2:
        px, py, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])
        best_d2 = float("inf")
        best_t = t
        for i in range(len(rows) - 1):
            ax, ay, az = float(rows[i][1]), float(rows[i][2]), float(rows[i][3])
            bx, by, bz = float(rows[i + 1][1]), float(rows[i + 1][2]), float(rows[i + 1][3])
            dx, dy, dz = bx - ax, by - ay, bz - az
            len2 = dx * dx + dy * dy + dz * dz
            s = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / len2)) if len2 > 1e-8 else 0.0
            cx, cy, cz = ax + dx * s, ay + dy * s, az + dz * s
            d2 = (px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_t = float(rows[i][0]) + (float(rows[i + 1][0]) - float(rows[i][0])) * s
        ghost_elapsed = best_t
    p_elapsed = float(player_elapsed) if player_elapsed is not None else t
    return {
        "time": t,
        "duration": duration,
        "x": float(a[1]) + (float(b[1]) - float(a[1])) * u,
        "y": float(a[2]) + (float(b[2]) - float(a[2])) * u,
        "z": float(a[3]) + (float(b[3]) - float(a[3])) * u,
        "yaw": yaw,
        "ghostElapsed": ghost_elapsed,
        "playerElapsed": p_elapsed,
        "deltaSec": ghost_elapsed - p_elapsed,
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
    room: str | None = None,
    relay: str | None = None,
    backend: str | None = None,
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
    if room:
        attrs.append(f'room="{html.escape(room, quote=True)}"')
    if relay:
        attrs.append(f'relay="{html.escape(relay, quote=True)}"')
    if backend:
        attrs.append(f'backend="{html.escape(backend, quote=True)}"')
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
        "scene_format_max": SCENE_V7_VERSION,
        "title": title,
        "entry_html": destination.name,
        "og_image": og_image or "",
        "streamed_assets": assets,
        "streamed_asset_count": len(assets),
        "mobile_vram_budget_mb": MOBILE_VRAM_BUDGET_MB,
        "downgrades": meta.get("downgrades") or [],
        "custom_shader_native_webgl2": bool(meta.get("custom_shader_native_webgl2", False)),
        "custom_shader_native_webgpu": bool(meta.get("custom_shader_native_webgpu", False)),
        "webgpu_tier1": True,
        "embed_snippet": embed_snippet,
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path
