"""Area F round 2 + v37 Stream 5: parallel file-read + image decode for the glTF / GLB loader.

Gathers every unique texture's image source (confined external `.gltf` file path, in-memory GLB
`bufferView` byte span, or inline `data:` URI bytes) and reads+decodes them in parallel on a
`JobPool`, largest first (LPT scheduling across all online cores). Each job writes only its own
output slot, so the decoded model is identical to the serial loop.
`FLINT_SOTA_PARALLEL_DECODE=0` keeps the decode on the calling thread.

Lives in `flint.assets` (not `flint.render`) because the loader must not import the renderer.
"""
from std.collections import List
from std.ffi import external_call
from std.math import max, min
from flint.core.detsort import stable_order
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool
from flint.core.safe_fs import ConfinedPath, SAFE_FS_OK, read_confined_regular
from flint.platform.os import env_now
from flint.assets.image import NativeImage
from flint.assets.jpeg import decode_image_auto
from flint.assets.ktx2 import (
    KTX2_TARGET_NATIVE,
    VK_FORMAT_R8G8B8A8_SRGB,
    VK_FORMAT_R8G8B8A8_UNORM,
    decode_ktx2_gpu,
    decode_ktx2_gpu_with_pool,
    default_ktx2_gpu_target,
    is_ktx2_magic,
)
from flint.assets.model import NativeTexture


struct _DecodeCtx(Movable):
    var blobs: Int  # List[List[UInt8]]
    var order: Int  # List[Int]
    var out: Int  # List[NativeImage]
    var max_dim: Int

    def __init__(out self):
        self.blobs = 0
        self.order = 0
        self.out = 0
        self.max_dim = 4096


def _decode_worker(ctx_addr: Int, job: Int):
    var c = Pointer[_DecodeCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var blobs = Pointer[List[List[UInt8]], ImmutAnyOrigin](unsafe_from_address=c[].blobs)
    var order = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c[].order)
    var out = Pointer[List[NativeImage], MutAnyOrigin](unsafe_from_address=c[].out)
    var i = order[][job]
    if len(blobs[][i]) > 0:
        out[][i] = decode_image_auto(blobs[][i], c[].max_dim)


def sota_decode_threads() -> Int:
    var e = env_now("FLINT_SOTA_PARALLEL_DECODE")
    if e == "0":
        return 0
    var logical = Int(external_call["sysconf", Int64](Int32(84)))  # _SC_NPROCESSORS_ONLN
    return max(0, min(31, logical - 1))


def sota_decode_images(blobs: List[List[UInt8]], max_dim: Int) -> List[NativeImage]:
    """`decode_image_auto(blobs[i], max_dim)` for every i (empty blob -> invalid image)."""
    var n = len(blobs)
    var out = List[NativeImage](length=n, fill=NativeImage())
    var busy = 0
    for b in blobs:
        if len(b) > 0:
            busy += 1
    var threads = min(sota_decode_threads(), busy - 1)
    if threads <= 0:
        for i in range(n):
            if len(blobs[i]) > 0:
                out[i] = decode_image_auto(blobs[i], max_dim)
        return out^
    var neg = List[Int](capacity=n)
    for b in blobs:
        neg.append(-len(b))
    var order = stable_order(neg)
    var pool = JobPool()
    _ = pool.start(threads)
    var ctx = _DecodeCtx()
    ctx.blobs = Int(Pointer(to=blobs))
    ctx.order = Int(Pointer(to=order))
    ctx.out = Int(Pointer(to=out))
    ctx.max_dim = max_dim
    run_parallel_ctx(pool, n, ctx, _decode_worker)
    _ = len(order)
    pool.stop()
    return out^


# ---------------------------------------------------------------------------------------------
# Unified glTF / GLB parallel image-source reader + decoder (files, binary spans, inline bytes)
# ---------------------------------------------------------------------------------------------

comptime SOTA_IMG_SRC_NONE = 0
comptime SOTA_IMG_SRC_SPAN = 1
comptime SOTA_IMG_SRC_BYTES = 2
comptime SOTA_IMG_SRC_FILE = 3


struct SotaImageSource(Copyable, Movable):
    var kind: Int
    var span_offset: Int
    var span_length: Int
    var est_bytes: Int
    var mime: String
    var bytes: List[UInt8]
    var confined: ConfinedPath

    def __init__(out self):
        self.kind = SOTA_IMG_SRC_NONE
        self.span_offset = 0
        self.span_length = 0
        self.est_bytes = 0
        self.mime = String()
        self.bytes = List[UInt8]()
        self.confined = ConfinedPath()


def _sniff_mime_fast(data: List[UInt8]) -> String:
    if len(data) >= 3 and data[0] == 0xFF and data[1] == 0xD8:
        return "image/jpeg"
    if len(data) >= 4 and data[0] == 0x89 and data[1] == 0x50 and data[2] == 0x4E and data[3] == 0x47:
        return "image/png"
    if len(data) >= 12 and data[0] == 0x52 and data[1] == 0x49 and data[8] == 0x57 and data[9] == 0x45:
        return "image/webp"
    if len(data) >= 12 and data[0] == 0xAB and data[1] == 0x4B and data[2] == 0x54 and data[3] == 0x58:
        return "image/ktx2"
    if len(data) >= 4 and data[0] == 0x44 and data[1] == 0x44 and data[2] == 0x53:
        return "image/vnd-ms.dds"
    return ""


def _decode_bytes_to_texture(
    var bytes: List[UInt8],
    mime_in: String,
    max_dim: Int,
    ktx2_target: Int,
    ktx2_pool_addr: Int,
) -> NativeTexture:
    var texture = NativeTexture()
    if len(bytes) == 0:
        return texture^
    var mime = mime_in
    if is_ktx2_magic(bytes):
        var eff_target = (
            default_ktx2_gpu_target() if ktx2_target == KTX2_TARGET_NATIVE else ktx2_target
        )
        var gpu = (
            decode_ktx2_gpu_with_pool(
                bytes,
                eff_target,
                Pointer[JobPool, MutAnyOrigin](unsafe_from_address=ktx2_pool_addr)[unsafe_offset=0],
            )
            if ktx2_pool_addr != 0
            else decode_ktx2_gpu(bytes, eff_target)
        )
        if gpu.valid and len(gpu.mips) > 0:
            texture.width = gpu.width
            texture.height = gpu.height
            texture.gpu_vk_format = gpu.vk_format
            texture.gpu_passthrough = gpu.passthrough
            texture.gpu_mips = List[List[UInt8]](capacity=len(gpu.mips))
            for m in range(len(gpu.mips)):
                texture.gpu_mips.append(gpu.mips[m].data.copy())
            texture.encoded = bytes^
            texture.mime = mime if mime.byte_length() > 0 else String("image/ktx2")
            if (
                (gpu.vk_format == VK_FORMAT_R8G8B8A8_UNORM or gpu.vk_format == VK_FORMAT_R8G8B8A8_SRGB)
                and len(gpu.mips[0].data) >= gpu.width * gpu.height * 4
            ):
                var npix = gpu.width * gpu.height
                texture.pixels = List[UInt32](capacity=npix)
                ref raw0 = gpu.mips[0].data
                for pi in range(npix):
                    var o = pi * 4
                    texture.pixels.append(
                        (UInt32(raw0[o + 3]) << UInt32(24))
                        | (UInt32(raw0[o]) << UInt32(16))
                        | (UInt32(raw0[o + 1]) << UInt32(8))
                        | UInt32(raw0[o + 2])
                    )
            return texture^
    var decoded = decode_image_auto(bytes, max_dim)
    if decoded.valid:
        texture.width = decoded.width
        texture.height = decoded.height
        swap(texture.pixels, decoded.pixels)
    else:
        if mime.byte_length() == 0:
            mime = _sniff_mime_fast(bytes)
        texture.encoded = bytes^
        texture.mime = mime
    return texture^


struct _SourceDecodeCtx(Movable):
    var sources: Int  # List[SotaImageSource]
    var binary: Int  # List[UInt8]
    var order: Int  # List[Int]
    var out: Int  # List[NativeTexture]
    var read_ok: Int  # List[Bool]
    var max_dim: Int
    var ktx2_target: Int
    var ktx2_pool_addr: Int

    def __init__(out self):
        self.sources = 0
        self.binary = 0
        self.order = 0
        self.out = 0
        self.read_ok = 0
        self.max_dim = 4096
        self.ktx2_target = KTX2_TARGET_NATIVE
        self.ktx2_pool_addr = 0


def _decode_one_source(
    ref src: SotaImageSource,
    ref binary: List[UInt8],
    max_dim: Int,
    ktx2_target: Int,
    ktx2_pool_addr: Int,
) -> Tuple[NativeTexture, Bool]:
    if src.kind == SOTA_IMG_SRC_NONE:
        return (NativeTexture(), True)
    var bytes = List[UInt8]()
    if src.kind == SOTA_IMG_SRC_FILE:
        var loaded = read_confined_regular(src.confined, 0x7FFFFFFF)
        if loaded[0] != SAFE_FS_OK or len(loaded[1]) == 0:
            return (NativeTexture(), False)
        swap(bytes, loaded[1])
    elif src.kind == SOTA_IMG_SRC_SPAN:
        if src.span_offset >= 0 and src.span_length > 0 and src.span_offset <= len(binary) and src.span_length <= len(binary) - src.span_offset:
            bytes = List[UInt8](length=src.span_length, fill=0)
            _ = external_call["memcpy", Int](
                Int(bytes.unsafe_ptr()), Int(binary.unsafe_ptr()) + src.span_offset, src.span_length
            )
    elif src.kind == SOTA_IMG_SRC_BYTES:
        bytes = src.bytes.copy()
    if len(bytes) == 0:
        return (NativeTexture(), src.kind != SOTA_IMG_SRC_FILE)
    var tex = _decode_bytes_to_texture(bytes^, src.mime, max_dim, ktx2_target, ktx2_pool_addr)
    return (tex^, True)


def _source_decode_worker(ctx_addr: Int, job: Int):
    var c = Pointer[_SourceDecodeCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var sources = Pointer[List[SotaImageSource], ImmutAnyOrigin](unsafe_from_address=c[].sources)
    var binary = Pointer[List[UInt8], ImmutAnyOrigin](unsafe_from_address=c[].binary)
    var order = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=c[].order)
    var out = Pointer[List[NativeTexture], MutAnyOrigin](unsafe_from_address=c[].out)
    var read_ok = Pointer[List[Bool], MutAnyOrigin](unsafe_from_address=c[].read_ok)
    var i = order[][job]
    var res = _decode_one_source(sources[][i], binary[], c[].max_dim, c[].ktx2_target, c[].ktx2_pool_addr)
    swap(out[][i], res[0])
    read_ok[][i] = res[1]


def sota_decode_image_sources(
    sources: List[SotaImageSource],
    binary: List[UInt8],
    max_dim: Int = 4096,
    ktx2_target: Int = KTX2_TARGET_NATIVE,
    pool_addr: Int = 0,
) -> Tuple[List[NativeTexture], List[Bool]]:
    """Reads and decodes all glTF/GLB image sources in parallel (largest-first on `JobPool`)."""
    var n = len(sources)
    var out = List[NativeTexture](length=n, fill=NativeTexture())
    var read_ok = List[Bool](length=n, fill=True)
    var busy = 0
    for i in range(n):
        if sources[i].kind != SOTA_IMG_SRC_NONE:
            busy += 1
    if busy == 0:
        return (out^, read_ok^)

    var neg = List[Int](capacity=n)
    for i in range(n):
        neg.append(-sources[i].est_bytes)
    var order = stable_order(neg)

    var max_threads = sota_decode_threads()
    if busy == 1 or max_threads <= 0:
        for j in range(n):
            var i = order[j]
            var res = _decode_one_source(sources[i], binary, max_dim, ktx2_target, pool_addr)
            swap(out[i], res[0])
            read_ok[i] = res[1]
        return (out^, read_ok^)

    var ctx = _SourceDecodeCtx()
    ctx.sources = Int(Pointer(to=sources))
    ctx.binary = Int(Pointer(to=binary))
    ctx.order = Int(Pointer(to=order))
    ctx.out = Int(Pointer(to=out))
    ctx.read_ok = Int(Pointer(to=read_ok))
    ctx.max_dim = max_dim
    ctx.ktx2_target = ktx2_target
    # Avoid nested pool contention when dispatching across multiple worker threads simultaneously.
    ctx.ktx2_pool_addr = 0

    if pool_addr != 0:
        var ext_pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_addr)
        if ext_pool[].ready():
            run_parallel_ctx(ext_pool[], n, ctx, _source_decode_worker)
            _ = len(order)
            _ = len(binary)
            return (out^, read_ok^)

    var threads = min(max_threads, busy - 1)
    var pool = JobPool()
    _ = pool.start(threads)
    run_parallel_ctx(pool, n, ctx, _source_decode_worker)
    _ = len(order)
    _ = len(binary)
    pool.stop()
    return (out^, read_ok^)
