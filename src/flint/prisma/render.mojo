"""Native CPU and MAX dispatch. Only the display path applies the guide filter."""
from std.math import exp, abs, isfinite
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from flint.platform.max_context import open_max_context
from flint.assets.image import encode_png, linear_to_srgb_u8
from flint.ml.depth.export import encode_exr
from flint.core.math import Vec3
from flint.core.jobs import JobPool, default_worker_count
from flint.core.ecs import run_parallel_ctx
from flint.prisma.files import save_new
from flint.prisma.geometry import require
from flint.prisma.trace import pixel, FP, luma, sat
from flint.prisma.accel import HEADER


def _kernel(b: FP, dst: FP, width: Int32, start: Int32, stop: Int32):
    var i = Int(global_idx.x)
    if i < Int(width) * Int(width):
        pixel(b, dst, i, Int(width), Int(start), Int(stop))


@fieldwise_init
struct _Rows(Movable):
    var data: Int
    var dst: Int
    var width: Int
    var spp: Int


def _row(address: Int, y: Int):
    var ctx = Pointer[_Rows, ImmAnyOrigin](unsafe_from_address=address)
    var w = ctx[].width
    for i in range(y * w, (y + 1) * w):
        pixel(FP(unsafe_from_address=ctx[].data), FP(unsafe_from_address=ctx[].dst), i, w, 0, ctx[].spp)


def render(
    data: List[Float32],
    width: Int,
    spp: Int,
    gpu: Bool = True,
    batch: Int = 8,
    workers: Int = 0,
    progressive: String = "",
) raises -> List[Float32]:
    """Trace a packed scene from pack_scene. Return unnormalized RGB and guides."""
    require(1 <= width <= 4096 and 1 <= spp <= 65536 and 1 <= batch <= 65536, "Invalid render dimensions")
    require(len(data) >= HEADER and data[13] >= 1 and data[28] >= 1, "Invalid scene buffer")
    require(0 <= workers <= 128 and (not gpu or workers == 0), "Workers apply to CPU only")
    require(progressive == "" or (gpu and spp > 1), "Checkpoints need MAX and at least two samples")
    var count = width * width
    var result = List[Float32](length=count * 9, fill=0)
    if gpu:
        var ctx = open_max_context()
        var host = ctx.enqueue_create_host_buffer[DType.float32](len(data))
        for i in range(len(data)):
            host[i] = data[i]
        var scene = ctx.enqueue_create_buffer[DType.float32](len(data))
        var device = ctx.enqueue_create_buffer[DType.float32](len(result))
        var film = ctx.enqueue_create_host_buffer[DType.float32](len(result))
        ctx.enqueue_copy(scene, host)
        var start = 0
        var checkpoint = 1
        while start < spp:
            var stop = min(spp, start + batch)
            if progressive != "" and checkpoint <= 64:
                stop = min(stop, checkpoint)
            ctx.enqueue_function[_kernel](
                FP(unsafe_from_address=Int(scene.unsafe_ptr())),
                FP(unsafe_from_address=Int(device.unsafe_ptr())),
                Int32(width),
                Int32(start),
                Int32(stop),
                grid_dim=(count + 127) // 128,
                block_dim=128,
            )
            start = stop
            if progressive != "" and stop == checkpoint and stop < spp and checkpoint <= 64:
                ctx.enqueue_copy(film, device)
                ctx.synchronize()
                for i in range(len(result)):
                    result[i] = film[i]
                var name = String("00" if stop < 10 else "0") + String(stop) + ".ppm"
                save_new(
                    progressive + "/" + name,
                    develop(result, width, stop, data[21], False, "ppm", data[16] > 0),
                )
                checkpoint *= 4
        ctx.enqueue_copy(film, device)
        ctx.synchronize()
        _ = host[0]
        for i in range(len(result)):
            result[i] = film[i]
    else:
        var rows = _Rows(Int(data.unsafe_ptr()), Int(result.unsafe_ptr()), width, spp)
        var pool = JobPool()
        var n = default_worker_count() if workers == 0 else workers - 1
        require(pool.start(min(n, width - 1)), "Cannot start render workers")
        run_parallel_ctx(pool, width, rows, _row)
        pool.stop()
        _ = data[0]
    return result^


def average(raw: List[Float32], w: Int, spp: Int) raises -> List[Vec3]:
    require(w > 0 and w <= 4096 and spp > 0 and len(raw) == 9 * w * w)
    var image = List[Vec3](capacity=w * w)
    for i in range(0, len(raw), 9):
        var c = Vec3(raw[i], raw[i + 1], raw[i + 2]) * (1 / Float32(spp))
        require(isfinite(c.x) and isfinite(c.y) and isfinite(c.z), "Nonfinite radiance")
        image.append(c)
    return image^


def denoise(mut image: List[Vec3], raw: List[Float32], w: Int, spp: Int):
    var variance = List[Float32](capacity=w * w)
    for i in range(len(image)):
        var m = luma(image[i])
        variance.append(max(Float32(0), raw[9 * i + 3] / Float32(spp) - m * m) / Float32(max(1, spp - 1)))
    var buffer = List[Vec3](length=w * w, fill=Vec3())
    for step in [1, 2, 4]:
        for i in range(w * w):
            var a = i * 9
            var n = Vec3(raw[a + 4], raw[a + 5], raw[a + 6]) if raw[a + 8] != -1 else Vec3(0, 0, 1)
            var col = image[i]
            var total: Float32 = 1
            var bias = 0.002 + 0.014 * luma(col)
            for v in range(-2, 3):
                var y = i // w + v * step
                if y < 0 or y >= w:
                    continue
                for u in range(-2, 3):
                    var x = i % w + u * step
                    if x < 0 or x >= w or (u == 0 and v == 0):
                        continue
                    var j = y * w + x
                    var b = j * 9
                    if raw[b + 8] != raw[a + 8]:
                        continue
                    var m = Vec3(raw[b + 4], raw[b + 5], raw[b + 6]) if raw[b + 8] != -1 else Vec3(0, 0, 1)
                    var z = abs(raw[a + 7] - raw[b + 7]) / (0.5 + 0.018 * raw[a + 7] * Float32(step))
                    var delta = image[i] - image[j]
                    var sigma = (variance[i] + variance[j]) * 3 / Float32(step) + bias * bias
                    var weight = exp(
                        -0.55 * Float32(u * u + v * v)
                        - 12 * (1 - sat(n.dot(m)))
                        - z * z
                        - delta.dot(delta) / (3 * sigma)
                    )
                    col = col + image[j] * weight
                    total += weight
            buffer[i] = col * (1 / total)
        var old = image^
        image = buffer^
        buffer = old^


def channel(x: Float32, photographic: Bool) -> UInt32:
    if not photographic:
        var value = 1 - 0.44 * exp(-(x - 0.56) / 0.44) if x > 0.56 else x
        return UInt32(linear_to_srgb_u8(value))
    return UInt32(linear_to_srgb_u8(sat(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14))))


def develop(
    raw: List[Float32],
    w: Int,
    spp: Int,
    ev_gain: Float32,
    filter: Bool,
    kind: String,
    photographic: Bool = True,
) raises -> List[UInt8]:
    var image = average(raw, w, spp)
    if kind == "exr":
        var planes = List[List[Float32]]()
        for i in range(3):
            var p = List[Float32](capacity=w * w)
            for v in image:
                p.append(v.x if i == 0 else v.y if i == 1 else v.z)
            planes.append(p^)
        return encode_exr(["R", "G", "B"], planes, w, w)
    require(kind == "png" or kind == "ppm", "Expected PNG, PPM or EXR")
    var pixels = display(image^, raw, w, spp, ev_gain, filter, photographic)
    if kind == "ppm":
        var header = "P6\n" + String(w) + " " + String(w) + "\n255\n"
        var ppm = List[UInt8](header.as_bytes())
        for p in pixels:
            ppm.append(UInt8((p >> 16) & 255))
            ppm.append(UInt8((p >> 8) & 255))
            ppm.append(UInt8(p & 255))
        return ppm^
    return encode_png(pixels, w, w, "Flint Prisma")


def display(
    var image: List[Vec3],
    raw: List[Float32],
    w: Int,
    spp: Int,
    ev_gain: Float32,
    filter: Bool,
    photographic: Bool,
) raises -> List[UInt32]:
    require(1 <= w <= 4096 and spp > 0 and len(image) == w * w and len(raw) == 9 * w * w, "Invalid film")
    if filter and spp > 1:
        denoise(image, raw, w, spp)
    var pixels = List[UInt32](capacity=w * w)
    for v in image:
        var c = v * ev_gain
        var r = channel(c.x, photographic)
        var g = channel(c.y, photographic)
        var b = channel(c.z, photographic)
        pixels.append(0xFF000000 | (r << 16) | (g << 8) | b)
    return pixels^
