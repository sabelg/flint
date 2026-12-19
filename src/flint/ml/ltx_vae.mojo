"""Native LTX video decoder, using channels-last activations and tiled 3D convolution."""
from std.math import clamp, sqrt
from flint.ml.ltx_layers import LtxWeights, add, bf, modulate, silu
from flint.ml.tensor import Tensor


def conv(
    mut weights: LtxWeights,
    x: Tensor,
    t: Int,
    h: Int,
    w: Int,
    key: String,
    co: Int,
    causal: Bool = False,
) raises -> Tensor:
    var ci = x.shape[1]
    var output = Tensor.zeros([t * h * w, co])
    for first in range(0, t * h * w, 256):
        var n = min(256, t * h * w - first)
        var patches = Tensor.zeros([n, 27 * ci])
        for i in range(n):
            var p = first + i
            for dt in range(3):
                var frame = clamp(p // (w * h) + dt - (2 if causal else 1), 0, t - 1)
                for dy in range(3):
                    var yy = p // w % h + dy - 1
                    if yy < 0 or yy >= h:
                        continue
                    for dx in range(3):
                        var xx = p % w + dx - 1
                        if xx >= 0 and xx < w:
                            var src = ((frame * h + yy) * w + xx) * ci
                            var dst = (i * 27 + dt * 9 + dy * 3 + dx) * ci
                            for c in range(ci):
                                patches.f[dst + c] = x.f[src + c]
        var result = weights.linear(patches, key, co)
        for i in range(n * co):
            output.f[first * co + i] = result.f[i]
    return output^


def pixel_norm(mut x: Tensor):
    var width = x.shape[1]
    for i in range(x.shape[0]):
        var ss = Float32(0)
        for c in range(width):
            var v = x.f[i * width + c]
            ss += bf(v * v)
        var denom = bf(sqrt(bf(bf(ss / Float32(width)) + 1e-8)))
        for c in range(width):
            x.f[i * width + c] = bf(x.f[i * width + c] / denom)


def upsample(x: Tensor, projected: Tensor, t: Int, h: Int, w: Int) -> Tensor:
    var ci = x.shape[1]
    var co = ci // 2
    var y = Tensor.zeros([(t * 2 - 1) * h * w * 4, co])
    for row in range(y.shape[0]):
        var f = row // (h * w * 4) + 1
        var yy = row // (2 * w) % (2 * h)
        var xx = row % (2 * w)
        var p = (f // 2 * h + yy // 2) * w + xx // 2
        var phase = f % 2 * 4 + yy % 2 * 2 + xx % 2
        for c in range(co):
            y.f[row * co + c] = bf(
                projected.f[(p * co + c) * 8 + phase]
                + x.f[p * ci + c % (ci // 8) * 8 + phase]
            )
    return y^


def decode_video(
    mut weights: LtxWeights,
    latents: Tensor,
    frames: Int,
    height: Int,
    width: Int,
) raises -> List[List[UInt32]]:
    var t = frames
    var h = height
    var w = width
    var prefix = String("vae.decoder.")
    var mean = weights.model.tensor(
        "vae.per_channel_statistics.mean-of-means", [128]
    )
    var stddev = weights.model.tensor(
        "vae.per_channel_statistics.std-of-means", [128]
    )
    var z = latents.copy()
    for i in range(len(z.f)):
        z.f[i] = bf(z.f[i] * stddev.f[i % 128] + mean.f[i % 128])
    var x = conv(weights, z, t, h, w, prefix + "conv_in.conv", 1024)
    var time = (
        Float32(0.05)
        * weights.model.tensor(prefix + "timestep_scale_multiplier", [1]).f[0]
    )
    for g in range(4):
        var key = prefix + "up_blocks." + String(2 * g) + "."
        var ch = x.shape[1]
        var embed = weights.time_embedding(
            time, key + "time_embedder.timestep_embedder", 4 * ch
        )
        for layer in range(5):
            var block = key + "res_blocks." + String(layer) + "."
            var table = weights.model.tensor(
                block + "scale_shift_table", [4, ch]
            )
            add(table, embed)
            var y = x.copy()
            pixel_norm(y)
            modulate(y, table, 0, 1)
            silu(y)
            y = conv(weights, y, t, h, w, block + "conv1.conv", ch)
            pixel_norm(y)
            modulate(y, table, 2, 3)
            silu(y)
            add(x, conv(weights, y, t, h, w, block + "conv2.conv", ch))
        if g < 3:
            var up = conv(
                weights,
                x,
                t,
                h,
                w,
                prefix + "up_blocks." + String(g * 2 + 1) + ".conv.conv",
                ch * 4,
            )
            x = upsample(x, up, t, h, w)
            t = t * 2 - 1
            h *= 2
            w *= 2
    pixel_norm(x)
    var table = weights.model.tensor(
        prefix + "last_scale_shift_table", [2, 128]
    )
    add(
        table,
        weights.time_embedding(
            time, prefix + "last_time_embedder.timestep_embedder", 256
        ),
    )
    modulate(x, table, 0, 1)
    silu(x)
    var rgb = conv(weights, x, t, h, w, prefix + "conv_out.conv", 48)
    var result = List[List[UInt32]]()
    for f in range(t):
        var pixels = List[UInt32](capacity=w * h * 16)
        for yy in range(h * 4):
            for xx in range(w * 4):
                var start = (
                    ((f * h + yy // 4) * w + xx // 4) * 48
                    + (xx % 4) * 4
                    + yy % 4
                )
                var pixel = UInt32(0xFF000000)
                for c in range(3):
                    var value = clamp(
                        rgb.f[start + c * 16] * 0.5 + 0.5,
                        Float32(0),
                        Float32(1),
                    )
                    pixel |= UInt32(Int(value * 255)) << UInt32(16 - c * 8)
                pixels.append(pixel)
        result.append(pixels^)
    return result^
