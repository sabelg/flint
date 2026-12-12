"""Encode a row-major PNG storyboard with the distilled LTX causal video VAE."""
from flint.assets.image import decode_png
from flint.ml.ltx_layers import LtxWeights, add, bf, silu
from flint.ml.ltx_vae import conv, pixel_norm
from flint.ml.tensor import Tensor
from flint.platform.os import file_size, read_bytes


def _packed_rgb(path: String, t: Int, h: Int, w: Int) raises -> Tensor:
    var cols = 1
    while cols * cols < t:
        cols += 1
    var rows = (t + cols - 1) // cols
    var size = file_size(path)
    if size <= 0 or size > rows * cols * h * w * 5 + 65536:
        raise Error("Invalid motion guide PNG size")
    var img = decode_png(read_bytes(path), max(cols * w, rows * h))
    if img.width != cols * w or img.height != rows * h or not img.valid:
        raise Error(
            "The guide must contain the requested frames in a row-major square grid"
        )
    var x = Tensor.zeros([t * (h // 4) * (w // 4), 48])
    for f in range(t):
        for y in range(h):
            for xx in range(w):
                var pixel = img.pixels[
                    (f // cols * h + y) * img.width + f % cols * w + xx
                ]
                var at = (
                    ((f * (h // 4) + y // 4) * (w // 4) + xx // 4) * 48
                    + xx % 4 * 4
                    + y % 4
                )
                for c in range(3):
                    var byte = (pixel >> UInt32(16 - 8 * c)) & 255
                    x.f[at + c * 16] = bf(Float32(byte) / 127.5 - 1)
    return x^


@always_inline
def _phase_row(
    f: Int, y: Int, x: Int, phase: Int, side: Int, h: Int, w: Int
) -> Int:
    return (
        ((f + phase // (side * side)) * h + y + phase // side % side) * w
        + x
        + phase % side
    )


def _downsample(
    mut weights: LtxWeights,
    x: Tensor,
    t: Int,
    h: Int,
    w: Int,
    st: Int,
    sh: Int,
    key: String,
) raises -> Tensor:
    var ci = x.shape[1]
    var co = 2 * ci
    var phases = st * sh * sh
    var group = phases // 2
    var pad = st - 1
    var padded = Tensor.zeros([(t + pad) * h * w, ci])
    var frame_size = h * w * ci
    for f in range(t + pad):
        var source = max(0, f - pad) * frame_size
        for i in range(frame_size):
            padded.f[f * frame_size + i] = x.f[source + i]
    var proj = conv(weights, padded, t + pad, h, w, key, co // phases, True)
    var ow = w // sh
    var oh = h // sh
    var y = Tensor.zeros([((t + pad) // st) * oh * ow, co])
    for row in range(y.shape[0]):
        var f = row // (oh * ow) * st
        var yy = row // ow % oh * sh
        var xx = row % ow * sh
        for c in range(co):
            var skip = Float32(0)
            for g in range(group):
                var channel = c * group + g
                var phase = channel % phases
                var p = _phase_row(f, yy, xx, phase, sh, h, w)
                skip += padded.f[p * ci + channel // phases]
            var phase = c % phases
            var p = _phase_row(f, yy, xx, phase, sh, h, w)
            y.f[row * co + c] = bf(
                bf(skip / Float32(group))
                + proj.f[p * (co // phases) + c // phases]
            )
    return y^


def encode_guide(
    model_dir: String,
    path: String,
    frames: Int,
    height: Int,
    width: Int,
) raises -> Tensor:
    var rgb = _packed_rgb(path, frames, height, width)
    var weights = LtxWeights(model_dir + "/encoder.safetensors")
    var t = frames
    var h = height // 4
    var w = width // 4
    var prefix = String("vae.encoder.")
    var x = conv(weights, rgb, t, h, w, prefix + "conv_in.conv", 128, True)
    var depths: List[Int] = [4, 6, 6, 2, 2]
    for g in range(len(depths)):
        var key = prefix + "down_blocks." + String(2 * g) + ".res_blocks."
        var channels = x.shape[1]
        for layer in range(depths[g]):
            var block = key + String(layer)
            var y = x.copy()
            pixel_norm(y)
            silu(y)
            y = conv(weights, y, t, h, w, block + ".conv1.conv", channels, True)
            pixel_norm(y)
            silu(y)
            add(
                x,
                conv(
                    weights, y, t, h, w, block + ".conv2.conv", channels, True
                ),
            )
        if g < 4:
            var st = 1 if g == 0 else 2
            var sh = 1 if g == 1 else 2
            x = _downsample(
                weights,
                x,
                t,
                h,
                w,
                st,
                sh,
                prefix + "down_blocks." + String(2 * g + 1) + ".conv.conv",
            )
            t = (t + st - 1) // st
            h //= sh
            w //= sh
    pixel_norm(x)
    silu(x)
    var posterior = conv(
        weights, x, t, h, w, prefix + "conv_out.conv", 129, True
    )
    var mu = weights.model.tensor(
        "vae.per_channel_statistics.mean-of-means", [128]
    )
    var stddev = weights.model.tensor(
        "vae.per_channel_statistics.std-of-means", [128]
    )
    var z = Tensor.zeros([t * h * w, 128])
    for r in range(z.shape[0]):
        for c in range(128):
            z.f[r * 128 + c] = bf(
                bf(posterior.f[r * 129 + c] - mu.f[c]) / stddev.f[c]
            )
    return z^
