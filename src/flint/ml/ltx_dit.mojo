"""LTX-Video 2B v0.9.6 distilled text-conditioned velocity prediction."""
from std.math import cos, exp, log, sin
from flint.ml.tensor import Tensor
from flint.ml.ltx_layers import (
    LtxWeights,
    add,
    bf,
    gate_add,
    gelu,
    modulate,
    normalize,
    silu,
)

comptime PREFIX = "model.diffusion_model."


def ltx_angles(frames: Int, height: Int, width: Int, fps: Int) -> Tensor:
    # Checkpoint interleaves time, Y and X frequencies after two identity channels.
    var angles = Tensor.zeros([frames * height * width, 2048])
    for i in range(angles.shape[0]):
        angles.f[i * 2048] = 1
        var t = Float32(max((i // (width * height)) * 8 - 7, 0)) / Float32(
            fps * 20
        )
        var y = Float32((i // width) % height * 32) / 2048
        var x = Float32(i % width * 32) / 2048
        for g in range(341):
            var frequency = (
                exp(log(Float32(10000)) * Float32(g) / 340) * 1.5707963267948966
            )
            for axis in range(3):
                var pos = t if axis == 0 else (y if axis == 1 else x)
                var angle = frequency * (2 * pos - 1)
                var j = i * 2048 + 2 + 6 * g + 2 * axis
                angles.f[j] = bf(cos(angle))
                angles.f[j + 1] = bf(sin(angle))
    return angles^


def rotate(mut x: Tensor, angles: Tensor):
    for i in range(0, len(x.f), 2):
        var a = x.f[i]
        var b = x.f[i + 1]
        var c = angles.f[i]
        var s = angles.f[i + 1]
        x.f[i] = bf(bf(a * c) - bf(b * s))
        x.f[i + 1] = bf(bf(b * c) + bf(a * s))


def caption(mut weights: LtxWeights, text: Tensor) raises -> Tensor:
    var key = String(PREFIX) + "caption_projection."
    var x = weights.linear(text, key + "linear_1", 2048)
    gelu(x)
    return weights.linear(x, key + "linear_2", 2048)


def attention(
    mut weights: LtxWeights,
    x: Tensor,
    context: Tensor,
    key: String,
    angles: Tensor,
) raises -> Tensor:
    var q = normalize(
        weights.linear(x, key + "to_q", 2048),
        weights.model.tensor(key + "q_norm.weight", [2048]),
        1e-5,
    )
    var k = normalize(
        weights.linear(context, key + "to_k", 2048),
        weights.model.tensor(key + "k_norm.weight", [2048]),
        1e-5,
    )
    if len(angles.f):
        rotate(q, angles)
        rotate(k, angles)
    var v = weights.linear(context, key + "to_v", 2048)
    var mixed = weights.video_attention(q, k, v)
    return weights.linear(mixed, key + "to_out.0", 2048)


def predict_velocity(
    mut weights: LtxWeights,
    latent: Tensor,
    text: Tensor,
    angles: Tensor,
    sigma: Float32,
) raises -> Tensor:
    var prefix = String(PREFIX)
    var emb = weights.time_embedding(
        sigma * 1000, prefix + "adaln_single.emb.timestep_embedder", 2048
    )
    var activated = emb.copy()
    silu(activated)
    var ada = weights.linear(activated, prefix + "adaln_single.linear", 12288)
    var x = weights.linear(latent, prefix + "patchify_proj", 2048)
    for layer in range(28):
        var key = prefix + "transformer_blocks." + String(layer) + "."
        var table = weights.model.tensor(key + "scale_shift_table", [6, 2048])
        add(table, ada)
        var z = normalize(x, Tensor(), 1e-6)
        modulate(z, table, 0, 1)
        gate_add(x, attention(weights, z, z, key + "attn1.", angles), table, 2)
        var cross = attention(weights, x, text, key + "attn2.", Tensor())
        add(x, cross)
        z = normalize(x, Tensor(), 1e-6)
        modulate(z, table, 3, 4)
        var hidden = weights.linear(z, key + "ff.net.0.proj", 8192)
        gelu(hidden)
        gate_add(x, weights.linear(hidden, key + "ff.net.2", 2048), table, 5)
    var table = weights.model.tensor(prefix + "scale_shift_table", [2, 2048])
    for i in range(len(table.f)):
        table.f[i] = bf(table.f[i] + emb.f[i % 2048])
    var z = normalize(x, Tensor(), 1e-6, True)
    modulate(z, table, 0, 1)
    return weights.linear(z, prefix + "proj_out", 128)
