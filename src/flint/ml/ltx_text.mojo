"""Native T5-XXL encoder for the active prompt tokens of LTX-Video 2B."""
from std.math import log
from flint.ml.ltx_layers import LtxWeights, add, attend, bf, gelu, normalize
from flint.ml.sentencepiece import SentencePiece
from flint.ml.tensor import Tensor


def ltx_text(root: String, prompt: String) raises -> Tensor:
    var sp = SentencePiece.load(root + "/spiece.model")
    var ids = sp.encode(prompt)
    # LTX's reference tokenizer reserves one position for EOS.
    var count = min(len(ids) + 1, 256)
    var layers = LtxWeights(root + "/text.safetensors")
    var embeddings = layers.model.tensor_compact("shared.weight", [32128, 4096])
    var x = Tensor.zeros([count, 4096])
    for r in range(count):
        var id = 1 if r == count - 1 else ids[r]
        for c in range(4096):
            x.f[r * 4096 + c] = embeddings.fget(id * 4096 + c)
    var buckets = layers.model.tensor(
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        [32, 64],
    )
    var bias = Tensor.zeros([count * count, 64])
    for r in range(count):
        for s in range(count):
            var dist = abs(s - r)
            var bucket = dist if dist < 8 else min(
                15, 8 + Int(log(Float32(dist) / 8) / log(Float32(16)) * 8)
            )
            bucket += 16 if s > r else 0
            for h in range(64):
                bias.f[(r * count + s) * 64 + h] = buckets.f[bucket * 64 + h]
    for layer in range(24):
        var key = "encoder.block." + String(layer) + ".layer."
        var z = normalize(
            x, layers.model.tensor(key + "0.layer_norm.weight", [4096]), 1e-6
        )
        var a = key + "0.SelfAttention."
        var q = layers.linear(z, a + "q", 4096, False)
        var k = layers.linear(z, a + "k", 4096, False)
        var v = layers.linear(z, a + "v", 4096, False)
        add(x, layers.linear(attend(q, k, v, bias), a + "o", 4096, False))
        z = normalize(
            x, layers.model.tensor(key + "1.layer_norm.weight", [4096]), 1e-6
        )
        var ff = key + "1.DenseReluDense."
        var hidden = layers.linear(z, ff + "wi_0", 10240, False)
        gelu(hidden)
        var up = layers.linear(z, ff + "wi_1", 10240, False)
        for i in range(len(hidden.f)):
            hidden.f[i] = bf(hidden.f[i] * up.f[i])
        add(x, layers.linear(hidden, ff + "wo", 4096, False))
    return normalize(
        x, layers.model.tensor("encoder.final_layer_norm.weight", [4096]), 1e-6
    )
