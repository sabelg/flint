"""CLIP ViT-L/14 text conditioning for TRELLIS Text XL, in Mojo 1.2.

TRELLIS conditions both of its flows on CLIP's `last_hidden_state`: 77 tokens, 768
wide, after the final LayerNorm, with no projection. Prompts are padded with the
end-of-text token to 77, as `max_length` padding does upstream.

`embed` adds CLIPTextModelWithProjection's pooled path (the first end-of-text token's
state through `text_projection`), the joint text / image space `flint.ml.trellis_clip`
scores renders in.
"""
from std.math import exp, sqrt
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.kimodo_text import KimodoTokenizer
from flint.ml.ops import layer_norm
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import Tensor
from flint.ml.vision_ops import weighted_linear

comptime CLIP_TOKENS: Int = 77
comptime CLIP_WIDTH: Int = 768
comptime _HEADS: Int = 12
comptime _DIM: Int = 64
comptime _START: Int = 49406
comptime _END: Int = 49407
comptime CLIP_EMBED: Int = 768


def clip_eos_index(ids: List[Int]) -> Int:
    """Where CLIP pools: the first end-of-text token, as `input_ids.argmax(-1)` picks."""
    for i in range(len(ids)):
        if ids[i] == _END:
            return i
    return len(ids) - 1


def clip_tokens(tokenizer: KimodoTokenizer, prompt: String) raises -> List[Int]:
    """CLIP token IDs for `prompt`, framed and padded to 77; "" gives the empty prompt."""
    var ids = List[Int]()
    if String(prompt.strip()).byte_length() == 0:
        ids.append(_START)
        ids.append(_END)
    else:
        ids = tokenizer.encode(prompt, clip=True)
    if len(ids) > CLIP_TOKENS:
        raise Error("The prompt is longer than CLIP's 77 tokens")
    while len(ids) < CLIP_TOKENS:
        ids.append(_END)
    return ids^


struct ClipTextEncoder(Movable):
    var weights: SafeTensorWeights
    var tokenizer: KimodoTokenizer
    var pool: JobPool

    def __init__(out self, clip_dir: String) raises:
        """`clip_dir` holds openai/clip-vit-large-patch14's model.safetensors and tokenizer.json."""
        self.weights = SafeTensorWeights(clip_dir + "/model.safetensors", 2 << 30)
        self.tokenizer = KimodoTokenizer(clip_dir + "/tokenizer.json")
        self.pool = JobPool()
        _ = self.pool.start(default_worker_count())

    def _norm(self, x: Tensor, key: String) raises -> Tensor:
        return layer_norm(
            x,
            self.weights.tensor(key + ".weight", [CLIP_WIDTH]),
            self.weights.tensor(key + ".bias", [CLIP_WIDTH]),
            True,
            1e-5,
        )

    def encode_ids(mut self, ids: List[Int]) raises -> Tensor:
        """[77, 768] hidden states for 77 token IDs."""
        if len(ids) != CLIP_TOKENS:
            raise Error("CLIP expects 77 token IDs")
        var table = self.weights.tensor("text_model.embeddings.token_embedding.weight", [49408, CLIP_WIDTH])
        var pos = self.weights.tensor("text_model.embeddings.position_embedding.weight", [CLIP_TOKENS, CLIP_WIDTH])
        var x = Tensor.zeros([CLIP_TOKENS, CLIP_WIDTH])
        for t in range(CLIP_TOKENS):
            if ids[t] < 0 or ids[t] >= 49408:
                raise Error("CLIP token ID out of range")
            for j in range(CLIP_WIDTH):
                x.f[t * CLIP_WIDTH + j] = table.f[ids[t] * CLIP_WIDTH + j] + pos.f[t * CLIP_WIDTH + j]
        for layer in range(12):
            var key = "text_model.encoder.layers." + String(layer) + "."
            var h = self._norm(x, key + "layer_norm1")
            var q = weighted_linear(self.weights, self.pool, h, key + "self_attn.q_proj", CLIP_WIDTH)
            var k = weighted_linear(self.weights, self.pool, h, key + "self_attn.k_proj", CLIP_WIDTH)
            var v = weighted_linear(self.weights, self.pool, h, key + "self_attn.v_proj", CLIP_WIDTH)
            var att = Tensor.zeros([CLIP_TOKENS, CLIP_WIDTH])
            var scores = List[Float32](length=CLIP_TOKENS, fill=0)
            for head in range(_HEADS):
                for i in range(CLIP_TOKENS):
                    var peak = -Float32.MAX
                    # Causal mask: token i attends to tokens 0..i.
                    for j in range(i + 1):
                        var dot: Float32 = 0
                        for d in range(_DIM):
                            dot += q.f[i * CLIP_WIDTH + head * _DIM + d] * k.f[j * CLIP_WIDTH + head * _DIM + d]
                        scores[j] = dot / sqrt(Float32(_DIM))
                        peak = max(peak, scores[j])
                    var total: Float32 = 0
                    for j in range(i + 1):
                        scores[j] = exp(scores[j] - peak)
                        total += scores[j]
                    for d in range(_DIM):
                        var acc: Float32 = 0
                        for j in range(i + 1):
                            acc += scores[j] * v.f[j * CLIP_WIDTH + head * _DIM + d]
                        att.f[i * CLIP_WIDTH + head * _DIM + d] = acc / total
            h = weighted_linear(self.weights, self.pool, att, key + "self_attn.out_proj", CLIP_WIDTH)
            for i in range(len(x.f)):
                x.f[i] += h.f[i]
            h = self._norm(x, key + "layer_norm2")
            h = weighted_linear(self.weights, self.pool, h, key + "mlp.fc1", 3072)
            for i in range(len(h.f)):
                # quick_gelu
                h.f[i] = h.f[i] / (1 + exp(Float32(-1.702) * h.f[i]))
            h = weighted_linear(self.weights, self.pool, h, key + "mlp.fc2", CLIP_WIDTH)
            for i in range(len(x.f)):
                x.f[i] += h.f[i]
        return self._norm(x, "text_model.final_layer_norm")

    def encode(mut self, prompt: String) raises -> Tensor:
        var ids = clip_tokens(self.tokenizer, prompt)
        return self.encode_ids(ids)

    def project(mut self, hidden: Tensor, ids: List[Int]) raises -> List[Float32]:
        """The 768-d projected text embedding from `encode_ids(ids)`'s hidden states."""
        if hidden.shape != [CLIP_TOKENS, CLIP_WIDTH]:
            raise Error("Expected [77, 768] CLIP hidden states")
        var row = Tensor.zeros([1, CLIP_WIDTH])
        var e = clip_eos_index(ids)
        for j in range(CLIP_WIDTH):
            row.f[j] = hidden.f[e * CLIP_WIDTH + j]
        var out = weighted_linear(self.weights, self.pool, row, "text_projection", CLIP_EMBED, False)
        return out.owned_floats()

    def embed(mut self, prompt: String) raises -> List[Float32]:
        """CLIP's projected (unnormalized) text embedding of `prompt`."""
        var ids = clip_tokens(self.tokenizer, prompt)
        var hidden = self.encode_ids(ids)
        return self.project(hidden, ids)
