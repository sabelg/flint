"""FLUX.2 klein base text-to-image in Mojo: Qwen3-8B states, the base denoiser with
classifier-free guidance, and the FLUX.2 VAE decoder.

Follows diffusers' Flux2KleinPipeline for the non-distilled base checkpoint:
the Qwen3 chat framing with thinking disabled, hidden states of layers 9/18/27
over a right-padded 512-token window, the empty prompt as the negative,
`noise = neg + g * (pos - neg)`, sigmas `linspace(1, 1/N, N)` shifted by the
empirical `mu` (exponential time shift), Euler flow-matching steps, and the
batch-norm de-normalization before decoding. Defaults are 1024 x 1024, 50
steps and guidance 4, as in the pipeline. The UltraTex modules provide the
denoiser (run without LoRA adapters, with dense attention), the Qwen3 encoder
and the VAE. Initial noise uses torch's CPU generator for a [1, 128, H/16, W/16]
tensor, so a seed can be replayed with a CPU `torch.Generator` in diffusers.
"""
from std.math import exp
from flint.assets.image import NativeImage
from flint.assets.json_write import json_quote
from flint.ml.qwen_tokenizer import QwenTokenizer
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import Tensor
from flint.ml.trellis_flow import TorchCpuRandom
from flint.ml.ultratex_attention import _precision
from flint.ml.ultratex_dit import UltraTexDiT
from flint.ml.ultratex_text import ultratex_text_batch
from flint.ml.ultratex_vae import UltraTexVAE


def flux2_subject_prompt(prompt: String) -> String:
    """Frame a description as one centred, full-body subject on plain white for clean cut-outs."""
    return (
        "A single "
        + prompt
        + ", one subject only, full body, entirely in frame, centered, standing in a neutral"
        " three-quarter view, isolated on a plain pure white background, soft even studio"
        " lighting, no ground shadow, no text, no border, high detail 3D game asset concept"
    )


def flux2_empirical_mu(image_seq_len: Int, steps: Int) -> Float64:
    """diffusers' `compute_empirical_mu` for FLUX.2."""
    var a1 = 8.73809524e-05
    var b1 = 1.89833333
    var a2 = 0.00016927
    var b2 = 0.45666666
    var seq = Float64(image_seq_len)
    if image_seq_len > 4300:
        return a2 * seq + b2
    var m200 = a2 * seq + b2
    var m10 = a1 * seq + b1
    var a = (m200 - m10) / 190.0
    var b = m200 - 200.0 * a
    return a * Float64(steps) + b


def flux2_sigmas(steps: Int, image_seq_len: Int) raises -> List[Float32]:
    """`steps + 1` noise levels from 1 to 0 after the exponential time shift."""
    if steps < 1:
        raise Error("FLUX.2 needs at least one step")
    var mu = exp(flux2_empirical_mu(image_seq_len, steps))
    var out = List[Float32]()
    for i in range(steps):
        var s = 1.0 - Float64(i) * (1.0 - 1.0 / Float64(steps)) / Float64(max(1, steps - 1))
        if steps == 1:
            s = 1.0
        out.append(Float32(mu / (mu + (1.0 / s - 1.0))))
    out.append(0)
    return out^


def flux2_noise(side: Int, seed: UInt32) raises -> Tensor:
    """torch.randn(1, 128, side/16, side/16) on the CPU generator, packed to [tokens, 128]."""
    var n = side // 16
    var rng = TorchCpuRandom(seed)
    var flat = rng.randn(128 * n * n)
    var out = Tensor.zeros([n * n, 128])
    for c in range(128):
        for p in range(n * n):
            out.f[p * 128 + c] = Float32(BFloat16(flat[c * n * n + p]))
    return out^


def _decoder_name(key: String) -> String:
    """Map a FLUX.2 VAE tensor name (diffusers or BFL `ae`) to the UltraTex decoder layout."""
    if key.startswith("post_quant_conv."):
        return key.copy()
    if not key.startswith("decoder."):
        return ""
    var name = String(key[byte=8:])
    for i in range(4):
        var level = String(i)
        var bfl = String(3 - i)
        name = name.replace("up_blocks." + level + ".resnets.", "up." + bfl + ".block.")
        name = name.replace("up_blocks." + level + ".upsamplers.0.", "up." + bfl + ".upsample.")
    name = name.replace("conv_shortcut.", "nin_shortcut.").replace("conv_norm_out.", "norm_out.")
    name = (
        name.replace("mid_block.resnets.0.", "mid.block_1.")
        .replace("mid_block.resnets.1.", "mid.block_2.")
        .replace("mid_block.attentions.0.", "mid.attn_1.")
    )
    name = name.replace(".attn_1.group_norm.", ".attn_1.norm.").replace(".attn_1.to_out.0.", ".attn_1.proj_out.")
    name = (
        name.replace(".attn_1.to_q.", ".attn_1.q.")
        .replace(".attn_1.to_k.", ".attn_1.k.")
        .replace(".attn_1.to_v.", ".attn_1.v.")
    )
    return name^


def flux2_decoder_weights(vae_path: String) raises -> SafeTensorWeights:
    """Rename the decoder tensors of a FLUX.2 autoencoder in memory (no copy on disk).

    Accepts the public diffusers `vae/diffusion_pytorch_model.safetensors` (BF16) and
    BFL's `ae.safetensors` (FP32). Only the header is rewritten; tensor bytes are reused.
    """
    var src = SafeTensorWeights(vae_path, 1 << 30)
    var root = src.header.root
    var entries = String("{")
    var count = 0
    for i in range(len(src.header.nodes[root].keys)):
        var key = src.header.nodes[root].keys[i]
        var name = _decoder_name(key)
        if name.byte_length() == 0:
            continue
        var node = src.header.nodes[root].children[i]
        var dims = src.header.object_get(node, "shape")
        var shape = List[Int]()
        for j in range(src.header.array_size(dims)):
            shape.append(src.header.integer(src.header.at(dims, j)))
        if ".attn_1." in name and len(shape) == 2:
            shape.extend([1, 1])
        var pair = src.header.object_get(node, "data_offsets")
        var text = String("[")
        for j in range(len(shape)):
            if j:
                text += ","
            text += String(shape[j])
        text += "]"
        if count:
            entries += ","
        entries += (
            json_quote(name)
            + ':{"dtype":'
            + json_quote(src.header.text(src.header.object_get(node, "dtype")))
            + ',"shape":'
            + text
            + ',"data_offsets":['
            + String(src.header.integer(src.header.at(pair, 0)))
            + ","
            + String(src.header.integer(src.header.at(pair, 1)))
            + "]}"
        )
        count += 1
    entries += "}"
    while entries.byte_length() % 8:
        entries += " "
    if count < 100:
        raise Error("Expected a FLUX.2 autoencoder with decoder weights: " + vae_path)
    var archive = List[UInt8](capacity=8 + entries.byte_length() + len(src.archive) - src.data_offset)
    comptime for j in range(8):
        archive.append(UInt8(UInt64(entries.byte_length()) >> UInt64(j * 8)))
    archive.extend(entries.as_bytes())
    archive.extend(src.archive[src.data_offset :])
    return SafeTensorWeights(archive^)


def flux2_vae(vae_path: String, use_gpu: Bool) raises -> UltraTexVAE:
    """The stock FLUX.2 decoder (not UltraTex's foreground decoder) with its latent statistics."""
    return UltraTexVAE(SafeTensorWeights(vae_path, 1 << 30), flux2_decoder_weights(vae_path), use_gpu)


def flux2_text_contexts(
    qwen_dir: String, prompt: String, use_gpu: Bool, verbose: Bool = False
) raises -> List[Tensor]:
    """[positive, negative] Qwen3-8B contexts, each [512, 12288]. The negative is the empty prompt."""
    var tok = QwenTokenizer(qwen_dir + "/tokenizer.json")
    var batch = List[List[Int]]()
    batch.append(tok.chat_ids(prompt))
    batch.append(tok.chat_ids(""))
    if verbose:
        print("Qwen3-8B: encoding", len(batch[0]), "prompt tokens and the empty negative")
    return ultratex_text_batch(qwen_dir, batch, use_gpu)


def flux2_sample(
    mut net: UltraTexDiT,
    positive: Tensor,
    negative: Tensor,
    var latents: Tensor,
    side: Int,
    steps: Int,
    guidance: Float32,
    verbose: Bool = False,
) raises -> Tensor:
    """Euler flow-matching from packed noise [(side/16)^2, 128] to a clean latent."""
    var n = side // 16
    var ids = Tensor.zeros([n * n, 4])
    for p in range(n * n):
        ids.f[p * 4 + 1] = Float32(p // n)
        ids.f[p * 4 + 2] = Float32(p % n)
    var sigmas = flux2_sigmas(steps, n * n)
    var cfg = guidance > 1 and len(negative.f) > 0
    var bf = net.bf16
    for step in range(steps):
        if verbose:
            print("FLUX.2 step", step + 1, "of", steps, "sigma", sigmas[step])
        var sigma = sigmas[step]
        var time = Float32(BFloat16(sigma * 1000)) / 1000
        var v = net.velocity(latents, ids, positive, time)
        if cfg:
            var neg = net.velocity(latents, ids, negative, time)
            for i in range(len(v.f)):
                var delta = _precision(v.f[i] - neg.f[i], bf)
                v.f[i] = _precision(neg.f[i] + _precision(guidance * delta, bf), bf)
        var dt = sigmas[step + 1] - sigma
        for i in range(len(latents.f)):
            latents.f[i] = Float32(BFloat16(latents.f[i] + dt * v.f[i]))
    return latents^


def flux2_decode(mut vae: UltraTexVAE, latents: Tensor, side: Int) raises -> NativeImage:
    """Decode packed latents to an opaque RGB image."""
    var n = side // 16
    var z = Tensor.zeros([n, n, 128])
    for i in range(len(z.f)):
        z.f[i] = latents.f[i]
    var image = vae.decode(z)
    var out = NativeImage()
    out.valid = True
    out.width = image.shape[1]
    out.height = image.shape[0]
    out.pixels = List[UInt32](length=out.width * out.height, fill=0xFF000000)
    for i in range(out.width * out.height):
        var p = UInt32(0xFF000000)
        comptime for c in range(3):
            var v = (image.f[3 * i + c] * 0.5 + 0.5) * 255 + 0.5
            p |= UInt32(Int(max(Float32(0), min(Float32(255), v)))) << UInt32(8 * (2 - c))
        out.pixels[i] = p
    return out^


def flux2_text_to_image(
    prompt: String,
    qwen_dir: String,
    flux_path: String,
    vae_path: String,
    seed: UInt32 = 42,
    size: Int = 1024,
    steps: Int = 50,
    guidance: Float32 = 4,
    use_gpu: Bool = True,
    verbose: Bool = False,
    subject_framing: Bool = True,
) raises -> NativeImage:
    """Generate a `size` x `size` RGB image with FLUX.2 klein base 9B.

    Each stage frees its weights before the next one loads: Qwen3-8B (~16 GB), the
    9B denoiser (~18 GB), then the VAE.
    """
    if size < 256 or size > 2048 or size % 16 or steps < 1:
        raise Error("Expected a 256..2048 image size divisible by 16 and at least one step")
    var text = flux2_subject_prompt(prompt) if subject_framing else prompt.copy()
    if verbose:
        print("Prompt:", text)
    var contexts = flux2_text_contexts(qwen_dir, text, use_gpu, verbose)
    var net = UltraTexDiT(flux_path, "", ratio=1.0, use_gpu=use_gpu)
    var latents = flux2_sample(
        net, contexts[0], contexts[1], flux2_noise(size, seed), size, steps, guidance, verbose
    )
    _ = net^  # release the denoiser (host and device copies) before the VAE loads
    if verbose:
        print("Decoding the FLUX.2 latent")
    var vae = flux2_vae(vae_path, use_gpu)
    return flux2_decode(vae, latents, size)
