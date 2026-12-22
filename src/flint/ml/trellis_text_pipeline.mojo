"""Text to 3D with Microsoft TRELLIS Text XL, in pure Mojo 1.2.

    prompt -> CLIP ViT-L/14 text states (cond, and "" for guidance)
           -> sparse-structure flow, 25 Euler steps, CFG 7.5 on t in [0.5, 0.95]
           -> structure decoder: occupied voxels on 64^3
           -> structured-latent flow on those voxels, same sampler
           -> mesh decoder: FlexiCubes features on 256^3 -> mesh
           -> Gaussian decoder: 32 Gaussians per voxel -> colour baked into a texture atlas

Seeds follow `torch.manual_seed(seed)` on the CPU generator: the structure noise is
drawn first, then the latent noise, as TrellisTextTo3DPipeline does.

`generate_trellis_text_best` samples several seeds and keeps the model whose renders
CLIP ViT-L/14 matches best to the prompt (`flint.ml.trellis_clip`). It runs stage by
stage over all seeds, so the text is encoded once and each network's weights are
loaded onto the GPU once.

`fast_attention` runs the flows' attention on fp16 tensor cores (TrellisGpu
`tensor_core_attention`): much faster, but a seed no longer reproduces the default
float32-attention sample exactly.

`model_dir` is a TRELLIS-text-xlarge checkout (MIT): `ckpts/` with both text flows,
`shared/ckpts/` with the TRELLIS-image-large structure and mesh decoders, and `clip/`
with openai/clip-vit-large-patch14. Models stay outside the repository, see licenses/.
"""
from std.time import perf_counter_ns
from flint.assets.model import NativeModel
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.tensor import Tensor
from flint.ml.trellis2 import TrellisStructureDecoder, structure_coordinates
from flint.ml.trellis_decoder import TrellisMeshDecoder, subdivided_xyz
from flint.ml.trellis_flow import (
    TorchCpuRandom,
    TrellisLatentFlow,
    TrellisStructureFlow,
    sample_trellis_flow,
)
from flint.ml.trellis_gpu import TrellisGpu
from flint.ml.trellis_gaussians import (
    GaussianColorField,
    TrellisGaussians,
    bake_gaussian_texture,
    decode_trellis_gaussians,
    gaussian_vertex_colors,
)
from flint.ml.trellis_mesh import TrellisSurface, trellis_flexicubes, trellis_mesh, trellis_model
from flint.ml.trellis_clip import clip_score_embedding
from flint.ml.trellis_text import ClipTextEncoder, clip_tokens


def _denormalize(mut slat: Tensor):
    """TRELLIS-text-xlarge pipeline.json slat_normalization."""
    var mean: List[Float64] = [
        -2.1687545776367188, -0.004347046371549368, -0.13352349400520325, -0.08418072760105133,
        -0.5271206498146057, 0.7238689064979553, -1.1414450407028198, 1.2039363384246826,
    ]
    var std: List[Float64] = [
        2.377650737762451, 2.386378288269043, 2.124418020248413, 2.1748552322387695,
        2.663944721221924, 2.371192216873169, 2.6217446327209473, 2.684523105621338,
    ]
    for i in range(len(slat.f)):
        slat.f[i] = Float32(Float64(slat.f[i]) * std[i % 8] + mean[i % 8])


def _structure(
    mut gpu: TrellisGpu, root: String, cond: Tensor, neg: Tensor, var noise: Tensor, steps: Int, verbose: Bool
) raises -> Tensor:
    var flow = TrellisStructureFlow(gpu, root + "ckpts/ss_flow_txt_dit_XL_16l8_fp16.safetensors", cond, neg)
    var z = sample_trellis_flow(flow, gpu, noise^, steps, verbose)
    _ = flow.segments
    gpu.clear()
    return z^


def _latent(
    mut gpu: TrellisGpu, root: String, cond: Tensor, neg: Tensor, coords: Tensor, var x: Tensor, steps: Int, verbose: Bool
) raises -> Tensor:
    var flow = TrellisLatentFlow(gpu, root + "ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.safetensors", cond, neg, coords)
    var slat = sample_trellis_flow(flow, gpu, x^, steps, verbose)
    _ = flow.segments
    gpu.clear()
    _denormalize(slat)
    return slat^


def _features(mut gpu: TrellisGpu, root: String, slat: Tensor, coords: Tensor) raises -> Tensor:
    var decoder = TrellisMeshDecoder(root + "shared/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors")
    var feats = decoder.decode(gpu, slat, coords)
    gpu.clear()
    return feats^


def _seconds(t0: Int) -> String:
    return String((Int(perf_counter_ns()) - t0) // 1000000) + " ms"


struct TrellisLatent(Movable):
    """The denormalized structured latent [N, 8] on its [N, 4] 64^3 voxel coordinates."""

    var slat: Tensor
    var coords: Tensor

    def __init__(out self, var slat: Tensor, var coords: Tensor):
        self.slat = slat^
        self.coords = coords^


def trellis_text_latent(
    prompt: String,
    model_dir: String,
    seed: UInt32 = 42,
    steps: Int = 25,
    verbose: Bool = False,
    fast_attention: Bool = False,
) raises -> TrellisLatent:
    """Text encoding, sparse structure and structured latent for `prompt`."""
    if String(prompt.strip()).byte_length() == 0:
        raise Error("Describe the object to generate")
    var root = _root(model_dir)
    var t0 = Int(perf_counter_ns())
    var clip = ClipTextEncoder(root + "clip")
    var cond = clip.encode(prompt)
    var neg = clip.encode("")
    if verbose:
        print("[trellis] text encoded,", _seconds(t0))

    var gpu = TrellisGpu()
    gpu.tensor_core_attention = fast_attention
    var rng = TorchCpuRandom(seed)
    var noise = Tensor.floats([8, 16, 16, 16], rng.randn(8 * 4096))
    t0 = Int(perf_counter_ns())
    var z = _structure(gpu, root, cond, neg, noise^, steps, verbose)
    var pool = JobPool()
    _ = pool.start(default_worker_count())
    var dec = TrellisStructureDecoder(root + "shared/ckpts/ss_dec_conv3d_16l8_fp16.safetensors")
    var coords = structure_coordinates(dec.decode(pool, z), 64)
    var n = coords.shape[0]
    if n == 0:
        raise Error("TRELLIS found no occupied voxels for this prompt")
    if verbose:
        print("[trellis] structure:", n, "voxels,", _seconds(t0))

    t0 = Int(perf_counter_ns())
    var x = Tensor.floats([n, 8], rng.randn(8 * n))
    var slat = _latent(gpu, root, cond, neg, coords, x^, steps, verbose)
    if verbose:
        print("[trellis] structured latent,", _seconds(t0))
    return TrellisLatent(slat^, coords^)


def _root(model_dir: String) -> String:
    var root = model_dir
    if not root.endswith("/"):
        root += "/"
    return root


def trellis_latent_surface(latent: TrellisLatent, model_dir: String, verbose: Bool = False) raises -> TrellisSurface:
    """Mesh decoder plus FlexiCubes: every dual vertex, mesh-head colours and triangles."""
    var t0 = Int(perf_counter_ns())
    var gpu = TrellisGpu()
    var feats = _features(gpu, _root(model_dir), latent.slat, latent.coords)
    var surface = trellis_flexicubes(subdivided_xyz(latent.coords, 2), feats)
    if verbose:
        print("[trellis] mesh:", surface.vertex_count(), "vertices,", surface.face_count(), "faces,", _seconds(t0))
    return surface^


def trellis_latent_gaussians(latent: TrellisLatent, model_dir: String, verbose: Bool = False) raises -> TrellisGaussians:
    """The Gaussian decoder's 32 Gaussians per voxel (TRELLIS frame)."""
    var t0 = Int(perf_counter_ns())
    var gpu = TrellisGpu()
    var g = decode_trellis_gaussians(
        gpu, _root(model_dir) + "shared/ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors", latent.slat, latent.coords
    )
    gpu.clear()
    if verbose:
        print("[trellis] gaussians:", g.count(), _seconds(t0))
    return g^


def trellis_text_surface(
    prompt: String,
    model_dir: String,
    seed: UInt32 = 42,
    steps: Int = 25,
    verbose: Bool = False,
    fast_attention: Bool = False,
) raises -> TrellisSurface:
    """The raw FlexiCubes surface (every dual vertex, colours, triangles) for `prompt`."""
    var latent = trellis_text_latent(prompt, model_dir, seed, steps, verbose, fast_attention)
    return trellis_latent_surface(latent, model_dir, verbose)


comptime COLORS_MESH: Int = 0
comptime COLORS_GAUSSIAN_VERTEX: Int = 1
comptime COLORS_GAUSSIAN_TEXTURE: Int = 2


def trellis_latent_model(
    latent: TrellisLatent,
    model_dir: String,
    target_faces: Int = 200000,
    colors: Int = COLORS_GAUSSIAN_TEXTURE,
    texture_size: Int = 4096,
    verbose: Bool = False,
) raises -> NativeModel:
    """Mesh from the latent, coloured by the mesh head, Gaussian vertex colours or a
    Gaussian-baked texture atlas."""
    var mesh = trellis_mesh(trellis_latent_surface(latent, model_dir, verbose), target_faces)
    if colors == COLORS_MESH:
        return trellis_model(mesh^)
    var field = GaussianColorField(trellis_latent_gaussians(latent, model_dir, verbose))
    var t0 = Int(perf_counter_ns())
    if colors == COLORS_GAUSSIAN_VERTEX:
        gaussian_vertex_colors(mesh, field)
        if verbose:
            print("[trellis] vertex colours from gaussians,", _seconds(t0))
        return trellis_model(mesh^)
    var model = bake_gaussian_texture(mesh, field, texture_size)
    if verbose:
        print("[trellis] baked", texture_size, "texture,", _seconds(t0))
    return model^


def generate_trellis_text(
    prompt: String,
    model_dir: String,
    seed: UInt32 = 42,
    steps: Int = 25,
    target_faces: Int = 200000,
    verbose: Bool = False,
    colors: Int = COLORS_GAUSSIAN_TEXTURE,
    texture_size: Int = 4096,
    fast_attention: Bool = False,
) raises -> NativeModel:
    """A Y-up model in [-0.5, 0.5]^3 for `prompt`, simplified to about `target_faces`
    triangles (0 keeps the full FlexiCubes mesh). By default colour comes from the Gaussian
    decoder, baked into a `texture_size`^2 atlas."""
    var latent = trellis_text_latent(prompt, model_dir, seed, steps, verbose, fast_attention)
    return trellis_latent_model(latent, model_dir, target_faces, colors, texture_size, verbose)


struct TrellisBestOf(Movable):
    """Best-of-N result: the winning model, every seed's CLIP score (-1 when a seed gave no
    voxels) and, when asked for, every candidate model in seed order."""

    var model: NativeModel
    var seeds: List[UInt32]
    var scores: List[Float32]
    var best: Int
    var candidates: List[NativeModel]

    def __init__(out self):
        self.model = NativeModel()
        self.seeds = List[UInt32]()
        self.scores = List[Float32]()
        self.best = -1
        self.candidates = List[NativeModel]()

    def best_seed(self) -> UInt32:
        return self.seeds[self.best] if self.best >= 0 else UInt32(0)


def generate_trellis_text_best(
    prompt: String,
    model_dir: String,
    seeds: List[UInt32],
    steps: Int = 25,
    target_faces: Int = 200000,
    verbose: Bool = False,
    fast_attention: Bool = False,
    keep_candidates: Bool = False,
    colors: Int = COLORS_GAUSSIAN_TEXTURE,
    texture_size: Int = 4096,
) raises -> TrellisBestOf:
    """Generate one model per seed and keep the one with the highest `clip_score` against
    `prompt`. Candidates are scored (and kept) with mesh-head colours; the winner is then
    coloured as `colors` asks, so it equals `generate_trellis_text(prompt, model_dir, seed, ...)`."""
    if String(prompt.strip()).byte_length() == 0:
        raise Error("Describe the object to generate")
    if len(seeds) == 0:
        raise Error("Best-of-N needs at least one seed")
    var root = _root(model_dir)
    var n_seeds = len(seeds)
    var t0 = Int(perf_counter_ns())
    var clip = ClipTextEncoder(root + "clip")
    var ids = clip_tokens(clip.tokenizer, prompt)
    var cond = clip.encode_ids(ids)
    var text = clip.project(cond, ids)
    var neg = clip.encode("")
    if verbose:
        print("[trellis] text encoded once for", n_seeds, "seeds,", _seconds(t0))

    # Sparse structure: one flow, every seed.
    var gpu = TrellisGpu()
    gpu.tensor_core_attention = fast_attention
    var structures = List[Tensor]()
    var flow = TrellisStructureFlow(gpu, root + "ckpts/ss_flow_txt_dit_XL_16l8_fp16.safetensors", cond, neg)
    for i in range(n_seeds):
        t0 = Int(perf_counter_ns())
        var rng = TorchCpuRandom(seeds[i])
        var noise = Tensor.floats([8, 16, 16, 16], rng.randn(8 * 4096))
        structures.append(sample_trellis_flow(flow, gpu, noise^, steps, False))
        if verbose:
            print("[trellis] seed", seeds[i], "structure sampled,", _seconds(t0))
    _ = flow.segments
    gpu.clear()

    var pool = JobPool()
    _ = pool.start(default_worker_count())
    var decoder = TrellisStructureDecoder(root + "shared/ckpts/ss_dec_conv3d_16l8_fp16.safetensors")
    var coords = List[Tensor]()
    for i in range(n_seeds):
        coords.append(structure_coordinates(decoder.decode(pool, structures[i]), 64))
        if verbose:
            print("[trellis] seed", seeds[i], "structure:", coords[i].shape[0], "voxels")

    # Structured latents: the flow's resident weights carry over between seeds; only the
    # per-voxel tables are rebuilt.
    var slats = List[Tensor]()
    for i in range(n_seeds):
        var n = coords[i].shape[0]
        if n == 0:
            slats.append(Tensor())
            continue
        t0 = Int(perf_counter_ns())
        var rng = TorchCpuRandom(seeds[i])
        _ = rng.randn(8 * 4096)
        var x = Tensor.floats([n, 8], rng.randn(8 * n))
        var mark = len(gpu.tables)
        var latent = TrellisLatentFlow(
            gpu, root + "ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.safetensors", cond, neg, coords[i]
        )
        var slat = sample_trellis_flow(latent, gpu, x^, steps, False)
        _ = latent.segments
        gpu.flush()
        gpu.release_tables(mark)
        _denormalize(slat)
        slats.append(slat^)
        if verbose:
            print("[trellis] seed", seeds[i], "structured latent,", _seconds(t0))
    gpu.clear()

    var result = TrellisBestOf()
    result.seeds = seeds.copy()
    var mesh_decoder = TrellisMeshDecoder(root + "shared/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors")
    var best_score = -Float32.MAX
    for i in range(n_seeds):
        if coords[i].shape[0] == 0:
            result.scores.append(-1)
            if keep_candidates:
                result.candidates.append(NativeModel())
            continue
        t0 = Int(perf_counter_ns())
        var feats = mesh_decoder.decode(gpu, slats[i], coords[i])
        var surface = trellis_flexicubes(subdivided_xyz(coords[i], 2), feats)
        var model = trellis_model(trellis_mesh(surface, target_faces))
        var score = clip_score_embedding(clip, model, text)
        result.scores.append(score)
        if verbose:
            print("[trellis] seed", seeds[i], "mesh:", len(model.meshes[0].indices) // 3, "triangles, CLIP score", score, ",", _seconds(t0))
        if score > best_score:
            best_score = score
            result.best = i
        if keep_candidates:
            result.candidates.append(model^)
    gpu.clear()
    if result.best < 0:
        raise Error("TRELLIS found no occupied voxels for any seed")
    var b = result.best
    result.model = trellis_latent_model(
        TrellisLatent(slats[b].copy(), coords[b].copy()), model_dir, target_faces, colors, texture_size, verbose
    )
    return result^
