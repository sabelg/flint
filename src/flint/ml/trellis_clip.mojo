"""CLIP ViT-L/14 scoring of generated models against their prompt, in pure Mojo 1.2.

    model -> render_model_rgba from a few orbit views -> crop to the subject, square,
          on white -> CLIPImageProcessor (shortest side 224 with PIL bicubic, centre
          crop 224, /255, CLIP mean / std) -> vision tower -> `visual_projection`
          -> cosine similarity with the prompt's projected text embedding

The score is the mean cosine over the views. Best-of-N seed selection in
`flint.ml.trellis_text_pipeline` keeps the model that scores highest. Both towers come
from one openai/clip-vit-large-patch14 `model.safetensors`, the checkpoint TRELLIS Text
already loads for its conditioning, so `ClipTextEncoder` owns the weights.
"""
from std.math import sqrt
from flint.assets.image import NativeImage
from flint.assets.model import NativeModel
from flint.ml.hi3d_image import _frame, vision_tower
from flint.ml.mesh_render import render_model_rgba
from flint.ml.tensor import Tensor
from flint.ml.trellis2_image import _resize
from flint.ml.trellis_text import CLIP_EMBED, ClipTextEncoder
from flint.ml.vision_ops import weighted_linear

comptime CLIP_IMAGE: Int = 224
comptime CLIP_PATCH: Int = 14
comptime _GRID: Int = CLIP_IMAGE // CLIP_PATCH
comptime CLIP_RENDER: Int = 512


def clip_mean(c: Int) -> Float32:
    if c == 0:
        return 0.48145466
    if c == 1:
        return 0.4578275
    return 0.40821073


def clip_std(c: Int) -> Float32:
    if c == 0:
        return 0.26862954
    if c == 1:
        return 0.26130258
    return 0.27577711


def clip_view_yaw(i: Int) -> Float32:
    """Front, three-quarter, side and the other three-quarter."""
    if i == 1:
        return 45
    if i == 2:
        return 90
    if i == 3:
        return -45
    return 0


comptime CLIP_VIEWS: Int = 4
comptime CLIP_PITCH: Float32 = 10


def clip_pixels(pixels: List[UInt32], width: Int, height: Int) raises -> Tensor:
    """CLIPImageProcessor on an opaque NativeImage-style 0xAARRGGBB image: [3, 224, 224]."""
    if width < 1 or height < 1 or len(pixels) != width * height:
        raise Error("Invalid CLIP input image")
    # Resize the shortest edge to 224, the longer one to int(224 * long / short).
    var nw = CLIP_IMAGE
    var nh = CLIP_IMAGE
    if width < height:
        nh = Int(Float64(CLIP_IMAGE) * Float64(height) / Float64(width))
    elif height < width:
        nw = Int(Float64(CLIP_IMAGE) * Float64(width) / Float64(height))
    var resized = _resize(pixels.copy(), width, height, nw, nh, cubic=True)
    var top = (nh - CLIP_IMAGE) // 2
    var left = (nw - CLIP_IMAGE) // 2
    var out = Tensor.zeros([3, CLIP_IMAGE, CLIP_IMAGE])
    for y in range(CLIP_IMAGE):
        for x in range(CLIP_IMAGE):
            var p = resized[(y + top) * nw + x + left]
            for c in range(3):
                var v = Float32(Int((p >> UInt32(16 - 8 * c)) & 255)) * Float32(1.0 / 255.0)
                out.f[(c * CLIP_IMAGE + y) * CLIP_IMAGE + x] = (v - clip_mean(c)) / clip_std(c)
    return out^


def clip_patches(pixels: Tensor) raises -> Tensor:
    """[3, 224, 224] pixel values as [256, 588] rows of 14x14 patches, channel-major per patch,
    matching the [1024, 3, 14, 14] patch embedding."""
    if pixels.shape != [3, CLIP_IMAGE, CLIP_IMAGE]:
        raise Error("Expected [3, 224, 224] CLIP pixel values")
    var out = Tensor.zeros([_GRID * _GRID, 3 * CLIP_PATCH * CLIP_PATCH])
    for c in range(3):
        for y in range(CLIP_IMAGE):
            for x in range(CLIP_IMAGE):
                var row = (y // CLIP_PATCH) * _GRID + x // CLIP_PATCH
                var col = (c * CLIP_PATCH + y % CLIP_PATCH) * CLIP_PATCH + x % CLIP_PATCH
                out.f[row * 588 + col] = pixels.f[(c * CLIP_IMAGE + y) * CLIP_IMAGE + x]
    return out^


def clip_view_pixels(image: NativeImage) raises -> Tensor:
    """A transparent render cropped square around its subject (10% margin a side), composited
    on white, then CLIP-preprocessed."""
    var frame = _frame(image)
    var side = Int(sqrt(Float64(len(frame))))
    return clip_pixels(frame, side, side)


def cosine_similarity(a: List[Float32], b: List[Float32]) raises -> Float32:
    if len(a) != len(b) or len(a) == 0:
        raise Error("Cosine similarity needs two vectors of one length")
    var dot = Float64(0)
    var aa = Float64(0)
    var bb = Float64(0)
    for i in range(len(a)):
        dot += Float64(a[i]) * Float64(b[i])
        aa += Float64(a[i]) * Float64(a[i])
        bb += Float64(b[i]) * Float64(b[i])
    return Float32(dot / max(Float64(1e-24), sqrt(aa * bb)))


def mean_cosine(views: List[List[Float32]], text: List[Float32]) raises -> Float32:
    """The average cosine similarity of each view embedding with `text`."""
    if len(views) == 0:
        raise Error("No views to score")
    var total = Float64(0)
    for v in views:
        total += Float64(cosine_similarity(v, text))
    return Float32(total / Float64(len(views)))


def clip_image_embedding(mut clip: ClipTextEncoder, pixels: Tensor) raises -> List[Float32]:
    """CLIPVisionModelWithProjection: the 768-d (unnormalized) image embedding of [3,224,224]
    preprocessed pixel values."""
    var pooled = vision_tower(clip.pool, clip.weights, clip_patches(pixels), True)
    var out = weighted_linear(clip.weights, clip.pool, pooled, "visual_projection", CLIP_EMBED, False)
    return out.owned_floats()


def clip_view_images(model: NativeModel, size: Int = CLIP_RENDER) raises -> List[NativeImage]:
    var out = List[NativeImage]()
    for i in range(CLIP_VIEWS):
        out.append(render_model_rgba(model, size, clip_view_yaw(i), CLIP_PITCH))
    return out^


def clip_score_embedding(mut clip: ClipTextEncoder, model: NativeModel, text: List[Float32]) raises -> Float32:
    """Mean cosine similarity between `text` (a projected CLIP text embedding) and the model's
    front, three-quarter, side and back three-quarter renders."""
    var views = List[List[Float32]]()
    for i in range(CLIP_VIEWS):
        var image = render_model_rgba(model, CLIP_RENDER, clip_view_yaw(i), CLIP_PITCH)
        views.append(clip_image_embedding(clip, clip_view_pixels(image)))
    return mean_cosine(views, text)


def clip_score(mut clip: ClipTextEncoder, model: NativeModel, prompt: String) raises -> Float32:
    """How well the model's renders match `prompt` in CLIP space (cosine, about 0.1..0.4)."""
    var text = clip.embed(prompt)
    return clip_score_embedding(clip, model, text)


def clip_score(model: NativeModel, prompt: String, clip_dir: String) raises -> Float32:
    """`clip_score` loading openai/clip-vit-large-patch14 from `clip_dir`."""
    var clip = ClipTextEncoder(clip_dir)
    return clip_score(clip, model, prompt)
