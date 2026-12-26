"""CLIP best-of-N scoring for TRELLIS Text: model-free unit tests for the PIL bicubic
resize, CLIP preprocessing, patch layout, pooling index, cosine scoring and the render
colour convention. The vision tower itself is checked against Hugging Face CLIP with
the real weights (see examples/trellis_text --best-of)."""

from std.testing import assert_almost_equal, assert_equal, assert_true
from flint.assets.model import NativeMesh, NativeModel
from flint.ml.mesh_render import render_model_rgba
from flint.ml.trellis2_image import _resize
from flint.ml.trellis_clip import (
    CLIP_IMAGE,
    clip_mean,
    clip_patches,
    clip_pixels,
    clip_std,
    clip_view_pixels,
    cosine_similarity,
    mean_cosine,
)
from flint.ml.trellis_text import clip_eos_index
from flint.ml.tensor import Tensor


def _argb(r: Int, g: Int, b: Int) -> UInt32:
    return UInt32(0xFF000000) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)


def _channel(p: UInt32, c: Int) -> Int:
    """c = 0 red, 1 green, 2 blue of a 0xAARRGGBB pixel."""
    return Int((p >> UInt32(16 - 8 * c)) & 255)


def _pattern() -> List[UInt32]:
    var px = List[UInt32]()
    for y in range(5):
        for x in range(7):
            px.append(_argb((x * 37 + y * 11) % 256, (x * x * 5 + y * 29) % 256, (255 - x * 31 - y * 7) % 256))
    return px^


def test_bicubic_matches_pil() raises:
    # PIL: Image.resize((4, 3), Image.BICUBIC) of the 7x5 pattern, then (10, 8) row 3.
    var down = _resize(_pattern(), 7, 5, 4, 3, cubic=True)
    var want: List[Int] = [
        19, 11, 241, 81, 32, 188, 149, 87, 132, 211, 172, 79,
        37, 59, 229, 99, 80, 176, 167, 137, 120, 234, 185, 67,
        55, 107, 217, 117, 128, 164, 191, 193, 108, 165, 117, 55,
    ]
    for i in range(12):
        for c in range(3):
            assert_equal(_channel(down[i], c), want[3 * i + c])
    var up = _resize(_pattern(), 7, 5, 10, 8, cubic=True)
    var row: List[Int] = [
        16, 49, 245, 36, 51, 228, 65, 57, 204, 91, 68, 183, 117, 84, 161,
        143, 105, 139, 169, 131, 117, 195, 161, 96, 224, 212, 72, 243, 252, 55,
    ]
    for x in range(10):
        for c in range(3):
            assert_equal(_channel(up[3 * 10 + x], c), row[3 * x + c])


def test_preprocess_constant_and_crop() raises:
    var white = List[UInt32](length=300 * 300, fill=_argb(255, 255, 255))
    var px = clip_pixels(white, 300, 300)
    assert_true(px.shape == [3, CLIP_IMAGE, CLIP_IMAGE])
    for c in range(3):
        var want = (1 - clip_mean(c)) / clip_std(c)
        assert_almost_equal(px.f[c * 224 * 224], want, atol=1e-6)
        assert_almost_equal(px.f[c * 224 * 224 + 224 * 224 - 1], want, atol=1e-6)
    # 448 x 224: the short side is already 224, so only the centre crop applies.
    var wide = List[UInt32]()
    for y in range(224):
        for x in range(448):
            wide.append(_argb(x % 256, y, 0))
    px = clip_pixels(wide, 448, 224)
    for x in [0, 1, 100, 223]:
        var r = Float32((x + 112) % 256) / 255
        assert_almost_equal(px.f[5 * 224 + x], (r - clip_mean(0)) / clip_std(0), atol=1e-6)
        assert_almost_equal(px.f[224 * 224 + 5 * 224 + x], (Float32(5) / 255 - clip_mean(1)) / clip_std(1), atol=1e-6)


def test_patch_layout() raises:
    var px = Tensor.zeros([3, 224, 224])
    for i in range(len(px.f)):
        px.f[i] = Float32(i)
    var patches = clip_patches(px)
    assert_true(patches.shape == [256, 588])
    for probe in [(0, 0, 0), (2, 13, 13), (1, 100, 37), (2, 223, 223)]:
        var c = probe[0]
        var y = probe[1]
        var x = probe[2]
        var row = (y // 14) * 16 + x // 14
        var col = (c * 14 + y % 14) * 14 + x % 14
        assert_equal(patches.f[row * 588 + col], Float32((c * 224 + y) * 224 + x))


def test_eos_index() raises:
    var ids: List[Int] = [49406, 320, 1615, 49407, 49407, 49407]
    assert_equal(clip_eos_index(ids), 3)
    var empty: List[Int] = [49406, 49407, 49407]
    assert_equal(clip_eos_index(empty), 1)


def test_cosine_scoring() raises:
    var a: List[Float32] = [1, 2, 3, 4]
    var b: List[Float32] = [2, 4, 6, 8]
    var c: List[Float32] = [-1, -2, -3, -4]
    var d: List[Float32] = [2, -1, 0, 0]
    assert_almost_equal(cosine_similarity(a, b), 1, atol=1e-6)
    assert_almost_equal(cosine_similarity(a, c), -1, atol=1e-6)
    assert_almost_equal(cosine_similarity(d, [1, 2, 0, 0]), 0, atol=1e-6)
    var views = List[List[Float32]]()
    views.append(b.copy())
    views.append(c.copy())
    views.append(a.copy())
    assert_almost_equal(mean_cosine(views, a), Float32(1.0 / 3.0), atol=1e-6)


def _red_quad() -> NativeModel:
    var mesh = NativeMesh()
    mesh.positions = [-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]
    mesh.indices = [0, 1, 2, 0, 2, 3]
    for _ in range(4):
        mesh.colors.extend([UInt8(200), UInt8(10), UInt8(20), UInt8(255)])
    var model = NativeModel()
    model.meshes.append(mesh^)
    return model^


def test_render_is_argb_and_framed() raises:
    var image = render_model_rgba(_red_quad(), 64)
    var centre = image.pixels[32 * 64 + 32]
    assert_equal(Int(centre >> 24), 255)
    assert_true(_channel(centre, 0) > 100 and _channel(centre, 2) < 50)
    assert_equal(Int(image.pixels[0] >> 24), 0)
    # Cropped to the quad with a 10% margin a side on white: corners white, centre red.
    var px = clip_view_pixels(image)
    var corner = (1 - clip_mean(0)) / clip_std(0)
    assert_almost_equal(px.f[0], corner, atol=1e-5)
    assert_true(px.f[112 * 224 + 112] > 0 and px.f[2 * 224 * 224 + 112 * 224 + 112] < -1)


def main() raises:
    test_bicubic_matches_pil()
    test_preprocess_constant_and_crop()
    test_patch_layout()
    test_eos_index()
    test_cosine_scoring()
    test_render_is_argb_and_framed()
    print("trellis clip: all tests passed")
