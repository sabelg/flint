"""UltraTex atlas baking: mip-safe gutter padding and guided metallic-roughness (no models)."""
from std.testing import assert_equal, assert_true
from flint.assets.image import NativeImage
from flint.assets.model import NativeMesh, NativeTexture
from flint.ml.ultratex_mesh import (
    ULTRATEX_DEFAULT_MR,
    UltraTexProjector,
    _mix_prior,
    ultratex_finish_material,
    ultratex_pad,
)


def _atlas(side: Int, fill: UInt32) -> NativeTexture:
    var tex = NativeTexture()
    tex.width = 3 * side
    tex.height = 2 * side
    tex.pixels = List[UInt32](length=6 * side * side, fill=fill)
    return tex^


def _at(side: Int, tile: Int, x: Int, y: Int) -> Int:
    return ((tile // 3) * side + y) * 3 * side + (tile % 3) * side + x


def _channel(p: UInt32, shift: Int) -> Int:
    return Int((p >> UInt32(shift)) & 255)


def _assert_no_white_mips(tex: NativeTexture, limit: Int) raises:
    """Every texel of every 2x2 box mip stays below `limit` in all colour channels."""
    var w = tex.width
    var h = tex.height
    var level = List[SIMD[DType.float32, 4]]()
    for p in tex.pixels:
        level.append(
            SIMD[DType.float32, 4](
                Float32(_channel(p, 16)), Float32(_channel(p, 8)), Float32(_channel(p, 0)), 0
            )
        )
    while True:
        for v in level:
            assert_true(v[0] < Float32(limit) and v[1] < Float32(limit) and v[2] < Float32(limit))
        if w == 1 or h == 1:
            break
        var nw = w // 2
        var nh = h // 2
        var next = List[SIMD[DType.float32, 4]]()
        for y in range(nh):
            for x in range(nw):
                next.append(
                    (
                        level[2 * y * w + 2 * x]
                        + level[2 * y * w + 2 * x + 1]
                        + level[(2 * y + 1) * w + 2 * x]
                        + level[(2 * y + 1) * w + 2 * x + 1]
                    )
                    * 0.25
                )
        level = next^
        w = nw
        h = nh


def test_pad_fills_every_texel() raises:
    var side = 16
    var tex = _atlas(side, 0xFFFFFFFF)
    var filled = List[Bool](length=6 * side * side, fill=False)
    # A dark island in tile 0 and another in tile 4; the other tiles hold nothing.
    for y in range(5, 9):
        for x in range(6, 11):
            tex.pixels[_at(side, 0, x, y)] = 0xFF204060
            filled[_at(side, 0, x, y)] = True
    tex.pixels[_at(side, 4, 3, 12)] = 0xFF402010
    filled[_at(side, 4, 3, 12)] = True
    ultratex_pad(tex, filled^, side, 0xFF808080)
    for tile in range(6):
        for y in range(side):
            for x in range(side):
                var p = tex.pixels[_at(side, tile, x, y)]
                if tile == 0:
                    assert_equal(p, UInt32(0xFF204060))
                elif tile == 4:
                    assert_equal(p, UInt32(0xFF402010))
                else:
                    # Empty tiles take the mean seed colour (20 x 0x204060 + 1 x 0x402010).
                    assert_equal(p, UInt32(0xFF223E5C))
    _assert_no_white_mips(tex, 0x70)


def test_pad_extends_edge_colours() raises:
    """Padding grows each chart's own edge colour, not a neighbour across the tile line."""
    var side = 16
    var tex = _atlas(side, 0xFFFFFFFF)
    var filled = List[Bool](length=6 * side * side, fill=False)
    for y in range(side):
        tex.pixels[_at(side, 0, side - 1, y)] = 0xFF101010
        filled[_at(side, 0, side - 1, y)] = True
        tex.pixels[_at(side, 1, 0, y)] = 0xFF603030
        filled[_at(side, 1, 0, y)] = True
    ultratex_pad(tex, filled^, side, 0xFF808080)
    assert_equal(tex.pixels[_at(side, 0, 0, 7)], UInt32(0xFF101010))
    assert_equal(tex.pixels[_at(side, 1, side - 1, 7)], UInt32(0xFF603030))


def test_blend_leaves_no_background() raises:
    """A white generator background never survives baking, at any mip level."""
    var mesh = NativeMesh()
    mesh.positions = [-1, -1, 0, 1, -1, 0, 0, 1, 0]
    mesh.normals = [0, 0, 1, 0, 0, 1, 0, 0, 1]
    mesh.indices = [0, 1, 2]
    var projector = UltraTexProjector(mesh, 32)
    var image = NativeImage()
    image.valid = True
    image.width = projector.normals.width
    image.height = projector.normals.height
    image.pixels = List[UInt32](length=image.width * image.height, fill=0xFFFFFFFF)
    for i in range(len(image.pixels)):
        if projector.depth[i] > 0:
            image.pixels[i] = 0xFF305070
    var tex = projector.blend(image)
    for p in tex.pixels:
        assert_true(_channel(p, 16) < 0x40 and _channel(p, 8) < 0x60 and _channel(p, 0) < 0x80)
    _assert_no_white_mips(tex, 0x80)
    # The silhouette ring is trusted less than the interior.
    assert_true(projector.edge[_at(32, 0, 16, 16)] == 1)
    var conf = projector.confidence()
    var edge_seen = False
    for y in range(32):
        var i = _at(32, 0, 0, y)
        for x in range(32):
            if conf[i + x] < 0 or projector.edge[i + x] >= 0.1:
                continue
            edge_seen = True
            assert_true(conf[i + x] < 0.1)
    assert_true(edge_seen)


def test_guided_metallic_roughness() raises:
    var side = 16
    var n = 6 * side * side
    var base = _atlas(side, 0xFF606060)
    # Glossy-cloth chart in tile 0: roughness 150, metallic 0.
    var mr = _atlas(side, 0xFFFFFFFF)
    var conf = List[Float32](length=n, fill=-1)
    for y in range(side):
        for x in range(side):
            mr.pixels[_at(side, 0, x, y)] = 0xFFFF9600
            conf[_at(side, 0, x, y)] = 1
    # A confident but isolated speck: mirror-smooth metal.
    mr.pixels[_at(side, 0, 5, 5)] = 0xFFFF05FF
    # A texel no view trusts, holding background bleed.
    mr.pixels[_at(side, 0, 9, 9)] = 0xFFFFFFFF
    conf[_at(side, 0, 9, 9)] = 0.05
    # Tile 1: surface nobody saw reliably -> non-metal, mid roughness.
    for y in range(side):
        for x in range(side):
            mr.pixels[_at(side, 1, x, y)] = 0xFFFF10F0
            conf[_at(side, 1, x, y)] = 0.1
    # Tile 2: a real material edge that follows the base colour.
    for y in range(side):
        for x in range(side):
            var metal = x < 8
            base.pixels[_at(side, 2, x, y)] = 0xFFC0A040 if metal else 0xFF203080
            mr.pixels[_at(side, 2, x, y)] = 0xFFFF3CE6 if metal else 0xFFFFC800
            conf[_at(side, 2, x, y)] = 1
    ultratex_finish_material(mr, base, conf, side)

    var speck = mr.pixels[_at(side, 0, 5, 5)]
    assert_true(abs(_channel(speck, 8) - 150) <= 20)
    assert_true(_channel(speck, 0) <= 20)
    var bleed = mr.pixels[_at(side, 0, 9, 9)]
    assert_true(abs(_channel(bleed, 8) - 150) <= 6 and _channel(bleed, 0) <= 4)
    assert_equal(mr.pixels[_at(side, 0, 12, 3)], UInt32(0xFFFF9600))
    var unseen = mr.pixels[_at(side, 1, 8, 8)]
    assert_equal(unseen, ULTRATEX_DEFAULT_MR)
    assert_equal(mr.pixels[_at(side, 2, 7, 8)], UInt32(0xFFFF3CE6))
    assert_equal(mr.pixels[_at(side, 2, 8, 8)], UInt32(0xFFFFC800))
    # Tiles without surface are padded from their neighbours' values or the default.
    for tile in range(3, 6):
        for y in range(side):
            for x in range(side):
                assert_true(mr.pixels[_at(side, tile, x, y)] != UInt32(0xFFFFFFFF))


def test_prior_keeps_dark_cloth() raises:
    """A well-seen dark view keeps its colour; only near-pure black or white views defer to the prior."""
    assert_equal(_mix_prior(0xFF141414, 0xFF505050, 1, 1), UInt32(0xFF141414))
    assert_equal(_mix_prior(0xFF040404, 0xFF505050, 1, 1), UInt32(0xFF505050))
    assert_equal(_mix_prior(0xFFF0F0F0, 0xFF303030, 1, 1), UInt32(0xFF303030))


def main() raises:
    test_pad_fills_every_texel()
    test_pad_extends_edge_colours()
    test_blend_leaves_no_background()
    test_guided_metallic_roughness()
    test_prior_keeps_dark_cloth()
    print("test_flint_v5_ultratex_bake: OK")
