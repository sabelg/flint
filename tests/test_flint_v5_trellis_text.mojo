"""TRELLIS Text XL port: model-free unit tests for the noise, sampler schedule, sparse
tables, FlexiCubes extraction, the Gaussian head and colour baking, mesh clean-up and the
reference renderer. The full pipeline is checked by examples/trellis_text."""

from flint.platform.os import env_now
from flint.ml.trellis_gpu import TrellisGpu
from std.math import sqrt
from std.testing import assert_almost_equal, assert_equal, assert_true
from flint.ml.tensor import DT_I32, Tensor
from flint.ml.trellis_decoder import _lut, _row_at, _sub_table, subdivided_xyz, window_tables
from flint.ml.trellis_flow import TorchCpuRandom, downsample_coords, trellis_time
from flint.ml.trellis_mesh import TRELLIS_RES, trellis_flexicubes, trellis_mesh, trellis_model
from flint.assets.model import NativeMesh, NativeTexture
from flint.core.math import Vec3
from flint.ml.mesh_render import render_model_rgba
from flint.ml.text_hi3d_pipeline import match_frame, remove_small_components, transfer_colors
from flint.ml.trellis_gaussians import (
    GS_FEATURES,
    GaussianColorField,
    TrellisGaussians,
    bake_gaussian_texture,
    gaussian_head,
    gaussian_vertex_colors,
)


def test_torch_noise() raises:
    # torch.manual_seed(42); torch.randn(1, 8, 16, 16, 16), then torch.randn(29431, 8).
    var rng = TorchCpuRandom(42)
    var ss = rng.randn(8 * 4096)
    assert_almost_equal(ss[0], 1.9269150495529175, atol=1e-6)
    assert_almost_equal(ss[2], 0.9007171988487244, atol=1e-6)
    assert_almost_equal(ss[17], -0.15959732234477997, atol=1e-6)
    assert_almost_equal(ss[32767], -0.2654118239879608, atol=1e-6)
    var slat = rng.randn(8 * 29431)
    assert_almost_equal(slat[0], -0.7837820649147034, atol=1e-6)
    assert_almost_equal(slat[235447], 0.9570959806442261, atol=1e-6)


def test_schedule() raises:
    assert_almost_equal(trellis_time(0, 25), 1.0)
    assert_almost_equal(trellis_time(25, 25), 0.0)
    # rescale_t = 3: t' = 3t / (1 + 2t)
    assert_almost_equal(trellis_time(20, 25), 0.6 / 1.4, atol=1e-12)


def _coords(xyz: List[Int]) raises -> Tensor:
    var rows = List[Int]()
    for i in range(len(xyz) // 3):
        rows.append(0)
        for j in range(3):
            rows.append(xyz[3 * i + j])
    return Tensor.ints(DT_I32, [len(xyz) // 3, 4], rows^)


def test_downsample() raises:
    var coords = _coords([3, 0, 0, 2, 1, 1, 0, 5, 0, 1, 4, 1])
    var down = downsample_coords(coords)
    assert_equal(down[0].shape[0], 2)
    # Sorted halved codes: (0, 2, 0) before (1, 0, 0).
    assert_equal(down[0].i[2], 2)
    assert_equal(down[0].i[5], 1)
    assert_equal(down[1][0], 1)
    assert_equal(down[1][1], 1)
    assert_equal(down[1][2], 0)
    assert_equal(down[1][3], 0)


def test_windows() raises:
    var coords = _coords([0, 0, 0, 9, 0, 0, 1, 1, 1, 7, 7, 7, 8, 0, 0])
    var plain = window_tables(coords, 0)
    var shifted = window_tables(coords, 4)
    # Unshifted: rows 0, 2, 3 share window (0,0,0); rows 1 and 4 share (1,0,0).
    for t in [plain.copy(), shifted.copy()]:
        var fwd = t[0].copy()
        var bwd = t[1].copy()
        var seg = t[2].copy()
        for i in range(5):
            assert_equal(Int(bwd[Int(fwd[i])]), i)
            assert_true(seg[2 * i] <= Int32(i) and Int32(i) < seg[2 * i + 1])
    var plain_seg = plain[2].copy()
    assert_equal(Int(plain_seg[1] - plain_seg[0]), 3)
    # Shifted by 4, (9,0,0) -> (13,4,4) and (8,0,0) -> (12,4,4) share window (1,0,0).
    var back = shifted[1].copy()
    var seg = shifted[2].copy()
    var row = Int(back[4])
    assert_equal(Int(seg[2 * row + 1] - seg[2 * row]), 2)


def test_subdivided_neighbours() raises:
    var coords = _coords([5, 5, 5, 6, 5, 5])
    var lut = _lut(coords)
    var xyz1 = subdivided_xyz(coords, 1)
    assert_equal(len(xyz1), 48)
    # Child 4 of row 0 sits at (11, 10, 10); its +x neighbour is child 0 of row 1.
    assert_equal(xyz1[12], 11)
    assert_equal(_row_at(lut, 12, 10, 10, 1), 8)
    var to_child = _sub_table(lut, xyz1, 1, 1)
    var to_parent = _sub_table(lut, xyz1, 1, 0)
    var plus_x = 2 * 9 + 1 * 3 + 1
    assert_equal(Int(to_child[4 * 27 + plus_x]), 8)
    assert_equal(Int(to_parent[4 * 27 + plus_x]), 1)
    assert_equal(Int(to_parent[0 * 27 + 0]), -1)


def test_flexicubes_sphere() raises:
    # SDF of a sphere of radius 20 voxels at the grid centre, on a solid ball of voxels (a hollow
    # band would add an inner surface: vertices no voxel touches count as outside).
    var xyz = List[Int]()
    var c = Float32(TRELLIS_RES // 2)
    for x in range(100, 156):
        for y in range(100, 156):
            for z in range(100, 156):
                var d = sqrt((Float32(x) + 0.5 - c) ** 2 + (Float32(y) + 0.5 - c) ** 2 + (Float32(z) + 0.5 - c) ** 2)
                if d < 22:
                    xyz.append(x)
                    xyz.append(y)
                    xyz.append(z)
    var m = len(xyz) // 3
    var feats = Tensor.zeros([m, 101])
    for i in range(m):
        for k in range(8):
            var px = Float32(xyz[3 * i] + (k & 1)) - c
            var py = Float32(xyz[3 * i + 1] + ((k >> 1) & 1)) - c
            var pz = Float32(xyz[3 * i + 2] + (k >> 2)) - c
            # +1/256 cancels the extractor's sdf_bias.
            feats.f[i * 101 + k] = (sqrt(px * px + py * py + pz * pz) - 20 + 1) / Float32(TRELLIS_RES)
            feats.f[i * 101 + 53 + 6 * k] = 4  # red logit
    var surface = trellis_flexicubes(xyz, feats)
    assert_true(surface.face_count() > 1000)
    # Closed surface: every undirected edge belongs to exactly two triangles.
    var uses = Dict[Int, Int]()
    for f in range(surface.face_count()):
        for e in range(3):
            var a = surface.faces[3 * f + e]
            var b = surface.faces[3 * f + (e + 1) % 3]
            var key = min(a, b) * 10000000 + max(a, b)
            uses[key] = uses.get(key, 0) + 1
    for entry in uses.items():
        assert_equal(entry.value, 2)
    # Dual vertices sit on the sphere, radius 20 / 256 in model units.
    for v in range(surface.vertex_count()):
        var r = sqrt(surface.vertices[3 * v] ** 2 + surface.vertices[3 * v + 1] ** 2 + surface.vertices[3 * v + 2] ** 2)
        assert_true(abs(r - Float32(20) / Float32(TRELLIS_RES)) < Float32(1.5) / Float32(TRELLIS_RES))
    var mesh = trellis_mesh(surface, 0)
    assert_equal(len(mesh.indices) // 3, surface.face_count())
    assert_true(mesh.colors[0] > 240 and mesh.colors[1] == 128)


def _blob(x: Float32, y: Float32, z: Float32, r: Float32, g: Float32, b: Float32, mut out: TrellisGaussians):
    """One isotropic Gaussian (TRELLIS frame), sigma 0.01, opacity 0.9."""
    out.xyz.append(x)
    out.xyz.append(y)
    out.xyz.append(z)
    out.color.append(r)
    out.color.append(g)
    out.color.append(b)
    out.opacity.append(0.9)
    for _ in range(3):
        out.scale.append(0.01)
    out.rotation.append(1)
    for _ in range(3):
        out.rotation.append(0)


def test_gaussian_head() raises:
    # Zero features: offsets tanh(perturbation), grey DC colour, biased opacity and scale.
    var coords = Tensor.ints(DT_I32, [1, 4], [0, 10, 20, 30])
    var feats = Tensor.floats([1, GS_FEATURES], List[Float32](length=GS_FEATURES, fill=0))
    var perturb = Tensor.floats([32, 3], List[Float32](length=96, fill=0))
    var g = gaussian_head(feats, coords, perturb)
    assert_equal(g.count(), 32)
    assert_almost_equal(g.xyz[0], Float32(10.5) / 64 - 0.5, atol=1e-6)
    assert_almost_equal(g.xyz[1], Float32(20.5) / 64 - 0.5, atol=1e-6)
    assert_almost_equal(g.xyz[2], Float32(30.5) / 64 - 0.5, atol=1e-6)
    assert_almost_equal(g.color[0], 0.5, atol=1e-6)
    assert_almost_equal(g.opacity[0], 0.1, atol=1e-6)
    assert_almost_equal(g.scale[0], Float32(sqrt(Float64(0.004) ** 2 + Float64(9e-4) ** 2)), atol=1e-6)
    assert_almost_equal(g.rotation[0], 1, atol=1e-6)
    # A positive offset logit moves the Gaussian by tanh(x) * 0.75 voxels; DC 1 adds C0.
    feats.f[0] = 100
    feats.f[96] = 1
    g = gaussian_head(feats, coords, perturb)
    assert_almost_equal(g.xyz[0], (Float32(10.5) + 0.75) / 64 - 0.5, atol=1e-5)
    assert_almost_equal(g.color[0], Float32(0.5 + 0.28209479177387814), atol=1e-6)


def test_gaussian_colors() raises:
    # Red near +x, blue near -x (TRELLIS frame, Z-up); the field works in the Y-up mesh frame.
    var g = TrellisGaussians()
    _blob(0.1, 0.0, 0.2, 1, 0, 0, g)
    _blob(-0.1, 0.0, 0.2, 0, 0, 1, g)
    var field = GaussianColorField(g)
    var red = field.sample(Vec3(0.1, 0.2, 0.0), Vec3())
    assert_true(red.x > 0.99 and red.z < 0.01)
    var blue = field.sample(Vec3(-0.1, 0.2, 0.0), Vec3())
    assert_true(blue.z > 0.99 and blue.x < 0.01)
    var mid = field.sample(Vec3(0.0, 0.2, 0.0), Vec3())
    assert_almost_equal(mid.x, mid.z, atol=1e-3)
    # Far away, the nearest Gaussian in the cell (or the fallback) is used.
    var far = field.sample(Vec3(0.45, -0.45, 0.45), Vec3(0.25, 0.5, 0.75))
    assert_almost_equal(far.y, 0.5, atol=1e-6)

    # A quad straddling both colours: vertex colours and a baked atlas.
    var mesh = NativeMesh()
    var corners: List[Float32] = [-0.1, 0.19, 0, 0.1, 0.19, 0, 0.1, 0.21, 0, -0.1, 0.21, 0]
    mesh.positions = corners^
    mesh.indices = [0, 1, 2, 0, 2, 3]
    gaussian_vertex_colors(mesh, field)
    assert_true(mesh.colors[0] < 5 and mesh.colors[2] > 250)
    assert_true(mesh.colors[4] > 250 and mesh.colors[6] < 5)
    var baked = bake_gaussian_texture(mesh, field, 256)
    assert_equal(len(baked.textures), 1)
    assert_equal(baked.meshes[0].texture, 0)
    assert_equal(len(baked.meshes[0].texcoords), 12)
    for t in baked.meshes[0].texcoords:
        assert_true(t >= 0 and t <= 1)
    # The texel under each red corner is red.
    var u = baked.meshes[0].texcoords[2]
    var v = baked.meshes[0].texcoords[3]
    var texel = baked.textures[0].pixels[Int(v * 256) * 256 + Int(u * 256)]
    assert_true(((texel >> 16) & 255) > 200 and (texel & 255) < 50)
    # The renderer samples the texture: the red half of the quad shows up red.
    var image = render_model_rgba(baked, 64)
    var right = image.pixels[32 * 64 + 59]
    assert_true((right >> 24) == 255 and ((right >> 16) & 255) > 100 and (right & 255) < 30)


def _box(mut mesh: NativeMesh, c: Vec3, h: Float32):
    var base = len(mesh.positions) // 3
    for i in range(8):
        mesh.positions.append(c.x + (h if i & 1 else -h))
        mesh.positions.append(c.y + (h if i & 2 else -h))
        mesh.positions.append(c.z + (h if i & 4 else -h))
        for k in range(4):
            mesh.colors.append(UInt8(i * 30 + k))
    var quads: List[Int] = [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5]
    for q in range(6):
        mesh.indices.append(base + quads[4 * q])
        mesh.indices.append(base + quads[4 * q + 1])
        mesh.indices.append(base + quads[4 * q + 2])
        mesh.indices.append(base + quads[4 * q])
        mesh.indices.append(base + quads[4 * q + 2])
        mesh.indices.append(base + quads[4 * q + 3])


def test_mesh_cleanup() raises:
    # Two boxes; with a 60% threshold of 24 triangles, neither 12-triangle box survives,
    # with 40% both do. A stray single triangle goes at 8% (2 of 25 triangles).
    var mesh = NativeMesh()
    _box(mesh, Vec3(0, 0, 0), 0.2)
    _box(mesh, Vec3(0.4, 0, 0), 0.05)
    var copy = mesh.copy()
    assert_equal(remove_small_components(copy, 0.4), 0)
    var tiny = mesh.copy()
    var base = len(tiny.positions) // 3
    for i in range(9):
        tiny.positions.append(Float32(i) * 0.01)
    for k in range(4 * 3):
        tiny.colors.append(UInt8(k))
    tiny.indices.append(base)
    tiny.indices.append(base + 1)
    tiny.indices.append(base + 2)
    assert_equal(remove_small_components(tiny, 0.08), 1)
    assert_equal(len(tiny.indices), 72)
    assert_equal(len(tiny.positions), 48)
    assert_equal(len(tiny.colors), 64)
    # Vertices are renumbered by first use: new vertex 1 is the first face's second corner (old 2).
    assert_equal(tiny.colors[4], UInt8(60))
    assert_almost_equal(tiny.positions[4], 0.2, atol=1e-6)
    # match_frame maps a unit box onto the large box's frame.
    var unit = NativeMesh()
    _box(unit, Vec3(1, 1, 1), 1)
    var big = NativeMesh()
    _box(big, Vec3(0, 0, 0), 0.2)
    match_frame(unit, big)
    assert_almost_equal(unit.positions[0], -0.2, atol=1e-6)
    assert_almost_equal(unit.positions[21], 0.2, atol=1e-6)


def test_transfer_colors_facing() raises:
    # A thin slab: top face red, bottom face blue, 0.002 apart. A target point slightly
    # below the top surface but with an upward normal must take red, not the nearer blue.
    var source = NativeMesh()
    var slab: List[Float32] = [
        -1, 0.001, -1, 1, 0.001, -1, 1, 0.001, 1, -1, 0.001, 1,
        -1, -0.001, -1, 1, -0.001, -1, 1, -0.001, 1, -1, -0.001, 1,
    ]
    source.positions = slab^
    source.indices = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7]
    for v in range(8):
        source.colors.append(UInt8(255 if v < 4 else 0))
        source.colors.append(0)
        source.colors.append(UInt8(0 if v < 4 else 255))
        source.colors.append(255)
    var target = NativeMesh()
    var tri: List[Float32] = [-1, -0.0008, -1, 1, -0.0008, 1, 1, -0.0008, -1]
    target.positions = tri^
    target.indices = [0, 1, 2]
    transfer_colors(target, source)
    assert_equal(target.colors[0], 255)
    assert_equal(target.colors[2], 0)


def test_device_attention() raises:
    # Packed Q/K/V with distinct offsets, two heads, and a final partial key tile.
    var gpu = TrellisGpu()
    var empty = gpu.empty(0, 80)
    var normalized = gpu.group_norm(empty, 8, 1e-6, -1, -1)
    assert_equal(normalized.count(), 0)
    var q = Tensor.zeros([3, 161])
    var kv = Tensor.zeros([69, 322])
    for i in range(len(q.f)):
        q.f[i] = Float32(i % 11 - 5) / 8
    for i in range(len(kv.f)):
        kv.f[i] = Float32(i % 17 - 8) / 8
    var query = gpu.upload(q)
    var keys = gpu.upload(kv)
    var baseline = gpu.full_attention(query, 1, keys, 1, 162, 2, 80)
    var expected = gpu.download(baseline)
    gpu.tensor_core_attention = True
    var tiled = gpu.full_attention(query, 1, keys, 1, 162, 2, 80)
    var actual = gpu.download(tiled)
    for i in range(len(expected.f)):
        assert_true(abs(actual.f[i] - expected.f[i]) <= 0.0005)


def main() raises:
    if env_now("FLINT_ML_GPU") == "1":
        test_device_attention()
    test_torch_noise()
    test_schedule()
    test_downsample()
    test_windows()
    test_subdivided_neighbours()
    test_flexicubes_sphere()
    test_gaussian_head()
    test_gaussian_colors()
    test_mesh_cleanup()
    test_transfer_colors_facing()
    print("test_flint_v5_trellis_text: OK")
