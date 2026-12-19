"""TRELLIS SLatGaussianDecoder and Gaussian colour baking, in Mojo 1.2.

The TRELLIS mesh decoder's colour head is coarse and desaturated; TRELLIS itself takes
colour from its Gaussian decoder. That decoder shares the mesh decoder's trunk (input
linear, absolute positions, 12 swin8 blocks) and ends in an fp32 LayerNorm plus a linear
to 448 values per voxel: 32 Gaussians of offset (3), SH DC colour (3), scale (3),
rotation (4) and opacity (1), laid out field by field.

Instead of rendering views and optimizing a texture, colour is read straight off the
Gaussian field: at a surface point p the colour is the opacity- and density-weighted mean
of the nearby Gaussians, w = alpha * exp(-0.5 * d^T Sigma^-1 d). That colours mesh
vertices (any mesh in the TRELLIS frame, e.g. a Hi3D refinement) or the texels of a
per-triangle texture atlas.
"""
from std.math import exp, log, sqrt, tanh
from flint.assets.model import NativeMesh, NativeModel, NativeTexture
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool, default_worker_count
from flint.core.math import Vec3
from flint.ml.tensor import Tensor
from flint.ml.trellis_decoder import DEC_WIDTH, TrellisMeshDecoder
from flint.ml.trellis_gpu import TrellisGpu
from flint.ml.trellis_mesh import trellis_model
from flint.ml.vision_ops import weighted_linear

comptime GS_PER_VOXEL: Int = 32
comptime GS_FEATURES: Int = 448
comptime _SH_C0: Float32 = 0.28209479177387814
comptime _RESOLUTION: Float32 = 64
comptime _VOXEL_SIZE: Float32 = 1.5
comptime _SCALING_BIAS: Float64 = 4e-3
comptime _OPACITY_BIAS: Float64 = 0.1
comptime _MIN_KERNEL: Float32 = 9e-4
comptime _ROTATION_LR: Float32 = 0.1


struct TrellisGaussians(Movable):
    """Activated Gaussians in the TRELLIS frame (Z-up, [-0.5, 0.5]^3), voxel-major order."""

    var xyz: List[Float32]
    var color: List[Float32]
    var opacity: List[Float32]
    var scale: List[Float32]
    var rotation: List[Float32]

    def __init__(out self):
        self.xyz = List[Float32]()
        self.color = List[Float32]()
        self.opacity = List[Float32]()
        self.scale = List[Float32]()
        self.rotation = List[Float32]()

    def count(self) -> Int:
        return len(self.opacity)


@always_inline
def _softplus(x: Float32) -> Float32:
    if x > 20:
        return x
    return Float32(log(1 + exp(Float64(x))))


def gaussian_head(features: Tensor, coords: Tensor, perturbation: Tensor) raises -> TrellisGaussians:
    """Map [N, 448] decoder outputs on [N, 4] voxel coordinates to activated Gaussians."""
    var n = coords.shape[0]
    if features.shape != [n, GS_FEATURES] or perturbation.shape != [GS_PER_VOXEL, 3]:
        raise Error("Expected [N, 448] Gaussian features and a [32, 3] offset perturbation")
    var scale_bias = Float32(log(exp(_SCALING_BIAS) - 1))
    var opacity_bias = Float32(log(_OPACITY_BIAS / (1 - _OPACITY_BIAS)))
    var g = TrellisGaussians()
    var m = n * GS_PER_VOXEL
    g.xyz = List[Float32](capacity=3 * m)
    g.color = List[Float32](capacity=3 * m)
    g.opacity = List[Float32](capacity=m)
    g.scale = List[Float32](capacity=3 * m)
    g.rotation = List[Float32](capacity=4 * m)
    for v in range(n):
        var row = v * GS_FEATURES
        for k in range(GS_PER_VOXEL):
            for a in range(3):
                var centre = (Float32(coords.i[v * 4 + 1 + a]) + 0.5) / _RESOLUTION
                var off = features.f[row + 3 * k + a] + perturbation.f[3 * k + a]
                var shift = tanh(off) / _RESOLUTION * 0.5 * _VOXEL_SIZE
                g.xyz.append(centre + shift - 0.5)
            for a in range(3):
                g.color.append(features.f[row + 96 + 3 * k + a] * _SH_C0 + 0.5)
            for a in range(3):
                var s = _softplus(features.f[row + 192 + 3 * k + a] + scale_bias)
                g.scale.append(sqrt(s * s + _MIN_KERNEL * _MIN_KERNEL))
            var q = SIMD[DType.float32, 4](0)
            for a in range(4):
                q[a] = features.f[row + 288 + 4 * k + a] * _ROTATION_LR + Float32(1 if a == 0 else 0)
            var ql = sqrt((q * q).reduce_add())
            for a in range(4):
                g.rotation.append(q[a] / max(Float32(1e-12), ql))
            var o = features.f[row + 416 + k] + opacity_bias
            g.opacity.append(Float32(1 / (1 + exp(-Float64(o)))))
    return g^


def decode_trellis_gaussians(mut gpu: TrellisGpu, path: String, slat: Tensor, coords: Tensor) raises -> TrellisGaussians:
    """Run slat_dec_gs_swin8_B_64l8gs32 on the denormalized structured latent."""
    var decoder = TrellisMeshDecoder(path)
    var mark = len(gpu.tables)
    var x = decoder.torso(gpu, slat, coords)
    var h = gpu.download(x)
    gpu.release_tables(mark)
    _ = x.count()
    # fp32 LayerNorm without affine (F.layer_norm, eps 1e-5), then the fp32 output linear.
    var width = DEC_WIDTH
    for r in range(h.shape[0]):
        var mean = Float64(0)
        for j in range(width):
            mean += Float64(h.f[r * width + j])
        mean /= Float64(width)
        var var_ = Float64(0)
        for j in range(width):
            var d = Float64(h.f[r * width + j]) - mean
            var_ += d * d
        var inv = 1 / sqrt(var_ / Float64(width) + 1e-5)
        for j in range(width):
            h.f[r * width + j] = Float32((Float64(h.f[r * width + j]) - mean) * inv)
    var features = weighted_linear(decoder.weights, decoder.pool, h, "out_layer", GS_FEATURES)
    var perturbation = decoder.weights.tensor("offset_perturbation", [GS_PER_VOXEL, 3])
    return gaussian_head(features, coords, perturbation)


# ---------------------------------------------------------------- colour field


comptime _CELLS: Int = 160
comptime _MAX_REACH: Float32 = 0.03


struct GaussianColorField(Movable):
    """Gaussians in the Y-up mesh frame ((x, y, z) -> (x, z, -y)) with a uniform-grid index."""

    var centre: List[Float32]
    var inverse: List[Float32]  # symmetric Sigma^-1: xx, yy, zz, xy, xz, yz
    var color: List[Float32]
    var opacity: List[Float32]
    var first: List[Int32]
    var items: List[Int32]

    def __init__(out self, gaussians: TrellisGaussians, min_opacity: Float32 = 0.02) raises:
        self.centre = List[Float32]()
        self.inverse = List[Float32]()
        self.color = List[Float32]()
        self.opacity = List[Float32]()
        self.first = List[Int32]()
        self.items = List[Int32]()
        var reach = List[Float32]()
        for i in range(gaussians.count()):
            if gaussians.opacity[i] < min_opacity:
                continue
            self.centre.append(gaussians.xyz[3 * i])
            self.centre.append(gaussians.xyz[3 * i + 2])
            self.centre.append(-gaussians.xyz[3 * i + 1])
            for a in range(3):
                self.color.append(min(Float32(1), max(Float32(0), gaussians.color[3 * i + a])))
            self.opacity.append(gaussians.opacity[i])
            var w = gaussians.rotation[4 * i]
            var x = gaussians.rotation[4 * i + 1]
            var y = gaussians.rotation[4 * i + 2]
            var z = gaussians.rotation[4 * i + 3]
            # TRELLIS build_rotation (w, x, y, z), rows then mapped to Y-up: r0, r2, -r1.
            var r0 = Vec3(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y))
            var r1 = Vec3(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x))
            var r2 = Vec3(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
            var a0 = r0
            var a1 = r2
            var a2 = r1 * Float32(-1)
            var s = Vec3(gaussians.scale[3 * i], gaussians.scale[3 * i + 1], gaussians.scale[3 * i + 2])
            var k = Vec3(1 / (s.x * s.x), 1 / (s.y * s.y), 1 / (s.z * s.z))
            self.inverse.append(a0.x * a0.x * k.x + a0.y * a0.y * k.y + a0.z * a0.z * k.z)
            self.inverse.append(a1.x * a1.x * k.x + a1.y * a1.y * k.y + a1.z * a1.z * k.z)
            self.inverse.append(a2.x * a2.x * k.x + a2.y * a2.y * k.y + a2.z * a2.z * k.z)
            self.inverse.append(a0.x * a1.x * k.x + a0.y * a1.y * k.y + a0.z * a1.z * k.z)
            self.inverse.append(a0.x * a2.x * k.x + a0.y * a2.y * k.y + a0.z * a2.z * k.z)
            self.inverse.append(a1.x * a2.x * k.x + a1.y * a2.y * k.y + a1.z * a2.z * k.z)
            reach.append(min(_MAX_REACH, 3 * max(s.x, max(s.y, s.z))))
        var m = len(self.opacity)
        if m == 0:
            raise Error("The Gaussian field is empty")
        comptime G = _CELLS
        var counts = List[Int32](length=G * G * G + 1, fill=0)
        for pass_ in range(2):
            if pass_ == 1:
                for c in range(G * G * G):
                    counts[c + 1] += counts[c]
                self.items = List[Int32](length=Int(counts[G * G * G]), fill=0)
                self.first = counts.copy()
            for i in range(m):
                var lo = List[Int](capacity=3)
                var hi = List[Int](capacity=3)
                for a in range(3):
                    lo.append(_cell(self.centre[3 * i + a] - reach[i]))
                    hi.append(_cell(self.centre[3 * i + a] + reach[i]))
                for cx in range(lo[0], hi[0] + 1):
                    for cy in range(lo[1], hi[1] + 1):
                        for cz in range(lo[2], hi[2] + 1):
                            var c = (cx * G + cy) * G + cz
                            if pass_ == 0:
                                counts[c + 1] += 1
                            else:
                                self.items[Int(counts[c])] = Int32(i)
                                counts[c] += 1

    def sample(self, p: Vec3, fallback: Vec3) -> Vec3:
        """Density-weighted colour at `p` (0..1 RGB), or `fallback` where no Gaussian reaches."""
        comptime G = _CELLS
        var c = (_cell(p.x) * G + _cell(p.y)) * G + _cell(p.z)
        var acc = Vec3()
        var total = Float32(0)
        var best = -1
        var best_d = Float32.MAX
        for j in range(Int(self.first[c]), Int(self.first[c + 1])):
            var i = Int(self.items[j])
            var d = p - Vec3(self.centre[3 * i], self.centre[3 * i + 1], self.centre[3 * i + 2])
            var q = (
                self.inverse[6 * i] * d.x * d.x
                + self.inverse[6 * i + 1] * d.y * d.y
                + self.inverse[6 * i + 2] * d.z * d.z
                + 2 * (self.inverse[6 * i + 3] * d.x * d.y + self.inverse[6 * i + 4] * d.x * d.z + self.inverse[6 * i + 5] * d.y * d.z)
            )
            if q < best_d:
                best_d = q
                best = i
            if q > 18:
                continue
            var w = self.opacity[i] * exp(-0.5 * q)
            acc = acc + Vec3(self.color[3 * i], self.color[3 * i + 1], self.color[3 * i + 2]) * w
            total += w
        if total > 1e-4:
            return acc * (1 / total)
        if best >= 0:
            return Vec3(self.color[3 * best], self.color[3 * best + 1], self.color[3 * best + 2])
        # Nothing indexed here: nearest Gaussian centre in the surrounding 5^3 cells.
        var near = -1
        var near_d = Float32.MAX
        var cx = _cell(p.x)
        var cy = _cell(p.y)
        var cz = _cell(p.z)
        for x in range(max(0, cx - 2), min(G, cx + 3)):
            for y in range(max(0, cy - 2), min(G, cy + 3)):
                for z in range(max(0, cz - 2), min(G, cz + 3)):
                    var k = (x * G + y) * G + z
                    for j in range(Int(self.first[k]), Int(self.first[k + 1])):
                        var i = Int(self.items[j])
                        var d = p - Vec3(self.centre[3 * i], self.centre[3 * i + 1], self.centre[3 * i + 2])
                        if d.dot(d) < near_d:
                            near_d = d.dot(d)
                            near = i
        if near >= 0:
            return Vec3(self.color[3 * near], self.color[3 * near + 1], self.color[3 * near + 2])
        return fallback


@always_inline
def _cell(v: Float32) -> Int:
    return min(_CELLS - 1, max(0, Int((v + 0.5) * Float32(_CELLS))))


@always_inline
def _byte(v: Float32) -> UInt8:
    return UInt8(Int(min(Float32(1), max(Float32(0), v)) * 255 + 0.5))


def gaussian_vertex_colors(mut mesh: NativeMesh, field: GaussianColorField):
    """Recolour every vertex of a Y-up mesh in the TRELLIS frame from the Gaussian field."""
    var n = len(mesh.positions) // 3
    var had = len(mesh.colors) >= 4 * n
    var colors = List[UInt8](capacity=4 * n)
    for v in range(n):
        var fallback = Vec3(0.5, 0.5, 0.5)
        if had:
            fallback = Vec3(Float32(Int(mesh.colors[4 * v])), Float32(Int(mesh.colors[4 * v + 1])), Float32(Int(mesh.colors[4 * v + 2]))) * (1 / Float32(255))
        var c = field.sample(Vec3(mesh.positions[3 * v], mesh.positions[3 * v + 1], mesh.positions[3 * v + 2]), fallback)
        colors.append(_byte(c.x))
        colors.append(_byte(c.y))
        colors.append(_byte(c.z))
        colors.append(255)
    mesh.colors = colors^


@always_inline
def _rgba(c: Vec3) -> UInt32:
    """Flint ARGB texel (red in bits 16-23), as encode_png and the GLB writer expect."""
    return (UInt32(_byte(c.x)) << 16) | (UInt32(_byte(c.y)) << 8) | UInt32(_byte(c.z)) | UInt32(0xFF000000)


@fieldwise_init
struct _Bake(Copyable, Movable):
    var field: Int
    var positions: Int
    var indices: Int
    var pixels: Int
    var faces: Int
    var grid: Int
    var cell: Int
    var size: Int
    var gap: Float32


comptime _BAKE_FACES: Int = 512


def _bake_faces(addr: Int, job: Int):
    var c = Pointer[_Bake, MutAnyOrigin](unsafe_from_address=addr)
    var field = Pointer[GaussianColorField, MutAnyOrigin](unsafe_from_address=c[].field)
    var size = c[].size
    var cell = c[].cell
    var inset = Float32(1)
    var span = Float32(cell) - 2 * inset
    for f in range(job * _BAKE_FACES, min(c[].faces, (job + 1) * _BAKE_FACES)):
        var pair = f // 2
        var upper = f % 2 == 1
        var x0 = (pair % c[].grid) * cell
        var y0 = (pair // c[].grid) * cell
        var corners = List[Vec3](capacity=3)
        for k in range(3):
            var v = Pointer[Int, MutAnyOrigin](unsafe_from_address=c[].indices + 8 * (3 * f + k))[]
            var p = c[].positions + 12 * v
            corners.append(
                Vec3(
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=p)[],
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=p + 4)[],
                    Pointer[Float32, MutAnyOrigin](unsafe_from_address=p + 8)[],
                )
            )
        for ty in range(cell):
            for tx in range(cell):
                var a = (Float32(tx) + 0.5 - inset) / span
                var b = (Float32(ty) + 0.5 - inset) / span
                var mine = (a + b > 1) if upper else (a + b <= 1)
                if not mine and (upper or f != c[].faces - 1):
                    continue
                # Lower half: corners (0,0), (1-g,0), (0,1-g); upper: (1,1), (g,1), (1,g).
                var keep = 1 - c[].gap
                var u = ((1 - a) if upper else a) / keep
                var w = ((1 - b) if upper else b) / keep
                u = min(Float32(1), max(Float32(0), u))
                w = min(Float32(1), max(Float32(0), w))
                if u + w > 1:
                    var t = u + w
                    u /= t
                    w /= t
                var p = corners[0] * (1 - u - w) + corners[1] * u + corners[2] * w
                var texel = _rgba(field[].sample(p, Vec3(0.5, 0.5, 0.5)))
                Pointer[UInt32, MutAnyOrigin](unsafe_from_address=c[].pixels + 4 * ((y0 + ty) * size + x0 + tx))[] = texel


def bake_gaussian_texture(mesh: NativeMesh, field: GaussianColorField, size: Int = 4096) raises -> NativeModel:
    """A textured copy of `mesh`: every triangle pair gets its own square cell of a
    `size`^2 atlas (lower-left and upper-right halves, split by a 1.5-texel band), with
    every texel, gutters included, coloured from the Gaussian field at its (clamped) point
    on the triangle."""
    var faces = len(mesh.indices) // 3
    if faces == 0:
        raise Error("Nothing to bake")
    var pairs = (faces + 1) // 2
    var grid = 1
    while grid * grid < pairs:
        grid += 1
    var cell = size // grid
    if cell < 4:
        raise Error("Texture too small for " + String(faces) + " triangles; simplify the mesh or raise the size")
    var inset = Float32(1)
    var span = Float32(cell) - 2 * inset
    var out = NativeMesh()
    var texture = NativeTexture()
    texture.width = size
    texture.height = size
    texture.pixels = List[UInt32](length=size * size, fill=0xFF808080)
    var has_normals = len(mesh.normals) == len(mesh.positions)
    # The halves of a cell are separated along the diagonal so bilinear filtering never
    # mixes the two triangles (their diagonal edges are different 3D edges).
    var gap = min(Float32(0.3), Float32(1.5) / span)
    var la_lo: List[Float32] = [0, 1 - gap, 0]
    var lb_lo: List[Float32] = [0, 0, 1 - gap]
    var la_up: List[Float32] = [1, gap, 1]
    var lb_up: List[Float32] = [1, 1, gap]
    for f in range(faces):
        var pair = f // 2
        var upper = f % 2 == 1
        var x0 = (pair % grid) * cell
        var y0 = (pair // grid) * cell
        for k in range(3):
            var v = mesh.indices[3 * f + k]
            for a in range(3):
                out.positions.append(mesh.positions[3 * v + a])
            if has_normals:
                for a in range(3):
                    out.normals.append(mesh.normals[3 * v + a])
            var la = la_up[k] if upper else la_lo[k]
            var lb = lb_up[k] if upper else lb_lo[k]
            out.texcoords.append((Float32(x0) + inset + la * span) / Float32(size))
            out.texcoords.append((Float32(y0) + inset + lb * span) / Float32(size))
            out.indices.append(3 * f + k)
    var pool = JobPool()
    _ = pool.start(default_worker_count())
    var ctx = _Bake(
        Int(Pointer(to=field)),
        Int(mesh.positions.unsafe_ptr()),
        Int(mesh.indices.unsafe_ptr()),
        Int(texture.pixels.unsafe_ptr()),
        faces,
        grid,
        cell,
        size,
        gap,
    )
    run_parallel_ctx(pool, (faces + _BAKE_FACES - 1) // _BAKE_FACES, ctx, _bake_faces)
    _ = mesh.positions[0]
    _ = mesh.indices[0]
    _ = texture.pixels[0]
    out.roughness = mesh.roughness
    out.metallic = mesh.metallic
    out.base_color = 0xFFFFFFFF
    out.texture = 0
    var model = trellis_model(out^)
    model.textures.append(texture^)
    return model^
