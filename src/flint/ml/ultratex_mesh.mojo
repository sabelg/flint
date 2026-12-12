"""Render Hi3D geometry in the six TexVerse cameras and project material views back to a GLB."""
from std.math import isfinite
from flint.assets.image import NativeImage
from flint.assets.model import NativeMesh, NativeTexture
from flint.core.math import Vec3


def _blender(a: Vec3) -> Vec3:
    return Vec3(a.x, -a.z, a.y)


def _vertex(values: List[Float32], i: Int) -> Vec3:
    return Vec3(values[3 * i], values[3 * i + 1], values[3 * i + 2])


def _camera(v: Vec3, tile: Int) -> Vec3:
    # OpenGL camera axes for canonical views [000,001,003; 002,004,005].
    if tile == 0:
        return Vec3(v.x, v.z, -v.y)
    if tile == 1:
        return Vec3(-v.y, v.z, -v.x)
    if tile == 2:
        return Vec3(v.y, v.z, v.x)
    if tile == 3:
        return Vec3(-v.x, v.z, v.y)
    if tile == 4:
        return Vec3(v.x, v.y, v.z)
    return Vec3(-v.x, v.y, -v.z)


struct UltraTexProjector(Movable):
    var side: Int
    var center: Vec3
    var distance: Float32
    var depth: List[Float32]
    var normals: NativeImage
    var positions: List[Vec3]
    var shading: List[Vec3]
    var faces: List[Int]
    # Per atlas pixel, how far a generated view can be trusted there: 1 inside surfaces,
    # falling toward 0 within a few pixels of a silhouette or depth step, where the
    # generator's object outline and its background bleed onto the surface.
    var edge: List[Float32]

    def __init__(out self, mesh: NativeMesh, side: Int) raises:
        if (
            side < 16
            or side > 2048
            or side % 16
            or len(mesh.positions) < 9
            or len(mesh.positions) % 3
            or len(mesh.indices) < 3
            or len(mesh.indices) % 3
            or len(mesh.normals) != len(mesh.positions)
        ):
            raise Error("Expected indexed Hi3D triangles with vertex normals and a tile size divisible by 16")
        self.side = side
        self.faces = mesh.indices.copy()
        self.positions = List[Vec3]()
        self.shading = List[Vec3]()
        var lo = _blender(_vertex(mesh.positions, 0))
        var hi = lo
        for i in range(len(mesh.positions) // 3):
            var p = _blender(_vertex(mesh.positions, i))
            var n = _blender(_vertex(mesh.normals, i))
            if not (
                isfinite(p.x)
                and isfinite(p.y)
                and isfinite(p.z)
                and isfinite(n.x)
                and isfinite(n.y)
                and isfinite(n.z)
            ):
                raise Error("Nonfinite mesh geometry")
            self.positions.append(p)
            self.shading.append(n)
            lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
        for v in self.faces:
            if v < 0 or v >= len(self.positions):
                raise Error("Mesh index out of bounds")
        self.center = (hi + lo) * 0.5
        self.distance = 0
        for v in self.positions:
            for tile in range(6):
                var cam = _camera(v - self.center, tile)
                self.distance = max(
                    self.distance, cam.z + Float32(1.5625 / 0.46) * max(abs(cam.x), abs(cam.y))
                )
        if self.distance <= 0 or not isfinite(self.distance):
            raise Error("Degenerate mesh bounds")
        self.normals = NativeImage()
        self.normals.valid = True
        self.normals.width = side * 3
        self.normals.height = side * 2
        self.normals.pixels = List[UInt32](length=6 * side * side, fill=0)
        self.depth = List[Float32](length=6 * side * side, fill=0)
        self.edge = List[Float32]()
        for tile in range(6):
            var projected = List[Vec3](capacity=len(self.positions))
            for p in self.positions:
                projected.append(self.project(p, tile))
            for f in range(0, len(self.faces), 3):
                self._raster(projected, f, tile)
        self.edge = self._edge_trust()

    def _edge_trust(self) -> List[Float32]:
        var w = 3 * self.side
        var n = len(self.depth)
        var reach = max(2, self.side // 256)
        var dist = List[Int](length=n, fill=reach)
        for i in range(n):
            var d = self.depth[i]
            if d <= 0:
                continue
            var x = i % w
            var y = i // w
            for k in range(4):
                var xx = x + (1 if k == 0 else (-1 if k == 1 else 0))
                var yy = y + (1 if k == 2 else (-1 if k == 3 else 0))
                if xx < 0 or yy < 0 or yy >= 2 * self.side or xx // self.side != x // self.side or yy // self.side != y // self.side:
                    dist[i] = 0
                    break
                var e = self.depth[yy * w + xx]
                if e <= 0 or abs(e - d) > d * 0.01:
                    dist[i] = 0
                    break
        for step in range(1, reach):
            var next = dist.copy()
            for i in range(n):
                if dist[i] != reach or self.depth[i] <= 0:
                    continue
                var x = i % w
                var y = i // w
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        var xx = x + dx
                        var yy = y + dy
                        if xx < 0 or yy < 0 or yy >= 2 * self.side or xx // self.side != x // self.side or yy // self.side != y // self.side:
                            continue
                        if dist[yy * w + xx] == step - 1:
                            next[i] = step
            dist = next^
        var out = List[Float32](length=n, fill=0)
        for i in range(n):
            if self.depth[i] > 0:
                var t = min(Float32(1), (Float32(dist[i]) + 0.5) / Float32(reach))
                out[i] = t * t
        return out^

    def project(self, p: Vec3, tile: Int) -> Vec3:
        var c = _camera(p - self.center, tile)
        var inv = 1 / max(Float32(1e-12), self.distance - c.z)
        var scale = Float32(self.side) * 1.5625 * inv
        return Vec3(Float32(self.side) * 0.5 + c.x * scale, Float32(self.side) * 0.5 - c.y * scale, inv)

    def _pixel(self, x: Int, y: Int, tile: Int) -> Int:
        return ((tile // 3) * self.side + y) * 3 * self.side + (tile % 3) * self.side + x

    def _raster(mut self, projected: List[Vec3], f: Int, tile: Int):
        var ia = self.faces[f]
        var ib = self.faces[f + 1]
        var ic = self.faces[f + 2]
        var a = projected[ia]
        var b = projected[ib]
        var c = projected[ic]
        var det = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y)
        if abs(det) < 1e-10:
            return
        for y in range(
            max(0, Int(min(a.y, min(b.y, c.y)))), min(self.side, 1 + Int(max(a.y, max(b.y, c.y))))
        ):
            for x in range(
                max(0, Int(min(a.x, min(b.x, c.x)))), min(self.side, 1 + Int(max(a.x, max(b.x, c.x))))
            ):
                var dx = Float32(x) + 0.5 - c.x
                var dy = Float32(y) + 0.5 - c.y
                var wa = ((b.y - c.y) * dx + (c.x - b.x) * dy) / det
                var wb = ((c.y - a.y) * dx + (a.x - c.x) * dy) / det
                var wc = 1 - wa - wb
                if min(wa, min(wb, wc)) < 0:
                    continue
                wa *= a.z
                wb *= b.z
                wc *= c.z
                var z = wa + wb + wc
                var index = self._pixel(x, y, tile)
                if z <= self.depth[index]:
                    continue
                self.depth[index] = z
                var normal = (
                    self.shading[ia] * wa + self.shading[ib] * wb + self.shading[ic] * wc
                ).normalized()
                var red = UInt32(127.5 * (min(Float32(1), max(Float32(-1), normal.x)) + 1) + 0.5)
                var green = UInt32(127.5 * (min(Float32(1), max(Float32(-1), normal.y)) + 1) + 0.5)
                var blue = UInt32(127.5 * (min(Float32(1), max(Float32(-1), normal.z)) + 1) + 0.5)
                self.normals.pixels[index] = 0xFF000000 | (red << 16) | (green << 8) | blue

    def mesh_with_uvs(self) -> NativeMesh:
        """Choose the most front-facing visible projection per face; split vertices at view seams."""
        var mesh = NativeMesh()
        var mapped = Dict[Int, Int]()
        for f in range(0, len(self.faces), 3):
            var a = self.positions[self.faces[f]]
            var b = self.positions[self.faces[f + 1]]
            var c = self.positions[self.faces[f + 2]]
            var center = (a + b + c) * (1 / Float32(3))
            var normal = (b - a).cross(c - a)
            normal = normal * (1 / max(Float32(1e-30), normal.length()))
            var best = 0
            var score = -Float32.MAX
            for tile in range(6):
                var p = self.project(center, tile)
                var depth = self.depth[
                    self._pixel(
                        min(self.side - 1, max(0, Int(p.x))), min(self.side - 1, max(0, Int(p.y))), tile
                    )
                ]
                var value = _camera(normal, tile).z
                if depth > p.z * (1 + Float32(2) / Float32(self.side)):
                    value -= 3
                if value > score:
                    best = tile
                    score = value
            for j in range(3):
                var v = self.faces[f + j]
                var key = v * 6 + best
                var id = mapped.get(key, -1)
                if id < 0:
                    id = len(mesh.positions) // 3
                    mapped[key] = id
                    var p = self.project(self.positions[v], best)
                    var pos = self.positions[v]
                    var norm = self.shading[v]
                    mesh.positions.extend([pos.x, pos.z, -pos.y])
                    mesh.normals.extend([norm.x, norm.z, -norm.y])
                    mesh.texcoords.append((p.x + Float32((best % 3) * self.side)) / Float32(3 * self.side))
                    mesh.texcoords.append((p.y + Float32((best // 3) * self.side)) / Float32(2 * self.side))
                mesh.indices.append(id)
        return mesh^

    def world(self, x: Int, y: Int, tile: Int) -> Vec3:
        """Surface point under atlas pixel (x, y) of `tile`, in the projector's Blender frame."""
        var dist = 1 / self.depth[self._pixel(x, y, tile)]
        var scale = dist / (1.5625 * Float32(self.side))
        var u = (Float32(x) + 0.5 - Float32(self.side) * 0.5) * scale
        var v = (Float32(self.side) * 0.5 - Float32(y) - 0.5) * scale
        var z = self.distance - dist
        var pos = Vec3(u, -z, v)
        if tile == 1:
            pos = Vec3(-z, -u, v)
        elif tile == 2:
            pos = Vec3(z, u, v)
        elif tile == 3:
            pos = Vec3(-u, z, v)
        elif tile == 4:
            pos = Vec3(u, v, z)
        elif tile == 5:
            pos = Vec3(-u, v, -z)
        return pos + self.center

    def mesh_point(self, x: Int, y: Int, tile: Int) -> Vec3:
        """Surface point under atlas pixel (x, y) of `tile`, in the input mesh's Y-up frame."""
        var p = self.world(x, y, tile)
        return Vec3(p.x, p.z, -p.y)

    def _view_sample(self, pos: Vec3, normal: Vec3, view: Int) -> Int:
        """Atlas pixel of `view` that sees the surface point `pos` (facing `normal`), or -1."""
        if _camera(normal, view).z <= 0:
            return -1
        var projected = self.project(pos, view)
        var xx = Int(projected.x)
        var yy = Int(projected.y)
        if min(xx, yy) < 0 or max(xx, yy) >= self.side:
            return -1
        var sample = self._pixel(xx, yy, view)
        var depth = self.depth[sample]
        if (
            depth <= 0
            or abs(depth - projected.z) > projected.z * Float32(2) / Float32(self.side)
            or normal.dot(_unpack_normal(self.normals.pixels[sample])) < 0.8
        ):
            return -1
        return sample

    def confidence(self) -> List[Float32]:
        """Per atlas pixel: -1 where no surface maps, else the cosine of the most head-on
        consistent camera scaled by its edge trust (0 when no camera sees the surface)."""
        var out = List[Float32](length=len(self.depth), fill=-1)
        for tile in range(6):
            for y in range(self.side):
                for x in range(self.side):
                    var idx = self._pixel(x, y, tile)
                    if self.depth[idx] <= 0:
                        continue
                    var pos = self.world(x, y, tile)
                    var normal = _unpack_normal(self.normals.pixels[idx])
                    var best = Float32(0)
                    for view in range(6):
                        var sample = self._view_sample(pos, normal, view)
                        if sample >= 0:
                            best = max(best, _camera(normal, view).z * self.edge[sample])
                    out[idx] = best
        return out^

    def blend(
        self, image: NativeImage, linear_data: Bool = False, prior: NativeImage = NativeImage(), pad: Bool = True
    ) raises -> NativeTexture:
        """Reproject visible surface samples into a shared six-view texture and pad chart edges.

        A valid `prior` atlas (same layout, a colour known for every covered pixel) takes
        over where no view sees the surface well (grazing or hidden from all six cameras)
        and where the views give a near-white or near-black value the prior disagrees with.
        Prior texels far brighter than the surface around them are darkened first.
        Views are trusted less within a few pixels of silhouettes and depth steps, where
        the generator's background bleeds in. With `pad`, every pixel no camera filled
        well (gutters, surface no view sees, and without a prior, surface seen only at
        such edges) is grown from the surrounding surface colours, so no sample at any
        mip level reads the generator's background.
        """
        var w = self.normals.width
        var h = self.normals.height
        if not image.valid or image.width != w or image.height != h or len(image.pixels) != w * h:
            raise Error("Material atlas dimensions must match normal views")
        var use_prior = prior.valid
        if use_prior and (prior.width != w or prior.height != h or len(prior.pixels) != w * h):
            raise Error("Prior atlas dimensions must match normal views")
        var guide = List[UInt32]()
        if use_prior:
            guide = self._despeckle(prior.pixels)
        var tex = NativeTexture()
        tex.width = w
        tex.height = h
        tex.pixels = image.pixels.copy()
        var filled = List[Bool](length=w * h, fill=False)
        var decode = List[Float32]()
        for j in range(256):
            var x = Float32(j) / 255
            decode.append(
                x if linear_data else (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** Float32(2.4))
            )
        for tile in range(6):
            for y in range(self.side):
                for x in range(self.side):
                    var idx = self._pixel(x, y, tile)
                    if self.depth[idx] <= 0:
                        continue
                    var pos = self.world(x, y, tile)
                    var normal = _unpack_normal(self.normals.pixels[idx])
                    var sum = SIMD[DType.float32, 4](0)
                    var total = Float32(0)
                    var best = Float32(0)
                    for view in range(6):
                        var sample = self._view_sample(pos, normal, view)
                        if sample < 0:
                            continue
                        var angle = _camera(normal, view).z
                        var trust = self.edge[sample]
                        var weight = angle * angle * angle * angle * trust
                        total += weight
                        best = max(best, angle * trust)
                        comptime for c in range(3):
                            sum[c] += weight * decode[Int((image.pixels[sample] >> UInt32(8 * c)) & 255)]
                    if total > 0:
                        var pixel = UInt32(0xFF000000)
                        comptime for c in range(3):
                            var a = min(Float32(1), max(Float32(0), sum[c] / total))
                            var val = a if linear_data else (
                                12.92 * a if a <= 0.0031308 else 1.055 * (a ** Float32(1 / 2.4)) - 0.055
                            )
                            pixel |= UInt32(min(Float32(255), max(Float32(0), 255 * val + 0.5))) << UInt32(
                                8 * c
                            )
                        tex.pixels[idx] = pixel
                        # Without a prior, texels only seen next to a silhouette or depth
                        # step are regrown from the trusted surface around them.
                        filled[idx] = best >= ULTRATEX_MIN_TRUST
                    if use_prior:
                        tex.pixels[idx] = _mix_prior(
                            tex.pixels[idx], guide[idx], best if total > 0 else Float32(0), -normal.y
                        )
                        filled[idx] = True
        if pad:
            ultratex_pad(tex, filled^, self.side, UInt32(0xFF808080))
        return tex^

    def _despeckle(self, pixels: List[UInt32]) -> List[UInt32]:
        """Darken prior texels much brighter than the median luminance of the surface
        around them (thin light streaks from stray Gaussians), keeping their hue."""
        var w = 3 * self.side
        var radius = max(2, self.side // 128)
        var out = pixels.copy()
        var lum = List[Int](length=len(pixels), fill=-1)
        for i in range(len(pixels)):
            if self.depth[i] > 0:
                var p = pixels[i]
                lum[i] = (Int((p >> 16) & 255) + Int((p >> 8) & 255) + Int(p & 255)) // 3
        var hist = List[Int](length=64, fill=0)
        for i in range(len(pixels)):
            if lum[i] < 0:
                continue
            var x = i % w
            var y = i // w
            var x0 = (x // self.side) * self.side
            var y0 = (y // self.side) * self.side
            for k in range(64):
                hist[k] = 0
            var count = 0
            for yy in range(max(y0, y - radius), min(y0 + self.side, y + radius + 1)):
                for xx in range(max(x0, x - radius), min(x0 + self.side, x + radius + 1)):
                    var l = lum[yy * w + xx]
                    if l >= 0:
                        hist[l >> 2] += 1
                        count += 1
            var acc = 0
            var median = 0
            for k in range(64):
                acc += hist[k]
                if 2 * acc >= count:
                    median = 4 * k + 2
                    break
            if lum[i] <= median + 30:
                continue
            var scale = Float32(median + 30) / Float32(lum[i])
            var p = pixels[i]
            var q = p & 0xFF000000
            comptime for c in range(3):
                q |= UInt32(Float32(Int((p >> UInt32(8 * c)) & 255)) * scale + 0.5) << UInt32(8 * c)
            out[i] = q
        return out^

    def blend_material(self, image: NativeImage, base: NativeTexture) raises -> NativeTexture:
        """Metallic-roughness atlas (roughness green, metallic blue) from the generated views,
        guided by the finished base-colour atlas `base` and the view confidence, then padded."""
        var tex = self.blend(image, True, NativeImage(), False)
        ultratex_finish_material(tex, base, self.confidence(), self.side)
        return tex^


# Best view cosine x edge trust below which a texel's own views are not kept unguided.
comptime ULTRATEX_MIN_TRUST = Float32(0.1)
# Non-metal (blue 0), mid roughness (green 128), unoccluded (red 255).
comptime ULTRATEX_DEFAULT_MR = UInt32(0xFFFF8000)


def ultratex_pad(mut tex: NativeTexture, var filled: List[Bool], side: Int, fallback: UInt32):
    """Grow `filled` pixels outward ring by ring inside each `side`-square tile until the
    whole atlas is filled; each new pixel averages its already-filled 8-neighbours.

    Every pixel ends up a colour of its nearest chart, so bilinear taps and every mip
    level stay on surface colours. Tiles with nothing filled take the mean filled colour,
    or `fallback` when the atlas has none.
    """
    var w = tex.width
    var h = tex.height
    var n = w * h
    var queued = filled.copy()
    var ring = List[Int]()
    var mean = SIMD[DType.float64, 4](0)
    var seeds = 0
    for i in range(n):
        if not filled[i]:
            continue
        seeds += 1
        comptime for c in range(4):
            mean[c] += Float64(Int((tex.pixels[i] >> UInt32(8 * c)) & 255))
        _queue_neighbours(i, w, h, side, queued, ring)
    while len(ring) > 0:
        var colours = List[UInt32](capacity=len(ring))
        for i in ring:
            var x = i % w
            var y = i // w
            var tx = x // side
            var ty = y // side
            var sum = SIMD[DType.uint32, 4](0)
            var count = UInt32(0)
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    var xx = x + dx
                    var yy = y + dy
                    if xx < 0 or yy < 0 or xx >= w or yy >= h or xx // side != tx or yy // side != ty:
                        continue
                    var j = yy * w + xx
                    if not filled[j]:
                        continue
                    count += 1
                    comptime for c in range(4):
                        sum[c] += (tex.pixels[j] >> UInt32(8 * c)) & 255
            var pixel = UInt32(0)
            comptime for c in range(4):
                pixel |= ((sum[c] + count // 2) // max(UInt32(1), count)) << UInt32(8 * c)
            colours.append(pixel)
        var next = List[Int]()
        for k in range(len(ring)):
            tex.pixels[ring[k]] = colours[k]
            filled[ring[k]] = True
        for i in ring:
            _queue_neighbours(i, w, h, side, queued, next)
        ring = next^
    var rest = fallback
    if seeds > 0:
        rest = 0
        comptime for c in range(4):
            rest |= UInt32(Int(mean[c] / Float64(seeds) + 0.5)) << UInt32(8 * c)
    for i in range(n):
        if not filled[i]:
            tex.pixels[i] = rest


def _queue_neighbours(i: Int, w: Int, h: Int, side: Int, mut queued: List[Bool], mut out: List[Int]):
    var x = i % w
    var y = i // w
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            var xx = x + dx
            var yy = y + dy
            if xx < 0 or yy < 0 or xx >= w or yy >= h or xx // side != x // side or yy // side != y // side:
                continue
            var j = yy * w + xx
            if not queued[j]:
                queued[j] = True
                out.append(j)


def ultratex_finish_material(
    mut mr: NativeTexture, base: NativeTexture, confidence: List[Float32], side: Int, radius: Int = 4
):
    """Guide a blended metallic-roughness atlas by the base colour and view confidence, then pad it.

    `confidence` is `UltraTexProjector.confidence()`: -1 off the surface, else the best
    view cosine times its edge trust. For each surface pixel, a robust estimate comes from
    the confidence- and base-colour-weighted median of its tile neighbours within `radius`
    (similar base colour = same material), or non-metal mid roughness where none is
    reliable. The
    pixel keeps its own value as far as its confidence allows, clamped to the
    neighbourhood's median +- a MAD band, so isolated glossy or metallic specks vanish
    while material edges that follow the base colour survive.
    """
    var w = mr.width
    var h = mr.height
    var n = w * h
    var trust = List[Float32](length=n, fill=0)
    for i in range(n):
        trust[i] = _trust(confidence[i])
    var out = mr.pixels.copy()
    var hist = List[Float32](length=128, fill=0)
    for i in range(n):
        if confidence[i] < 0:
            continue
        var x = i % w
        var y = i // w
        var x0 = (x // side) * side
        var y0 = (y // side) * side
        var bi = base.pixels[i]
        for k in range(128):
            hist[k] = 0
        var seen = Float32(0)
        for yy in range(max(y0, y - radius), min(y0 + side, y + radius + 1)):
            for xx in range(max(x0, x - radius), min(x0 + side, x + radius + 1)):
                var j = yy * w + xx
                if j == i or trust[j] <= 0:
                    continue
                var weight = trust[j] * _similar(bi, base.pixels[j])
                if weight <= 0:
                    continue
                var q = mr.pixels[j]
                hist[Int((q >> 8) & 255) >> 2] += weight
                hist[64 + (Int(q & 255) >> 2)] += weight
                seen += weight
        # Shrink toward non-metal mid roughness by a fraction of one trusted neighbour.
        var r_med = Float32(128)
        var m_med = Float32(0)
        var r_mad = Float32(0)
        var m_mad = Float32(0)
        if seen > 0:
            var keep = seen / (seen + 0.5)
            r_med = _median(hist, 0, seen)
            m_med = _median(hist, 64, seen)
            r_mad = _mad(hist, 0, seen, r_med)
            m_mad = _mad(hist, 64, seen, m_med)
            r_med = 128 + (r_med - 128) * keep
            m_med *= keep
        var p = mr.pixels[i]
        var t = trust[i]
        var rough = _guided(Float32(Int((p >> 8) & 255)), r_med, r_mad, t)
        var metal = _guided(Float32(Int(p & 255)), m_med, m_mad, t)
        var red = (p >> 16) & 255 if t > 0 else UInt32(255)
        out[i] = 0xFF000000 | (red << 16) | (rough << 8) | metal
    mr.pixels = out^
    var filled = List[Bool](length=n, fill=False)
    for i in range(n):
        filled[i] = confidence[i] >= 0
    ultratex_pad(mr, filled^, side, ULTRATEX_DEFAULT_MR)


@always_inline
def _trust(best: Float32) -> Float32:
    """How far a texel's own projected value is believed, from its best view cosine."""
    var t = min(Float32(1), max(Float32(0), (best - 0.3) / 0.35))
    return t * t * (3 - 2 * t)


@always_inline
def _similar(a: UInt32, b: UInt32) -> Float32:
    """1 for equal base colours, falling to 0 at a distance of 0.25 (0..1 RGB)."""
    var d = Float32(0)
    comptime for c in range(3):
        var e = Float32(Int((a >> UInt32(8 * c)) & 255) - Int((b >> UInt32(8 * c)) & 255)) / 255
        d += e * e
    return max(Float32(0), 1 - d / 0.0625)


def _median(hist: List[Float32], offset: Int, total: Float32) -> Float32:
    """Weighted median (0..255) of a 64-bin histogram, interpolated within its bin."""
    var acc = Float32(0)
    var half = total * 0.5
    for k in range(64):
        var v = hist[offset + k]
        if acc + v >= half and v > 0:
            return (Float32(k) + (half - acc) / v) * 4
        acc += v
    return 255


def _mad(hist: List[Float32], offset: Int, total: Float32, median: Float32) -> Float32:
    """Weighted mean absolute deviation (0..255) about `median`, from bin centres."""
    var acc = Float32(0)
    for k in range(64):
        acc += hist[offset + k] * abs(Float32(k) * 4 + 2 - median)
    return acc / max(Float32(1e-6), total)


@always_inline
def _guided(value: Float32, median: Float32, spread: Float32, trust: Float32) -> UInt32:
    var band = 2 * spread + 16
    var kept = min(median + band, max(median - band, value))
    return UInt32(min(Float32(255), max(Float32(0), median + (kept - median) * trust + 0.5)))


def _mix_prior(view: UInt32, prior: UInt32, best: Float32, front: Float32) -> UInt32:
    """Blend the view colour toward the prior.

    The view weight falls with how obliquely the best camera saw the texel, and on
    surfaces facing away from the reference (front) camera, which UltraTex invents with
    no reference to follow, at most 60% of the colour comes from the views.
    """
    var t = min(Float32(1), max(Float32(0), (best - 0.3) / 0.35))
    t = t * t * (3 - 2 * t)
    if front < 0:
        t *= 1 - 0.4 * min(Float32(1), -2 * front)
    var lv = Float32(0)
    var lp = Float32(0)
    comptime for c in range(3):
        lv += Float32(Int((view >> UInt32(8 * c)) & 255))
        lp += Float32(Int((prior >> UInt32(8 * c)) & 255))
    lv /= 765
    lp /= 765
    # Near-black only means a hole in the view when it is close to pure black: dark
    # cloth sits around 0.05-0.1, and swapping it for a lighter prior speckles it.
    if (lv > 0.85 or lv < 0.04) and abs(lv - lp) > 0.12:
        t = 0
    var pixel = UInt32(0xFF000000)
    comptime for c in range(3):
        var a = Float32(Int((view >> UInt32(8 * c)) & 255))
        var b = Float32(Int((prior >> UInt32(8 * c)) & 255))
        pixel |= UInt32(min(Float32(255), b + (a - b) * t + 0.5)) << UInt32(8 * c)
    return pixel


def _unpack_normal(pixel: UInt32) -> Vec3:
    return Vec3(
        Float32((pixel >> 16) & 255) / 127.5 - 1,
        Float32((pixel >> 8) & 255) / 127.5 - 1,
        Float32(pixel & 255) / 127.5 - 1,
    )
