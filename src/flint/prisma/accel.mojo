"""Bounded triangle BVH with pre-order skip indices shared by CPU and MAX."""
from std.math import abs, cos, sin, sqrt, tan, exp2
from flint.core.math import Vec3
from flint.core.json import JsonDocument
from flint.assets.hdr_image import decode_hdr_or_exr
from flint.platform.os import read_bytes, file_size
from flint.prisma.scene import Scene, Ink, fields, opt, flag, num, vec, count
from flint.prisma.geometry import PI, unit, require
from flint.prisma.textures import FP, load_map, texel
from flint.prisma.exchange import lower, upper, append3

comptime LIGHT = 64
comptime MATERIAL = 320
comptime HEADER = MATERIAL + 257 * 32
comptime NODE = 9
comptime TRI = 35


@fieldwise_init
struct Triangle(Copyable, ImplicitlyCopyable, Movable):
    var a: Vec3
    var b: Vec3
    var c: Vec3
    var na: Vec3
    var nb: Vec3
    var nc: Vec3
    var la: Vec3
    var lb: Vec3
    var lc: Vec3
    var slot: Int
    var part: Int

    def center(self) -> Vec3:
        return (self.a + self.b + self.c) * (1.0 / 3.0)


@fieldwise_init
struct Branch(Copyable, ImplicitlyCopyable, Movable):
    var low: Vec3
    var high: Vec3
    var skip: Int
    var first: Int
    var size: Int


def axis(v: Vec3, i: Int) -> Float32:
    return v.x if i == 0 else v.y if i == 1 else v.z


def area(v: Vec3) -> Float32:
    return v.x * v.y + v.y * v.z + v.z * v.x


@fieldwise_init
struct Bucket(Copyable, ImplicitlyCopyable, Movable):
    var low: Vec3
    var high: Vec3
    var count: Int
    var prefix: Float32


struct Tree(Movable):
    var tris: List[Triangle]
    var order: List[Int]
    var nodes: List[Branch]

    def __init__(out self):
        self.tris = []
        self.order = []
        self.nodes = []

    def split(mut self, a: Int, b: Int, depth: Int, mut buckets: List[Bucket]):
        var lo = Vec3(1e30, 1e30, 1e30)
        var hi = -lo
        var c0 = lo
        var c1 = hi
        for j in range(a, b):
            ref f = self.tris[self.order[j]]
            lo = lower(lo, lower(f.a, lower(f.b, f.c)))
            hi = upper(hi, upper(f.a, upper(f.b, f.c)))
            c0 = lower(c0, f.center())
            c1 = upper(c1, f.center())
        var at = len(self.nodes)
        self.nodes.append(Branch(lo, hi, at + 1, a, b - a))
        if b - a <= 5 or depth >= 48:
            return
        # Prisma's 12-bin surface-area heuristic. Children may reuse the
        # scratch storage once this node has selected its partition.
        var dim = -1
        var pivot = 0
        var scale: Float32 = 0
        var cost = Float32(b - a) * area(hi - lo)
        for k in range(3):
            var base = axis(c0, k)
            var span = axis(c1, k) - base
            if span < 1e-7:
                continue
            var s = 12 / span
            for j in range(12):
                buckets[j] = Bucket(hi, lo, 0, 0)
            for j in range(a, b):
                ref f = self.tris[self.order[j]]
                var index = min(11, max(0, Int((axis(f.center(), k) - base) * s)))
                ref bucket = buckets[index]
                bucket.low = lower(bucket.low, lower(f.a, lower(f.b, f.c)))
                bucket.high = upper(bucket.high, upper(f.a, upper(f.b, f.c)))
                bucket.count += 1
            var low = hi
            var high = lo
            var total = 0
            for j in range(12):
                low = lower(low, buckets[j].low)
                high = upper(high, buckets[j].high)
                total += buckets[j].count
                buckets[j].prefix = Float32(total) * area(high - low)
            low = hi
            high = lo
            total = 0
            for j in range(11, 0, -1):
                low = lower(low, buckets[j].low)
                high = upper(high, buckets[j].high)
                total += buckets[j].count
                var trial = buckets[j - 1].prefix + Float32(total) * area(high - low) + area(hi - lo) * 0.6
                if trial < cost:
                    cost = trial
                    pivot = j
                    scale = s
                    dim = k
        if dim < 0:
            return
        var m = a
        for j in range(a, b):
            if (axis(self.tris[self.order[j]].center(), dim) - axis(c0, dim)) * scale < Float32(pivot):
                var old = self.order[j]
                self.order[j] = self.order[m]
                self.order[m] = old
                m += 1
        if m == a or m == b:
            return
        self.split(a, m, depth + 1, buckets)
        self.split(m, b, depth + 1, buckets)
        self.nodes[at].size = 0
        self.nodes[at].skip = len(self.nodes)

    def build(mut self, s: Scene) raises -> String:
        var old = len(self.tris)
        self.tris.clear()
        for part in range(len(s.parts)):
            ref p = s.parts[part]
            if p.mesh < 0:
                continue
            ref mesh = s.meshes[p.mesh]
            var q = p.world.q
            var o = p.world.p
            for j in range(0, len(mesh.indices), 3):
                var a = mesh.indices[j]
                var b = mesh.indices[j + 1]
                var c = mesh.indices[j + 2]
                var u = mesh.points[a]
                var v = mesh.points[b]
                var w = mesh.points[c]
                self.tris.append(
                    Triangle(
                        o + q.rotate(u),
                        o + q.rotate(v),
                        o + q.rotate(w),
                        q.rotate(mesh.normals[a]),
                        q.rotate(mesh.normals[b]),
                        q.rotate(mesh.normals[c]),
                        u,
                        v,
                        w,
                        p.material,
                        part,
                    )
                )
        require(len(self.tris) > 0, "Empty mesh")
        if old != len(self.tris) or not self.nodes:
            self.order.clear()
            self.nodes.clear()
            for i in range(len(self.tris)):
                self.order.append(i)
            var scratch = List[Bucket](length=12, fill=Bucket(Vec3(), Vec3(), 0, 0))
            self.split(0, len(self.tris), 0, scratch)
            return "build"
        self.refit()
        return "refit"

    def refit(mut self):
        # A leaf owns a fixed list of triangle IDs. Even complete replacement
        # of a same-count mesh is safe once every leaf and ancestor is refit.
        for j in range(len(self.nodes) - 1, -1, -1):
            var node = self.nodes[j]
            var lo = Vec3(1e30, 1e30, 1e30)
            var hi = -lo
            if node.size > 0:
                for f in range(node.first, node.first + node.size):
                    ref t = self.tris[self.order[f]]
                    lo = lower(lo, lower(t.a, lower(t.b, t.c)))
                    hi = upper(hi, upper(t.a, upper(t.b, t.c)))
            else:
                var left = self.nodes[j + 1]
                var right = self.nodes[left.skip]
                lo = lower(left.low, right.low)
                hi = upper(left.high, right.high)
            self.nodes[j].low = lo
            self.nodes[j].high = hi


def put3(mut buf: List[Float32], i: Int, v: Vec3):
    buf[i] = v.x
    buf[i + 1] = v.y
    buf[i + 2] = v.z


def add_light(mut buf: List[Float32], pos: Vec3, target: Vec3, w: Float32, h: Float32, col: Vec3) raises:
    var index = Int(buf[15])
    require(index < 16 and (target - pos).length() > 1e-5, "Invalid light direction or count")
    var k = LIGHT + 16 * index
    var n = unit(target - pos)
    var axis = unit(n.cross(Vec3(0, 0, 1) if abs(n.y) > 0.999999 else Vec3(0, 1, 0)))
    put3(buf, k, pos)
    put3(buf, k + 3, n)
    put3(buf, k + 6, axis * w)
    put3(buf, k + 9, axis.cross(n) * h)
    put3(buf, k + 12, col)
    buf[k + 15] = w * h
    buf[15] += 1


def pack_scene(s: Scene, tree: Tree, photo: JsonDocument, depth: Int = 2) raises -> List[Float32]:
    var buf = List[Float32](length=HEADER, fill=0)
    var root = photo.root
    var photographic = photo.valid and root >= 0
    if photographic:
        fields(
            photo,
            root,
            "clamp hdri rotation gain lights floor floor_radius floor_rough sweep marble focal_mm f_stop focus_mm ev bounces textures denoise dispersion backdrop orthographic_mm mask fibers",
        )
        var glass = photo.object_get(root, "dispersion")
        if glass >= 0:
            put3(buf, 46, vec(photo, glass, 1.001, 2.5))
    var focal = opt(photo, root, "focal_mm", 0, 8, 500)
    var tanhalf = 18 / focal if focal > 0 else tan(s.fov * (PI / 360))
    var forward = unit(s.target - s.eye)
    var right = unit(forward.cross(Vec3(0, 1, 0)))
    put3(buf, 0, s.eye)
    put3(buf, 3, forward)
    put3(buf, 6, right)
    put3(buf, 9, right.cross(forward))
    buf[12] = tanhalf
    # Orthographic span in millimetres at the authored zoom. The ratio
    # preserves cursor-anchored zoom for both projection types.
    var span_mm = opt(photo, root, "orthographic_mm", 0, 0.01, 100000)
    if span_mm > 0:
        require(focal == 0 and photo.object_get(root, "f_stop") < 0, "Orthographic cameras have no lens")
        buf[37] = (s.target - s.eye).length()
        buf[12] = span_mm / (2 * buf[37])
    for mode in ["mask", "fibers"]:
        var selected = photo.object_get(root, mode)
        if selected >= 0:
            var slot = photo.text(selected)
            require(
                buf[38] == 0 and slot in s.names, "Choose one existing material for the diagnostic view"
            )
            buf[38] = 1 if mode == "mask" else 2
            for j in range(len(s.names)):
                if s.names[j] == slot:
                    buf[39] = Float32(j)
    buf[13] = Float32(len(tree.nodes))
    buf[14] = Float32(count(photo, root, "bounces", 7, 32) if photographic else depth + 1)
    buf[16] = Float32(Int(photographic))
    buf[17] = opt(photo, root, "floor_radius", Float32(10000 if photographic else 0), 0, 100000)
    var backdrop = photo.object_get(root, "backdrop")
    if backdrop >= 0:
        for key in ["hdri", "sweep", "marble", "floor", "floor_radius", "floor_rough"]:
            require(photo.object_get(root, key) < 0, "Atelier backdrop conflicts with " + key)
        var modes = ["amber", "marine", "alloy", "grid"]
        for i in range(len(modes)):
            if photo.text(backdrop) == modes[i]:
                buf[36] = Float32(i + 1)
        require(buf[36] > 0, "Unknown backdrop")
        buf[17] = 0
    buf[18] = Float32(Int(flag(photo, root, "marble")))
    buf[19] = opt(photo, root, "gain", 1, 0, 100)
    # Radiance cap per sample. 0 removes it, for reference images.
    var cap = opt(photo, root, "clamp", 10, 0, 1000000)
    buf[49] = cap if cap > 0 else Float32(1e30)
    buf[20] = opt(photo, root, "rotation", 0, -360, 360) * PI / 180
    buf[21] = exp2(opt(photo, root, "ev", 0, -12, 12))
    buf[22] = opt(photo, root, "focus_mm", (s.target - s.eye).length(), 1, 100000)
    var stop = opt(photo, root, "f_stop", 0, 0.7, 128)
    if stop > 0:
        buf[23] = 9 / (tanhalf * stop)
    buf[24] = Float32(Int(flag(photo, root, "denoise")))
    put3(buf, 25, Vec3(0.16, 0.16, 0.16) if photographic else s.background)
    var maps = photo.object_get(root, "textures")
    if maps >= 0:
        require(photo.nodes[maps].kind == 5, "Invalid textures")
        for key in photo.nodes[maps].keys:
            require(key in s.names, "Unknown texture slot " + key)
    var pixels = List[Float32]()
    var loaded = Dict[String, Int]()
    var relief = False
    for i in range(len(s.names)):
        var k = MATERIAL + i * 32
        var ink = s.materials[i]
        buf[k + 10] = 50
        put3(buf, k, ink.color)
        buf[k + 3] = ink.metal
        buf[k + 4] = ink.rough
        buf[k + 5] = ink.ior
        buf[k + 6] = ink.grain
        buf[k + 7] = ink.coat
        buf[k + 8] = ink.anisotropy
        var t = photo.object_get(maps, s.names[i])
        if t >= 0:
            fields(photo, t, "pattern scale_mm plane color roughness normal height displacement_mm")
            var plane = photo.text(photo.object_get(t, "plane"), "xz")
            require(plane == "xy" or plane == "xz" or plane == "yz", "Unknown texture plane")
            buf[k + 11] = Float32(0 if plane == "xy" else 1 if plane == "xz" else 2)
            var amount = photo.object_get(t, "displacement_mm")
            require(
                (amount >= 0) == (photo.object_get(t, "height") >= 0), "Pair height and displacement_mm"
            )
            if amount >= 0:
                buf[k + 12] = num(photo, amount, -100, 100)
                relief = True
            var channel = 0
            for key in ["color", "roughness", "normal", "height"]:
                var a = photo.object_get(t, key)
                if a >= 0:
                    var index = load_map(photo.text(a), channel == 0, pixels, loaded)
                    # Split large map offsets into two exactly representable integers.
                    buf[k + 13 + channel * 2] = Float32(1 + index % 65536)
                    buf[k + 14 + channel * 2] = Float32(index // 65536)
                channel += 1
            var pattern = photo.text(photo.object_get(t, "pattern"), "plain")
            var found = False
            var patterns = [
                "plain",
                "wood",
                "brushed",
                "glaze",
                "foam",
                "liquid",
                "portrait",
                "glazeGradient",
                "paper",
                "satinMetal",
            ]
            for j in range(len(patterns)):
                if patterns[j] == pattern:
                    buf[k + 9] = Float32(j)
                    found = True
            require(found, "Unknown pattern")
            buf[k + 10] = opt(photo, t, "scale_mm", 50, 0.01)
    var floor_slot = MATERIAL + 256 * 32
    var floor = photo.object_get(root, "floor")
    put3(buf, floor_slot, vec(photo, floor, 0, 1) if floor >= 0 else Vec3(0.4, 0.4, 0.4))
    buf[floor_slot + 4] = opt(photo, root, "floor_rough", 0.55, 0, 1)
    buf[floor_slot + 5] = 1
    var sweep = photo.object_get(root, "sweep")
    if sweep >= 0:
        fields(photo, sweep, "angle start radius")
        var angle = num(photo, photo.object_get(sweep, "angle"), -360, 360) * PI / 180
        buf[31] = sin(angle)
        buf[32] = cos(angle)
        buf[33] = num(photo, photo.object_get(sweep, "start"), 1)
        buf[34] = num(photo, photo.object_get(sweep, "radius"), 1)
    var lights = photo.object_get(root, "lights")
    require(
        lights < 0 or (photo.nodes[lights].kind == 4 and photo.array_size(lights) <= 16), "Invalid lights"
    )
    for j in range(photo.array_size(lights)):
        var l = photo.at(lights, j)
        fields(photo, l, "pos target size radiance")
        var size = photo.object_get(l, "size")
        require(photo.array_size(size) == 2, "Invalid light size")
        add_light(
            buf,
            vec(photo, photo.object_get(l, "pos")),
            vec(photo, photo.object_get(l, "target")),
            num(photo, photo.at(size, 0), 0.1, 10000),
            num(photo, photo.at(size, 1), 0.1, 10000),
            vec(photo, photo.object_get(l, "radiance"), 0, 1000),
        )
    var hdri = photo.object_get(root, "hdri")
    if not photographic:
        var span = max((s.eye - s.target).length() * tanhalf, Float32(0.1))
        var a = s.light * PI / 180
        var x = Vec3(cos(a), 0, -sin(a))
        var z = Vec3(sin(a), 0, cos(a))
        var y = Vec3(0, 1, 0)
        var t = s.target
        add_light(
            buf, t + (x * (-2.1) + y * 2.6 + z * 2) * span, t, span * 2, span * 2.8, Vec3(7, 6.5, 5.8)
        )
        add_light(buf, t + (x * 2 + y * 1.7 - z * 1.8) * span, t, span, span * 2.8, Vec3(6, 6.5, 7.5))
        add_light(buf, t + (x * 2.4 + z * 1.4) * span, t, span * 0.52, span * 3, Vec3(3.2, 3.3, 3.6))
        add_light(buf, t + y * 3 * span, t, span * 2.4, span * 1.2, Vec3(4, 4, 4))
    elif hdri < 0 and buf[15] == 0:
        add_light(buf, Vec3(-400, 600, 300), Vec3(0, 100, 0), 500, 500, Vec3(6, 5.7, 5.4))
    var displaced = Tree()
    if relief:
        displaced.tris = tree.tris.copy()
        displaced.nodes = tree.nodes.copy()
        displaced.order = tree.order.copy()
        var ptr = FP(unsafe_from_address=Int(pixels.unsafe_ptr()))
        for j in range(len(displaced.tris)):
            ref t = displaced.tris[j]
            var k = MATERIAL + 32 * t.slot
            if buf[k + 19] == 0:
                continue
            var index = Int(buf[k + 19]) - 1 + 65536 * Int(buf[k + 20])
            var plane = Int(buf[k + 11])
            var scale = buf[k + 10]
            var normal = Vec3(0, 0, 1) if plane == 0 else Vec3(0, 1, 0) if plane == 1 else Vec3(1, 0, 0)
            var axis = s.parts[t.part].world.q.rotate(normal) * buf[k + 12]
            t.a = t.a + axis * (texel(ptr, index, t.la, plane, scale).x - 0.5)
            t.b = t.b + axis * (texel(ptr, index, t.lb, plane, scale).x - 0.5)
            t.c = t.c + axis * (texel(ptr, index, t.lc, plane, scale).x - 0.5)
            var cross = (t.b - t.a).cross(t.c - t.a)
            require(cross.dot(cross) > 1e-18, "Displacement collapsed a face")
            t.na = unit(cross)
            t.nb = t.na
            t.nc = t.na
        displaced.refit()
    ref active = displaced if relief else tree
    for n in active.nodes:
        append3(buf, n.low)
        append3(buf, n.high)
        buf.append(Float32(n.skip))
        buf.append(Float32(n.first))
        buf.append(Float32(n.size))
    for j in active.order:
        ref t = active.tris[j]
        append3(buf, t.a)
        append3(buf, t.b - t.a)
        append3(buf, t.c - t.a)
        append3(buf, t.na)
        append3(buf, t.nb)
        append3(buf, t.nc)
        append3(buf, t.la)
        append3(buf, t.lb)
        append3(buf, t.lc)
        buf.append(Float32(t.slot))
        buf.append(Float32(t.part))
        var rotation = s.parts[t.part].world.q
        append3(buf, rotation.rotate(Vec3(1, 0, 0)))
        append3(buf, rotation.rotate(Vec3(0, 1, 0)))
    buf[28] = Float32(len(tree.tris))
    if hdri >= 0:
        var path = photo.text(hdri)
        require(
            path.find("\x00").or_else(-1) < 0 and file_size(path) > 0 and file_size(path) <= 128 * 1048576,
            "Invalid HDR environment " + path,
        )
        var env = decode_hdr_or_exr(read_bytes(path))
        require(env.valid and env.width <= 4096 and env.height <= 2048, "Invalid HDR panorama")
        buf[29] = Float32(env.width)
        buf[30] = Float32(env.height)
        # Sample the panorama by emitted power per texel solid angle.
        var total: Float64 = 0
        var sums = List[Float64](capacity=len(env.pixels))
        for y in range(env.height):
            var step = Float64(PI) / Float64(env.height)
            var area = (
                2 * Float64(PI) * (cos(step * Float64(y)) - cos(step * Float64(y + 1))) / Float64(env.width)
            )
            for x in range(env.width):
                var pixel = env.pixels[y * env.width + x]
                require(
                    min(pixel.x, min(pixel.y, pixel.z)) >= 0
                    and max(pixel.x, max(pixel.y, pixel.z)) <= 1e10,
                    "Invalid HDR value",
                )
                append3(buf, pixel)
                total += area * Float64(pixel.dot(Vec3(0.2126, 0.7152, 0.0722)))
                sums.append(total)
        require(total > 0, "Empty HDR illumination")
        buf[35] = 1 / Float32(total)
        for sum in sums:
            buf.append(Float32(sum / total))
    for v in pixels:
        buf.append(v)
    return buf^
