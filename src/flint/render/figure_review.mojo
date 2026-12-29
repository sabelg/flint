"""CPU review pictures of a rigged character: posed, coloured, shadowed and seen from several sides.

`render_figure_sheet` answers "does it look right from every side", `render_figure_view` takes one
picture, and `render_figure_strip` shows a clip at even times. No GPU or window is used.
"""
from std.math import cos, floor, isfinite, pi, pow, sin, sqrt, tan
from flint.assets.image import encode_png, linear_to_srgb_u8, srgb_u8_to_linear
from flint.assets.model import NativeModel
from flint.core.math import Mat4, Vec3
from flint.render.simd_canvas import SimdCanvas, pack_argb

comptime _SAMPLES = 2
comptime _FAR = Float32(1e9)
comptime _SHADOW_SIZE = 1536
comptime LOOK_PAINTED = 0
comptime LOOK_CLAY = 1
comptime LOOK_ANIME = 2


struct FigureView(Copyable, ImplicitlyCopyable, Movable):
    """A camera around the figure. Yaw 0 sees the front, 90 its left side; `low` and `high` frame it."""
    var yaw: Float32
    var pitch: Float32
    var low: Float32
    var high: Float32
    var span: Float32
    var target: Vec3

    def __init__(out self, yaw: Float32, pitch: Float32 = 4, low: Float32 = 0, high: Float32 = 1):
        self.yaw = yaw
        self.pitch = pitch
        self.low = low
        self.high = high
        self.span = 0
        self.target = Vec3()

    @staticmethod
    def shot(yaw: Float32, pitch: Float32, target: Vec3, span: Float32) -> Self:
        """A fixed camera: it looks at `target` and shows `span` metres from top to bottom."""
        var view = Self(yaw, pitch)
        view.span = span
        view.target = target
        return view


struct _Scene(Movable):
    """The posed figure as flat arrays."""
    var points: List[Vec3]
    var normals: List[Vec3]
    var colors: List[Vec3]
    var finish: List[Vec3]
    var fine: List[Bool]
    var triangles: List[Int]
    var low: Vec3
    var high: Vec3

    def __init__(out self):
        self.points = List[Vec3]()
        self.normals = List[Vec3]()
        self.colors = List[Vec3]()
        self.finish = List[Vec3]()
        self.fine = List[Bool]()
        self.triangles = List[Int]()
        self.low = Vec3(_FAR, _FAR, _FAR)
        self.high = Vec3(-_FAR, -_FAR, -_FAR)


def _pose(mut model: NativeModel, clip: Int, time: Float32) raises -> _Scene:
    if clip >= 0:
        model.sample_clip(clip, time)
    var world = model.global_transforms()
    var scene = _Scene()
    var bones = List[List[Mat4]]()
    for skin in model.skins:
        var row = List[Mat4]()
        for j in range(len(skin.joints)):
            var inverse = Mat4()
            for k in range(16):
                inverse.values[k] = skin.inverse_bind[j * 16 + k]
            row.append(world[skin.joints[j]].multiply(inverse))
        bones.append(row^)
    for m in range(len(model.meshes)):
        ref mesh = model.meshes[m]
        var base = len(scene.points)
        # Eyes and colours named ink... are drawn details already, so they take no line of their own.
        var fine = (mesh.roughness < 0.2 and mesh.metallic < 0.5) or mesh.material_name.startswith("ink")
        var tint = Vec3(srgb_u8_to_linear(Int((mesh.base_color >> 16) & 255)),
                        srgb_u8_to_linear(Int((mesh.base_color >> 8) & 255)),
                        srgb_u8_to_linear(Int(mesh.base_color & 255)))
        var skinned = mesh.skin >= 0 and mesh.skin < len(bones) and len(mesh.weights) >= 4 * mesh.vertex_count()
        for i in range(mesh.vertex_count()):
            var p = Vec3(mesh.positions[3 * i], mesh.positions[3 * i + 1], mesh.positions[3 * i + 2])
            var n = Vec3(mesh.normals[3 * i], mesh.normals[3 * i + 1], mesh.normals[3 * i + 2])
            if skinned:
                var moved = Vec3()
                var turned = Vec3()
                for k in range(4):
                    var w = mesh.weights[4 * i + k]
                    if w > 0:
                        ref bone = bones[mesh.skin][Int(mesh.joints[4 * i + k])]
                        moved = moved + bone.transform_point(p) * w
                        turned = turned + bone.transform_vector(n) * w
                p = moved
                n = turned.normalized()
            if not (isfinite(p.x) and isfinite(p.y) and isfinite(p.z)):
                raise Error("the pose moves a vertex of " + mesh.name + " to a point that is not finite")
            scene.points.append(p)
            scene.normals.append(n)
            scene.fine.append(fine)
            var color = tint
            if len(mesh.colors) == 4 * mesh.vertex_count():
                color = Vec3(tint.x * Float32(mesh.colors[4 * i]) / 255, tint.y * Float32(mesh.colors[4 * i + 1]) / 255,
                             tint.z * Float32(mesh.colors[4 * i + 2]) / 255)
            scene.colors.append(color)
            scene.finish.append(Vec3(mesh.roughness, mesh.metallic, mesh.emissive_strength if mesh.emissive_color.length_squared() > 0 else Float32(0)))
            scene.low = Vec3(min(scene.low.x, p.x), min(scene.low.y, p.y), min(scene.low.z, p.z))
            scene.high = Vec3(max(scene.high.x, p.x), max(scene.high.y, p.y), max(scene.high.z, p.z))
        for index in mesh.indices:
            if index < 0 or base + index >= len(scene.points):
                raise Error(mesh.name + " has a triangle index outside its vertices")
            scene.triangles.append(base + index)
    if len(scene.triangles) == 0:
        raise Error("there is nothing to draw")
    return scene^


struct _Shadow(Movable):
    """Depth from the key light, on a square plane."""
    var depth: List[Float32]
    var right: Vec3
    var up: Vec3
    var toward: Vec3
    var center: Vec3
    var scale: Float32

    def __init__(out self, scene: _Scene, toward: Vec3):
        self.depth = List[Float32](length=_SHADOW_SIZE * _SHADOW_SIZE, fill=-_FAR)
        self.toward = toward
        self.right = Vec3(0, 1, 0).cross(toward).normalized()
        self.up = toward.cross(self.right)
        self.center = (scene.low + scene.high) * 0.5
        self.scale = Float32(_SHADOW_SIZE) / max((scene.high - scene.low).length() * 1.04, Float32(1e-4))
        for t in range(0, len(scene.triangles), 3):
            var a = self.project(scene.points[scene.triangles[t]])
            var b = self.project(scene.points[scene.triangles[t + 1]])
            var c = self.project(scene.points[scene.triangles[t + 2]])
            var area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
            if abs(area) < 1e-9:
                continue
            for y in range(max(0, Int(min(a.y, min(b.y, c.y)))), min(_SHADOW_SIZE - 1, Int(max(a.y, max(b.y, c.y)))) + 1):
                for x in range(max(0, Int(min(a.x, min(b.x, c.x)))), min(_SHADOW_SIZE - 1, Int(max(a.x, max(b.x, c.x)))) + 1):
                    var px = Float32(x) + 0.5 - a.x
                    var py = Float32(y) + 0.5 - a.y
                    var v = (px * (c.y - a.y) - py * (c.x - a.x)) / area
                    var w = ((b.x - a.x) * py - (b.y - a.y) * px) / area
                    if v < 0 or w < 0 or v + w > 1:
                        continue
                    var z = a.z + (b.z - a.z) * v + (c.z - a.z) * w
                    var i = y * _SHADOW_SIZE + x
                    if z > self.depth[i]:
                        self.depth[i] = z

    def project(self, p: Vec3) -> Vec3:
        var d = p - self.center
        return Vec3(d.dot(self.right) * self.scale + _SHADOW_SIZE / 2, d.dot(self.up) * self.scale + _SHADOW_SIZE / 2, d.dot(self.toward))

    def light(self, p: Vec3, normal: Vec3, spread: Float32) -> Float32:
        """How much of the key light reaches a point, from 0 to 1."""
        var q = self.project(p + normal * 0.004)
        var lit = Float32(0)
        for j in range(-2, 3):
            for i in range(-2, 3):
                var x = Int(q.x + Float32(i) * spread)
                var y = Int(q.y + Float32(j) * spread)
                if x < 0 or y < 0 or x >= _SHADOW_SIZE or y >= _SHADOW_SIZE or self.depth[y * _SHADOW_SIZE + x] < q.z + 0.004:
                    lit += 1
        return lit / 25


def _toward(yaw: Float32, pitch: Float32) -> Vec3:
    var a = yaw * Float32(pi / 180)
    var b = pitch * Float32(pi / 180)
    return Vec3(sin(a) * cos(b), sin(b), cos(a) * cos(b))


def _draw(mut canvas: SimdCanvas, scene: _Scene, shadow: _Shadow, view: FigureView, left: Int, top: Int, width: Int, height: Int, look: Int):
    """Draws one cell with a long lens, then shades it from its depth and normals."""
    var w = width * _SAMPLES
    var h = height * _SAMPLES
    var tall = scene.high.y - scene.low.y
    var center = (scene.low + scene.high) * 0.5
    var y0 = scene.low.y + tall * view.low
    var y1 = scene.low.y + tall * view.high
    var close = view.high - view.low < 0.7 and view.span <= 0
    var target = Vec3(center.x, (y0 + y1) * 0.5, center.z) if view.span <= 0 else view.target
    if close:
        # Aim at the middle of what is inside the framed band, not of the whole figure.
        var lo = Vec3(_FAR, 0, _FAR)
        var hi = Vec3(-_FAR, 0, -_FAR)
        for p in scene.points:
            if p.y >= y0 and p.y <= y1:
                lo = Vec3(min(lo.x, p.x), 0, min(lo.z, p.z))
                hi = Vec3(max(hi.x, p.x), 0, max(hi.z, p.z))
        if hi.x > lo.x:
            target = Vec3((lo.x + hi.x) * 0.5, target.y, (lo.z + hi.z) * 0.5)
    var toward = _toward(view.yaw, view.pitch)
    var right = Vec3(0, 1, 0).cross(toward).normalized()
    var up = toward.cross(right)
    var span = (y1 - y0) * (Float32(1.06) if close else Float32(1.12))
    if view.span > 0:
        span = view.span
    elif not close:
        var side = Float32(0)
        for p in scene.points:
            side = max(side, abs((p - target).dot(right)))
        span = max(span, 2.12 * side * Float32(height) / Float32(width))
    comptime LENS = Float32(0.36)
    var distance = span / (2 * tan(LENS / 2))
    var eye = target + toward * distance
    var focal = Float32(h) / (2 * tan(LENS / 2))
    var depth = List[Float32](length=w * h, fill=0)
    var owner = List[Int32](length=w * h, fill=-1)
    var bary = List[Vec3](length=w * h, fill=Vec3())
    var screen = List[Vec3](capacity=len(scene.points))
    for p in scene.points:
        var d = p - eye
        var z = -d.dot(toward)
        var inv = 1 / max(z, Float32(1e-3))
        screen.append(Vec3(Float32(w) / 2 + d.dot(right) * focal * inv, Float32(h) / 2 - d.dot(up) * focal * inv, inv))
    for t in range(0, len(scene.triangles), 3):
        var a = screen[scene.triangles[t]]
        var b = screen[scene.triangles[t + 1]]
        var c = screen[scene.triangles[t + 2]]
        var area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
        if abs(area) < 1e-9:
            continue
        for y in range(max(0, Int(floor(min(a.y, min(b.y, c.y))))), min(h - 1, Int(max(a.y, max(b.y, c.y)))) + 1):
            for x in range(max(0, Int(floor(min(a.x, min(b.x, c.x))))), min(w - 1, Int(max(a.x, max(b.x, c.x)))) + 1):
                var px = Float32(x) + 0.5 - a.x
                var py = Float32(y) + 0.5 - a.y
                var v = (px * (c.y - a.y) - py * (c.x - a.x)) / area
                var u = ((b.x - a.x) * py - (b.y - a.y) * px) / area
                if v < -1e-6 or u < -1e-6 or v + u > 1.000001:
                    continue
                var inv = a.z + (b.z - a.z) * v + (c.z - a.z) * u
                var i = y * w + x
                if inv > depth[i]:
                    depth[i] = inv
                    owner[i] = Int32(t)
                    bary[i] = Vec3((1 - v - u) * a.z / inv, v * b.z / inv, u * c.z / inv)
    var color = List[Vec3](length=w * h, fill=Vec3())
    var key = shadow.toward
    var rim = _toward(view.yaw + 155, 28)
    var ground = scene.low.y if view.span <= 0 else Float32(0)
    for y in range(h):
        for x in range(w):
            var i = y * w + x
            var ray = (right * ((Float32(x) + 0.5 - Float32(w) / 2) / focal) + up * ((Float32(h) / 2 - Float32(y) - 0.5) / focal) - toward)
            var fade = Float32(y) / Float32(h)
            var back = Vec3(0.105, 0.120, 0.140) * (1.15 - 0.55 * fade)
            if owner[i] < 0:
                if ray.y < -1e-4 and not close:
                    var s = (ground - eye.y) / ray.y
                    var p = eye + ray * s
                    var out = (Vec3(p.x, 0, p.z) - Vec3(center.x, 0, center.z)).length() / max(tall, Float32(1e-3))
                    var near = max(Float32(0), 1 - out)
                    var contact = Float32(1)
                    if near > 0:
                        contact = 1 - (1 - shadow.light(p, Vec3(0, 1, 0), 5)) * 0.62 * near
                    back = back * (1 + 0.55 * near) * contact
                color[i] = back
                continue
            var t = Int(owner[i])
            var a = scene.triangles[t]
            var b = scene.triangles[t + 1]
            var c = scene.triangles[t + 2]
            var k = bary[i]
            var p = scene.points[a] * k.x + scene.points[b] * k.y + scene.points[c] * k.z
            var n = (scene.normals[a] * k.x + scene.normals[b] * k.y + scene.normals[c] * k.z).normalized()
            var face = (scene.points[b] - scene.points[a]).cross(scene.points[c] - scene.points[a]).normalized()
            var sees = (eye - p).normalized()
            if face.dot(sees) < 0 and n.dot(sees) < 0:
                n = -n
            var albedo = Vec3(0.52, 0.50, 0.47)
            var finish = Vec3(0.75, 0, 0)
            if look != LOOK_CLAY:
                albedo = scene.colors[a] * k.x + scene.colors[b] * k.y + scene.colors[c] * k.z
                finish = scene.finish[a]
            # Fade the shadow map out where the light only grazes, which is where it speckles.
            var graze = max(Float32(0), min(Float32(1), (n.dot(key) + 0.02) / 0.22))
            var shade = shadow.light(p, n, 1.6)
            if look == LOOK_ANIME:
                color[i] = _anime(albedo, finish, n, sees, key, view.yaw, shade)
                continue
            var lit = shade * graze * graze * (3 - 2 * graze)
            # Wrapped diffuse keeps cloth and skin from turning hard at the shadow edge.
            var facing = max(Float32(0), (n.dot(key) + 0.12) / 1.12) * lit
            var sky = 0.5 + 0.5 * n.y
            var open = _openness(depth, w, h, x, y, 1 / depth[i], focal, tall)
            var fill = (Vec3(0.30, 0.36, 0.46) * sky + Vec3(0.22, 0.17, 0.13) * (1 - sky)) * open
            var glancing = 1 - max(Float32(0), n.dot(sees))
            var edge = max(Float32(0), n.dot(rim)) * glancing * glancing * open
            var light = Vec3(2.25, 2.08, 1.86) * facing + fill + Vec3(0.9, 1.05, 1.3) * edge
            var half = (key + sees).normalized()
            var gloss = max(Float32(0.03), finish.x * finish.x)
            var sharp = max(Float32(0), n.dot(half))
            var d2 = sharp * sharp * (gloss * gloss - 1) + 1
            var spec = gloss * gloss / (4 * d2 * d2) * lit * max(Float32(0), n.dot(key))
            var f5 = glancing * glancing * glancing * glancing * glancing
            var f0 = Vec3(0.04, 0.04, 0.04) * (1 - finish.y) + albedo * finish.y
            var shine = f0 + (Vec3(1, 1, 1) - f0) * (f5 * (1 - 0.7 * finish.x))
            var mirror = n * (2 * n.dot(sees)) - sees
            var sky_mirror = (0.16 + 0.5 * max(Float32(0), mirror.y)) * open
            var hot = min(spec, Float32(6)) * 1.6 + sky_mirror
            var result = Vec3(albedo.x * light.x, albedo.y * light.y, albedo.z * light.z) * (1 - finish.y) + shine * hot
            color[i] = result + albedo * finish.z
    if look == LOOK_ANIME:
        _ink(color, depth, owner, scene, w, h, max(1, Int(Float32(h) / 700 + 0.5)))
    for y in range(height):
        for x in range(width):
            var sum = Vec3()
            for j in range(_SAMPLES):
                for k in range(_SAMPLES):
                    var c = color[(y * _SAMPLES + j) * w + x * _SAMPLES + k]
                    var drawn = look == LOOK_ANIME and owner[(y * _SAMPLES + j) * w + x * _SAMPLES + k] >= 0
                    sum = sum + (c if drawn else Vec3(_tone(c.x), _tone(c.y), _tone(c.z)))
            sum = sum * (Float32(1) / (_SAMPLES * _SAMPLES))
            canvas.pixels[(top + y) * canvas.width + left + x] = pack_argb(
                linear_to_srgb_u8(sum.x), linear_to_srgb_u8(sum.y), linear_to_srgb_u8(sum.z))


def _anime(albedo: Vec3, finish: Vec3, n: Vec3, sees: Vec3, key: Vec3, yaw: Float32, shade: Float32) -> Vec3:
    """Two flat tones with a hard edge. The dark tone is cooler and richer than the light one, never grey."""
    # Eyes stay clear of the shadow that hair throws on a face.
    var wet = finish.x < 0.2 and finish.y < 0.5
    var on = n.dot(key) > 0.10 and (shade > 0.5 or wet)
    var a = Vec3(max(albedo.x, Float32(1e-5)), max(albedo.y, Float32(1e-5)), max(albedo.z, Float32(1e-5)))
    var out = a * 1.12 if on else Vec3(pow(a.x, Float32(1.18)) * 0.40, pow(a.y, Float32(1.18)) * 0.33, pow(a.z, Float32(1.18)) * 0.50)
    var shiny = finish.y > 0.5 or finish.x < 0.5
    var half = (key + sees).normalized()
    if on and shiny and n.dot(half) > (Float32(0.90) if finish.y > 0.5 else Float32(0.955)):
        out = out + a * 0.9 + Vec3(0.10, 0.10, 0.10)
    if n.dot(sees) < 0.28 and n.dot(_toward(yaw + 155, 24)) > 0.35:
        out = out + a * 0.7 + Vec3(0.03, 0.03, 0.03)
    out = out + a * (finish.z * 0.6)
    return Vec3(min(Float32(1), out.x), min(Float32(1), out.y), min(Float32(1), out.z))


def _ink(mut color: List[Vec3], depth: List[Float32], owner: List[Int32], scene: _Scene, w: Int, h: Int, width: Int):
    """Draws lines where one surface passes in front of another, in a dark shade of the nearer colour."""
    var source = color.copy()
    for y in range(h):
        for x in range(w):
            var i = y * w + x
            var here = 1 / depth[i] if owner[i] >= 0 else _FAR
            var front = -1
            var nearest = here
            for dy in range(-width, width + 1):
                for dx in range(-width, width + 1):
                    if dx * dx + dy * dy > width * width + 1:
                        continue
                    var px = x + dx
                    var py = y + dy
                    if px < 0 or py < 0 or px >= w or py >= h:
                        continue
                    var j = py * w + px
                    if owner[j] < 0:
                        continue
                    var there = 1 / depth[j]
                    if there < nearest - 0.007 and not scene.fine[scene.triangles[Int(owner[j])]]:
                        nearest = there
                        front = j
            if front < 0:
                continue
            # A sloped surface changes depth too: a line needs a real step, not a steep slope.
            var back_x = x + (x - front % w)
            var back_y = y + (y - front // w)
            if owner[i] >= 0 and back_x >= 0 and back_y >= 0 and back_x < w and back_y < h:
                var b = back_y * w + back_x
                if owner[b] >= 0 and 1 / depth[b] - here > (here - nearest) * 0.5:
                    continue
            color[i] = source[front] * 0.045 + Vec3(0.004, 0.002, 0.005)


def _tone(v: Float32) -> Float32:
    """A soft shoulder above mid grey."""
    var x = max(Float32(0), v)
    return min(Float32(1), x * (1 + x * 0.16) / (1 + x * 0.62))


def _openness(depth: List[Float32], w: Int, h: Int, x: Int, y: Int, distance: Float32, focal: Float32, tall: Float32) -> Float32:
    """Darkens creases by looking for nearer surfaces around a pixel."""
    var hidden = Float32(0)
    var turn = Float32((x * 7 + y * 13) % 16) * Float32(pi / 8)
    comptime TAPS = 24
    for k in range(TAPS):
        var angle = turn + Float32(k) * 2.399963
        var reach = tall * 0.035 * sqrt((Float32(k) + 0.5) / TAPS)
        var px = x + Int(cos(angle) * reach * focal / distance)
        var py = y + Int(sin(angle) * reach * focal / distance)
        if px < 0 or py < 0 or px >= w or py >= h:
            continue
        var inv = depth[py * w + px]
        if inv <= 0:
            continue
        var nearer = distance - 1 / inv
        if nearer > tall * 0.002:
            hidden += min(Float32(1), nearer / (tall * 0.012)) * (Float32(1) if nearer < tall * 0.06 else Float32(0.25))
    return 1 - 0.72 * hidden / TAPS


def _check_clip(model: NativeModel, clip: Int) raises:
    if clip >= len(model.animations):
        raise Error("the figure has " + String(len(model.animations)) + " clips")


def render_figure_sheet(mut model: NativeModel, clip: Int = -1, time: Float32 = 0, look: Int = LOOK_PAINTED) raises -> List[UInt8]:
    """Front, three-quarter, side and back, with the head from the front, three-quarter and side below."""
    _check_clip(model, clip)
    var scene = _pose(model, clip, time)
    var shadow = _Shadow(scene, _toward(-38, 46))
    comptime W = 400
    comptime H = 800
    comptime HEAD = 520
    var canvas = SimdCanvas(W * 4, H + HEAD)
    canvas.clear(0x202830, 0x202830)
    var yaws: List[Float32] = [0, 38, 90, 180]
    var names: List[String] = ["FRONT", "THREE-QUARTER", "LEFT SIDE", "BACK"]
    for i in range(4):
        _draw(canvas, scene, shadow, FigureView(yaws[i]), i * W, 0, W, H, look)
        canvas.draw_text(i * W + 14, 12, names[i], 0xB6C8D2, 1)
    comptime WIDE = W * 4 // 3
    var head_yaws: List[Float32] = [0, 38, 90]
    # Close views follow a joint named head. Without one they show the top fifth of the figure.
    var head = -1
    for i in range(len(model.nodes)):
        if model.nodes[i].name == "head":
            head = i
    for i in range(3):
        var view = FigureView(head_yaws[i], 2, 0.80, 1.005)
        if head >= 0:
            var at = model.global_transforms()[head].transform_point(Vec3())
            view = FigureView.shot(head_yaws[i], 2, Vec3(at.x, at.y + 0.115, at.z), 0.44)
        _draw(canvas, scene, shadow, view, i * WIDE, H, WIDE, HEAD, look)
    for i in range(1, 4):
        canvas.draw_rect(i * W, 0, 1, H, 0x3A4650)
    for i in range(1, 3):
        canvas.draw_rect(i * WIDE, H, 1, HEAD, 0x3A4650)
    canvas.draw_rect(0, H, W * 4, 1, 0x3A4650)
    return encode_png(canvas.pixels, canvas.width, canvas.height)


def render_figure_view(mut model: NativeModel, view: FigureView, width: Int = 900, height: Int = 1200, clip: Int = -1,
                       time: Float32 = 0, look: Int = LOOK_PAINTED) raises -> List[UInt8]:
    """One picture. `view.low` and `view.high` crop by height, so 0.8 to 1 is the head."""
    _check_clip(model, clip)
    if width < 64 or height < 64 or width > 4096 or height > 4096:
        raise Error("a picture is 64 to 4096 pixels on each side")
    if view.high <= view.low:
        raise Error("the view's high must be above its low")
    var scene = _pose(model, clip, time)
    var shadow = _Shadow(scene, _toward(view.yaw - 40, 46))
    var canvas = SimdCanvas(width, height)
    _draw(canvas, scene, shadow, view, 0, 0, width, height, look)
    return encode_png(canvas.pixels, canvas.width, canvas.height)


def render_figure_strip(mut model: NativeModel, clip: Int, frames: Int = 6, yaw: Float32 = 60, look: Int = LOOK_PAINTED) raises -> List[UInt8]:
    """A clip at even times, left to right, for checking how the rig bends."""
    if clip < 0:
        raise Error("choose a clip")
    _check_clip(model, clip)
    if frames < 1 or frames > 12:
        raise Error("a strip has 1 to 12 frames")
    comptime W = 300
    comptime H = 620
    var canvas = SimdCanvas(W * frames, H)
    var scenes = List[_Scene]()
    var low = Vec3(_FAR, 0, _FAR)
    var high = Vec3(-_FAR, -_FAR, -_FAR)
    for f in range(frames):
        var scene = _pose(model, clip, model.animations[clip].duration * Float32(f) / Float32(frames))
        low = Vec3(min(low.x, scene.low.x), min(low.y, scene.low.y), min(low.z, scene.low.z))
        high = Vec3(max(high.x, scene.high.x), max(high.y, scene.high.y), max(high.z, scene.high.z))
        scenes.append(scene^)
    # One frame for the whole strip, standing on y = 0, so that height changes can be seen.
    for f in range(frames):
        scenes[f].low = low
        scenes[f].high = high
        var shadow = _Shadow(scenes[f], _toward(-38, 46))
        _draw(canvas, scenes[f], shadow, FigureView(yaw), f * W, 0, W, H, look)
    return encode_png(canvas.pixels, canvas.width, canvas.height)


def figure_clip_ground(mut model: NativeModel, clip: Int, frames: Int = 12) raises -> List[Float32]:
    """The height of the lowest point at even times. A walk that stays on the ground reads near zero."""
    _check_clip(model, clip)
    if clip < 0 or frames < 1:
        raise Error("choose a clip and at least one frame")
    var out = List[Float32]()
    for f in range(frames):
        out.append(_pose(model, clip, model.animations[clip].duration * Float32(f) / Float32(frames)).low.y)
    return out^


def render_figure_faces(mut model: NativeModel, clips: List[Int], center: Vec3, span: Float32, yaw: Float32 = 18, look: Int = LOOK_ANIME) raises -> List[UInt8]:
    """The same head once for each clip, for comparing expressions."""
    if len(clips) == 0 or len(clips) > 12:
        raise Error("choose 1 to 12 faces")
    comptime SIZE = 420
    var across = min(3, len(clips))
    var down = (len(clips) + across - 1) // across
    var canvas = SimdCanvas(SIZE * across, SIZE * down)
    for i in range(len(clips)):
        _check_clip(model, clips[i])
        var scene = _pose(model, clips[i], 0)
        var shadow = _Shadow(scene, _toward(yaw - 40, 46))
        _draw(canvas, scene, shadow, FigureView.shot(yaw, 2, center, span), i % across * SIZE, i // across * SIZE, SIZE, SIZE, look)
        canvas.draw_text(i % across * SIZE + 12, i // across * SIZE + 12, model.animations[clips[i]].name.upper(), 0xE8E2D4, 1)
    return encode_png(canvas.pixels, canvas.width, canvas.height)


def shot_at(shots: List[List[Float32]], time: Float32) -> FigureView:
    """The camera at a time. Rows are time, yaw, pitch, height, span, x and z; two rows at one time make a cut."""
    var i = 0
    while i + 1 < len(shots) and shots[i + 1][0] <= time + 1e-4:
        i += 1
    ref a = shots[i]
    if i + 1 >= len(shots) or shots[i + 1][0] <= a[0]:
        return FigureView.shot(a[1], a[2], Vec3(a[5], a[3], a[6]), a[4])
    ref b = shots[i + 1]
    var t = max(Float32(0), min(Float32(1), (time - a[0]) / (b[0] - a[0])))
    t = t * t * (3 - 2 * t)
    return FigureView.shot(a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t,
                           Vec3(a[5] + (b[5] - a[5]) * t, a[3] + (b[3] - a[3]) * t, a[6] + (b[6] - a[6]) * t), a[4] + (b[4] - a[4]) * t)


def render_figure_film(mut model: NativeModel, clip: Int, shots: List[List[Float32]], frames: Int = 12, width: Int = 480,
                       height: Int = 270, look: Int = LOOK_ANIME) raises -> List[UInt8]:
    """A storyboard: stills at even times, four across, seen through the clip's own camera."""
    _check_clip(model, clip)
    if clip < 0 or len(shots) == 0:
        raise Error("choose a clip that has shots")
    if frames < 1 or frames > 48 or width < 64 or height < 64 or width > 1920 or height > 1920:
        raise Error("a storyboard has 1 to 48 frames of 64 to 1920 pixels")
    var across = min(4, frames)
    var canvas = SimdCanvas(width * across, height * ((frames + across - 1) // across))
    for f in range(frames):
        var time = model.animations[clip].duration * (Float32(f) + 0.5) / Float32(frames)
        var view = shot_at(shots, time)
        var scene = _pose(model, clip, time)
        var shadow = _Shadow(scene, _toward(-38, 46))
        _draw(canvas, scene, shadow, view, f % across * width, f // across * height, width, height, look)
        canvas.draw_text(f % across * width + 8, f // across * height + 8, String(Int(time * 100) // 100) + "." + String(Int(time * 10) % 10), 0xE8E2D4, 1)
    return encode_png(canvas.pixels, canvas.width, canvas.height)
