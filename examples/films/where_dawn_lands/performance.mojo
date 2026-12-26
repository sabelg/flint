"""Render the exported GLB using its embedded clip and inverse bind matrices."""
from std.math import sin, cos, sqrt, abs, min, max, tan
from flint.assets.model import NativeModel
from flint.core.math import Vec3, Mat4
from flint.assets.image import NativeImage
from skeleton import pulse
from main import Scene, traveler, TAU, mix, ease


def local(v: Vec3) -> Vec3:
    return Vec3(0.83205 * v.x - 0.5547 * v.z, v.y, 0.5547 * v.x + 0.83205 * v.z)


def look(mut scene: Scene, eye: Vec3, target: Vec3, fov: Float32):
    scene.eye = eye
    scene.front = (target - eye).normalized()
    scene.right = Vec3(0, 1, 0).cross(scene.front).normalized()
    scene.up = scene.front.cross(scene.right)
    scene.lens = Float32(scene.h) * 0.5 / tan(fov * TAU / 720)


def pose(mut model: NativeModel, t: Float32) -> List[Mat4]:
    model.sample_clip(0, t)
    var matrices = model.global_transforms()
    return matrices^


def joint(world: List[Mat4], i: Int) -> Vec3:
    return traveler() + local(world[i].transform_point(Vec3()))


# Bind-space projections. The visible eye corners, lip and jaw anchors
# were checked against frames 576 and 900 before reflecting the near cheek.
def expression(tex: NativeImage, v: Vec3, ink: Vec3, amount: Float32) -> Vec3:
    var y = v.y - 1.623
    var z = abs(v.z)
    var mask = (
        ease(0.081, 0.129, v.x) * ease(0.146, 0.107, z) * ease(0.119, 0.069, y) * ease(-0.17, -0.132, y)
    )
    mask *= 1 - ease(0.057, 0.111, z) * ease(-0.063, -0.12, y)
    if mask <= 0:
        return ink
    var surprise = tex.width == 440
    var sx = (304 - 9 * ease(-0.061, -0.099, y) - z * 968) if surprise else (
        482 - 31 * ease(-0.074, -0.16, y) - z * 1734
    )
    var sy = (318 - y * 911) if surprise else (378 - y * 1720)
    var pixel = tex.pixels[
        max(0, min(tex.height - 1, Int(sy))) * tex.width + max(0, min(tex.width - 1, Int(sx)))
    ]
    var pigment = Vec3(Float32((pixel >> 16) & 255), Float32((pixel >> 8) & 255), Float32(pixel & 255))
    return mix(ink, pigment, mask * amount)


def actor(
    mut scene: Scene,
    model: NativeModel,
    world: List[Mat4],
    surprise: NativeImage,
    worried: NativeImage,
    head_only: Bool = False,
):
    var fear = pulse(22.66, 23.36, 25.57, 26.3, scene.t)
    var wonder = pulse(36.19, 36.55, 38.54, 39.36, scene.t)
    ref skin = model.skins[0]
    var pal = List[Mat4]()
    for i in range(len(skin.joints)):
        var inv = Mat4()
        for j in range(16):
            inv.values[j] = skin.inverse_bind[16 * i + j]
        pal.append(world[skin.joints[i]].multiply(inv))
    var base = traveler()
    var sun = local(Vec3(0.60, 0.73, -0.31)).normalized()
    # Orthographic sun pass for casts from the bangs, hood and folded wool.
    var light_right = Vec3(0, 1, 0).cross(sun).normalized()
    var light_up = sun.cross(light_right)
    var anchor = joint(world, 2)
    var shadow = Scene(640, scene.t)
    var coords = List[Vec3]()
    var sample_at = List[Vec3]()
    var albedo = List[Vec3]()
    var cuts = List[Int]()
    for index in range(len(model.meshes)):
        cuts.append(len(coords))
        ref mesh = model.meshes[index]
        var count = mesh.vertex_count()
        var offset = len(coords)
        for i in range(count):
            var v = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
            var n = Vec3(mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2])
            var p = Vec3()
            var normal = Vec3()
            for j in range(4):
                var k = i * 4 + j
                var w = mesh.weights[k]
                if w > 0:
                    ref mat = pal[Int(mesh.joints[k])]
                    p = p + mat.transform_point(v) * w
                    normal = normal + mat.transform_vector(n) * w
            p = base + local(p)
            normal = local(normal).normalized()
            var view = (scene.eye - p).normalized()
            var k = i * 4
            var ink = Vec3(
                sqrt(Float32(mesh.colors[k]) * 255),
                sqrt(Float32(mesh.colors[k + 1]) * 255),
                sqrt(Float32(mesh.colors[k + 2]) * 255),
            )
            var ndl = normal.dot(sun)
            var shade = 0.49 + 0.34 * ease(-0.23, 0.12, ndl) + 0.27 * max(Float32(0), ndl)
            var rim = 1 - abs(view.dot(normal))
            if index == 4:
                if fear > 0:
                    ink = expression(worried, v, ink, fear)
                elif wonder > 0:
                    ink = expression(surprise, v, ink, wonder)
                var scatter = ease(-0.61, 0.17, -ndl) * rim * rim
                ink = ink + Vec3(37, 10, 3) * scatter
                shade = 0.71 + 0.32 * ease(-0.46, 0.34, ndl)
            elif index == 5:
                var stroke = sin(173 * v.y + 88 * v.z + 6 * sin(17 * v.x))
                shade = 0.74 + 0.34 * ease(-0.28, 0.67, ndl) + 0.044 * stroke
                ink = ink + Vec3(13, 12, 4) * ease(1.685, 1.814, v.y)
                if fear > 0:
                    var flare = ease(1.647, 1.791, v.y) * ease(-0.005, 0.149, v.x)
                    ink = mix(ink, Vec3(215, 213, 208), 0.93 * fear * (1 - flare))
            elif index == 2 or index == 0:
                var patina = 0.051 * sin(71 * v.x + 59 * v.y + 14 * sin(21 * v.z)) + 0.032 * cos(
                    116 * v.y - 34 * v.x
                )
                shade += patina
                if ink.y > ink.x * 0.93:
                    shade *= 0.85 + 0.18 * ease(1.14, 1.38, v.y)
                elif ink.x < 152:
                    shade *= 0.79
            elif index == 3:
                shade += 0.1 * ease(1.1, 1.3, v.y)
            var light = ink * shade + Vec3(68, 49, 24) * (rim * rim * max(Float32(0), normal.y))
            albedo.append(light)
            coords.append(scene.project(p))
            var rel = p - anchor
            sample_at.append(
                Vec3(320 + rel.dot(light_right) * 191, 206 - rel.dot(light_up) * 191, 4 + rel.dot(sun))
            )
        for k in range(0, len(mesh.indices), 3):
            shadow.raster(
                sample_at[offset + mesh.indices[k]],
                sample_at[offset + mesh.indices[k + 1]],
                sample_at[offset + mesh.indices[k + 2]],
                Vec3(),
            )
    for index in range(len(model.meshes)):
        if head_only and index < 4:
            continue
        ref mesh = model.meshes[index]
        var start = cuts[index]
        for j in range(start, start + mesh.vertex_count()):
            var p = sample_at[j]
            var x = Int(p.x)
            var y = Int(p.y)
            if x < 2 or x >= 638 or y < 2 or y >= 358:
                continue
            var dark = Float32(0)
            for u in range(-1, 2):
                for v in range(-1, 2):
                    dark += ease(0.008, 0.041, shadow.depth[(y + u) * 640 + x + v] - p.z)
            dark *= Float32(0.018 if index == 4 else 0.037)
            albedo[j] = mix(albedo[j], albedo[j] * 0.24 + Vec3(15, 6, 10), dark)
        for k in range(0, len(mesh.indices), 3):
            var a = start + mesh.indices[k]
            var b = start + mesh.indices[k + 1]
            var c = start + mesh.indices[k + 2]
            scene.shaded(coords[a], coords[b], coords[c], albedo[a], albedo[b], albedo[c])
