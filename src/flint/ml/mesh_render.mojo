"""A small CPU rasterizer that turns a generated model into a reference image.

Image-conditioned refiners such as Hi3D need a picture of the object. This renders a
NativeModel's meshes orthographically from a yaw / pitch orbit around its centre, with
vertex colours (or the mesh base colour), Lambert shading plus ambient light, onto a
transparent background, so the subject can be cropped by its alpha.
"""
from std.math import cos, sin, sqrt
from flint.assets.image import NativeImage
from flint.assets.model import NativeModel
from flint.core.math import Vec3


@always_inline
def _channel(p: UInt32, c: Int) -> Float32:
    """Channel `c` (0 red, 1 green, 2 blue) of a Flint ARGB pixel (red in bits 16-23)."""
    return Float32(Int((p >> UInt32(16 - 8 * c)) & 255))


def render_model_rgba(
    model: NativeModel,
    size: Int = 768,
    yaw_degrees: Float32 = 0,
    pitch_degrees: Float32 = 0,
    fill: Float32 = 0.9,
    center: Vec3 = Vec3(),
    radius: Float32 = 0,
) raises -> NativeImage:
    """ARGB render (Flint's NativeImage layout, red in bits 16-23) looking down -Z after the orbit rotation; +Y is up.
    The model's bounding sphere fills `fill` of the frame; `radius > 0` frames the sphere
    (`center`, `radius`) instead, so a turntable or a clip keeps one camera."""
    if size < 16 or size > 4096:
        raise Error("Render size must be 16..4096")
    var yaw = yaw_degrees * Float32(3.14159265358979 / 180)
    var pitch = pitch_degrees * Float32(3.14159265358979 / 180)
    var cy = cos(yaw)
    var sy = sin(yaw)
    var cp = cos(pitch)
    var sp = sin(pitch)
    # Bounding box over every mesh.
    var lo = Vec3(Float32.MAX, Float32.MAX, Float32.MAX)
    var hi = Vec3(-Float32.MAX, -Float32.MAX, -Float32.MAX)
    for m in range(len(model.meshes)):
        ref p = model.meshes[m].positions
        for i in range(0, len(p), 3):
            lo = Vec3(min(lo.x, p[i]), min(lo.y, p[i + 1]), min(lo.z, p[i + 2]))
            hi = Vec3(max(hi.x, p[i]), max(hi.y, p[i + 1]), max(hi.z, p[i + 2]))
    if lo.x > hi.x:
        raise Error("Nothing to render")
    var mid = (lo + hi) * 0.5
    var frame_radius = max(Float32(1e-6), (hi - lo).length() * 0.5)
    if radius > 0:
        mid = center
        frame_radius = radius
    var scale = Float32(size) * fill * 0.5 / frame_radius
    var light = Vec3(0.35, 0.6, 0.72)
    light = light * (1 / light.length())
    var depth = List[Float32](length=size * size, fill=-Float32.MAX)
    var image = NativeImage()
    image.width = size
    image.height = size
    image.valid = True
    image.pixels = List[UInt32](length=size * size, fill=0)
    for m in range(len(model.meshes)):
        ref mesh = model.meshes[m]
        var n = len(mesh.positions) // 3
        var has_color = len(mesh.colors) >= 4 * n
        var tex = mesh.texture
        var textured = tex >= 0 and tex < len(model.textures) and len(mesh.texcoords) >= 2 * n and model.textures[tex].width > 0
        var sx = List[Float32](capacity=n)
        var sy2 = List[Float32](capacity=n)
        var sz = List[Float32](capacity=n)
        var view = List[Vec3](capacity=n)
        for v in range(n):
            var x = mesh.positions[3 * v] - mid.x
            var y = mesh.positions[3 * v + 1] - mid.y
            var z = mesh.positions[3 * v + 2] - mid.z
            var x1 = x * cy + z * sy
            var z1 = -x * sy + z * cy
            var y2 = y * cp - z1 * sp
            var z2 = y * sp + z1 * cp
            view.append(Vec3(x1, y2, z2))
            sx.append(Float32(size) * 0.5 + x1 * scale)
            sy2.append(Float32(size) * 0.5 - y2 * scale)
            sz.append(z2)
        for f in range(0, len(mesh.indices), 3):
            var a = mesh.indices[f]
            var b = mesh.indices[f + 1]
            var c = mesh.indices[f + 2]
            var normal = (view[b] - view[a]).cross(view[c] - view[a])
            var nl = normal.length()
            if nl <= 0:
                continue
            normal = normal * (1 / nl)
            var shade = Float32(0.3) + Float32(0.7) * abs(normal.dot(light))
            var r: Float32 = 0
            var g: Float32 = 0
            var bl: Float32 = 0
            if has_color and not textured:
                for k in [a, b, c]:
                    r += Float32(Int(mesh.colors[4 * k]))
                    g += Float32(Int(mesh.colors[4 * k + 1]))
                    bl += Float32(Int(mesh.colors[4 * k + 2]))
                r /= 3
                g /= 3
                bl /= 3
            else:
                r = _channel(mesh.base_color, 0)
                g = _channel(mesh.base_color, 1)
                bl = _channel(mesh.base_color, 2)
            var pixel = UInt32(0xFF000000)
            pixel |= UInt32(Int(min(Float32(255), r * shade))) << 16
            pixel |= UInt32(Int(min(Float32(255), g * shade))) << 8
            pixel |= UInt32(Int(min(Float32(255), bl * shade)))
            var x0 = max(0, Int(min(sx[a], min(sx[b], sx[c]))))
            var x1 = min(size - 1, Int(max(sx[a], max(sx[b], sx[c]))) + 1)
            var y0 = max(0, Int(min(sy2[a], min(sy2[b], sy2[c]))))
            var y1 = min(size - 1, Int(max(sy2[a], max(sy2[b], sy2[c]))) + 1)
            var den = (sy2[b] - sy2[c]) * (sx[a] - sx[c]) + (sx[c] - sx[b]) * (sy2[a] - sy2[c])
            if den == 0:
                continue
            for py in range(y0, y1 + 1):
                for px in range(x0, x1 + 1):
                    var fx = Float32(px) + 0.5
                    var fy = Float32(py) + 0.5
                    var w0 = ((sy2[b] - sy2[c]) * (fx - sx[c]) + (sx[c] - sx[b]) * (fy - sy2[c])) / den
                    var w1 = ((sy2[c] - sy2[a]) * (fx - sx[c]) + (sx[a] - sx[c]) * (fy - sy2[c])) / den
                    var w2 = 1 - w0 - w1
                    if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                        continue
                    var z = w0 * sz[a] + w1 * sz[b] + w2 * sz[c]
                    var k = py * size + px
                    if z > depth[k]:
                        depth[k] = z
                        if textured:
                            var u = w0 * mesh.texcoords[2 * a] + w1 * mesh.texcoords[2 * b] + w2 * mesh.texcoords[2 * c]
                            var v = w0 * mesh.texcoords[2 * a + 1] + w1 * mesh.texcoords[2 * b + 1] + w2 * mesh.texcoords[2 * c + 1]
                            ref t = model.textures[tex]
                            var tx = min(t.width - 1, max(0, Int(u * Float32(t.width))))
                            var ty = min(t.height - 1, max(0, Int(v * Float32(t.height))))
                            var texel = t.pixels[ty * t.width + tx]
                            var tint = UInt32(0xFF000000)
                            for ch in range(3):
                                var value = _channel(texel, ch) * _channel(pixel, ch) / 255
                                tint |= UInt32(Int(min(Float32(255), value))) << UInt32(16 - 8 * ch)
                            image.pixels[k] = tint
                        else:
                            image.pixels[k] = pixel
    return image^
