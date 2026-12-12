"""Baked instrument graduations for the isolated top cap of a profile extrusion."""
from std.math import atan2, floor, sqrt
from flint.assets.model import NativeMesh, NativeModel, NativeTexture


def _ink(distance: Float32, width: Float32) -> Float32:
    # One texel of antialiasing at the edge of each printed line.
    return max(Float32(0), min(Float32(1), width + Float32(0.5) - abs(distance)))


def _dial_texture() -> NativeTexture:
    comptime SIDE = 256
    var tex = NativeTexture()
    tex.width = SIDE
    tex.height = SIDE
    tex.pixels.reserve(SIDE * SIDE)
    for y in range(SIDE):
        for x in range(SIDE):
            var dx = Float32(x) - Float32(SIDE - 1) * Float32(0.5)
            var dy = Float32(y) - Float32(SIDE - 1) * Float32(0.5)
            var radius = sqrt(dx * dx + dy * dy)
            var angle = atan2(dy, dx)
            var sector = angle * Float32(60.0 / 6.283185307179586)
            var tick = Int(floor(sector + Float32(0.5)))
            var along = abs(sector - Float32(tick)) * radius * Float32(6.283185307179586 / 60)
            var major = tick % 5 == 0
            var ink = max(_ink(radius - 107, 0.8), _ink(radius - 86, 0.5))
            if radius >= (Float32(89) if major else Float32(99)) and radius < 107:
                ink = max(ink, _ink(along, Float32(1.3) if major else Float32(0.65)))
            var tone = UInt32(255 - Int(ink * 212))
            tex.pixels.append(0xFF000000 | (tone << 16) | (tone << 8) | tone)
    return tex^


def apply_dial_print(mut model: NativeModel, mut mesh: NativeMesh) raises:
    """The extruder duplicates cap vertices. Give the upper cap an XZ chart
    and sample a white gutter for every unprinted surface, including the rim."""
    var min_x: Float32 = 0
    var max_x: Float32 = 0
    var min_z: Float32 = 0
    var max_z: Float32 = 0
    var count = 0
    for i in range(mesh.vertex_count()):
        if mesh.normals[3 * i + 1] < Float32(0.99999):
            continue
        var x = mesh.positions[3 * i]
        var z = mesh.positions[3 * i + 2]
        if count == 0:
            min_x = x
            max_x = x
            min_z = z
            max_z = z
        min_x = min(min_x, x)
        max_x = max(max_x, x)
        min_z = min(min_z, z)
        max_z = max(max_z, z)
        count += 1
    var span = min(max_x - min_x, max_z - min_z)
    if count < 3 or span <= Float32(1e-5):
        raise Error("dial_print requires an extruded plate with a flat upper cap")
    var cx = (min_x + max_x) * Float32(0.5)
    var cz = (min_z + max_z) * Float32(0.5)
    # The whole chart fits in a single UV tile, even on an oblong dial.
    var inv_span = Float32(0.98) / max(max_x - min_x, max_z - min_z)
    for i in range(mesh.vertex_count()):
        var u: Float32 = 0.01
        var v: Float32 = 0.01
        if mesh.normals[3 * i + 1] >= Float32(0.99999):
            u = Float32(0.5) + (mesh.positions[3 * i] - cx) * inv_span
            v = Float32(0.5) + (mesh.positions[3 * i + 2] - cz) * inv_span
        mesh.texcoords[2 * i] = u
        mesh.texcoords[2 * i + 1] = v
    mesh.texture = len(model.textures)
    model.textures.append(_dial_texture())
