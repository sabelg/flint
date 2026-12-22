"""Feathered shadow under the skiff's tapered fuselage and two engine nacelles."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

def contact_shadow(mut stage: Stage3D, width: Float32, length: Float32):
    var mesh = MeshBuilder()
    var up = Vec3(0, 1, 0)
    for part in range(3):
        var x = Float32(0 if part == 0 else 2 * part - 3) * width * .45
        var z = (Float32(0) if part == 0 else Float32(-.19)) * length
        var w = width * Float32(.58 if part == 0 else .35)
        var h = length * Float32(.90 if part == 0 else .51)
        var center = mesh.add_vertex(Vec3(x, 0, z), up, .5, .5, 0xB2222A39)
        for ring in range(2):
            var r = Float32(.55) if ring == 0 else Float32(1)
            var color = UInt32(0x72222A39 if ring == 0 else 0x00222A39)
            for i in range(24):
                var a = Float32(i) * 6.2831853 / 24
                var taper = 1 - .25 * sin(a)
                _ = mesh.add_vertex(Vec3(x + w*r*cos(a)*taper, 0, z + h*r*sin(a)), up, 0, 0, color)
        for i in range(24):
            var a = center + 1 + i
            var b = center + 1 + (i + 1) % 24
            mesh.add_tri(center, a, b)
            mesh.add_quad(a, a+24, b+24, b)
    _ = stage.add(mesh^.finish(), mat_pbr(Vec3(.14,.18,.24), opacity=.63), name="Vehicle ground shadow")
