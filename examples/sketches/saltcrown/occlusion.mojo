"""Bake short-range sky occlusion into the opaque architecture's authored sRGB colors."""
from std.math import cos, sin, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.physics.bvh import Bvh8MeshCollider, MeshTriangle


def _vector(data: List[Float32], vertex: Int) -> Vec3:
    var i = vertex * 3
    return Vec3(data[i], data[i + 1], data[i + 2])


def _opaque(mesh: NativeMesh) -> Bool:
    return mesh.alpha_mode == 0 and mesh.emissive_strength == 0


struct CavityBaker(Movable):
    """Accumulate meshes in one coordinate system, build once, then shade each receiver."""
    var tree: Bvh8MeshCollider

    def __init__(out self):
        self.tree = Bvh8MeshCollider()

    def add(mut self, mesh: NativeMesh):
        if not _opaque(mesh): return
        var count = mesh.vertex_count()
        var has_color = len(mesh.colors) == count * 4
        for i in range(len(mesh.indices) // 3):
            var a = mesh.indices[i*3]
            var b = mesh.indices[i*3+1]
            var c = mesh.indices[i*3+2]
            if a < 0 or b < 0 or c < 0 or a >= count or b >= count or c >= count: continue
            if has_color and (mesh.colors[a*4+3] != 255 or mesh.colors[b*4+3] != 255 or mesh.colors[c*4+3] != 255): continue
            self.tree.triangles.append(MeshTriangle(_vector(mesh.positions,a), _vector(mesh.positions,b), _vector(mesh.positions,c)))

    def build(mut self):
        self.tree.build_tree()

    def shade(self, mut mesh: NativeMesh, radius: Float32 = 3.2, strength: Float32 = .62):
        var count = mesh.vertex_count()
        if not _opaque(mesh) or self.tree.root_node < 0 or radius <= 0 or strength <= 0 or strength > 1: return
        if len(mesh.normals) != count*3: return
        if len(mesh.colors) == 0:
            mesh.colors = List[UInt8](length=count*4, fill=255)
        if len(mesh.colors) != count*4: return

        # Move samples a few millimetres into their own faces. Otherwise a point
        # shared by a column and its plinth lies exactly on both triangle planes.
        var inward = List[Vec3](length=count, fill=Vec3())
        for i in range(len(mesh.indices) // 3):
            var a = mesh.indices[i*3]
            var b = mesh.indices[i*3+1]
            var c = mesh.indices[i*3+2]
            if a < 0 or b < 0 or c < 0 or a >= count or b >= count or c >= count: continue
            var pa = _vector(mesh.positions,a)
            var pb = _vector(mesh.positions,b)
            var pc = _vector(mesh.positions,c)
            var center = (pa + pb + pc) * Float32(1.0/3.0)
            inward[a] = inward[a] + (center-pa).normalized()
            inward[b] = inward[b] + (center-pb).normalized()
            inward[c] = inward[c] + (center-pc).normalized()

        comptime SAMPLES = 12
        var samples = List[Vec3](capacity=SAMPLES)
        for i in range(SAMPLES):
            var r2 = (Float32(i)+.5) / Float32(SAMPLES)
            var r = sqrt(r2)
            var phi = Float32(i)*2.39996323
            samples.append(Vec3(r*cos(phi), r*sin(phi), sqrt(1-r2)))

        for i in range(count):
            if mesh.colors[i*4+3] != 255: continue
            var n = _vector(mesh.normals,i).normalized()
            if n.length_squared() < .5: continue
            var axis = Vec3(0,0,1) if abs(n.z) < .87 else Vec3(0,1,0)
            var tangent = axis.cross(n).normalized()
            var bitangent = n.cross(tangent)
            var inset = (inward[i]-n*n.dot(inward[i])).normalized()
            var origin = _vector(mesh.positions,i) + n*.012 + inset*.021
            var blocked = Float32(0)
            for s in samples:
                var ray = tangent*s.x + bitangent*s.y + n*s.z
                var h = self.tree.raycast(origin,ray,radius)
                if h.hit:
                    var near = 1-h.t/radius
                    blocked += near*near
            # Mesh colors are sRGB and Flint decodes them before shading.
            var srgb_gain = sqrt(1-strength*blocked/Float32(SAMPLES))
            for ch in range(3):
                var j = i*4+ch
                mesh.colors[j] = UInt8(Float32(mesh.colors[j])*srgb_gain+.5)


def shade_cavities(mut mesh: NativeMesh, radius: Float32 = 3.2, strength: Float32 = .62):
    var bake = CavityBaker()
    bake.add(mesh)
    bake.build()
    bake.shade(mesh,radius,strength)
