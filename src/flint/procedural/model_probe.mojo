"""Through-Y bore inspection on final indexed triangles in authored part coordinates."""
from std.collections import Dict
from std.math import round
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3


def mesh_point(mesh: NativeMesh, vertex: Int) -> Vec3:
    var k = 3 * vertex
    return Vec3(mesh.positions[k], mesh.positions[k + 1], mesh.positions[k + 2])


def _side(a: Vec3, b: Vec3, x: Float64, z: Float64) -> Float64:
    return (Float64(b.x) - Float64(a.x)) * (z - Float64(a.z)) - (Float64(b.z) - Float64(a.z)) * (
        x - Float64(a.x)
    )


def _ray_touches(a: Vec3, b: Vec3, c: Vec3, x: Float32, z: Float32) -> Bool:
    if x < min(a.x, min(b.x, c.x)) or x > max(a.x, max(b.x, c.x)):
        return False
    if z < min(a.z, min(b.z, c.z)) or z > max(a.z, max(b.z, c.z)):
        return False
    var ab = _side(a, b, Float64(x), Float64(z))
    var bc = _side(b, c, Float64(x), Float64(z))
    var ca = _side(c, a, Float64(x), Float64(z))
    # A ray on the edge or vertical face is not a verified clear passage.
    return min(ab, min(bc, ca)) >= 0 or max(ab, max(bc, ca)) <= 0


struct _Section(Movable):
    var ids: Dict[Tuple[Int, Int], Int]
    var parents: List[Int]
    var degree: List[Int]
    var crossings: List[Int]

    def __init__(out self):
        self.ids = Dict[Tuple[Int, Int], Int]()
        self.parents = List[Int]()
        self.degree = List[Int]()
        self.crossings = List[Int]()

    def vertex(mut self, x: Float64, z: Float64, low: Vec3, scale: Float64) raises -> Int:
        var key = (Int(round((x - Float64(low.x)) * scale)), Int(round((z - Float64(low.z)) * scale)))
        if key in self.ids:
            return self.ids[key]
        var i = len(self.parents)
        self.ids[key] = i
        self.parents.append(i)
        self.degree.append(0)
        self.crossings.append(0)
        return i

    def root(mut self, var i: Int) -> Int:
        while self.parents[i] != i:
            var p = self.parents[i]
            self.parents[i] = self.parents[p]
            i = self.parents[i]
        return i


def _slice_edge(a: Vec3, b: Vec3, y: Float64) -> Tuple[Float64, Float64]:
    var f = (y - Float64(a.y)) / (Float64(b.y) - Float64(a.y))
    return (
        Float64(a.x) + f * (Float64(b.x) - Float64(a.x)),
        Float64(a.z) + f * (Float64(b.z) - Float64(a.z)),
    )


def check_model_bore(mesh: NativeMesh, x: Float32, z: Float32, low: Vec3, high: Vec3) raises:
    """Require a clear axial ray AND a hole surrounding it in a closed horizontal section."""
    if x <= low.x or x >= high.x or z <= low.z or z >= high.z:
        raise Error("bore lies outside part bounds")
    var y = Float64(low.y) + (Float64(high.y) - Float64(low.y)) * 0.50317291
    var span = max(Float64(high.x) - Float64(low.x), Float64(high.z) - Float64(low.z))
    var scale = 1.0e7 / span
    var section = _Section()
    for i in range(0, len(mesh.indices), 3):
        var a = mesh_point(mesh, mesh.indices[i])
        var b = mesh_point(mesh, mesh.indices[i + 1])
        var c = mesh_point(mesh, mesh.indices[i + 2])
        if _ray_touches(a, b, c, x, z):
            raise Error("bore is blocked by an exported triangle")
        # The odd vertex and its two incident edges define a section segment.
        var sa = Float64(a.y) < y
        var sb = Float64(b.y) < y
        var sc = Float64(c.y) < y
        if sa == sb and sb == sc:
            continue
        var p: Tuple[Float64, Float64]
        var q: Tuple[Float64, Float64]
        if sa == sb:
            p = _slice_edge(c, a, y)
            q = _slice_edge(c, b, y)
        elif sb == sc:
            p = _slice_edge(a, b, y)
            q = _slice_edge(a, c, y)
        else:
            p = _slice_edge(b, a, y)
            q = _slice_edge(b, c, y)
        var u = section.vertex(p[0], p[1], low, scale)
        var v = section.vertex(q[0], q[1], low, scale)
        if u == v:
            continue
        var ru = section.root(u)
        var rv = section.root(v)
        section.parents[rv] = ru
        section.degree[u] += 1
        section.degree[v] += 1
        if (p[1] > Float64(z)) != (q[1] > Float64(z)):
            var hit = p[0] + (Float64(z) - p[1]) * (q[0] - p[0]) / (q[1] - p[1])
            if hit > Float64(x):
                section.crossings[u] += 1
    var counts = List[Int](length=len(section.degree), fill=0)
    for i in range(len(counts)):
        if section.degree[i] != 0 and section.degree[i] != 2:
            raise Error("bore inconclusive: horizontal section has an open or branched contour")
        var r = section.root(i)
        counts[r] += section.crossings[i]
    var enclosing = 0
    for count in counts:
        enclosing += count % 2
    if enclosing < 2 or enclosing % 2:
        raise Error("bore inconclusive: centerline has no enclosed through-hole in the horizontal section")
