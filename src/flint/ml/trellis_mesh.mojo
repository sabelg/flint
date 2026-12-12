"""FlexiCubes mesh extraction for TRELLIS (SparseFeatures2Mesh, res 256, vertex colours).

Each decoded 256^3 voxel carries 101 features: 8 corner SDFs, 8x3 corner deformations,
21 FlexiCubes weights (12 edge betas, 8 corner alphas, 1 gamma) and 8x6 corner colours.
Corner values shared by several voxels are averaged onto the grid vertex. Vertices no
voxel touches keep the outside SDF 1, no deformation and colour logit 0, and cubes no
voxel covers use neutral weights, as the dense grid upstream does.

Dual vertices are the beta-weighted mean of their edge group's crossings, each crossing
interpolated with alpha-scaled SDFs; colours follow the same weights. Every surface edge
shared by four cubes becomes a quad, split along the diagonal with the larger gamma
product. Tables from FlexiCubes, see licenses/hi3d/FlexiCubes-LICENSE.txt.
"""
from std.math import exp, tanh
from flint.assets.meshlet import simplify_mesh_qem
from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.core.detsort import stable_order
from flint.core.math import Vec3
from flint.ml.hi3d_cube_tables import ambiguous_cases, edge_groups
from flint.ml.tensor import Tensor

comptime TRELLIS_RES: Int = 256
comptime _WEIGHT_SCALE: Float32 = 0.99


@always_inline
def _sigmoid(x: Float32) -> Float32:
    return 1 / (1 + exp(-x))


@always_inline
def _corner_key(lin: Int, k: Int) -> Int:
    comptime R = TRELLIS_RES
    comptime V = R + 1
    var x = lin // (R * R)
    var y = lin // R % R
    var z = lin % R
    return ((x + (k & 1)) * V + y + ((k >> 1) & 1)) * V + z + (k >> 2)


@always_inline
def _corner_sdf(vid: List[Int32], sdf: List[Float32], key: Int) -> Float32:
    var id = Int(vid[key])
    return sdf[id] if id >= 0 else Float32(1)


def _case_of(vid: List[Int32], sdf: List[Float32], lin: Int) -> Int:
    var c = 0
    for k in range(8):
        if _corner_sdf(vid, sdf, _corner_key(lin, k)) < 0:
            c |= 1 << k
    return c


@always_inline
def _grid_position(key: Int, axis: Int) -> Float32:
    """Undeformed position of grid vertex `key` along `axis`."""
    comptime V = TRELLIS_RES + 1
    var c = key // (V * V) if axis == 0 else (key // V % V if axis == 1 else key % V)
    return Float32(c) / Float32(TRELLIS_RES) - 0.5


struct TrellisSurface(Movable):
    """Raw FlexiCubes output: every dual vertex, its colour, and the triangles."""

    var vertices: List[Float32]
    var colors: List[Float32]
    var faces: List[Int]

    def __init__(out self):
        self.vertices = List[Float32]()
        self.colors = List[Float32]()
        self.faces = List[Int]()

    def vertex_count(self) -> Int:
        return len(self.vertices) // 3

    def face_count(self) -> Int:
        return len(self.faces) // 3


def trellis_flexicubes(xyz: List[Int], feats: Tensor) raises -> TrellisSurface:
    """FlexiCubes over [M, 3] voxel coordinates on the 256^3 grid with their [M, 101] features."""
    comptime R = TRELLIS_RES
    comptime V = R + 1
    var m = len(xyz) // 3
    if feats.shape != [m, 101]:
        raise Error("Expected [M, 101] FlexiCubes features")
    # ------------------------------------------------ corner attributes onto vertices
    var vid = List[Int32](length=V * V * V, fill=-1)
    var cube = List[Int32](length=R * R * R, fill=-1)
    var sums = List[Float32]()  # 10 per vertex: sdf, deform xyz, 6 colour logits
    var counts = List[Int32]()
    var keys = List[Int]()
    for i in range(m):
        var x = xyz[3 * i]
        var y = xyz[3 * i + 1]
        var z = xyz[3 * i + 2]
        if min(x, min(y, z)) < 0 or max(x, max(y, z)) >= R:
            raise Error("TRELLIS voxel outside the 256^3 grid")
        cube[(x * R + y) * R + z] = Int32(i)
        var base = i * 101
        for k in range(8):
            var key = ((x + (k & 1)) * V + y + ((k >> 1) & 1)) * V + z + (k >> 2)
            var id = Int(vid[key])
            if id < 0:
                id = len(counts)
                vid[key] = Int32(id)
                counts.append(0)
                keys.append(key)
                for _ in range(10):
                    sums.append(0)
            counts[id] += 1
            sums[10 * id] += feats.f[base + k]
            for j in range(3):
                sums[10 * id + 1 + j] += feats.f[base + 8 + 3 * k + j]
            for j in range(6):
                sums[10 * id + 4 + j] += feats.f[base + 53 + 6 * k + j]
    var nv = len(counts)
    var sdf = List[Float32](length=nv, fill=0)
    var pos = List[Float32](length=3 * nv, fill=0)
    var col = List[Float32](length=6 * nv, fill=0)
    var bias = Float32(-1) / Float32(R)
    var reach = (1 - Float32(1e-8)) / Float32(2 * R)
    for v in range(nv):
        var inv = 1 / Float32(counts[v])
        sdf[v] = sums[10 * v] * inv + bias
        var key = keys[v]
        var c = [key // (V * V), key // V % V, key % V]
        for j in range(3):
            pos[3 * v + j] = Float32(c[j]) / Float32(R) - 0.5 + reach * tanh(sums[10 * v + 1 + j] * inv)
        for j in range(6):
            col[6 * v + j] = _sigmoid(sums[10 * v + 4 + j] * inv)

    # ------------------------------------------------ candidate and surface cubes
    var near = List[UInt8](length=R * R * R, fill=0)
    for i in range(m):
        var x = xyz[3 * i]
        var y = xyz[3 * i + 1]
        var z = xyz[3 * i + 2]
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    var a = x + dx
                    var b = y + dy
                    var c = z + dz
                    if min(a, min(b, c)) >= 0 and max(a, max(b, c)) < R:
                        near[(a * R + b) * R + c] = 1

    var check = ambiguous_cases()
    var groups = edge_groups()
    var ends: List[Int] = [0, 1, 1, 5, 4, 5, 0, 4, 2, 3, 3, 7, 6, 7, 2, 6, 2, 0, 3, 1, 7, 5, 6, 4]
    var surface = TrellisSurface()
    var gamma = List[Float32]()
    var edge_keys = List[Int]()
    var edge_vd = List[Int]()
    var edge_first = List[Float32]()  # SDF at the edge's first endpoint, for winding
    var beta = List[Float32](length=12, fill=1)
    var alpha = List[Float32](length=8, fill=1)
    for lin in range(R * R * R):
        if near[lin] == 0:
            continue
        var case_id = _case_of(vid, sdf, lin)
        if case_id == 0 or case_id == 255:
            continue
        var ci = 5 * case_id
        if check[ci] != 0:
            var ax = lin // (R * R) + check[ci + 1]
            var ay = lin // R % R + check[ci + 2]
            var az = lin % R + check[ci + 3]
            if min(ax, min(ay, az)) >= 0 and max(ax, max(ay, az)) < R:
                if check[5 * _case_of(vid, sdf, (ax * R + ay) * R + az)] == 1:
                    case_id = check[ci + 4]
        var g = Float32(0.5)
        var row = Int(cube[lin])
        if row >= 0:
            var base = row * 101 + 32
            for e in range(12):
                beta[e] = tanh(feats.f[base + e]) * _WEIGHT_SCALE + 1
            for k in range(8):
                alpha[k] = tanh(feats.f[base + 12 + k]) * _WEIGHT_SCALE + 1
            g = _sigmoid(feats.f[base + 20]) * _WEIGHT_SCALE + (1 - _WEIGHT_SCALE) / 2
        else:
            for e in range(12):
                beta[e] = 1
            for k in range(8):
                alpha[k] = 1
        for group in range(4):
            var packed = groups[4 * case_id + group]
            if packed == 0:
                break
            var vd = surface.vertex_count()
            var p = SIMD[DType.float32, 4](0)
            var c = SIMD[DType.float32, 8](0)
            var wsum = Float32(0)
            while packed > 0:
                var edge = (packed & 15) - 1
                packed >>= 4
                var c0 = ends[2 * edge]
                var c1 = ends[2 * edge + 1]
                var a = _corner_key(lin, c0)
                var b = _corner_key(lin, c1)
                var ia = Int(vid[a])
                var ib = Int(vid[b])
                var s0 = _corner_sdf(vid, sdf, a)
                var s1 = _corner_sdf(vid, sdf, b)
                var w0 = s0 * alpha[c0]
                var w1 = s1 * alpha[c1]
                var den = w1 - w0
                var bw = beta[edge]
                for j in range(3):
                    var x0 = pos[3 * ia + j] if ia >= 0 else _grid_position(a, j)
                    var x1 = pos[3 * ib + j] if ib >= 0 else _grid_position(b, j)
                    p[j] += bw * (x0 * w1 - x1 * w0) / den
                for j in range(6):
                    var k0 = col[6 * ia + j] if ia >= 0 else Float32(0.5)
                    var k1 = col[6 * ib + j] if ib >= 0 else Float32(0.5)
                    c[j] += bw * (k0 * w1 - k1 * w0) / den
                wsum += bw
                var axis = 0 if abs(a - b) == 1 else (1 if abs(a - b) == V else 2)
                edge_keys.append(min(a, b) * 3 + axis)
                edge_vd.append(vd)
                edge_first.append(s0)
            for j in range(3):
                surface.vertices.append(p[j] / wsum)
            for j in range(6):
                surface.colors.append(c[j] / wsum)
            gamma.append(g)

    # ------------------------------------------------ quads around shared surface edges
    var order = stable_order(edge_keys)
    var i = 0
    while i < len(order):
        var j = i
        while j < len(order) and edge_keys[order[j]] == edge_keys[order[i]]:
            j += 1
        if j - i == 4:
            var q0 = edge_vd[order[i]]
            var q1 = edge_vd[order[i + 1]]
            var q2 = edge_vd[order[i + 2]]
            var q3 = edge_vd[order[i + 3]]
            var r = SIMD[DType.int64, 4](0)
            if edge_first[order[i]] > 0:
                r[0] = Int64(q0)
                r[1] = Int64(q1)
                r[2] = Int64(q3)
                r[3] = Int64(q2)
            else:
                r[0] = Int64(q2)
                r[1] = Int64(q3)
                r[2] = Int64(q1)
                r[3] = Int64(q0)
            if gamma[Int(r[0])] * gamma[Int(r[2])] > gamma[Int(r[1])] * gamma[Int(r[3])]:
                surface.faces.append(Int(r[0]))
                surface.faces.append(Int(r[1]))
                surface.faces.append(Int(r[2]))
                surface.faces.append(Int(r[0]))
                surface.faces.append(Int(r[2]))
                surface.faces.append(Int(r[3]))
            else:
                surface.faces.append(Int(r[0]))
                surface.faces.append(Int(r[1]))
                surface.faces.append(Int(r[3]))
                surface.faces.append(Int(r[3]))
                surface.faces.append(Int(r[1]))
                surface.faces.append(Int(r[2]))
        i = j
    return surface^


def _channel(v: Float32) -> UInt8:
    return UInt8(Int(min(Float32(1), max(Float32(0), v)) * 255 + 0.5))


def trellis_mesh(surface: TrellisSurface, target_faces: Int = 200000) raises -> NativeMesh:
    """A Y-up NativeMesh with vertex colours and normals, simplified to about `target_faces`
    triangles when larger (0 keeps every triangle). TRELLIS is Z-up: (x, y, z) -> (x, z, -y)."""
    if surface.face_count() == 0:
        raise Error("TRELLIS produced an empty surface")
    var mesh = NativeMesh()
    var mapping = List[Int](length=surface.vertex_count(), fill=-1)
    for v in surface.faces:
        if mapping[v] < 0:
            mapping[v] = len(mesh.positions) // 3
            mesh.positions.append(surface.vertices[3 * v])
            mesh.positions.append(surface.vertices[3 * v + 2])
            mesh.positions.append(-surface.vertices[3 * v + 1])
            for j in range(3):
                mesh.colors.append(_channel(surface.colors[6 * v + j]))
            mesh.colors.append(255)
        mesh.indices.append(mapping[v])
    if target_faces > 0 and len(mesh.indices) // 3 > target_faces:
        var reduced = simplify_mesh_qem(mesh, target_faces, True)
        mesh = reduced[0].copy()
    var normals = List[Vec3](length=len(mesh.positions) // 3, fill=Vec3())
    for f in range(0, len(mesh.indices), 3):
        var a = mesh.indices[f]
        var b = mesh.indices[f + 1]
        var c = mesh.indices[f + 2]
        var p = Vec3(mesh.positions[3 * a], mesh.positions[3 * a + 1], mesh.positions[3 * a + 2])
        var q = Vec3(mesh.positions[3 * b], mesh.positions[3 * b + 1], mesh.positions[3 * b + 2])
        var r = Vec3(mesh.positions[3 * c], mesh.positions[3 * c + 1], mesh.positions[3 * c + 2])
        var normal = (q - p).cross(r - p)
        normals[a] = normals[a] + normal
        normals[b] = normals[b] + normal
        normals[c] = normals[c] + normal
    mesh.normals = List[Float32](capacity=len(mesh.positions))
    for v in normals:
        var n = v * (1 / max(Float32(1e-30), v.length()))
        mesh.normals.append(n.x)
        mesh.normals.append(n.y)
        mesh.normals.append(n.z)
    mesh.roughness = 0.8
    mesh.metallic = 0
    return mesh^


def trellis_model(var mesh: NativeMesh, name: String = "TRELLIS") -> NativeModel:
    var model = NativeModel()
    var node = NativeNode()
    node.name = name
    node.mesh = 0
    node.mesh_indices.append(0)
    model.meshes.append(mesh^)
    model.nodes.append(node^)
    model.roots.append(0)
    return model^
