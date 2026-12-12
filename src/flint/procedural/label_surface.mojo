"""Extract the exterior voxel faces of each nonzero uint8 label into its own named GLB node."""
from std.math import isfinite
from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.core.math import Vec3


def _dual_corner(data: List[UInt8], nx: Int, ny: Int, nz: Int, x: Int, y: Int, z: Int) -> Vec3:
    # Place the dual vertex at the centroid of label-changing cube edges.
    # Clamp displacement to preserve thin features and multi-material junctions.
    var labels = List[UInt8](length=8, fill=0)
    for i in range(8):
        var xx = x - 1 + (i & 1)
        var yy = y - 1 + ((i >> 1) & 1)
        var zz = z - 1 + ((i >> 2) & 1)
        if 0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz:
            labels[i] = data[(zz * ny + yy) * nx + xx]
    var accum = Vec3()
    var count = 0
    for i in range(8):
        for axis in range(3):
            var mask = 1 << axis
            if (i & mask) != 0 or labels[i] == labels[i | mask]:
                continue
            var px = Float32(i & 1) - 0.5
            var py = Float32((i >> 1) & 1) - 0.5
            var pz = Float32((i >> 2) & 1) - 0.5
            accum = accum + Vec3(0 if axis == 0 else px, 0 if axis == 1 else py, 0 if axis == 2 else pz)
            count += 1
    var d = accum * (1 / Float32(max(1, count)))
    return Vec3(
        Float32(x) + max(Float32(-0.24), min(Float32(0.24), d.x)),
        Float32(y) + max(Float32(-0.24), min(Float32(0.24), d.y)),
        Float32(z) + max(Float32(-0.24), min(Float32(0.24), d.z)),
    )


def label_surfaces(
    data: List[UInt8], nx: Int, ny: Int, nz: Int, spacing: Vec3, origin: Vec3, smooth: Bool = False
) raises -> NativeModel:
    if (
        nx < 1
        or ny < 1
        or nz < 1
        or nx > Int.MAX // ny
        or nx * ny > Int.MAX // nz
        or nx * ny * nz != len(data)
    ):
        raise Error("volume size does not match its dimensions")
    for axis in [spacing.x, spacing.y, spacing.z]:
        if not isfinite(axis) or axis <= 0:
            raise Error("invalid voxel spacing")
    if not (
        isfinite(origin.x + Float32(nx) * spacing.x)
        and isfinite(origin.y + Float32(ny) * spacing.y)
        and isfinite(origin.z + Float32(nz) * spacing.z)
    ):
        raise Error("volume extent exceeds representable coordinates")
    var model = NativeModel()
    var meshes = List[Int](length=256, fill=-1)
    # Cube corners are binary xyz. The six groups wind outwards in -x,+x,-y,+y,-z,+z order.
    var triangles: List[Int] = [0, 1, 2, 0, 2, 3]
    var corners: List[Int] = [0, 4, 6, 2, 1, 3, 7, 5, 0, 1, 5, 4, 2, 6, 7, 3, 0, 2, 3, 1, 4, 5, 7, 6]
    var steps: List[Int] = [-1, 1, -nx, nx, -nx * ny, nx * ny]
    for i in range(len(data)):
        var label = Int(data[i])
        if not label:
            continue
        if meshes[label] < 0:
            var mesh = NativeMesh()
            mesh.name = "label-" + String(label)
            var node = NativeNode()
            node.name = mesh.name
            node.mesh = len(model.meshes)
            node.mesh_indices.append(node.mesh)
            meshes[label] = node.mesh
            model.roots.append(len(model.nodes))
            model.nodes.append(node^)
            model.meshes.append(mesh^)
    # Create each material interface once, then emit it to both editable parts.
    var dual = Dict[Int, Vec3]()
    var by_label = Dict[Int, Int]()
    for i in range(len(data)):
        var label = Int(data[i])
        if label == 0:
            continue
        var x = i % nx
        var y = (i // nx) % ny
        var z = i // (nx * ny)
        for d in range(6):
            var outside = (
                (d == 0 and x == 0)
                or (d == 1 and x == nx - 1)
                or (d == 2 and y == 0)
                or (d == 3 and y == ny - 1)
                or (d == 4 and z == 0)
                or (d == 5 and z == nz - 1)
            )
            if not outside and data[i + steps[d]] == data[i]:
                continue
            var other = 0 if outside else Int(data[i + steps[d]])
            if other and label > other:
                continue
            var verts = List[Vec3]()
            var corner_ids = List[Int]()
            for k in range(4):
                var v = corners[4 * d + k]
                var xx = x + (v & 1)
                var yy = y + ((v >> 1) & 1)
                var zz = z + ((v >> 2) & 1)
                var pos = Vec3(Float32(xx), Float32(yy), Float32(zz))
                if smooth:
                    var key = (zz * (ny + 1) + yy) * (nx + 1) + xx
                    corner_ids.append(key)
                    if key not in dual:
                        dual[key] = _dual_corner(data, nx, ny, nz, xx, yy, zz)
                    pos = dual[key]
                verts.append(origin + Vec3(pos.x * spacing.x, pos.y * spacing.y, pos.z * spacing.z))
            for side in range(2 if other else 1):
                ref mesh = model.meshes[meshes[label if side == 0 else other]]
                var first = len(mesh.positions) // 3
                var cross = (verts[2] - verts[0]).cross(verts[3] - verts[1])
                var magnitude = max(abs(cross.x), abs(cross.y), abs(cross.z))
                if magnitude == 0 or not isfinite(magnitude):
                    raise Error("voxel face exceeds coordinate precision")
                var n = Vec3(cross.x / magnitude, cross.y / magnitude, cross.z / magnitude).normalized()
                if side:
                    n = n * -1
                var ids = List[Int]()
                for k in range(4):
                    var id = first + k
                    if smooth:
                        var key = corner_ids[k] * 256 + (label if side == 0 else other)
                        if key in by_label:
                            id = by_label[key]
                            mesh.normals[id * 3] += n.x
                            mesh.normals[id * 3 + 1] += n.y
                            mesh.normals[id * 3 + 2] += n.z
                            ids.append(id)
                            continue
                        id = len(mesh.positions) // 3
                        by_label[key] = id
                    var v = verts[k]
                    mesh.positions.extend([v.x, v.y, v.z])
                    mesh.normals.extend([n.x, n.y, n.z])
                    ids.append(id)
                for k in range(6):
                    mesh.indices.append(ids[triangles[k if side == 0 else 5 - k]])
    if smooth:
        for mi in range(len(model.meshes)):
            ref mesh = model.meshes[mi]
            for k in range(0, len(mesh.normals), 3):
                var n = Vec3(mesh.normals[k], mesh.normals[k + 1], mesh.normals[k + 2]).normalized()
                mesh.normals[k] = n.x
                mesh.normals[k + 1] = n.y
                mesh.normals[k + 2] = n.z
    if not len(model.meshes):
        raise Error("volume contains only background")
    return model^
