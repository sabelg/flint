"""Deterministic geodesic Voronoi remeshing with area/curvature weighting and pinned samples."""
from std.collections import Dict, Set
from std.math import isfinite, sqrt
from flint.core.detsort import MinHeap
from flint.core.math import Vec3


struct TriangleSurface(Copyable, Movable):
    var points: List[Vec3]
    var indices: List[Int]

    def __init__(out self):
        self.points = List[Vec3]()
        self.indices = List[Int]()


struct SurfaceClusters(Movable):
    var representatives: List[Int]
    var indices: List[Int]

    def __init__(out self):
        self.representatives = List[Int]()
        self.indices = List[Int]()


def _edge_id(a: Int, b: Int) -> UInt64:
    return (UInt64(min(a, b)) << 32) | UInt64(max(a, b))


def cluster_surface(
    mesh: TriangleSurface, budget: Int, gradation: Float32, pins: List[Int], lock_boundary: Bool
) raises -> SurfaceClusters:
    var n = len(mesh.points)
    if budget < 3 or budget > n or len(mesh.indices) % 3 != 0:
        raise Error("invalid vertex budget or triangle count")
    if not isfinite(gradation) or gradation < 0 or gradation > 30:
        raise Error("gradation must be between zero and thirty")
    var edges = Dict[UInt64, Int]()
    var adjacent = List[List[Int]]()
    var normals = List[Vec3](length=n, fill=Vec3())
    var area = List[Float32](length=n, fill=0)
    var density = List[Float32](length=n, fill=1)
    var extent = Float32(0)
    for i in range(n):
        adjacent.append(List[Int]())
        extent = max(extent, mesh.points[i].distance_to(mesh.points[0]))
    var scale = Float64(1e6) / max(Float64(extent), 1e-30)
    for f in range(0, len(mesh.indices), 3):
        var a = mesh.indices[f]
        var b = mesh.indices[f + 1]
        var c = mesh.indices[f + 2]
        if min(a, b, c) < 0 or max(a, b, c) >= n:
            raise Error("triangle index outside vertex array")
        var normal = (mesh.points[b] - mesh.points[a]).cross(mesh.points[c] - mesh.points[a])
        for k in range(3):
            var u = mesh.indices[f + k]
            var v = mesh.indices[f + (k + 1) % 3]
            var key = _edge_id(u, v)
            if key not in edges:
                adjacent[u].append(v)
                adjacent[v].append(u)
            edges[key] = edges.get(key, 0) + 1
            normals[u] = normals[u] + normal
            area[u] += normal.length()
    var pinned = Set[Int]()
    for p in pins:
        if p < 0 or p >= n:
            raise Error("pinned vertex outside mesh")
        pinned.add(p)
    for i in range(n):
        if area[i] <= 0:
            raise Error("remove loose or degenerate-only vertices before remeshing")
        normals[i] = normals[i].normalized()
    var total = Float64(0)
    for i in range(n):
        var bend = Float32(0)
        for j in adjacent[i]:
            bend = max(bend, 1 - normals[i].dot(normals[j]))
            if lock_boundary and edges[_edge_id(i, j)] == 1:
                pinned.add(i)
        density[i] += gradation * sqrt(max(Float32(0), bend))
        total += Float64(area[i]) * Float64(density[i])
    var seeds = List[Int]()
    var taken = List[Bool](length=n, fill=False)
    for i in range(n):
        if i in pinned:
            taken[i] = True
            seeds.append(i)
    # Every disconnected surface needs a seed. Further samples are stratified
    # by surface area and normal variation, then relaxed within connected cells.
    var component = List[Int](length=n, fill=-1)
    var components = 0
    for root in range(n):
        if component[root] >= 0:
            continue
        var todo: List[Int] = [root]
        component[root] = components
        var has_seed = False
        var at = 0
        while at < len(todo):
            var u = todo[at]
            at += 1
            has_seed = has_seed or taken[u]
            for v in adjacent[u]:
                if component[v] < 0:
                    component[v] = components
                    todo.append(v)
        components += 1
        if not has_seed:
            seeds.append(root)
            taken[root] = True
    if len(seeds) > budget:
        raise Error("vertex budget is below the pinned/component minimum")
    var extra = budget - len(seeds)
    if extra > 0:
        var cumulative = Float64(0)
        var slot = 0
        for i in range(n):
            cumulative += Float64(area[i]) * Float64(density[i])
            if slot < extra and cumulative >= (Float64(slot) + 0.5) * total / Float64(extra):
                slot += 1
                if not taken[i]:
                    seeds.append(i)
                    taken[i] = True
        for i in range(n):
            if len(seeds) >= budget:
                break
            if not taken[i]:
                seeds.append(i)
                taken[i] = True
    var owner = List[Int](length=n, fill=-1)
    for iteration in range(5):
        var distance = List[Int](length=n, fill=Int.MAX)
        var heap = MinHeap[]()
        for s in range(len(seeds)):
            owner[seeds[s]] = s
            distance[seeds[s]] = 0
            heap.push(0, seeds[s])
        while len(heap) > 0:
            var entry = heap.pop()
            var u = entry.value
            if distance[u] != entry.key:
                continue
            for v in adjacent[u]:
                var cost = Float64(mesh.points[u].distance_to(mesh.points[v])) * scale
                var d = entry.key + max(1, Int(cost * Float64((density[u] + density[v]) * 0.5)))
                if d < distance[v]:
                    distance[v] = d
                    owner[v] = owner[u]
                    heap.push(d, v)
        if iteration == 4:
            break
        var centers = List[Vec3](length=budget, fill=Vec3())
        var mass = List[Float32](length=budget, fill=0)
        var best = List[Float32](length=budget, fill=Float32(3.4028234e38))
        for i in range(n):
            var s = owner[i]
            var w = area[i] * density[i]
            centers[s] = centers[s] + mesh.points[i] * w
            mass[s] += w
        var next_seeds = seeds.copy()
        for i in range(n):
            var s = owner[i]
            if seeds[s] in pinned:
                continue
            var d = (mesh.points[i] - centers[s] * (1 / mass[s])).length_squared()
            if d < best[s]:
                next_seeds[s] = i
                best[s] = d
        if next_seeds == seeds:
            break
        seeds = next_seeds^
    var result = SurfaceClusters()
    var surviving = Set[Int]()
    var triples = Set[String]()
    var used = Dict[Int, Int]()
    for f in range(0, len(mesh.indices), 3):
        var a = owner[mesh.indices[f]]
        var b = owner[mesh.indices[f + 1]]
        var c = owner[mesh.indices[f + 2]]
        if a == b or a == c or b == c:
            continue
        var lo = min(a, b, c)
        var hi = max(a, b, c)
        var key = String(lo) + "/" + String(a + b + c - lo - hi) + "/" + String(hi)
        if key in triples:
            continue
        var p = mesh.points[seeds[a]]
        var cross = (mesh.points[seeds[b]] - p).cross(mesh.points[seeds[c]] - p)
        if cross.length_squared() == 0:
            continue
        surviving.add(component[seeds[a]])
        triples.add(key)
        for k in range(3):
            var v = seeds[owner[mesh.indices[f + k]]]
            if v not in used:
                used[v] = len(result.representatives)
                result.representatives.append(v)
            result.indices.append(used[v])
    if not len(result.indices):
        raise Error("no triangles survive this budget")
    if len(surviving) != components:
        raise Error("a connected component lost its surface; increase the vertex budget")
    for v in pinned:
        if v not in used:
            raise Error("pinned region collapsed; increase the vertex budget")
    return result^
