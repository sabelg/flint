"""Skin-weight clean-up for auto-rigged meshes (`flint.anim.skin_cleanup`), shared by
Make-It-Animatable and UniRig (both call `cleanup_skin_weights` on their dense [V, J] weights
before keeping the four largest per vertex).

Learned skinning smears weights across anything fused into the body: a bow held in the hand or
slung on the back gets arm, spine and head weights and streaks when the character moves. Three
passes fix that, all on the welded mesh (vertices on UV seams merged):

  1. `geodesic_cleanup`: a bone keeps weight only on vertices it reaches through the body.
     Distances run over mesh edges and interior voxels (`flint.anim.voxel_geodesic.voxel_geodesic`);
     a weight is zeroed where the voxel-geodesic distance from the bone (its head, middle and
     tail) exceeds `geodesic_k` x the straight-line distance to the same points (+ a slack). Then a few uniform Laplacian
     smoothing steps (vertices with a dominant weight > `lock` stay put).
  2. `rigidify_weights`:
     a. connected components other than the largest that look like props (small, elongated or
        mostly far from every bone) take their dominant bone with weight 1;
     b. props fused into the body: "seed" vertices far from every bone (> `far_factor` x that
        bone's limb radius, the median distance of the body's vertices to it) and thin (inward
        shape-diameter rays shorter than `thin_factor` x the limb diameter) are flood-filled over
        thin vertices; a region that is long (> `min_length` x the model height) and elongated
        (principal axes > `elongation` : 1) becomes rigid to the one bone holding most weight
        on its contact ring with the body (length and elongation are measured on the region's
        far vertices, so the stretch where it meets the body does not bend the axes);
     c. weights in a band of `band_rings` edge rings around each rigid region are re-solved by
        Laplacian (harmonic) interpolation between the rigid bone and the untouched body, so the
        seam does not tear.
  3. `finalize_weights`: weights below `prune` dropped, the `max_influences` largest kept, rows
     renormalised.

Everything is plain Mojo on flat lists: positions xyz [V * 3], triangle indices, dense weights
[V * J], bone heads / tails xyz [J * 3] in the same space as the positions.
"""

from std.math import sqrt, abs
from std.collections import Dict
from std.time import perf_counter_ns
from flint.core.math import Vec3
from flint.core.jobs import JobPool, default_worker_count
from flint.physics.bvh import Bvh8MeshCollider
from flint.anim.voxel_geodesic import voxel_geodesic

comptime _BIG: Float64 = 1.0e300


struct SkinCleanupConfig(Copyable, Movable):
    """Thresholds of the clean-up passes (see the module docstring)."""
    var geodesic: Bool
    var geodesic_k: Float64
    var geodesic_slack: Float64      # x model height, added to geodesic_k x Euclidean
    var geodesic_grid: Int
    var smooth_iterations: Int
    var lock: Float32
    var rigidify: Bool
    var far_factor: Float64
    var thin_factor: Float64
    var elongation: Float64
    var min_length: Float64          # x model height
    var small_component: Float64     # x model height: smaller separate pieces always go rigid
    var min_region_vertices: Int
    var band_rings: Int
    var band_iterations: Int
    var prune: Float32
    var max_influences: Int
    var verbose: Bool

    def __init__(out self):
        self.geodesic = True
        self.geodesic_k = 2.0
        self.geodesic_slack = 0.1
        self.geodesic_grid = 96
        self.smooth_iterations = 3
        self.lock = 0.9
        self.rigidify = True
        self.far_factor = 2.5
        self.thin_factor = 0.5
        self.elongation = 5.0
        self.min_length = 0.12
        self.small_component = 0.08
        self.min_region_vertices = 24
        self.band_rings = 3
        self.band_iterations = 40
        self.prune = 0.01
        self.max_influences = 8
        self.verbose = False


struct RigidRegion(Copyable, Movable):
    """A part made rigid: its (original) vertices, the bone it follows, whether it was a separate
    component (else fused into the body), its length and elongation."""
    var vertices: List[Int]
    var bone: Int
    var separate: Bool
    var length: Float64
    var elongation: Float64

    def __init__(out self):
        self.vertices = List[Int]()
        self.bone = -1
        self.separate = False
        self.length = 0
        self.elongation = 0


struct SkinCleanupReport(Copyable, Movable):
    var components: Int
    var regions: List[RigidRegion]
    var rigid_vertices: Int
    var geodesic_zeroed: Int
    var seconds: Float64

    def __init__(out self):
        self.components = 0
        self.regions = List[RigidRegion]()
        self.rigid_vertices = 0
        self.geodesic_zeroed = 0
        self.seconds = 0

    def summary(self) -> String:
        var fused = 0
        for ref r in self.regions:
            if not r.separate:
                fused += 1
        return ("components " + String(self.components) + ", rigid regions " + String(len(self.regions))
                + " (" + String(fused) + " fused), rigid vertices " + String(self.rigid_vertices)
                + ", geodesic leaks zeroed " + String(self.geodesic_zeroed) + ", " + String(self.seconds) + " s")


# --------------------------------------------------------------------------- welded mesh

struct WeldedMesh(Movable):
    """Vertices at the same position merged: `canon[i]` is original vertex i's welded id,
    `rep[k]` the first original vertex of welded vertex k; `tris` welded triangles (degenerate
    ones dropped) and a CSR neighbour list (`adj_start`, `adj`)."""
    var canon: List[Int]
    var rep: List[Int]
    var pos: List[Float32]
    var tris: List[Int]
    var adj_start: List[Int]
    var adj: List[Int]

    def __init__(out self):
        self.canon = List[Int]()
        self.rep = List[Int]()
        self.pos = List[Float32]()
        self.tris = List[Int]()
        self.adj_start = List[Int]()
        self.adj = List[Int]()

    def count(self) -> Int:
        return len(self.rep)

    def p(self, k: Int) -> Vec3:
        return Vec3(self.pos[k * 3], self.pos[k * 3 + 1], self.pos[k * 3 + 2])


def weld_mesh(positions: List[Float32], indices: List[Int]) -> WeldedMesh:
    """Merges vertices whose positions agree to ~1e-6 of the bounding box and builds the
    neighbour lists of the welded triangles."""
    var nv = len(positions) // 3
    var w = WeldedMesh()
    var lo = Vec3(3e38, 3e38, 3e38)
    var hi = Vec3(-3e38, -3e38, -3e38)
    for i in range(nv):
        var q = Vec3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2])
        lo = Vec3(min(lo.x, q.x), min(lo.y, q.y), min(lo.z, q.z))
        hi = Vec3(max(hi.x, q.x), max(hi.y, q.y), max(hi.z, q.z))
    var ext = max(max(hi.x - lo.x, hi.y - lo.y), max(hi.z - lo.z, Float32(1e-12)))
    var cells = Float64(1 << 20) - 1
    var key_of = Dict[Int, Int]()
    w.canon = List[Int](length=nv, fill=0)
    for i in range(nv):
        var qx = Int((Float64(positions[i * 3]) - Float64(lo.x)) / Float64(ext) * cells + 0.5)
        var qy = Int((Float64(positions[i * 3 + 1]) - Float64(lo.y)) / Float64(ext) * cells + 0.5)
        var qz = Int((Float64(positions[i * 3 + 2]) - Float64(lo.z)) / Float64(ext) * cells + 0.5)
        var key = (qx << 42) | (qy << 21) | qz
        var hit = key_of.get(key)
        if hit:
            w.canon[i] = hit.value()
        else:
            var k = len(w.rep)
            key_of[key] = k
            w.canon[i] = k
            w.rep.append(i)
            w.pos.append(positions[i * 3])
            w.pos.append(positions[i * 3 + 1])
            w.pos.append(positions[i * 3 + 2])
    var n = len(w.rep)
    for t in range(len(indices) // 3):
        var a = w.canon[indices[t * 3]]
        var b = w.canon[indices[t * 3 + 1]]
        var c = w.canon[indices[t * 3 + 2]]
        if a == b or b == c or a == c:
            continue
        w.tris.append(a)
        w.tris.append(b)
        w.tris.append(c)
    var deg = List[Int](length=n + 1, fill=0)
    var nt = len(w.tris) // 3
    for t in range(nt):
        for e in range(3):
            deg[w.tris[t * 3 + e] + 1] += 2
    for k in range(n):
        deg[k + 1] += deg[k]
    var raw = List[Int](length=deg[n], fill=0)
    var fill = deg.copy()
    for t in range(nt):
        for e in range(3):
            var a = w.tris[t * 3 + e]
            raw[fill[a]] = w.tris[t * 3 + (e + 1) % 3]
            fill[a] += 1
            raw[fill[a]] = w.tris[t * 3 + (e + 2) % 3]
            fill[a] += 1
    # de-duplicate each row
    var mark = List[Int](length=n, fill=-1)
    w.adj_start = List[Int](length=n + 1, fill=0)
    for k in range(n):
        w.adj_start[k] = len(w.adj)
        for e in range(deg[k], deg[k + 1]):
            var o = raw[e]
            if mark[o] != k:
                mark[o] = k
                w.adj.append(o)
    w.adj_start[n] = len(w.adj)
    return w^


def components_of(w: WeldedMesh) -> List[Int]:
    """Connected component id per welded vertex (ids in order of first vertex)."""
    var n = w.count()
    var comp = List[Int](length=n, fill=-1)
    var next = 0
    var stack = List[Int]()
    for s in range(n):
        if comp[s] >= 0:
            continue
        comp[s] = next
        stack.append(s)
        while len(stack) > 0:
            var u = stack.pop()
            for e in range(w.adj_start[u], w.adj_start[u + 1]):
                var o = w.adj[e]
                if comp[o] < 0:
                    comp[o] = next
                    stack.append(o)
        next += 1
    return comp^


def vertex_normals(w: WeldedMesh) -> List[Vec3]:
    """Area-weighted normals of the welded mesh."""
    var n = w.count()
    var acc = List[Vec3](length=n, fill=Vec3())
    for t in range(len(w.tris) // 3):
        var a = w.tris[t * 3]
        var b = w.tris[t * 3 + 1]
        var c = w.tris[t * 3 + 2]
        var fnrm = (w.p(b) - w.p(a)).cross(w.p(c) - w.p(a))
        acc[a] = acc[a] + fnrm
        acc[b] = acc[b] + fnrm
        acc[c] = acc[c] + fnrm
    for k in range(n):
        var l = acc[k].length()
        acc[k] = acc[k] * (Float32(1) / l) if l > 1e-30 else Vec3(0, 1, 0)
    return acc^


def segment_distance(p: Vec3, a: Vec3, b: Vec3) -> Float32:
    """Distance from p to the segment a-b."""
    var ab = b - a
    var l2 = ab.dot(ab)
    var t: Float32 = 0
    if l2 > 1e-20:
        t = max(Float32(0), min(Float32(1), (p - a).dot(ab) / l2))
    var d = p - (a + ab * t)
    return d.length()


def _bone(heads: List[Float32], j: Int) -> Vec3:
    return Vec3(heads[j * 3], heads[j * 3 + 1], heads[j * 3 + 2])


def principal_axes(pts: List[Vec3]) -> Tuple[Float64, Float64, Float64, Vec3]:
    """Standard deviations along the three principal axes (descending) of a point set, and the
    first axis (cyclic Jacobi on the 3x3 covariance)."""
    var n = len(pts)
    if n == 0:
        return (0.0, 0.0, 0.0, Vec3(1, 0, 0))
    var mx: Float64 = 0
    var my: Float64 = 0
    var mz: Float64 = 0
    for ref q in pts:
        mx += Float64(q.x)
        my += Float64(q.y)
        mz += Float64(q.z)
    mx /= Float64(n)
    my /= Float64(n)
    mz /= Float64(n)
    var a = List[Float64](length=9, fill=0.0)
    for ref q in pts:
        var d0 = Float64(q.x) - mx
        var d1 = Float64(q.y) - my
        var d2 = Float64(q.z) - mz
        a[0] += d0 * d0
        a[1] += d0 * d1
        a[2] += d0 * d2
        a[4] += d1 * d1
        a[5] += d1 * d2
        a[8] += d2 * d2
    a[3] = a[1]
    a[6] = a[2]
    a[7] = a[5]
    for k in range(9):
        a[k] /= Float64(n)
    var v = List[Float64](length=9, fill=0.0)
    v[0] = 1
    v[4] = 1
    v[8] = 1
    for _ in range(24):
        for pq in range(3):
            var p = 0 if pq < 2 else 1
            var q = 1 if pq == 0 else 2
            var apq = a[p * 3 + q]
            if abs(apq) < 1e-30:
                continue
            var theta = (a[q * 3 + q] - a[p * 3 + p]) / (2 * apq)
            var t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + sqrt(theta * theta + 1))
            var c = 1 / sqrt(t * t + 1)
            var s = t * c
            for k in range(3):
                var akp = a[k * 3 + p]
                var akq = a[k * 3 + q]
                a[k * 3 + p] = c * akp - s * akq
                a[k * 3 + q] = s * akp + c * akq
            for k in range(3):
                var apk = a[p * 3 + k]
                var aqk = a[q * 3 + k]
                a[p * 3 + k] = c * apk - s * aqk
                a[q * 3 + k] = s * apk + c * aqk
            for k in range(3):
                var vkp = v[k * 3 + p]
                var vkq = v[k * 3 + q]
                v[k * 3 + p] = c * vkp - s * vkq
                v[k * 3 + q] = s * vkp + c * vkq
    var ev = List[Float64](length=3, fill=0.0)
    for k in range(3):
        ev[k] = max(0.0, a[k * 4])
    var order = List[Int](length=3, fill=0)
    order[0] = 0
    order[1] = 1
    order[2] = 2
    for i in range(3):
        for j in range(i + 1, 3):
            if ev[order[j]] > ev[order[i]]:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp
    var c0 = order[0]
    return (sqrt(ev[order[0]]), sqrt(ev[order[1]]), sqrt(ev[order[2]]),
            Vec3(Float32(v[c0]), Float32(v[3 + c0]), Float32(v[6 + c0])))


def _extent_along(pts: List[Vec3], axis: Vec3) -> Float64:
    var lo: Float64 = 1e300
    var hi: Float64 = -1e300
    for ref q in pts:
        var d = Float64(q.dot(axis))
        lo = min(lo, d)
        hi = max(hi, d)
    return hi - lo if hi >= lo else 0.0


def shape_thickness(w: WeldedMesh, normals: List[Vec3], wanted: List[Bool]) -> List[Float32]:
    """Shape diameter of each wanted welded vertex: the median hit distance of three rays cast
    inwards (along -normal and tilted 25 degrees both ways); 1e30 when nothing is hit."""
    var n = w.count()
    var out = List[Float32](length=n, fill=Float32(1e30))
    var verts = List[Vec3](capacity=n)
    for k in range(n):
        verts.append(w.p(k))
    var idx = List[Int32](capacity=len(w.tris))
    for t in w.tris:
        idx.append(Int32(t))
    var bvh = Bvh8MeshCollider.build(verts, idx)
    var lo = Vec3(3e38, 3e38, 3e38)
    var hi = Vec3(-3e38, -3e38, -3e38)
    for ref q in verts:
        lo = Vec3(min(lo.x, q.x), min(lo.y, q.y), min(lo.z, q.z))
        hi = Vec3(max(hi.x, q.x), max(hi.y, q.y), max(hi.z, q.z))
    var eps = (hi - lo).length() * 1e-5
    for k in range(n):
        if not wanted[k]:
            continue
        var nrm = normals[k]
        var d0 = Vec3(-nrm.x, -nrm.y, -nrm.z)
        # a tangent
        var t = d0.cross(Vec3(1, 0, 0)) if abs(d0.x) < 0.9 else d0.cross(Vec3(0, 1, 0))
        t = t * (Float32(1) / max(t.length(), Float32(1e-20)))
        var ts = List[Float32]()
        for r in range(3):
            var d = d0
            if r == 1:
                d = d0 * Float32(0.906) + t * Float32(0.423)
            elif r == 2:
                d = d0 * Float32(0.906) - t * Float32(0.423)
            var h = bvh.raycast(verts[k] + d * eps, d, 1e6)
            ts.append(h.t + eps if h.hit else Float32(1e30))
        var a = ts[0]
        var b = ts[1]
        var c = ts[2]
        out[k] = max(min(a, b), min(max(a, b), c))
    return out^


# --------------------------------------------------------------------------- passes

def _bone_field(w: WeldedMesh, heads: List[Float32], tails: List[Float32], J: Int,
                mut nearest: List[Int], mut dist: List[Float32]):
    var n = w.count()
    nearest = List[Int](length=n, fill=0)
    dist = List[Float32](length=n, fill=0)
    for k in range(n):
        var q = w.p(k)
        var best: Float32 = 3e38
        var bj = 0
        for j in range(J):
            var d = segment_distance(q, _bone(heads, j), _bone(tails, j))
            if d < best:
                best = d
                bj = j
        nearest[k] = bj
        dist[k] = best


def _limb_radius(dist: List[Float32], nearest: List[Int], body: List[Bool], J: Int, floor_r: Float32) -> List[Float32]:
    """Median distance of the body's vertices to their nearest bone, per bone."""
    var per = List[List[Float32]]()
    for _ in range(J):
        per.append(List[Float32]())
    for k in range(len(dist)):
        if body[k]:
            per[nearest[k]].append(dist[k])
    var out = List[Float32](length=J, fill=floor_r)
    for j in range(J):
        if len(per[j]) > 0:
            sort(per[j])
            out[j] = max(floor_r, per[j][len(per[j]) // 2])
    return out^


def _row_argmax_sum(weights: List[Float32], J: Int, rows: List[Int]) -> Int:
    var acc = List[Float64](length=J, fill=0.0)
    for r in rows:
        for j in range(J):
            acc[j] += Float64(weights[r * J + j])
    var b = 0
    for j in range(1, J):
        if acc[j] > acc[b]:
            b = j
    return b


def _set_rigid(mut weights: List[Float32], J: Int, row: Int, bone: Int):
    for j in range(J):
        weights[row * J + j] = 0
    weights[row * J + bone] = 1


def rigidify_weights(w: WeldedMesh, mut weights: List[Float32], J: Int, heads: List[Float32], tails: List[Float32],
                     cfg: SkinCleanupConfig, mut report: SkinCleanupReport):
    """Rigid props (module docstring, pass 2). `weights` are per original vertex [V, J]."""
    var n = w.count()
    if n == 0 or J == 0:
        return
    # weights per welded vertex: those of its first original vertex
    var ww = List[Float32](length=n * J, fill=0)
    for k in range(n):
        for j in range(J):
            ww[k * J + j] = weights[w.rep[k] * J + j]
    var comp = components_of(w)
    var ncomp = 0
    for c in comp:
        ncomp = max(ncomp, c + 1)
    report.components = ncomp
    var csize = List[Int](length=ncomp, fill=0)
    for c in comp:
        csize[c] += 1
    var main = 0
    for c in range(ncomp):
        if csize[c] > csize[main]:
            main = c
    var lo: Float32 = 3e38
    var hi: Float32 = -3e38
    for k in range(n):
        lo = min(lo, w.pos[k * 3 + 1])
        hi = max(hi, w.pos[k * 3 + 1])
    var all_pts = List[Vec3](capacity=n)
    for k in range(n):
        all_pts.append(w.p(k))
    var pa = principal_axes(all_pts)
    var height = max(Float64(hi - lo), _extent_along(all_pts, pa[3]))
    var nearest = List[Int]()
    var bdist = List[Float32]()
    _bone_field(w, heads, tails, J, nearest, bdist)
    var body = List[Bool](length=n, fill=False)
    for k in range(n):
        body[k] = comp[k] == main
    var radius = _limb_radius(bdist, nearest, body, J, Float32(0.01 * height))
    var far = List[Bool](length=n, fill=False)
    for k in range(n):
        far[k] = Float64(bdist[k]) > cfg.far_factor * Float64(radius[nearest[k]])
    var fixed = List[Int](length=n, fill=-1)   # bone of a rigid welded vertex
    # a. separate components
    var members = List[List[Int]]()
    for _ in range(ncomp):
        members.append(List[Int]())
    for k in range(n):
        members[comp[k]].append(k)
    for c in range(ncomp):
        if c == main or len(members[c]) == 0:
            continue
        var pts = List[Vec3](capacity=len(members[c]))
        var nfar = 0
        for k in members[c]:
            pts.append(w.p(k))
            if far[k]:
                nfar += 1
        var ax = principal_axes(pts)
        var length = _extent_along(pts, ax[3])
        var elong = ax[0] / max(ax[1], 1e-12)
        var prop = (length < cfg.small_component * height
                    or (elong >= cfg.elongation and length >= cfg.min_length * height)
                    or Float64(nfar) >= 0.5 * Float64(len(members[c])))
        if cfg.verbose and len(members[c]) >= 200:
            print("[skin-cleanup] component", len(members[c]), "vertices, length", length / height, "x height, elongation",
                  elong, "far", Float64(nfar) / Float64(len(members[c])), "->", "rigid" if prop else "kept")
        if not prop:
            continue
        var bone = _row_argmax_sum(ww, J, members[c])
        var reg = RigidRegion()
        reg.bone = bone
        reg.separate = True
        reg.length = length
        reg.elongation = elong
        for k in members[c]:
            fixed[k] = bone
        reg.vertices = members[c].copy()
        report.regions.append(reg^)
    # b. fused thin, far, elongated regions on the main body
    var normals = vertex_normals(w)
    var wanted = List[Bool](length=n, fill=False)
    for k in range(n):
        # thickness is only needed near candidates: anything beyond one limb radius
        wanted[k] = body[k] and Float64(bdist[k]) > 0.8 * Float64(radius[nearest[k]])
    var thick = shape_thickness(w, normals, wanted)
    var thin = List[Bool](length=n, fill=False)
    for k in range(n):
        thin[k] = wanted[k] and Float64(thick[k]) < cfg.thin_factor * 2.0 * Float64(radius[nearest[k]])
    if cfg.verbose:
        var nf = 0
        var nt = 0
        var ns = 0
        for k in range(n):
            if far[k]:
                nf += 1
            if thin[k]:
                nt += 1
            if far[k] and thin[k]:
                ns += 1
        print("[skin-cleanup] height", height, "far", nf, "thin", nt, "seeds", ns)
    var region_of = List[Int](length=n, fill=-1)
    var next_region = 0
    var band_seeds = List[List[Int]]()
    for s in range(n):
        if not (thin[s] and far[s]) or region_of[s] >= 0 or fixed[s] >= 0:
            continue
        var reg_v = List[Int]()
        var stack = List[Int]()
        stack.append(s)
        region_of[s] = next_region
        while len(stack) > 0:
            var u = stack.pop()
            reg_v.append(u)
            for e in range(w.adj_start[u], w.adj_start[u + 1]):
                var o = w.adj[e]
                if region_of[o] < 0 and thin[o] and fixed[o] < 0:
                    region_of[o] = next_region
                    stack.append(o)
        var this_region = next_region
        next_region += 1
        if len(reg_v) < cfg.min_region_vertices:
            continue
        # shape of the part away from the body (its far vertices): the short stretch that
        # reaches into the body would bend the principal axes of an L-shaped region
        var pts = List[Vec3](capacity=len(reg_v))
        for k in reg_v:
            if far[k]:
                pts.append(w.p(k))
        var ax = principal_axes(pts)
        var length = _extent_along(pts, ax[3])
        var elong = ax[0] / max(ax[1], 1e-12)
        if cfg.verbose:
            print("[skin-cleanup] candidate region", len(reg_v), "vertices, length", length / height, "x height, elongation", elong)
        if elong < cfg.elongation or length < cfg.min_length * height:
            continue
        # contact ring: body vertices next to the region
        var contact = List[Int]()
        for u in reg_v:
            for e in range(w.adj_start[u], w.adj_start[u + 1]):
                var o = w.adj[e]
                if region_of[o] != this_region:
                    contact.append(o)
        var bone = _row_argmax_sum(ww, J, contact if len(contact) > 0 else reg_v)
        var reg = RigidRegion()
        reg.bone = bone
        reg.length = length
        reg.elongation = elong
        for k in reg_v:
            fixed[k] = bone
        reg.vertices = reg_v.copy()
        band_seeds.append(reg_v^)
        report.regions.append(reg^)
    # rigid rows
    for k in range(n):
        if fixed[k] >= 0:
            _set_rigid(ww, J, k, fixed[k])
    # c. harmonic band around each fused region: rings 1..band_rings solved, ring band_rings + 1
    # and the region fixed
    var ring = List[Int](length=n, fill=-1)
    var front = List[Int]()
    for seeds in band_seeds:
        for k in seeds:
            if ring[k] != 0:
                ring[k] = 0
                front.append(k)
    var band = List[Int]()
    for r in range(1, cfg.band_rings + 1):
        var nxt = List[Int]()
        for u in front:
            for e in range(w.adj_start[u], w.adj_start[u + 1]):
                var o = w.adj[e]
                if ring[o] < 0 and fixed[o] < 0:
                    ring[o] = r
                    nxt.append(o)
                    band.append(o)
        front = nxt^
    if len(band) > 0:
        var tmp = List[Float32](length=J, fill=0)
        for _ in range(cfg.band_iterations):
            for u in band:
                for j in range(J):
                    tmp[j] = 0
                var cnt = 0
                for e in range(w.adj_start[u], w.adj_start[u + 1]):
                    var o = w.adj[e]
                    cnt += 1
                    for j in range(J):
                        tmp[j] += ww[o * J + j]
                if cnt == 0:
                    continue
                var tot: Float32 = 0
                for j in range(J):
                    tot += tmp[j]
                if tot <= 0:
                    continue
                for j in range(J):
                    ww[u * J + j] = tmp[j] / tot
    # back to the original vertices
    var changed = List[Bool](length=n, fill=False)
    for k in range(n):
        changed[k] = fixed[k] >= 0 or ring[k] > 0
    for i in range(len(w.canon)):
        var k = w.canon[i]
        if changed[k]:
            for j in range(J):
                weights[i * J + j] = ww[k * J + j]
            if fixed[k] >= 0:
                report.rigid_vertices += 1
    # report original vertex lists
    for ref reg in report.regions:
        var orig = List[Int]()
        var inreg = List[Bool](length=n, fill=False)
        for k in reg.vertices:
            inreg[k] = True
        for i in range(len(w.canon)):
            if inreg[w.canon[i]]:
                orig.append(i)
        reg.vertices = orig^


def _source_distance(src: List[Float32], j: Int, q: Vec3) -> Float64:
    """Straight-line distance from q to the nearest of bone j's three geodesic sources."""
    var best: Float64 = _BIG
    for s in range(3):
        var at = (j * 3 + s) * 3
        best = min(best, Float64((q - Vec3(src[at], src[at + 1], src[at + 2])).length()))
    return best


def geodesic_cleanup(w: WeldedMesh, mut weights: List[Float32], J: Int, heads: List[Float32], tails: List[Float32],
                     cfg: SkinCleanupConfig, mut report: SkinCleanupReport) raises:
    """Zeroes a bone's weight where it only reaches the vertex around the outside of the body
    (voxel-geodesic distance > geodesic_k x Euclidean + slack), then smooths (module docstring,
    pass 1). `weights` are per original vertex [V, J]."""
    var n = w.count()
    if n == 0 or J == 0:
        return
    # each bone is a source at its head, middle and tail; its distance is the nearest of them
    var src = List[Float32](length=J * 9, fill=0)
    for j in range(J):
        for c in range(3):
            src[j * 9 + c] = heads[j * 3 + c]
            src[j * 9 + 3 + c] = (heads[j * 3 + c] + tails[j * 3 + c]) * 0.5
            src[j * 9 + 6 + c] = tails[j * 3 + c]
    var pool = JobPool()
    _ = pool.start(default_worker_count())
    var geo = voxel_geodesic(pool, w.pos, w.tris, src, cfg.geodesic_grid, grid_weight=1.0, min_axes=3, link_vertices=True)
    pool.stop()
    var gd = List[Float64](length=J * n, fill=_BIG)
    for j in range(J):
        for k in range(n):
            var g = min(geo.dist[(j * 3) * n + k], min(geo.dist[(j * 3 + 1) * n + k], geo.dist[(j * 3 + 2) * n + k]))
            gd[j * n + k] = g * geo.scale if g < _BIG else _BIG
    var lo: Float32 = 3e38
    var hi: Float32 = -3e38
    for k in range(n):
        lo = min(lo, w.pos[k * 3 + 1])
        hi = max(hi, w.pos[k * 3 + 1])
    var slack = cfg.geodesic_slack * Float64(hi - lo)
    var ww = List[Float32](length=n * J, fill=0)
    for k in range(n):
        for j in range(J):
            ww[k * J + j] = weights[w.rep[k] * J + j]
    var zeroed = 0
    for k in range(n):
        var q = w.p(k)
        var keep: Float32 = 0
        var removed: Float32 = 0
        for j in range(J):
            var wj = ww[k * J + j]
            if wj <= 0:
                continue
            var g = gd[j * n + k]
            if g >= _BIG:
                continue
            var e = _source_distance(src, j, q)
            if g > cfg.geodesic_k * e + slack:
                removed += wj
            else:
                keep += wj
        if removed <= 0 or keep <= 0:
            continue
        for j in range(J):
            var wj = ww[k * J + j]
            if wj <= 0:
                continue
            var g = gd[j * n + k]
            var e = _source_distance(src, j, q)
            if g < _BIG and g > cfg.geodesic_k * e + slack:
                ww[k * J + j] = 0
                zeroed += 1
            else:
                ww[k * J + j] = wj / keep
    report.geodesic_zeroed += zeroed
    # uniform Laplacian smoothing; dominant rows stay
    var nxt = ww.copy()
    for _ in range(cfg.smooth_iterations):
        for k in range(n):
            var best: Float32 = 0
            for j in range(J):
                best = max(best, ww[k * J + j])
            if best > cfg.lock:
                continue
            var cnt = w.adj_start[k + 1] - w.adj_start[k]
            if cnt == 0:
                continue
            for j in range(J):
                var acc: Float32 = 0
                for e in range(w.adj_start[k], w.adj_start[k + 1]):
                    acc += ww[w.adj[e] * J + j]
                nxt[k * J + j] = 0.5 * ww[k * J + j] + 0.5 * acc / Float32(cnt)
        ww = nxt.copy()
    for i in range(len(w.canon)):
        var k = w.canon[i]
        for j in range(J):
            weights[i * J + j] = ww[k * J + j]


def finalize_weights(mut weights: List[Float32], J: Int, prune: Float32, max_influences: Int):
    """Drops weights below `prune` (relative to the row sum), keeps the `max_influences` largest
    and renormalises each row (a row left empty keeps its largest weight)."""
    var nv = len(weights) // J if J > 0 else 0
    var top = List[Int](length=max_influences, fill=-1)
    for i in range(nv):
        var tot: Float32 = 0
        for j in range(J):
            tot += max(Float32(0), weights[i * J + j])
        if tot <= 0:
            continue
        for s in range(max_influences):
            top[s] = -1
        for j in range(J):
            var x = weights[i * J + j] / tot
            if x < prune:
                continue
            var slot = max_influences
            while slot > 0 and (top[slot - 1] < 0 or weights[i * J + top[slot - 1]] < weights[i * J + j]):
                slot -= 1
            if slot < max_influences:
                var k = max_influences - 1
                while k > slot:
                    top[k] = top[k - 1]
                    k -= 1
                top[slot] = j
        if top[0] < 0:
            var b = 0
            for j in range(1, J):
                if weights[i * J + j] > weights[i * J + b]:
                    b = j
            top[0] = b
        var keep: Float32 = 0
        for s in range(max_influences):
            if top[s] >= 0:
                keep += weights[i * J + top[s]]
        var row = List[Float32](length=J, fill=0)
        for s in range(max_influences):
            if top[s] >= 0:
                row[top[s]] = weights[i * J + top[s]] / keep if keep > 0 else Float32(1)
        for j in range(J):
            weights[i * J + j] = row[j]


def cleanup_skin_weights(positions: List[Float32], indices: List[Int], mut weights: List[Float32], J: Int,
                         heads: List[Float32], tails: List[Float32], cfg: SkinCleanupConfig) raises -> SkinCleanupReport:
    """All passes: geodesic leak clean-up, rigid props, then prune / top-k / renormalise.
    positions [V * 3], indices (triangles), weights [V * J] (modified), heads / tails [J * 3]."""
    var t0 = perf_counter_ns()
    var report = SkinCleanupReport()
    var w = weld_mesh(positions, indices)
    if cfg.geodesic:
        geodesic_cleanup(w, weights, J, heads, tails, cfg, report)
    if cfg.rigidify:
        rigidify_weights(w, weights, J, heads, tails, cfg, report)
    finalize_weights(weights, J, cfg.prune, cfg.max_influences)
    report.seconds = Float64(perf_counter_ns() - t0) / 1e9
    if cfg.verbose:
        print("[skin-cleanup]", report.summary())
    return report^
