"""Iso-surface extraction from SDF grids for Flint's geometry kit (`flint.procedural.isosurface`).

Grids:
  - `SdfGrid`: dense `nx * ny * nz` samples (index `(k * ny + j) * nx + i`), world point
    `origin + (i, j, k) * spacing`.
  - `SparseSdfGrid`: 8^3 bricks allocated on demand in a hash map; unallocated space reads as
    `background` (a large positive distance = outside). Image-to-3D decoders (TripoSG-style
    occupancy / SDF queries) only fill bricks near the surface.

Extractors (both produce watertight, outward-facing triangle meshes for closed level sets):
  - `marching_cubes`: Lorensen & Cline 1987 cell polygonisation, but table-free: each cube's
    polygons are built by walking its six faces (an inside arc on a face runs from an entry to an
    exit crossing; segments join each exit to the entry that closes the outside region, and chain
    across faces into loops). Ambiguous faces (four crossings) are resolved by the face-centre
    bilinear value, computed from the face's four samples in a canonical order so both cubes
    that share the face agree - this is what makes the result crack-free (the asymptotic-decider
    idea of Nielson & Hamann 1991, in its simplest consistent form). Vertices are shared per grid
    edge; normals come from the central-difference gradient.
  - `dual_contouring`: Ju, Losasso, Schaefer & Warren 2002. One vertex per sign-changing cell
    placed at the minimiser of the QEF sum (n_i . (x - p_i))^2 over its edge crossings (Hermite
    data from the gradient), regularised toward the crossings' mass point and clamped to the
    cell; one quad per sign-changing grid edge between its four cells. Keeps sharp edges and
    corners that marching cubes bevels.

Conventions: `inside_negative = True` treats `value < level` as solid (signed distance fields);
pass False for occupancy / density fields where larger means inside.
"""
from std.math import abs, floor, max, min, sqrt
from flint.core.math import Vec3
from flint.assets.model import NativeMesh
from flint.assets.mesh_kit import EdgeMap, recompute_normals, unit
from flint.procedural.subd import SubdCage, subdivide_to_mesh


comptime BRICK: Int = 8
comptime BRICK3: Int = BRICK * BRICK * BRICK


trait ScalarField:
    def value(self, i: Int, j: Int, k: Int) -> Float32:
        ...

    def point(self, i: Int, j: Int, k: Int) -> Vec3:
        ...


struct SdfGrid(Copyable, Movable, ScalarField):
    var nx: Int
    var ny: Int
    var nz: Int
    var origin: Vec3
    var spacing: Float32
    var values: List[Float32]

    def __init__(out self, nx: Int, ny: Int, nz: Int, origin: Vec3, spacing: Float32, fill: Float32 = 1.0):
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.origin = origin
        self.spacing = spacing
        self.values = List[Float32](length=nx * ny * nz, fill=fill)

    @always_inline
    def index(self, i: Int, j: Int, k: Int) -> Int:
        return (k * self.ny + j) * self.nx + i

    def value(self, i: Int, j: Int, k: Int) -> Float32:
        var ci = max(0, min(self.nx - 1, i))
        var cj = max(0, min(self.ny - 1, j))
        var ck = max(0, min(self.nz - 1, k))
        return self.values[self.index(ci, cj, ck)]

    def point(self, i: Int, j: Int, k: Int) -> Vec3:
        return self.origin + Vec3(Float32(i), Float32(j), Float32(k)) * self.spacing

    def set(mut self, i: Int, j: Int, k: Int, v: Float32):
        self.values[self.index(i, j, k)] = v


@always_inline
def _brick_key(bx: Int, by: Int, bz: Int) -> UInt64:
    return (UInt64(bx & 0x1FFFFF) << 42) | (UInt64(by & 0x1FFFFF) << 21) | UInt64(bz & 0x1FFFFF)


@always_inline
def _floor_div(a: Int, b: Int) -> Int:
    return a // b if a >= 0 else -((-a + b - 1) // b)


struct SparseSdfGrid(Movable, ScalarField):
    var origin: Vec3
    var spacing: Float32
    var background: Float32
    var map: EdgeMap
    var brick_coords: List[Int]   # 3 per brick
    var data: List[Float32]       # BRICK3 per brick
    var tiles: List[Float32]      # uniform (inactive) bricks, e.g. the solid interior

    def __init__(out self, origin: Vec3, spacing: Float32, background: Float32 = 1.0e9):
        self.origin = origin
        self.spacing = spacing
        self.background = background
        self.map = EdgeMap(64)
        self.brick_coords = List[Int]()
        self.data = List[Float32]()
        self.tiles = List[Float32]()

    def set_tile(mut self, bx: Int, by: Int, bz: Int, v: Float32):
        """Marks a whole brick as one constant value without storing voxels (an OpenVDB tile)."""
        var key = _brick_key(bx, by, bz)
        if self.map.find(key) >= 0:
            return
        self.map.set(key, -2 - len(self.tiles))
        self.tiles.append(v)

    def brick_count(self) -> Int:
        return len(self.brick_coords) // 3

    def _brick(mut self, bx: Int, by: Int, bz: Int) -> Int:
        var key = _brick_key(bx, by, bz)
        var b = self.map.find(key)
        if b >= 0:
            return b
        var tile_v = self.background
        if b <= -2:
            tile_v = self.tiles[-2 - b]
        b = self.brick_count()
        self.map.set(key, b)
        self.brick_coords.append(bx)
        self.brick_coords.append(by)
        self.brick_coords.append(bz)
        for _ in range(BRICK3):
            self.data.append(tile_v)
        return b

    def set(mut self, i: Int, j: Int, k: Int, v: Float32):
        var bx = _floor_div(i, BRICK)
        var by = _floor_div(j, BRICK)
        var bz = _floor_div(k, BRICK)
        var b = self._brick(bx, by, bz)
        var li = i - bx * BRICK
        var lj = j - by * BRICK
        var lk = k - bz * BRICK
        self.data[b * BRICK3 + (lk * BRICK + lj) * BRICK + li] = v

    def value(self, i: Int, j: Int, k: Int) -> Float32:
        var bx = _floor_div(i, BRICK)
        var by = _floor_div(j, BRICK)
        var bz = _floor_div(k, BRICK)
        var b = self.map.find(_brick_key(bx, by, bz))
        if b < 0:
            return self.background if b == -1 else self.tiles[-2 - b]
        var li = i - bx * BRICK
        var lj = j - by * BRICK
        var lk = k - bz * BRICK
        return self.data[b * BRICK3 + (lk * BRICK + lj) * BRICK + li]

    def point(self, i: Int, j: Int, k: Int) -> Vec3:
        return self.origin + Vec3(Float32(i), Float32(j), Float32(k)) * self.spacing


# ------------------------------------------------------------------------------- analytic fills

def sdf_sphere(p: Vec3, c: Vec3, r: Float32) -> Float32:
    return (p - c).length() - r


def sdf_box(p: Vec3, c: Vec3, half: Vec3) -> Float32:
    var d = p - c
    var q = Vec3(abs(d.x) - half.x, abs(d.y) - half.y, abs(d.z) - half.z)
    var outside = Vec3(max(q.x, 0), max(q.y, 0), max(q.z, 0)).length()
    return outside + min(max(q.x, max(q.y, q.z)), Float32(0))


def sdf_torus(p: Vec3, c: Vec3, major: Float32, minor: Float32) -> Float32:
    var d = p - c
    var qx = sqrt(d.x * d.x + d.z * d.z) - major
    return sqrt(qx * qx + d.y * d.y) - minor


def grid_from_sphere(n: Int, radius: Float32, extent: Float32) -> SdfGrid:
    var sp = 2.0 * extent / Float32(n - 1)
    var g = SdfGrid(n, n, n, Vec3(-extent, -extent, -extent), sp)
    for k in range(n):
        for j in range(n):
            for i in range(n):
                g.set(i, j, k, sdf_sphere(g.point(i, j, k), Vec3(0, 0, 0), radius))
    return g^


def grid_from_box(n: Int, half: Vec3, extent: Float32) -> SdfGrid:
    var sp = 2.0 * extent / Float32(n - 1)
    var g = SdfGrid(n, n, n, Vec3(-extent, -extent, -extent), sp)
    for k in range(n):
        for j in range(n):
            for i in range(n):
                g.set(i, j, k, sdf_box(g.point(i, j, k), Vec3(0, 0, 0), half))
    return g^


def grid_from_torus(n: Int, major: Float32, minor: Float32, extent: Float32) -> SdfGrid:
    var sp = 2.0 * extent / Float32(n - 1)
    var g = SdfGrid(n, n, n, Vec3(-extent, -extent, -extent), sp)
    for k in range(n):
        for j in range(n):
            for i in range(n):
                g.set(i, j, k, sdf_torus(g.point(i, j, k), Vec3(0, 0, 0), major, minor))
    return g^


def sparse_from_dense(g: SdfGrid, band: Float32) -> SparseSdfGrid:
    """Narrow-band copy: bricks holding any |value| <= band store their voxels; bricks entirely
    inside become negative tiles; everything else is the (outside) background."""
    var s = SparseSdfGrid(g.origin, g.spacing, 1.0e9)
    var nbx = (g.nx + BRICK - 1) // BRICK
    var nby = (g.ny + BRICK - 1) // BRICK
    var nbz = (g.nz + BRICK - 1) // BRICK
    for bz in range(nbz):
        for by in range(nby):
            for bx in range(nbx):
                var near = False
                var all_in = True
                for lk in range(BRICK):
                    for lj in range(BRICK):
                        for li in range(BRICK):
                            var v = g.value(bx * BRICK + li, by * BRICK + lj, bz * BRICK + lk)
                            if abs(v) <= band:
                                near = True
                            if v >= 0:
                                all_in = False
                if near:
                    for lk in range(BRICK):
                        for lj in range(BRICK):
                            for li in range(BRICK):
                                var i = bx * BRICK + li
                                var j = by * BRICK + lj
                                var k = bz * BRICK + lk
                                s.set(i, j, k, g.value(i, j, k))
                elif all_in:
                    s.set_tile(bx, by, bz, -s.background)
    return s^


# ------------------------------------------------------------------------------- shared cell data



@always_inline
def _corner(c: Int) -> Tuple[Int, Int, Int]:
    return (c & 1, (c >> 1) & 1, (c >> 2) & 1)


def _edge_id(a: Int, b: Int) -> Int:
    """Cube edge 0..11 for corners a, b (c = dx + 2 dy + 4 dz): axis * 4 + the other two bits."""
    var lo = min(a, b)
    var d = a ^ b
    var axis = 0 if d == 1 else (1 if d == 2 else 2)
    var rest: Int
    if axis == 0:
        rest = (lo >> 1) & 3
    elif axis == 1:
        rest = (lo & 1) | (((lo >> 2) & 1) << 1)
    else:
        rest = lo & 3
    return axis * 4 + rest


@always_inline
def _gkey(i: Int, j: Int, k: Int, axis: Int) -> UInt64:
    return (UInt64((i + 1) & 0xFFFFF) << 42) | (UInt64((j + 1) & 0xFFFFF) << 22) | (UInt64((k + 1) & 0xFFFFF) << 2) | UInt64(axis)


def _gradient[F: ScalarField](f: F, i: Int, j: Int, k: Int) -> Vec3:
    return Vec3(f.value(i + 1, j, k) - f.value(i - 1, j, k),
                f.value(i, j + 1, k) - f.value(i, j - 1, k),
                f.value(i, j, k + 1) - f.value(i, j, k - 1))


struct _CellTables(Movable):
    var e_a: List[Int]
    var e_b: List[Int]
    var faces: List[Int]

    def __init__(out self):
        self.e_a = List[Int](length=12, fill=0)
        self.e_b = List[Int](length=12, fill=0)
        # cube faces as corners counter-clockwise seen from outside: -x, +x, -y, +y, -z, +z
        self.faces = [0, 4, 6, 2, 1, 3, 7, 5, 0, 1, 5, 4, 2, 6, 7, 3, 0, 2, 3, 1, 4, 5, 7, 6]
        for a in range(8):
            for bit in [1, 2, 4]:
                var b = a | bit
                if b != a:
                    var e = _edge_id(a, b)
                    self.e_a[e] = a
                    self.e_b[e] = b


# ------------------------------------------------------------------------------- marching cubes

struct _McState(Movable):
    var mesh: NativeMesh
    var verts: EdgeMap
    var tab: _CellTables
    var nxt: List[Int]
    var vid: List[Int]
    var cv: List[Float32]
    var ins: List[Bool]
    var loop: List[Int]

    def __init__(out self, expected: Int):
        self.mesh = NativeMesh()
        self.verts = EdgeMap(expected)
        self.tab = _CellTables()
        self.nxt = List[Int](length=12, fill=-1)
        self.vid = List[Int](length=12, fill=-1)
        self.cv = List[Float32](length=8, fill=0.0)
        self.ins = List[Bool](length=8, fill=False)
        self.loop = List[Int]()


def _mc_cell[F: ScalarField](f: F, i: Int, j: Int, k: Int, level: Float32, inside_negative: Bool, mut st: _McState):
    var mask = 0
    for c in range(8):
        var o = _corner(c)
        var v = f.value(i + o[0], j + o[1], k + o[2])
        st.cv[c] = v
        var inside = (v < level) if inside_negative else (v > level)
        st.ins[c] = inside
        if inside:
            mask |= 1 << c
    if mask == 0 or mask == 255:
        return
    for e in range(12):
        st.nxt[e] = -1
        st.vid[e] = -1
    var cross = List[Int](length=4, fill=0)
    var is_exit = List[Bool](length=4, fill=False)
    for fc in range(6):
        var nc = 0
        for s in range(4):
            var a = st.tab.faces[fc * 4 + s]
            var b = st.tab.faces[fc * 4 + (s + 1) % 4]
            if st.ins[a] != st.ins[b]:
                cross[nc] = _edge_id(a, b)
                is_exit[nc] = st.ins[a]
                nc += 1
        if nc == 2:
            if is_exit[0]:
                st.nxt[cross[0]] = cross[1]
            else:
                st.nxt[cross[1]] = cross[0]
        elif nc == 4:
            var s0 = 0 if not is_exit[0] else 1
            var e1 = cross[s0]
            var l1 = cross[(s0 + 1) % 4]
            var e2 = cross[(s0 + 2) % 4]
            var l2 = cross[(s0 + 3) % 4]
            # face centre value, summed in a canonical (sorted) order so neighbours agree exactly
            var vals = List[Float32](capacity=4)
            for s in range(4):
                vals.append(st.cv[st.tab.faces[fc * 4 + s]])
            sort(vals)
            var centre = ((vals[0] + vals[1]) + (vals[2] + vals[3])) * 0.25
            var centre_in = (centre < level) if inside_negative else (centre > level)
            if centre_in:
                st.nxt[l1] = e2
                st.nxt[l2] = e1
            else:
                st.nxt[l1] = e1
                st.nxt[l2] = e2
    for e in range(12):
        if st.nxt[e] < 0 or st.vid[e] == -2:
            continue
        st.loop.clear()
        var cur = e
        while cur >= 0 and st.vid[cur] != -2:
            st.vid[cur] = -2
            var a = st.tab.e_a[cur]
            var axis = cur // 4
            var oa = _corner(a)
            var gi = i + oa[0]
            var gj = j + oa[1]
            var gk = k + oa[2]
            var key = _gkey(gi, gj, gk, axis)
            var vi = st.verts.insert(key, st.mesh.vertex_count())
            if vi == st.mesh.vertex_count():
                var b = st.tab.e_b[cur]
                var va = st.cv[a]
                var vb = st.cv[b]
                var t = (level - va) / (vb - va) if vb != va else Float32(0.5)
                t = max(Float32(0), min(Float32(1), t))
                var ob = _corner(b)
                var pa = f.point(gi, gj, gk)
                var pb = f.point(i + ob[0], j + ob[1], k + ob[2])
                var p = pa + (pb - pa) * t
                st.mesh.positions.append(p.x); st.mesh.positions.append(p.y); st.mesh.positions.append(p.z)
                var ga = _gradient(f, gi, gj, gk)
                var gb = _gradient(f, i + ob[0], j + ob[1], k + ob[2])
                var n = unit(ga + (gb - ga) * t, Vec3(0, 1, 0))
                if not inside_negative:
                    n = -n
                st.mesh.normals.append(n.x); st.mesh.normals.append(n.y); st.mesh.normals.append(n.z)
            st.loop.append(vi)
            cur = st.nxt[cur]
        for s in range(1, len(st.loop) - 1):
            st.mesh.indices.append(st.loop[0])
            st.mesh.indices.append(st.loop[s + 1])
            st.mesh.indices.append(st.loop[s])


def marching_cubes(g: SdfGrid, level: Float32 = 0.0, inside_negative: Bool = True) -> NativeMesh:
    var st = _McState(g.nx * g.ny * 4)
    for k in range(g.nz - 1):
        for j in range(g.ny - 1):
            for i in range(g.nx - 1):
                _mc_cell(g, i, j, k, level, inside_negative, st)
    return st.mesh.copy()


def _sparse_cells(s: SparseSdfGrid) -> List[Int]:
    """Cells (min corners, 3 ints each) whose 8 corners touch an allocated brick, deduplicated."""
    var out = List[Int]()
    var seen = EdgeMap(s.brick_count() * BRICK3 * 2)
    for b in range(s.brick_count()):
        var bx = s.brick_coords[b * 3]
        var by = s.brick_coords[b * 3 + 1]
        var bz = s.brick_coords[b * 3 + 2]
        for lk in range(-1, BRICK):
            for lj in range(-1, BRICK):
                for li in range(-1, BRICK):
                    var i = bx * BRICK + li
                    var j = by * BRICK + lj
                    var k = bz * BRICK + lk
                    var border = li < 0 or lj < 0 or lk < 0
                    if border:
                        # owned by its own brick when that brick stores voxels
                        if s.map.find(_brick_key(_floor_div(i, BRICK), _floor_div(j, BRICK), _floor_div(k, BRICK))) >= 0:
                            continue
                        var key = _gkey(i, j, k, 0)
                        if seen.find(key) >= 0:
                            continue
                        seen.set(key, 1)
                    out.append(i); out.append(j); out.append(k)
    return out^


def marching_cubes_sparse(s: SparseSdfGrid, level: Float32 = 0.0, inside_negative: Bool = True) -> NativeMesh:
    var st = _McState(s.brick_count() * BRICK * BRICK * 4)
    var cells = _sparse_cells(s)
    for c in range(len(cells) // 3):
        _mc_cell(s, cells[c * 3], cells[c * 3 + 1], cells[c * 3 + 2], level, inside_negative, st)
    return st.mesh.copy()


def marching_cubes_values(values: List[Float32], n: Int, origin: Float32, spacing: Float32, level: Float32 = 0.0,
                          flip: Bool = False) -> NativeMesh:
    """Drop-in for `flint.ml.triposg_mesh.marching_cubes`: an n^3 grid indexed `(i * n + j) * n + k`
    at `origin + (i, j, k) * spacing`, inside where v > level (`flip` swaps it)."""
    var g = SdfGrid(n, n, n, Vec3(origin, origin, origin), spacing)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                # transpose (i, j, k) -> dense x = i, y = j, z = k
                g.values[g.index(i, j, k)] = values[(i * n + j) * n + k]
    return marching_cubes(g, level, flip)


# ------------------------------------------------------------------------------- dual contouring

def _solve_qef(ata: List[Float64], atb: Vec3, mass: Vec3, count: Int, reg: Float64) -> Vec3:
    """Minimise |A x - b|^2 + reg * count * |x - mass|^2 (symmetric 3x3, Cramer's rule)."""
    var w = reg * Float64(count)
    var a00 = ata[0] + w
    var a01 = ata[1]
    var a02 = ata[2]
    var a11 = ata[3] + w
    var a12 = ata[4]
    var a22 = ata[5] + w
    var bx = Float64(atb.x) + w * Float64(mass.x)
    var by = Float64(atb.y) + w * Float64(mass.y)
    var bz = Float64(atb.z) + w * Float64(mass.z)
    var c00 = a11 * a22 - a12 * a12
    var c01 = a02 * a12 - a01 * a22
    var c02 = a01 * a12 - a02 * a11
    var det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) < 1e-30:
        return mass
    var c11 = a00 * a22 - a02 * a02
    var c12 = a01 * a02 - a00 * a12
    var c22 = a00 * a11 - a01 * a01
    var x = (c00 * bx + c01 * by + c02 * bz) / det
    var y = (c01 * bx + c11 * by + c12 * bz) / det
    var z = (c02 * bx + c12 * by + c22 * bz) / det
    return Vec3(Float32(x), Float32(y), Float32(z))


def _dc_vertex[F: ScalarField](f: F, i: Int, j: Int, k: Int, level: Float32, tab: _CellTables, reg: Float64) -> Tuple[Bool, Vec3]:
    var ata = List[Float64](length=6, fill=0.0)
    var atb = Vec3(0, 0, 0)
    var mass = Vec3(0, 0, 0)
    var count = 0
    var cv = List[Float32](length=8, fill=0.0)
    for c in range(8):
        var o = _corner(c)
        cv[c] = f.value(i + o[0], j + o[1], k + o[2])
    for e in range(12):
        var a = tab.e_a[e]
        var b = tab.e_b[e]
        if (cv[a] < level) == (cv[b] < level):
            continue
        var t = (level - cv[a]) / (cv[b] - cv[a])
        var oa = _corner(a)
        var ob = _corner(b)
        var pa = f.point(i + oa[0], j + oa[1], k + oa[2])
        var pb = f.point(i + ob[0], j + ob[1], k + ob[2])
        var p = pa + (pb - pa) * t
        var ga = _gradient(f, i + oa[0], j + oa[1], k + oa[2])
        var gb = _gradient(f, i + ob[0], j + ob[1], k + ob[2])
        var n = unit(ga + (gb - ga) * t, Vec3(0, 0, 0))
        var nx = Float64(n.x)
        var ny = Float64(n.y)
        var nz = Float64(n.z)
        ata[0] += nx * nx; ata[1] += nx * ny; ata[2] += nx * nz
        ata[3] += ny * ny; ata[4] += ny * nz; ata[5] += nz * nz
        var d = n.dot(p)
        atb = atb + n * d
        mass = mass + p
        count += 1
    if count == 0:
        return (False, Vec3(0, 0, 0))
    mass = mass * (1.0 / Float32(count))
    var x = _solve_qef(ata, atb, mass, count, reg)
    # clamp into the cell (slightly padded); fall back to the mass point if the QEF ran away
    var lo = f.point(i, j, k)
    var hi = f.point(i + 1, j + 1, k + 1)
    var pad = (hi.x - lo.x) * 0.05
    if x.x < lo.x - pad or x.y < lo.y - pad or x.z < lo.z - pad or x.x > hi.x + pad or x.y > hi.y + pad or x.z > hi.z + pad:
        x = Vec3(max(lo.x, min(hi.x, x.x)), max(lo.y, min(hi.y, x.y)), max(lo.z, min(hi.z, x.z)))
    return (True, x)


def _dc_run[F: ScalarField](f: F, cells: List[Int], level: Float32, inside_negative: Bool, reg: Float64) -> NativeMesh:
    var tab = _CellTables()
    var out = NativeMesh()
    var cell_v = EdgeMap(len(cells))
    for c in range(len(cells) // 3):
        var i = cells[c * 3]
        var j = cells[c * 3 + 1]
        var k = cells[c * 3 + 2]
        var r = _dc_vertex(f, i, j, k, level, tab, reg)
        if r[0]:
            cell_v.set(_gkey(i, j, k, 0), out.vertex_count())
            out.positions.append(r[1].x); out.positions.append(r[1].y); out.positions.append(r[1].z)
    # one quad per sign-changing grid edge, between the four cells around it
    for c in range(len(cells) // 3):
        var i = cells[c * 3]
        var j = cells[c * 3 + 1]
        var k = cells[c * 3 + 2]
        var v0 = f.value(i, j, k)
        for axis in range(3):
            var di = 1 if axis == 0 else 0
            var dj = 1 if axis == 1 else 0
            var dk = 1 if axis == 2 else 0
            var v1 = f.value(i + di, j + dj, k + dk)
            var in0 = (v0 < level)
            var in1 = (v1 < level)
            if in0 == in1:
                continue
            # the 4 cells sharing edge (i,j,k)->(+axis): offsets in the two other axes
            var q = List[Int](length=4, fill=-1)
            var ok = True
            for s in range(4):
                var u = 1 if (s == 1 or s == 2) else 0
                var w = 1 if s >= 2 else 0
                var ci = i
                var cj = j
                var ck = k
                if axis == 0:
                    cj -= u; ck -= w
                elif axis == 1:
                    ck -= u; ci -= w
                else:
                    ci -= u; cj -= w
                var vid = cell_v.find(_gkey(ci, cj, ck, 0))
                if vid < 0:
                    ok = False
                    break
                q[s] = vid
            if not ok:
                continue
            # orientation: normal along +axis when the solid is on the low side of the edge
            var solid_low = in0 if inside_negative else in1
            var a = q[0]
            var b = q[1]
            var cc = q[2]
            var d = q[3]
            var pa = Vec3(out.positions[a * 3], out.positions[a * 3 + 1], out.positions[a * 3 + 2])
            var pb = Vec3(out.positions[b * 3], out.positions[b * 3 + 1], out.positions[b * 3 + 2])
            var pc = Vec3(out.positions[cc * 3], out.positions[cc * 3 + 1], out.positions[cc * 3 + 2])
            var pd = Vec3(out.positions[d * 3], out.positions[d * 3 + 1], out.positions[d * 3 + 2])
            var split_ac = (pa - pc).length_squared() <= (pb - pd).length_squared()
            if solid_low:
                if split_ac:
                    _tri(out, a, b, cc); _tri(out, a, cc, d)
                else:
                    _tri(out, a, b, d); _tri(out, b, cc, d)
            else:
                if split_ac:
                    _tri(out, a, cc, b); _tri(out, a, d, cc)
                else:
                    _tri(out, a, d, b); _tri(out, b, d, cc)
    recompute_normals(out, False)
    return out^


@always_inline
def _tri(mut m: NativeMesh, a: Int, b: Int, c: Int):
    m.indices.append(a)
    m.indices.append(b)
    m.indices.append(c)


def dual_contouring(g: SdfGrid, level: Float32 = 0.0, inside_negative: Bool = True, regularization: Float64 = 0.02) -> NativeMesh:
    var cells = List[Int](capacity=(g.nx - 1) * (g.ny - 1) * (g.nz - 1) * 3)
    for k in range(g.nz - 1):
        for j in range(g.ny - 1):
            for i in range(g.nx - 1):
                cells.append(i); cells.append(j); cells.append(k)
    if inside_negative:
        return _dc_run(g, cells, level, True, regularization)
    var neg = g.copy()
    for i in range(len(neg.values)):
        neg.values[i] = -neg.values[i]
    return _dc_run(neg, cells, -level, True, regularization)


def _dc_sparse_brick_lookup(
    b: Int,
    lx: Int,
    ly: Int,
    lz: Int,
    brick_neighbors: List[Int],
) -> Int:
    """7-way negative-neighbor brick lookup matching `sdf_gpu._lookup_dc_cell_slot`."""
    var nx = lx
    var ny = ly
    var nz = lz
    var nb = b
    var ox = 1 if lx < 0 else 0
    var oy = 1 if ly < 0 else 0
    var oz = 1 if lz < 0 else 0
    var mask = ox | (oy << 1) | (oz << 2)
    if mask != 0:
        var nslot: Int
        if mask == 1:
            nslot = 0
        elif mask == 2:
            nslot = 1
        elif mask == 4:
            nslot = 2
        elif mask == 3:
            nslot = 3
        elif mask == 5:
            nslot = 4
        elif mask == 6:
            nslot = 5
        else:
            nslot = 6
        nb = brick_neighbors[b * 7 + nslot]
        if nb < 0:
            return -1
        if ox != 0:
            nx = BRICK - 1
        if oy != 0:
            ny = BRICK - 1
        if oz != 0:
            nz = BRICK - 1
    return nb * BRICK3 + (nz * BRICK + ny) * BRICK + nx


def dual_contouring_sparse(s: SparseSdfGrid, level: Float32 = 0.0, regularization: Float64 = 0.02) -> NativeMesh:
    """Sparse-brick Dual Contouring using the unified `8x8x8` brick + 7-way neighbor table topology
    matching `flint.procedural.sdf_gpu.GpuSdfVolume`."""
    var nb = s.brick_count()
    if nb <= 0:
        return NativeMesh()

    # Build expanded brick list including -1 border bricks adjacent to allocated bricks (for boundary crossings)
    var brick_map = EdgeMap(nb * 4 + 16)
    var bx_list = List[Int]()
    var by_list = List[Int]()
    var bz_list = List[Int]()
    for b in range(nb):
        var bx = s.brick_coords[b * 3]
        var by = s.brick_coords[b * 3 + 1]
        var bz = s.brick_coords[b * 3 + 2]
        for dz in range(-1, 1):
            for dy in range(-1, 1):
                for dx in range(-1, 1):
                    var cx = bx + dx
                    var cy = by + dy
                    var cz = bz + dz
                    var key = _brick_key(cx, cy, cz)
                    if brick_map.find(key) < 0:
                        var slot = len(bx_list)
                        brick_map.set(key, slot)
                        bx_list.append(cx)
                        by_list.append(cy)
                        bz_list.append(cz)

    var total_bricks = len(bx_list)
    var brick_neighbors = List[Int](length=total_bricks * 7, fill=-1)
    var offs = [
        (-1, 0, 0), (0, -1, 0), (0, 0, -1),
        (-1, -1, 0), (-1, 0, -1), (0, -1, -1), (-1, -1, -1),
    ]
    for b in range(total_bricks):
        var bx = bx_list[b]
        var by = by_list[b]
        var bz = bz_list[b]
        for k in range(7):
            brick_neighbors[b * 7 + k] = brick_map.find(_brick_key(bx + offs[k][0], by + offs[k][1], bz + offs[k][2]))

    var tab = _CellTables()
    var out = NativeMesh()
    var cell_vid = List[Int](length=total_bricks * BRICK3, fill=-1)

    for b in range(total_bricks):
        var bx0 = bx_list[b] * BRICK
        var by0 = by_list[b] * BRICK
        var bz0 = bz_list[b] * BRICK
        var cbase = b * BRICK3
        for lz in range(BRICK):
            for ly in range(BRICK):
                for lx in range(BRICK):
                    var r = _dc_vertex(s, bx0 + lx, by0 + ly, bz0 + lz, level, tab, regularization)
                    if r[0]:
                        cell_vid[cbase + (lz * BRICK + ly) * BRICK + lx] = out.vertex_count()
                        out.positions.append(r[1].x)
                        out.positions.append(r[1].y)
                        out.positions.append(r[1].z)

    for b in range(total_bricks):
        var bx0 = bx_list[b] * BRICK
        var by0 = by_list[b] * BRICK
        var bz0 = bz_list[b] * BRICK
        for lz in range(BRICK):
            for ly in range(BRICK):
                for lx in range(BRICK):
                    var gi = bx0 + lx
                    var gj = by0 + ly
                    var gk = bz0 + lz
                    var v0 = s.value(gi, gj, gk)
                    var in0 = v0 < level
                    for axis in range(3):
                        var di = 1 if axis == 0 else 0
                        var dj = 1 if axis == 1 else 0
                        var dk = 1 if axis == 2 else 0
                        var in1 = s.value(gi + di, gj + dj, gk + dk) < level
                        if in0 == in1:
                            continue
                        var s0: Int
                        var s1: Int
                        var s2: Int
                        var s3: Int
                        if axis == 0:
                            s0 = _dc_sparse_brick_lookup(b, lx, ly, lz, brick_neighbors)
                            s1 = _dc_sparse_brick_lookup(b, lx, ly - 1, lz, brick_neighbors)
                            s2 = _dc_sparse_brick_lookup(b, lx, ly - 1, lz - 1, brick_neighbors)
                            s3 = _dc_sparse_brick_lookup(b, lx, ly, lz - 1, brick_neighbors)
                        elif axis == 1:
                            s0 = _dc_sparse_brick_lookup(b, lx, ly, lz, brick_neighbors)
                            s1 = _dc_sparse_brick_lookup(b, lx, ly, lz - 1, brick_neighbors)
                            s2 = _dc_sparse_brick_lookup(b, lx - 1, ly, lz - 1, brick_neighbors)
                            s3 = _dc_sparse_brick_lookup(b, lx - 1, ly, lz, brick_neighbors)
                        else:
                            s0 = _dc_sparse_brick_lookup(b, lx, ly, lz, brick_neighbors)
                            s1 = _dc_sparse_brick_lookup(b, lx - 1, ly, lz, brick_neighbors)
                            s2 = _dc_sparse_brick_lookup(b, lx - 1, ly - 1, lz, brick_neighbors)
                            s3 = _dc_sparse_brick_lookup(b, lx, ly - 1, lz, brick_neighbors)
                        if s0 < 0 or s1 < 0 or s2 < 0 or s3 < 0:
                            continue
                        var a = cell_vid[s0]
                        var bb = cell_vid[s1]
                        var cc = cell_vid[s2]
                        var d = cell_vid[s3]
                        if a < 0 or bb < 0 or cc < 0 or d < 0:
                            continue
                        var pa = Vec3(out.positions[a * 3], out.positions[a * 3 + 1], out.positions[a * 3 + 2])
                        var pb = Vec3(out.positions[bb * 3], out.positions[bb * 3 + 1], out.positions[bb * 3 + 2])
                        var pc = Vec3(out.positions[cc * 3], out.positions[cc * 3 + 1], out.positions[cc * 3 + 2])
                        var pd = Vec3(out.positions[d * 3], out.positions[d * 3 + 1], out.positions[d * 3 + 2])
                        var split_ac = (pa - pc).length_squared() <= (pb - pd).length_squared()
                        if in0:
                            if split_ac:
                                _tri(out, a, bb, cc); _tri(out, a, cc, d)
                            else:
                                _tri(out, a, bb, d); _tri(out, bb, cc, d)
                        else:
                            if split_ac:
                                _tri(out, a, cc, bb); _tri(out, a, d, cc)
                            else:
                                _tri(out, a, d, bb); _tri(out, bb, d, cc)
    recompute_normals(out, False)
    return out^


def _closest_point_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Tuple[Vec3, Int]:
    """Ericson closest point on triangle `(a,b,c)` plus Voronoi region code (`0=face, 1..3=vert, 4..6=edge`)."""
    var ab = b - a
    var ac = c - a
    var ap = p - a
    var d1 = ab.dot(ap)
    var d2 = ac.dot(ap)
    if d1 <= Float32(0.0) and d2 <= Float32(0.0):
        return (a, 1)
    var bp = p - b
    var d3 = ab.dot(bp)
    var d4 = ac.dot(bp)
    if d3 >= Float32(0.0) and d4 <= d3:
        return (b, 2)
    var vc = d1 * d4 - d3 * d2
    if vc <= Float32(0.0) and d1 >= Float32(0.0) and d3 <= Float32(0.0):
        var v = d1 / max(Float32(1e-12), d1 - d3)
        return (a + ab * v, 4)
    var cp = p - c
    var d5 = ab.dot(cp)
    var d6 = ac.dot(cp)
    if d6 >= Float32(0.0) and d5 <= d6:
        return (c, 3)
    var vb = d5 * d2 - d1 * d6
    if vb <= Float32(0.0) and d2 >= Float32(0.0) and d6 <= Float32(0.0):
        var w = d2 / max(Float32(1e-12), d2 - d6)
        return (a + ac * w, 6)
    var va = d3 * d6 - d5 * d4
    if va <= Float32(0.0) and (d4 - d3) >= Float32(0.0) and (d5 - d6) >= Float32(0.0):
        var w = (d4 - d3) / max(Float32(1e-12), (d4 - d3) + (d5 - d6))
        return (b + (c - b) * w, 5)
    var denom = Float32(1.0) / max(Float32(1e-12), va + vb + vc)
    var v = vb * denom
    var w = vc * denom
    return (a + ab * v + ac * w, 0)


@always_inline
def _mesh_vpos(mesh: NativeMesh, idx: Int) -> Vec3:
    var k = idx * 3
    return Vec3(mesh.positions[k], mesh.positions[k + 1], mesh.positions[k + 2])


@fieldwise_init
struct _TriBvhNode(Copyable, ImplicitlyCopyable, Movable):
    var bmin: Vec3
    var bmax: Vec3
    var left: Int
    var right: Int
    var start: Int
    var count: Int


@always_inline
def _point_aabb_dist2(p: Vec3, bmin: Vec3, bmax: Vec3) -> Float32:
    var dx = max(Float32(0.0), max(bmin.x - p.x, p.x - bmax.x))
    var dy = max(Float32(0.0), max(bmin.y - p.y, p.y - bmax.y))
    var dz = max(Float32(0.0), max(bmin.z - p.z, p.z - bmax.z))
    return dx * dx + dy * dy + dz * dz


def _build_tri_bvh(
    tri_min: List[Vec3],
    tri_max: List[Vec3],
    tri_cen: List[Vec3],
    mut order: List[Int],
    mut nodes: List[_TriBvhNode],
    start: Int,
    count: Int,
) -> Int:
    var bmin = tri_min[order[start]]
    var bmax = tri_max[order[start]]
    var cmin = tri_cen[order[start]]
    var cmax = cmin
    for k in range(1, count):
        var t = order[start + k]
        var tmn = tri_min[t]
        var tmx = tri_max[t]
        var tc = tri_cen[t]
        bmin = Vec3(min(bmin.x, tmn.x), min(bmin.y, tmn.y), min(bmin.z, tmn.z))
        bmax = Vec3(max(bmax.x, tmx.x), max(bmax.y, tmx.y), max(bmax.z, tmx.z))
        cmin = Vec3(min(cmin.x, tc.x), min(cmin.y, tc.y), min(cmin.z, tc.z))
        cmax = Vec3(max(cmax.x, tc.x), max(cmax.y, tc.y), max(cmax.z, tc.z))

    var node_idx = len(nodes)
    nodes.append(_TriBvhNode(bmin, bmax, -1, -1, start, count))
    if count <= 4:
        return node_idx

    var ext = cmax - cmin
    var axis = 0
    if ext.y > ext.x and ext.y >= ext.z:
        axis = 1
    elif ext.z > ext.x and ext.z >= ext.y:
        axis = 2
    var mid_val = (cmin.x + cmax.x) * Float32(0.5)
    if axis == 1:
        mid_val = (cmin.y + cmax.y) * Float32(0.5)
    elif axis == 2:
        mid_val = (cmin.z + cmax.z) * Float32(0.5)

    var lo = start
    var hi = start + count - 1
    while lo <= hi:
        var tc = tri_cen[order[lo]]
        var v = tc.x if axis == 0 else (tc.y if axis == 1 else tc.z)
        if v < mid_val:
            lo += 1
        else:
            var tmp = order[lo]
            order[lo] = order[hi]
            order[hi] = tmp
            hi -= 1
    var left_cnt = lo - start
    if left_cnt <= 0 or left_cnt >= count:
        left_cnt = count // 2

    var left_idx = _build_tri_bvh(tri_min, tri_max, tri_cen, order, nodes, start, left_cnt)
    var right_idx = _build_tri_bvh(tri_min, tri_max, tri_cen, order, nodes, start + left_cnt, count - left_cnt)
    nodes[node_idx].left = left_idx
    nodes[node_idx].right = right_idx
    nodes[node_idx].count = 0
    return node_idx


def voxelize_mesh_to_sparse_sdf(
    mesh: NativeMesh,
    spacing: Float32 = 0.05,
    band_voxels: Int = 3,
) -> SparseSdfGrid:
    """BVH-accelerated narrow-band exact signed-distance voxelizer from any closed `NativeMesh` into `SparseSdfGrid`.
    Uses a binary AABB BVH with branch-and-bound distance pruning and angle-weighted vertex/face
    pseudo-normals (`Baerentzen & Aanaes 2005`) for exact O(log T) sign & distance queries."""
    var sp = max(Float32(1e-4), spacing)
    var band = max(2, band_voxels)
    var band_m = Float32(band) * sp
    var band_m2 = band_m * band_m
    var n_verts = len(mesh.positions) // 3
    var n_tris = len(mesh.indices) // 3
    if n_verts == 0 or n_tris == 0:
        return SparseSdfGrid(Vec3(), sp, band_m * Float32(2.0))

    var bmin = _mesh_vpos(mesh, 0)
    var bmax = _mesh_vpos(mesh, 0)
    for i in range(1, n_verts):
        var p = _mesh_vpos(mesh, i)
        bmin = Vec3(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
        bmax = Vec3(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
    var origin = bmin - Vec3(band_m + sp, band_m + sp, band_m + sp)

    # Precompute face normals, angle-weighted vertex pseudo-normals, and triangle AABBs for BVH
    var v_norm = List[Vec3](length=n_verts, fill=Vec3())
    var f_norm = List[Vec3](capacity=n_tris)
    var tri_a = List[Vec3](capacity=n_tris)
    var tri_b = List[Vec3](capacity=n_tris)
    var tri_c = List[Vec3](capacity=n_tris)
    var tri_ia = List[Int](capacity=n_tris)
    var tri_ib = List[Int](capacity=n_tris)
    var tri_ic = List[Int](capacity=n_tris)
    var tri_min = List[Vec3](capacity=n_tris)
    var tri_max = List[Vec3](capacity=n_tris)
    var tri_cen = List[Vec3](capacity=n_tris)

    for t in range(n_tris):
        var ia = mesh.indices[t * 3]
        var ib = mesh.indices[t * 3 + 1]
        var ic = mesh.indices[t * 3 + 2]
        if ia < 0 or ib < 0 or ic < 0 or ia >= n_verts or ib >= n_verts or ic >= n_verts:
            continue
        var a = _mesh_vpos(mesh, ia)
        var b = _mesh_vpos(mesh, ib)
        var c = _mesh_vpos(mesh, ic)
        var fn_vec = unit((b - a).cross(c - a))
        f_norm.append(fn_vec)
        tri_a.append(a); tri_b.append(b); tri_c.append(c)
        tri_ia.append(ia); tri_ib.append(ib); tri_ic.append(ic)
        var tmn = Vec3(min(a.x, min(b.x, c.x)), min(a.y, min(b.y, c.y)), min(a.z, min(b.z, c.z)))
        var tmx = Vec3(max(a.x, max(b.x, c.x)), max(a.y, max(b.y, c.y)), max(a.z, max(b.z, c.z)))
        tri_min.append(tmn)
        tri_max.append(tmx)
        tri_cen.append((a + b + c) * Float32(1.0 / 3.0))
        var eab = unit(b - a)
        var eac = unit(c - a)
        var ebc = unit(c - b)
        var wa = Float32(1.0) - max(Float32(-1.0), min(Float32(1.0), eab.dot(eac)))
        var wb = Float32(1.0) - max(Float32(-1.0), min(Float32(1.0), (-eab).dot(ebc)))
        var wc = Float32(1.0) - max(Float32(-1.0), min(Float32(1.0), (-eac).dot(-ebc)))
        v_norm[ia] = v_norm[ia] + fn_vec * max(Float32(0.05), wa)
        v_norm[ib] = v_norm[ib] + fn_vec * max(Float32(0.05), wb)
        v_norm[ic] = v_norm[ic] + fn_vec * max(Float32(0.05), wc)
    for i in range(n_verts):
        v_norm[i] = unit(v_norm[i])

    var valid_tris = len(tri_a)
    var bg = band_m * Float32(2.0)
    var grid = SparseSdfGrid(origin, sp, bg)
    if valid_tris == 0:
        return grid^

    # Build binary AABB BVH over valid triangles
    var order = List[Int](capacity=valid_tris)
    for t in range(valid_tris):
        order.append(t)
    var bvh_nodes = List[_TriBvhNode](capacity=valid_tris * 2)
    var root_node = _build_tri_bvh(tri_min, tri_max, tri_cen, order, bvh_nodes, 0, valid_tris)

    # Discover only bricks whose expanded AABBs touch any triangle narrow band
    var inv_sp = Float32(1.0) / sp
    var active_bricks_map = EdgeMap(valid_tris * 2 + 16)
    var brick_coords = List[Int]()
    for t in range(valid_tris):
        var tmn = tri_min[t]
        var tmx = tri_max[t]
        var bx0 = _floor_div(Int(floor((tmn.x - band_m - origin.x) * inv_sp)), BRICK)
        var by0 = _floor_div(Int(floor((tmn.y - band_m - origin.y) * inv_sp)), BRICK)
        var bz0 = _floor_div(Int(floor((tmn.z - band_m - origin.z) * inv_sp)), BRICK)
        var bx1 = _floor_div(Int(floor((tmx.x + band_m - origin.x) * inv_sp)) + 1, BRICK)
        var by1 = _floor_div(Int(floor((tmx.y + band_m - origin.y) * inv_sp)) + 1, BRICK)
        var bz1 = _floor_div(Int(floor((tmx.z + band_m - origin.z) * inv_sp)) + 1, BRICK)
        for bz in range(bz0, bz1 + 1):
            for by in range(by0, by1 + 1):
                for bx in range(bx0, bx1 + 1):
                    var key = _brick_key(bx, by, bz)
                    if active_bricks_map.find(key) < 0:
                        active_bricks_map.set(key, 1)
                        brick_coords.append(bx)
                        brick_coords.append(by)
                        brick_coords.append(bz)

    # Evaluate each active brick's voxels via branch-and-bound BVH closest-triangle traversal
    var stack = List[Int](capacity=64)
    var n_bricks = len(brick_coords) // 3
    for bi in range(n_bricks):
        var bx0 = brick_coords[bi * 3] * BRICK
        var by0 = brick_coords[bi * 3 + 1] * BRICK
        var bz0 = brick_coords[bi * 3 + 2] * BRICK
        for lk in range(BRICK):
            for lj in range(BRICK):
                for li in range(BRICK):
                    var ix = bx0 + li
                    var iy = by0 + lj
                    var iz = bz0 + lk
                    var wp = grid.point(ix, iy, iz)
                    var best_d2 = band_m2 + Float32(1.0e-6)
                    var best_t = -1
                    var best_cp = Vec3()
                    var best_reg = 0
                    stack.clear()
                    stack.append(root_node)
                    while len(stack) > 0:
                        var ni = stack.pop()
                        ref nd = bvh_nodes[ni]
                        if _point_aabb_dist2(wp, nd.bmin, nd.bmax) >= best_d2:
                            continue
                        if nd.count > 0:
                            for k in range(nd.count):
                                var t = order[nd.start + k]
                                if _point_aabb_dist2(wp, tri_min[t], tri_max[t]) >= best_d2:
                                    continue
                                var cp_reg = _closest_point_on_tri(wp, tri_a[t], tri_b[t], tri_c[t])
                                var diff = wp - cp_reg[0]
                                var d2 = diff.dot(diff)
                                if d2 < best_d2:
                                    best_d2 = d2
                                    best_t = t
                                    best_cp = cp_reg[0]
                                    best_reg = cp_reg[1]
                        else:
                            var dl = _point_aabb_dist2(wp, bvh_nodes[nd.left].bmin, bvh_nodes[nd.left].bmax)
                            var dr = _point_aabb_dist2(wp, bvh_nodes[nd.right].bmin, bvh_nodes[nd.right].bmax)
                            if dl < dr:
                                if dr < best_d2:
                                    stack.append(nd.right)
                                if dl < best_d2:
                                    stack.append(nd.left)
                            else:
                                if dl < best_d2:
                                    stack.append(nd.left)
                                if dr < best_d2:
                                    stack.append(nd.right)
                    if best_t >= 0 and best_d2 <= band_m2:
                        var diff = wp - best_cp
                        var dist = sqrt(best_d2)
                        var pnorm = f_norm[best_t]
                        var na = v_norm[tri_ia[best_t]]
                        var nb = v_norm[tri_ib[best_t]]
                        var nc = v_norm[tri_ic[best_t]]
                        if best_reg == 1:
                            pnorm = na
                        elif best_reg == 2:
                            pnorm = nb
                        elif best_reg == 3:
                            pnorm = nc
                        elif best_reg == 4:
                            pnorm = unit(na + nb)
                        elif best_reg == 5:
                            pnorm = unit(nb + nc)
                        elif best_reg == 6:
                            pnorm = unit(nc + na)
                        var signed_d = -dist if diff.dot(pnorm) < Float32(0.0) else dist
                        grid.set(ix, iy, iz, signed_d)
    return grid^


def voxelize_subd_to_sparse_sdf(
    cage: SubdCage,
    subd_levels: Int = 2,
    spacing: Float32 = 0.05,
    band_voxels: Int = 3,
) -> SparseSdfGrid:
    """Subdivides a Catmull-Clark `SubdCage` and voxelizes the resulting limit mesh into `SparseSdfGrid`."""
    var mesh = subdivide_to_mesh(cage, subd_levels)
    return voxelize_mesh_to_sparse_sdf(mesh, spacing, band_voxels)
