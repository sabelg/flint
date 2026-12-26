"""TRELLIS SLatMeshDecoder (swin8, 64^3 latent to 256^3 FlexiCubes features), in Mojo 1.2.

The decoder turns the [N, 8] structured latent on 64^3 voxels into 101 FlexiCubes features
per voxel on the 256^3 grid. It is an input linear plus absolute position embedding,
12 transformer blocks with shifted-window self-attention (8^3 windows, odd blocks shifted
by 4), then two SparseSubdivideBlock3d (GroupNorm32, SiLU, subdivide x2, two 3x3x3
convolutions and a 1x1x1 skip), and a float32 output linear.

Subdivision keeps every child of every parent, so the subdivided rows are never written
out: child row `p * 8 + k` sits at `2 * xyz[p] + (k >> 2, (k >> 1) & 1, k & 1)`, and the
convolutions read their inputs through neighbour tables that point at the parent rows.
"""
from flint.core.detsort import stable_order
from flint.core.jobs import JobPool, default_worker_count
from flint.ml.safetensors import SafeTensorWeights
from flint.ml.tensor import DT_I32, Tensor
from flint.ml.trellis_flow import absolute_position
from flint.ml.trellis_gpu import ACT_GELU, ACT_SILU, Rows, TrellisGpu, half
from flint.ml.vision_ops import weighted_linear

comptime DEC_WIDTH: Int = 768
comptime DEC_HEADS: Int = 12
comptime DEC_DIM: Int = 64
comptime DEC_BLOCKS: Int = 12
comptime DEC_WINDOW: Int = 8
comptime DEC_FEATURES: Int = 101
comptime _EDGE: Int = 64


def window_tables(coords: Tensor, shift: Int) raises -> Tuple[List[Int32], List[Int32], List[Int32]]:
    """Swin partition of [N, 4] coordinates into 8^3 windows after shifting by `shift`.
    Returns the window-sorted row order, its inverse, and each sorted row's [start, end) window."""
    var n = coords.shape[0]
    var top = List[Int](length=3, fill=0)
    for r in range(n):
        for a in range(3):
            top[a] = max(top[a], coords.i[r * 4 + 1 + a] + shift)
    var windows = List[Int](capacity=3)
    for a in range(3):
        windows.append((top[a] + 1 + DEC_WINDOW - 1) // DEC_WINDOW)
    var keys = List[Int](capacity=n)
    for r in range(n):
        var k = 0
        for a in range(3):
            k = k * windows[a] + (coords.i[r * 4 + 1 + a] + shift) // DEC_WINDOW
        keys.append(k)
    var order = stable_order(keys)
    var fwd = List[Int32](capacity=n)
    var bwd = List[Int32](length=n, fill=0)
    for i in range(n):
        fwd.append(Int32(order[i]))
        bwd[order[i]] = Int32(i)
    var seg = List[Int32](length=2 * n, fill=0)
    var start = 0
    for i in range(1, n + 1):
        if i == n or keys[order[i]] != keys[order[start]]:
            for j in range(start, i):
                seg[2 * j] = Int32(start)
                seg[2 * j + 1] = Int32(i)
            start = i
    return (fwd^, bwd^, seg^)


def _lut(coords: Tensor) raises -> List[Int32]:
    var lut = List[Int32](length=_EDGE * _EDGE * _EDGE, fill=-1)
    for r in range(coords.shape[0]):
        var x = coords.i[r * 4 + 1]
        var y = coords.i[r * 4 + 2]
        var z = coords.i[r * 4 + 3]
        if min(x, min(y, z)) < 0 or max(x, max(y, z)) >= _EDGE:
            raise Error("TRELLIS latent coordinates must lie on the 64^3 grid")
        if lut[(x * _EDGE + y) * _EDGE + z] >= 0:
            raise Error("Duplicate TRELLIS latent coordinate")
        lut[(x * _EDGE + y) * _EDGE + z] = Int32(r)
    return lut^


@always_inline
def _row_at(lut: List[Int32], x: Int, y: Int, z: Int, level: Int) -> Int:
    """Row of the voxel at `xyz` on the (64 << level) grid, or -1 when it is not occupied."""
    var edge = _EDGE << level
    if min(x, min(y, z)) < 0 or max(x, max(y, z)) >= edge:
        return -1
    var r = Int(lut[((x >> level) * _EDGE + (y >> level)) * _EDGE + (z >> level)])
    if r < 0:
        return -1
    for l in reversed(range(level)):
        r = r * 8 + (((x >> l) & 1) << 2) + (((y >> l) & 1) << 1) + ((z >> l) & 1)
    return r


def subdivided_xyz(coords: Tensor, level: Int) -> List[Int]:
    """[N * 8^level, 3] coordinates of the subdivided rows, in subdivision order."""
    var xyz = List[Int](capacity=3 * coords.shape[0])
    for r in range(coords.shape[0]):
        for a in range(3):
            xyz.append(coords.i[r * 4 + 1 + a])
    for _ in range(level):
        var next = List[Int](capacity=8 * len(xyz))
        for r in range(len(xyz) // 3):
            for k in range(8):
                next.append(2 * xyz[3 * r] + (k >> 2))
                next.append(2 * xyz[3 * r + 1] + ((k >> 1) & 1))
                next.append(2 * xyz[3 * r + 2] + (k & 1))
        xyz = next^
    return xyz^


def _sub_table(lut: List[Int32], xyz: List[Int], level: Int, source: Int) -> List[Int32]:
    """[rows, 27] neighbours of the level-`level` rows `xyz`, as rows of level `source`."""
    var rows = len(xyz) // 3
    var drop = level - source
    var table = List[Int32](capacity=27 * rows)
    for r in range(rows):
        var x = xyz[3 * r]
        var y = xyz[3 * r + 1]
        var z = xyz[3 * r + 2]
        for tap in range(27):
            var nx = x + tap // 9 - 1
            var ny = y + tap // 3 % 3 - 1
            var nz = z + tap % 3 - 1
            if min(nx, min(ny, nz)) < 0 or max(nx, max(ny, nz)) >= (_EDGE << level):
                table.append(-1)
            else:
                table.append(Int32(_row_at(lut, nx >> drop, ny >> drop, nz >> drop, source)))
    return table^


def _parents(rows: Int) -> List[Int32]:
    var p = List[Int32](capacity=8 * rows)
    for r in range(rows):
        for _ in range(8):
            p.append(Int32(r))
    return p^


struct TrellisMeshDecoder(Movable):
    var weights: SafeTensorWeights
    var pool: JobPool

    def __init__(out self, path: String) raises:
        """`path` is slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors."""
        self.weights = SafeTensorWeights(path, 2 << 30)
        self.pool = JobPool()
        _ = self.pool.start(default_worker_count())

    def torso(mut self, mut gpu: TrellisGpu, slat: Tensor, coords: Tensor) raises -> Rows:
        """Input layer, position embedding and the 12 swin blocks: [N, 768] on the device."""
        var n = coords.shape[0]
        if slat.shape != [n, 8]:
            raise Error("Expected [N, 8] structured latent features")
        var h = weighted_linear(self.weights, self.pool, slat, "input_layer", DEC_WIDTH)
        var pe = absolute_position(coords, DEC_WIDTH, False)
        for i in range(len(h.f)):
            h.f[i] = half(h.f[i] + pe.f[i])
        var x = gpu.upload(h)
        var tables = List[Int]()
        for shift in [0, DEC_WINDOW // 2]:
            var t = window_tables(coords, shift)
            tables.append(gpu.table(t[0]))
            tables.append(gpu.table(t[1]))
            tables.append(gpu.table(t[2]))
        for block in range(DEC_BLOCKS):
            var key = "blocks." + String(block) + "."
            var s = 3 * (block % 2)
            var n1 = gpu.norm(x, 1e-6)
            var qkv = gpu.linear(self.weights, n1, key + "attn.to_qkv", 3 * DEC_WIDTH)
            var sorted = gpu.gather(qkv, tables[s], n)
            var att = gpu.attention(sorted, 0, sorted, DEC_WIDTH, 2 * DEC_WIDTH, DEC_HEADS, DEC_DIM, tables[s + 2])
            var back = gpu.gather(att, tables[s + 1], n)
            var so = gpu.linear(self.weights, back, key + "attn.to_out", DEC_WIDTH)
            gpu.add(x, so)
            var n2 = gpu.norm(x, 1e-6)
            var up = gpu.linear(self.weights, n2, key + "mlp.mlp.0", 4 * DEC_WIDTH)
            gpu.activate(up, ACT_GELU)
            var down = gpu.linear(self.weights, up, key + "mlp.mlp.2", DEC_WIDTH)
            gpu.add(x, down)
            gpu.flush()
            _ = n1.count() + qkv.count() + sorted.count() + att.count() + back.count() + so.count()
            _ = n2.count() + up.count() + down.count()
        return x^

    def _subdivide(
        mut self, mut gpu: TrellisGpu, x: Rows, key: String, co: Int, first: Int, second: Int, parents: Int
    ) raises -> Rows:
        """SparseSubdivideBlock3d: `first` maps child rows to parent rows, `second` child to child."""
        var rows = 8 * x.rows
        var a = gpu.group_norm(
            x,
            32,
            1e-5,
            gpu.vector(self.weights, key + "act_layers.0.weight", [x.cols]),
            gpu.vector(self.weights, key + "act_layers.0.bias", [x.cols]),
            ACT_SILU,
        )
        var c1 = gpu.conv(self.weights, a, key + "out_layers.0.conv", co, first, rows)
        var g = gpu.group_norm(
            c1,
            32,
            1e-5,
            gpu.vector(self.weights, key + "out_layers.1.weight", [co]),
            gpu.vector(self.weights, key + "out_layers.1.bias", [co]),
            ACT_SILU,
        )
        var h = gpu.conv(self.weights, g, key + "out_layers.3.conv", co, second)
        var skip = gpu.linear(self.weights, x, key + "skip_connection.conv", co, pointwise=True)
        var wide = gpu.gather(skip, parents, rows)
        gpu.add(h, wide)
        gpu.flush()
        _ = a.count() + c1.count() + g.count() + skip.count() + wide.count()
        return h^

    def decode(mut self, mut gpu: TrellisGpu, slat: Tensor, coords: Tensor) raises -> Tensor:
        """[N * 64, 101] FlexiCubes features of the 256^3 rows (see `subdivided_xyz(coords, 2)`)."""
        if coords.dtype != DT_I32 or coords.rank() != 2 or coords.shape[1] != 4 or coords.shape[0] < 1:
            raise Error("Expected [N,4] int32 voxel coordinates")
        var n = coords.shape[0]
        var mark = len(gpu.tables)
        var x = self.torso(gpu, slat, coords)
        var lut = _lut(coords)
        var xyz1 = subdivided_xyz(coords, 1)
        var xyz2 = subdivided_xyz(coords, 2)
        var first0 = gpu.table(_sub_table(lut, xyz1, 1, 0))
        var second0 = gpu.table(_sub_table(lut, xyz1, 1, 1))
        var parents0 = gpu.table(_parents(n))
        var h1 = self._subdivide(gpu, x, "upsample.0.", DEC_WIDTH // 4, first0, second0, parents0)
        var first1 = gpu.table(_sub_table(lut, xyz2, 2, 1))
        var second1 = gpu.table(_sub_table(lut, xyz2, 2, 2))
        var parents1 = gpu.table(_parents(8 * n))
        var h2 = self._subdivide(gpu, h1, "upsample.1.", DEC_WIDTH // 8, first1, second1, parents1)
        var out = gpu.dense32(
            h2,
            gpu.vector(self.weights, "out_layer.weight", [DEC_FEATURES, DEC_WIDTH // 8]),
            gpu.vector(self.weights, "out_layer.bias", [DEC_FEATURES]),
            DEC_FEATURES,
        )
        var feats = gpu.download(out)
        gpu.release_tables(mark)
        _ = x.count() + h1.count() + h2.count()
        return feats^
