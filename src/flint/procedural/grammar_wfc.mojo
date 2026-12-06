"""Seeded Wave Function Collapse & Split-Grammar Architectural Settlement Generator (`flint.procedural.grammar_wfc`).

Pure-Mojo 1.2 deterministic architecture & settlement solver compatible with `arch_kit.mojo`,
`layout_solver.mojo`, `biome_scatter.mojo`, and `weathering.mojo`:
  - `WfcTileDef` & `WfcTileSet`: 6-face socket adjacency rules (`+X/-X/+Y/-Y/+Z/-Z`),
    automatic 90-degree Y rotational symmetry expansion, vertical load-bearing constraints,
    and ready-to-use settlement/district presets.
  - `WfcGrid3D`: Shannon-entropy minimum-remaining-values selection, AC-3 arc propagation,
    full state-stack backtracking on contradictions, adjacency verification, and BFS
    walkable-network connectivity validation.
  - `ScopeBox` & `SplitGrammarBuilding`: CGA-style architectural split grammar (`split_y`,
    `repeat_x`, pitched/flat roof, terrain-conforming foundation plinth, and `arch_kit`
    facade/arcade/rooftop details) emitting merged `NativeMesh`, weathering splats,
    `BiomeExclusionZone`s, and `LayoutEntityProxy` records.
"""
from std.collections import List
from std.math import abs, isfinite, log, max, min, sqrt
from flint.core.math import Quat, Vec3
from flint.core.detmath import det_cos, det_sin
from flint.core.rng import DetRng
from flint.assets.model import NativeMesh
from flint.procedural.shapes import box, merge, recompute_normals
from flint.procedural.arch_kit import (
    build_colonnade_arcade_bay,
    build_facade_mullion_spandrel_grid,
    build_rooftop_hvac_chiller,
)
from flint.procedural.biome_scatter import BiomeExclusionZone
from flint.procedural.layout_solver import LayoutEntityProxy
from flint.procedural.terrain_graph import TerrainField
from flint.procedural.weathering import WeatheringConfig, analyze_mesh_weathering

# 6-face indices: +X, -X, +Y, -Y, +Z, -Z
comptime FACE_POS_X: Int = 0
comptime FACE_NEG_X: Int = 1
comptime FACE_POS_Y: Int = 2
comptime FACE_NEG_Y: Int = 3
comptime FACE_POS_Z: Int = 4
comptime FACE_NEG_Z: Int = 5

# Standard architectural sockets
comptime SOCK_AIR: Int = 0
comptime SOCK_GROUND: Int = 1
comptime SOCK_STREET: Int = 2
comptime SOCK_PLAZA: Int = 3
comptime SOCK_WALL: Int = 4
comptime SOCK_ROOF_BASE: Int = 5
comptime SOCK_DOOR: Int = 6

# Architectural tile roles
comptime WFC_ROLE_EMPTY: Int = 0
comptime WFC_ROLE_STREET: Int = 1
comptime WFC_ROLE_PLAZA: Int = 2
comptime WFC_ROLE_HOUSE: Int = 3
comptime WFC_ROLE_ARCADE: Int = 4
comptime WFC_ROLE_TOWER: Int = 5
comptime WFC_ROLE_ROOF: Int = 6


@always_inline
def opposite_face(face: Int) -> Int:
    if face == FACE_POS_X:
        return FACE_NEG_X
    if face == FACE_NEG_X:
        return FACE_POS_X
    if face == FACE_POS_Y:
        return FACE_NEG_Y
    if face == FACE_NEG_Y:
        return FACE_POS_Y
    if face == FACE_POS_Z:
        return FACE_NEG_Z
    return FACE_POS_Z


@always_inline
def _popcount64(v_in: UInt64) -> Int:
    var v = v_in
    var c = 0
    while v != UInt64(0):
        v &= v - UInt64(1)
        c += 1
    return c


@always_inline
def _yaw_quat(yaw_rad: Float32) -> Quat:
    var half = yaw_rad * Float32(0.5)
    return Quat(Float32(0.0), det_sin(half), Float32(0.0), det_cos(half))


def _transform_mesh(mut mesh: NativeMesh, pos: Vec3, yaw_rad: Float32, scale: Vec3 = Vec3(1.0, 1.0, 1.0)):
    var cy = det_cos(yaw_rad)
    var sy = det_sin(yaw_rad)
    var n = mesh.vertex_count()
    for i in range(n):
        var px = mesh.positions[i * 3 + 0] * scale.x
        var py = mesh.positions[i * 3 + 1] * scale.y
        var pz = mesh.positions[i * 3 + 2] * scale.z
        mesh.positions[i * 3 + 0] = px * cy + pz * sy + pos.x
        mesh.positions[i * 3 + 1] = py + pos.y
        mesh.positions[i * 3 + 2] = -px * sy + pz * cy + pos.z
        if len(mesh.normals) >= (i + 1) * 3:
            var nx = mesh.normals[i * 3 + 0]
            var ny = mesh.normals[i * 3 + 1]
            var nz = mesh.normals[i * 3 + 2]
            mesh.normals[i * 3 + 0] = nx * cy + nz * sy
            mesh.normals[i * 3 + 1] = ny
            mesh.normals[i * 3 + 2] = -nx * sy + nz * cy
    mesh.ensure_bounds()


# ---------------------------------------------------------------------------
# 1. Seeded 3D Wave Function Collapse (WFC) with Backtracking
# ---------------------------------------------------------------------------


@fieldwise_init
struct WfcTileDef(Copyable, Movable):
    """Oriented tile prototype with 6-face socket IDs and structural rules."""
    var tile_id: Int
    var name: String
    var sockets: Array[Int, 6]
    var weight: Float32
    var walkable: Bool
    var requires_support: Bool
    var rot_y_steps: Int
    var role: Int

    @staticmethod
    def make(
        tile_id: Int,
        name: String,
        pos_x: Int,
        neg_x: Int,
        pos_y: Int,
        neg_y: Int,
        pos_z: Int,
        neg_z: Int,
        weight: Float32 = 1.0,
        walkable: Bool = False,
        requires_support: Bool = False,
        rot_y_steps: Int = 0,
        role: Int = WFC_ROLE_EMPTY,
    ) -> Self:
        var s = Array[Int, 6](fill=0)
        s[0] = pos_x
        s[1] = neg_x
        s[2] = pos_y
        s[3] = neg_y
        s[4] = pos_z
        s[5] = neg_z
        return Self(
            tile_id=tile_id,
            name=name,
            sockets=s^,
            weight=max(Float32(0.01), weight),
            walkable=walkable,
            requires_support=requires_support,
            rot_y_steps=rot_y_steps & 3,
            role=role,
        )

    def rotated_y_90(self, new_id: Int) -> Self:
        """Rotates horizontal sockets 90 degrees CCW around +Y: +X->-Z, -Z->-X, -X->+Z, +Z->+X."""
        var ns = Array[Int, 6](fill=0)
        ns[0] = self.sockets[FACE_POS_Z]  # new +X gets old +Z
        ns[1] = self.sockets[FACE_NEG_Z]  # new -X gets old -Z
        ns[2] = self.sockets[FACE_POS_Y]
        ns[3] = self.sockets[FACE_NEG_Y]
        ns[4] = self.sockets[FACE_NEG_X]  # new +Z gets old -X
        ns[5] = self.sockets[FACE_POS_X]  # new -Z gets old +X
        return Self(
            tile_id=new_id,
            name=self.name,
            sockets=ns^,
            weight=self.weight,
            walkable=self.walkable,
            requires_support=self.requires_support,
            rot_y_steps=(self.rot_y_steps + 1) & 3,
            role=self.role,
        )


struct WfcTileSet(Copyable, Movable):
    """Tile catalog (up to 64 oriented prototypes) with precomputed bitmask compatibility."""
    var tiles: List[WfcTileDef]
    var compat: List[Array[UInt64, 6]]

    def __init__(out self):
        self.tiles = List[WfcTileDef]()
        self.compat = List[Array[UInt64, 6]]()

    def add_tile(mut self, var tile: WfcTileDef, expand_rotations: Bool = False):
        if len(self.tiles) >= 64:
            return
        tile.tile_id = len(self.tiles)
        var base = tile.copy()
        self.tiles.append(tile^)
        if expand_rotations:
            var cur = base.copy()
            for _ in range(3):
                if len(self.tiles) >= 64:
                    break
                var nxt = cur.rotated_y_90(len(self.tiles))
                # Deduplicate identical horizontal socket signatures
                var dup = False
                for existing in range(len(self.tiles)):
                    ref e = self.tiles[existing]
                    if e.role == nxt.role and e.sockets[0] == nxt.sockets[0] and e.sockets[1] == nxt.sockets[1] and e.sockets[2] == nxt.sockets[2] and e.sockets[3] == nxt.sockets[3] and e.sockets[4] == nxt.sockets[4] and e.sockets[5] == nxt.sockets[5]:
                        dup = True
                        break
                if not dup:
                    self.tiles.append(nxt.copy())
                cur = nxt^
        self.rebuild_compatibility()

    def rebuild_compatibility(mut self):
        var n = len(self.tiles)
        self.compat.clear()
        self.compat.reserve(n)
        for i in range(n):
            var masks = Array[UInt64, 6](fill=UInt64(0))
            for f in range(6):
                var opp = opposite_face(f)
                var si = self.tiles[i].sockets[f]
                var m = UInt64(0)
                for j in range(n):
                    if self.tiles[j].sockets[opp] == si:
                        m |= UInt64(1) << UInt64(j)
                masks[f] = m
            self.compat.append(masks^)

    @staticmethod
    def settlement_preset() -> Self:
        """Built-in architectural settlement tileset with plazas, streets, houses, arcades, towers, roofs, and air."""
        var ts = Self()
        # 0: Open Air (upper levels & courtyard sky)
        ts.add_tile(
            WfcTileDef.make(0, "air", SOCK_AIR, SOCK_AIR, SOCK_AIR, SOCK_AIR, SOCK_AIR, SOCK_AIR, 1.5, False, False, 0, WFC_ROLE_EMPTY),
            False,
        )
        # 1: Open Plaza (connects streets & doorways, air above)
        ts.add_tile(
            WfcTileDef.make(1, "plaza", SOCK_STREET, SOCK_STREET, SOCK_AIR, SOCK_GROUND, SOCK_STREET, SOCK_STREET, 2.2, True, False, 0, WFC_ROLE_PLAZA),
            False,
        )
        # 2: Straight Street (east-west, rotatable to north-south)
        ts.add_tile(
            WfcTileDef.make(2, "street_straight", SOCK_STREET, SOCK_STREET, SOCK_AIR, SOCK_GROUND, SOCK_PLAZA, SOCK_PLAZA, 1.8, True, False, 0, WFC_ROLE_STREET),
            True,
        )
        # 3: Street Corner
        ts.add_tile(
            WfcTileDef.make(3, "street_corner", SOCK_STREET, SOCK_PLAZA, SOCK_AIR, SOCK_GROUND, SOCK_STREET, SOCK_PLAZA, 1.4, True, False, 0, WFC_ROLE_STREET),
            True,
        )
        # 4: House ground block (faces street on +Z, walls/plaza sides, roof base above)
        ts.add_tile(
            WfcTileDef.make(4, "house_ground", SOCK_PLAZA, SOCK_PLAZA, SOCK_ROOF_BASE, SOCK_GROUND, SOCK_STREET, SOCK_PLAZA, 2.4, False, True, 0, WFC_ROLE_HOUSE),
            True,
        )
        # 5: Colonnade Arcade (connects plaza & street, supports upper floor/roof)
        ts.add_tile(
            WfcTileDef.make(5, "arcade_ground", SOCK_STREET, SOCK_STREET, SOCK_ROOF_BASE, SOCK_GROUND, SOCK_STREET, SOCK_PLAZA, 1.6, True, True, 0, WFC_ROLE_ARCADE),
            True,
        )
        # 6: Courtyard Lawn / Buffer (plaza sockets all around)
        ts.add_tile(
            WfcTileDef.make(6, "courtyard", SOCK_PLAZA, SOCK_PLAZA, SOCK_AIR, SOCK_GROUND, SOCK_PLAZA, SOCK_PLAZA, 1.3, True, False, 0, WFC_ROLE_PLAZA),
            False,
        )
        # 7: Upper Story / Tower (sits on ROOF_BASE, topped by ROOF_BASE)
        ts.add_tile(
            WfcTileDef.make(7, "upper_story", SOCK_AIR, SOCK_AIR, SOCK_ROOF_BASE, SOCK_ROOF_BASE, SOCK_AIR, SOCK_AIR, 1.1, False, True, 0, WFC_ROLE_TOWER),
            False,
        )
        # 8: Pitched Roof Cap (sits on ROOF_BASE, open air on top & sides)
        ts.add_tile(
            WfcTileDef.make(8, "roof_cap", SOCK_AIR, SOCK_AIR, SOCK_AIR, SOCK_ROOF_BASE, SOCK_AIR, SOCK_AIR, 2.5, False, True, 0, WFC_ROLE_ROOF),
            False,
        )
        return ts^


@fieldwise_init
struct WfcPlacement(Copyable, Movable):
    """World-space placement record emitted by a solved `WfcGrid3D`."""
    var grid_x: Int
    var grid_y: Int
    var grid_z: Int
    var tile_id: Int
    var role: Int
    var name: String
    var position: Vec3
    var yaw_rad: Float32
    var cell_size: Float32
    var walkable: Bool


struct WfcSolveResult(Copyable, Movable):
    """Complete deterministic output of `WfcGrid3D.solve`."""
    var solved: Bool
    var nx: Int
    var ny: Int
    var nz: Int
    var backtracks: Int
    var cells: List[Int]
    var walkable_connected: Bool
    var walkable_count: Int

    def __init__(out self, nx: Int = 0, ny: Int = 0, nz: Int = 0):
        self.solved = False
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.backtracks = 0
        self.cells = List[Int](length=max(0, nx * ny * nz), fill=-1)
        self.walkable_connected = False
        self.walkable_count = 0

    @always_inline
    def at(self, x: Int, y: Int, z: Int) -> Int:
        return self.cells[(y * self.nz + z) * self.nx + x]


struct _WfcSnapshot(Copyable, Movable):
    var domains: List[UInt64]
    var cell_idx: Int
    var tried_tile: Int

    def __init__(out self, domains: List[UInt64], cell_idx: Int, tried_tile: Int):
        self.domains = domains.copy()
        self.cell_idx = cell_idx
        self.tried_tile = tried_tile


struct WfcGrid3D(Copyable, Movable):
    """3D Backtracking Wave Function Collapse solver with AC-3 propagation."""
    var nx: Int
    var ny: Int
    var nz: Int
    var tileset: WfcTileSet
    var domains: List[UInt64]
    var last_result: WfcSolveResult

    def __init__(out self, nx: Int, ny: Int, nz: Int, tileset: WfcTileSet):
        self.nx = max(1, min(64, nx))
        self.ny = max(1, min(16, ny))
        self.nz = max(1, min(64, nz))
        self.tileset = tileset.copy()
        var n_cells = self.nx * self.ny * self.nz
        var n_tiles = min(64, len(self.tileset.tiles))
        var full_mask = UInt64(0)
        for t in range(n_tiles):
            full_mask |= UInt64(1) << UInt64(t)
        self.domains = List[UInt64](length=n_cells, fill=full_mask)
        self.last_result = WfcSolveResult(self.nx, self.ny, self.nz)
        self._apply_vertical_ground_constraints()

    @always_inline
    def _idx(self, x: Int, y: Int, z: Int) -> Int:
        return (y * self.nz + z) * self.nx + x

    def _apply_vertical_ground_constraints(mut self):
        """Ground layer `y == 0` requires `SOCK_GROUND` on `-Y`; upper layers disallow `SOCK_GROUND` on `-Y`."""
        var n_tiles = min(64, len(self.tileset.tiles))
        var ground_mask = UInt64(0)
        var upper_mask = UInt64(0)
        for t in range(n_tiles):
            var bot_sock = self.tileset.tiles[t].sockets[FACE_NEG_Y]
            if bot_sock == SOCK_GROUND:
                ground_mask |= UInt64(1) << UInt64(t)
            else:
                upper_mask |= UInt64(1) << UInt64(t)
        if ground_mask == UInt64(0):
            return
        for z in range(self.nz):
            for x in range(self.nx):
                self.domains[self._idx(x, 0, z)] &= ground_mask
                for y in range(1, self.ny):
                    if upper_mask != UInt64(0):
                        self.domains[self._idx(x, y, z)] &= upper_mask

    def pin_cell_tile(mut self, x: Int, y: Int, z: Int, tile_id: Int) -> Bool:
        if x < 0 or x >= self.nx or y < 0 or y >= self.ny or z < 0 or z >= self.nz:
            return False
        if tile_id < 0 or tile_id >= len(self.tileset.tiles):
            return False
        var idx = self._idx(x, y, z)
        self.domains[idx] = UInt64(1) << UInt64(tile_id)
        return self._propagate_from(idx)

    def _neighbor(self, idx: Int, face: Int) -> Int:
        var layer = self.nx * self.nz
        var y = idx // layer
        var rem = idx % layer
        var z = rem // self.nx
        var x = rem % self.nx
        if face == FACE_POS_X:
            return self._idx(x + 1, y, z) if x + 1 < self.nx else -1
        if face == FACE_NEG_X:
            return self._idx(x - 1, y, z) if x > 0 else -1
        if face == FACE_POS_Y:
            return self._idx(x, y + 1, z) if y + 1 < self.ny else -1
        if face == FACE_NEG_Y:
            return self._idx(x, y - 1, z) if y > 0 else -1
        if face == FACE_POS_Z:
            return self._idx(x, y, z + 1) if z + 1 < self.nz else -1
        return self._idx(x, y, z - 1) if z > 0 else -1

    def _propagate_from(mut self, seed_idx: Int) -> Bool:
        var queue = List[Int]()
        var in_q = List[Bool](length=len(self.domains), fill=False)
        queue.append(seed_idx)
        in_q[seed_idx] = True
        var head = 0
        var n_tiles = min(64, len(self.tileset.tiles))

        while head < len(queue):
            var ci = queue[head]
            head += 1
            in_q[ci] = False
            var dom = self.domains[ci]
            if dom == UInt64(0):
                return False
            for f in range(6):
                var ni = self._neighbor(ci, f)
                if ni < 0:
                    continue
                var allowed = UInt64(0)
                var tmp = dom
                var bit_idx = 0
                while tmp != UInt64(0) and bit_idx < n_tiles:
                    if (tmp & UInt64(1)) != UInt64(0):
                        allowed |= self.tileset.compat[bit_idx][f]
                    tmp >>= UInt64(1)
                    bit_idx += 1
                var old_nd = self.domains[ni]
                var new_nd = old_nd & allowed
                if new_nd == UInt64(0):
                    return False
                if new_nd != old_nd:
                    self.domains[ni] = new_nd
                    if not in_q[ni]:
                        queue.append(ni)
                        in_q[ni] = True
        return True

    def _pick_min_entropy_cell(self, mut rng: DetRng) -> Int:
        var best_idx = -1
        var best_score = Float32(1.0e30)
        var n_tiles = min(64, len(self.tileset.tiles))
        for i in range(len(self.domains)):
            var dom = self.domains[i]
            var cnt = _popcount64(dom)
            if cnt <= 1:
                continue
            var sum_w = Float32(0.0)
            var sum_wlogw = Float32(0.0)
            var tmp = dom
            var t = 0
            while tmp != UInt64(0) and t < n_tiles:
                if (tmp & UInt64(1)) != UInt64(0):
                    var w = self.tileset.tiles[t].weight
                    sum_w += w
                    sum_wlogw += w * log(max(Float32(1.0e-5), w))
                tmp >>= UInt64(1)
                t += 1
            var ent = log(max(Float32(1.0e-5), sum_w)) - sum_wlogw / max(Float32(1.0e-5), sum_w)
            var score = ent + rng.next_f32() * Float32(1.0e-4)
            if score < best_score:
                best_score = score
                best_idx = i
        return best_idx

    def _choose_weighted_tile(self, dom: UInt64, mut rng: DetRng) -> Int:
        var n_tiles = min(64, len(self.tileset.tiles))
        var total_w = Float32(0.0)
        var tmp = dom
        var t = 0
        while tmp != UInt64(0) and t < n_tiles:
            if (tmp & UInt64(1)) != UInt64(0):
                total_w += self.tileset.tiles[t].weight
            tmp >>= UInt64(1)
            t += 1
        var pick = rng.next_f32() * total_w
        var acc = Float32(0.0)
        var last_valid = -1
        tmp = dom
        t = 0
        while tmp != UInt64(0) and t < n_tiles:
            if (tmp & UInt64(1)) != UInt64(0):
                last_valid = t
                acc += self.tileset.tiles[t].weight
                if acc >= pick:
                    return t
            tmp >>= UInt64(1)
            t += 1
        return last_valid

    def solve(mut self, seed: Int = 42, max_backtracks: Int = 512) -> WfcSolveResult:
        """Solves the 3D WFC grid deterministically with full backtracking."""
        var res = WfcSolveResult(self.nx, self.ny, self.nz)
        if len(self.tileset.tiles) == 0:
            return res^
        var rng = DetRng(UInt64(seed if seed != 0 else 1))
        var stack = List[_WfcSnapshot]()

        # Initial global AC-3 pass
        for i in range(len(self.domains)):
            if not self._propagate_from(i):
                self.last_result = res.copy()
                return res^

        var steps = 0
        var max_steps = len(self.domains) * 8 + max_backtracks * 4
        while steps < max_steps:
            steps += 1
            var ci = self._pick_min_entropy_cell(rng)
            if ci < 0:
                # All cells collapsed!
                res.solved = True
                break
            var chosen = self._choose_weighted_tile(self.domains[ci], rng)
            if chosen < 0:
                break
            stack.append(_WfcSnapshot(self.domains, ci, chosen))
            self.domains[ci] = UInt64(1) << UInt64(chosen)
            if not self._propagate_from(ci):
                # Backtrack until a branch with remaining choices succeeds
                var recovered = False
                while len(stack) > 0 and res.backtracks < max_backtracks:
                    res.backtracks += 1
                    var snap = stack.pop()
                    self.domains = snap.domains.copy()
                    var ban_mask = ~(UInt64(1) << UInt64(snap.tried_tile))
                    self.domains[snap.cell_idx] &= ban_mask
                    if self.domains[snap.cell_idx] != UInt64(0) and self._propagate_from(snap.cell_idx):
                        recovered = True
                        break
                if not recovered:
                    self.last_result = res.copy()
                    return res^

        if res.solved:
            for i in range(len(self.domains)):
                var dom = self.domains[i]
                var t = 0
                while t < 64 and ((dom >> UInt64(t)) & UInt64(1)) == UInt64(0):
                    t += 1
                res.cells[i] = t if t < len(self.tileset.tiles) else 0
            var wc = self._check_walkable_connectivity(res)
            res.walkable_connected = wc[0]
            res.walkable_count = wc[1]

        self.last_result = res.copy()
        return res^

    def _check_walkable_connectivity(self, res: WfcSolveResult) -> Tuple[Bool, Int]:
        var n_cells = len(res.cells)
        var walkable_total = 0
        var first_w = -1
        for i in range(n_cells):
            var tid = res.cells[i]
            if tid >= 0 and tid < len(self.tileset.tiles) and self.tileset.tiles[tid].walkable:
                walkable_total += 1
                if first_w < 0:
                    first_w = i
        if walkable_total == 0:
            return (True, 0)
        var visited = List[Bool](length=n_cells, fill=False)
        var q = List[Int]()
        q.append(first_w)
        visited[first_w] = True
        var head = 0
        while head < len(q):
            var cur = q[head]
            head += 1
            for f in range(6):
                var nb = self._neighbor(cur, f)
                if nb >= 0 and not visited[nb]:
                    var ntid = res.cells[nb]
                    if ntid >= 0 and ntid < len(self.tileset.tiles) and self.tileset.tiles[ntid].walkable:
                        visited[nb] = True
                        q.append(nb)
        return (len(q) == walkable_total, walkable_total)

    def verify_adjacency(self, res: WfcSolveResult) -> Bool:
        """Verifies every pair of adjacent collapsed cells satisfies 6-face socket matching."""
        if not res.solved or len(res.cells) != self.nx * self.ny * self.nz:
            return False
        for y in range(self.ny):
            for z in range(self.nz):
                for x in range(self.nx):
                    var ci = self._idx(x, y, z)
                    var ta = res.cells[ci]
                    if ta < 0 or ta >= len(self.tileset.tiles):
                        return False
                    for f in range(6):
                        var ni = self._neighbor(ci, f)
                        if ni < 0:
                            continue
                        var tb = res.cells[ni]
                        if tb < 0 or tb >= len(self.tileset.tiles):
                            return False
                        if self.tileset.tiles[ta].sockets[f] != self.tileset.tiles[tb].sockets[opposite_face(f)]:
                            return False
        return True

    def to_placements(
        self,
        res: WfcSolveResult,
        origin: Vec3 = Vec3(),
        cell_size: Float32 = 6.0,
        story_height: Float32 = 4.0,
    ) -> List[WfcPlacement]:
        var out = List[WfcPlacement]()
        if not res.solved:
            return out^
        var cs = max(Float32(0.5), cell_size)
        var sh = max(Float32(0.5), story_height)
        for y in range(self.ny):
            for z in range(self.nz):
                for x in range(self.nx):
                    var tid = res.at(x, y, z)
                    if tid < 0 or tid >= len(self.tileset.tiles):
                        continue
                    ref td = self.tileset.tiles[tid]
                    if td.role == WFC_ROLE_EMPTY:
                        continue
                    var pos = Vec3(
                        origin.x + (Float32(x) + Float32(0.5)) * cs,
                        origin.y + Float32(y) * sh,
                        origin.z + (Float32(z) + Float32(0.5)) * cs,
                    )
                    var yaw = Float32(td.rot_y_steps) * Float32(1.5707963)
                    out.append(
                        WfcPlacement(x, y, z, tid, td.role, td.name, pos, yaw, cs, td.walkable)
                    )
        return out^

    def to_placements_on_terrain(
        self,
        res: WfcSolveResult,
        terrain: TerrainField,
        origin: Vec3 = Vec3(),
        cell_size: Float32 = 6.0,
        story_height: Float32 = 4.0,
        max_slope: Float32 = 0.72,
    ) -> List[WfcPlacement]:
        """Samples `terrain` elevation & slope per `(x, z)` column, snapping foundations onto
        eroded terrain and skipping river/road-excluded or cliff-slope cells."""
        var out = List[WfcPlacement]()
        if not res.solved:
            return out^
        var cs = max(Float32(0.5), cell_size)
        var sh = max(Float32(0.5), story_height)
        var col_ok = List[Bool](length=self.nx * self.nz, fill=True)
        var col_base_y = List[Float32](length=self.nx * self.nz, fill=origin.y)
        for z in range(self.nz):
            for x in range(self.nx):
                var wx = origin.x + (Float32(x) + Float32(0.5)) * cs
                var wz = origin.z + (Float32(z) + Float32(0.5)) * cs
                var ci = z * self.nx + x
                var excl = terrain.sample_exclusion(wx, wz)
                var slope = terrain.sample_slope(wx, wz)
                if excl > Float32(0.35) or slope > max_slope:
                    col_ok[ci] = False
                col_base_y[ci] = terrain.sample_height(wx, wz)

        for y in range(self.ny):
            for z in range(self.nz):
                for x in range(self.nx):
                    var ci = z * self.nx + x
                    if not col_ok[ci]:
                        continue
                    var tid = res.at(x, y, z)
                    if tid < 0 or tid >= len(self.tileset.tiles):
                        continue
                    ref td = self.tileset.tiles[tid]
                    if td.role == WFC_ROLE_EMPTY:
                        continue
                    var pos = Vec3(
                        origin.x + (Float32(x) + Float32(0.5)) * cs,
                        col_base_y[ci] + Float32(y) * sh,
                        origin.z + (Float32(z) + Float32(0.5)) * cs,
                    )
                    var yaw = Float32(td.rot_y_steps) * Float32(1.5707963)
                    out.append(
                        WfcPlacement(x, y, z, tid, td.role, td.name, pos, yaw, cs, td.walkable)
                    )
        return out^

    def to_exclusion_zones_on_terrain(
        self,
        res: WfcSolveResult,
        terrain: TerrainField,
        origin: Vec3 = Vec3(),
        cell_size: Float32 = 6.0,
        story_height: Float32 = 4.0,
        max_slope: Float32 = 0.72,
    ) -> List[BiomeExclusionZone]:
        """Emits terrain-grounded `BiomeExclusionZone.aabb` volumes for every placed WFC cell."""
        var placements = self.to_placements_on_terrain(res, terrain, origin, cell_size, story_height, max_slope)
        var zones = List[BiomeExclusionZone](capacity=len(placements))
        for i in range(len(placements)):
            ref p = placements[i]
            var half = p.cell_size * Float32(0.5)
            var lo = Vec3(p.position.x - half, p.position.y - Float32(2.0), p.position.z - half)
            var hi = Vec3(p.position.x + half, p.position.y + story_height + Float32(2.0), p.position.z + half)
            zones.append(BiomeExclusionZone.aabb(lo, hi))
        return zones^

    def to_layout_proxies(
        self,
        res: WfcSolveResult,
        origin: Vec3 = Vec3(),
        cell_size: Float32 = 6.0,
        story_height: Float32 = 4.0,
    ) -> List[LayoutEntityProxy]:
        """Emits `LayoutEntityProxy` records compatible with `flint.procedural.layout_solver`."""
        var placements = self.to_placements(res, origin, cell_size, story_height)
        var proxies = List[LayoutEntityProxy](capacity=len(placements))
        for i in range(len(placements)):
            ref p = placements[i]
            var he = Vec3(p.cell_size * Float32(0.45), story_height * Float32(0.5), p.cell_size * Float32(0.45))
            if p.role == WFC_ROLE_STREET or p.role == WFC_ROLE_PLAZA:
                he.y = Float32(0.15)
            var center = Vec3(p.position.x, p.position.y + he.y, p.position.z)
            proxies.append(
                LayoutEntityProxy(
                    entity_id=1000 + i,
                    name=p.name,
                    position=center,
                    rotation=_yaw_quat(p.yaw_rad),
                    scale=Vec3(1.0, 1.0, 1.0),
                    local_half_extents=he,
                    movable=False,
                )
            )
        return proxies^

    def to_exclusion_zones(
        self,
        res: WfcSolveResult,
        origin: Vec3 = Vec3(),
        cell_size: Float32 = 6.0,
        story_height: Float32 = 4.0,
    ) -> List[BiomeExclusionZone]:
        """Emits `BiomeExclusionZone.aabb` volumes so biome trees/rocks never spawn inside buildings/streets."""
        var placements = self.to_placements(res, origin, cell_size, story_height)
        var zones = List[BiomeExclusionZone](capacity=len(placements))
        for i in range(len(placements)):
            ref p = placements[i]
            var half = p.cell_size * Float32(0.5)
            var lo = Vec3(p.position.x - half, p.position.y - Float32(1.0), p.position.z - half)
            var hi = Vec3(p.position.x + half, p.position.y + story_height + Float32(2.0), p.position.z + half)
            zones.append(BiomeExclusionZone.aabb(lo, hi))
        return zones^


# ---------------------------------------------------------------------------
# 2. Split-Grammar Architectural Synthesizer (CGA-style ScopeBox + arch_kit)
# ---------------------------------------------------------------------------


@fieldwise_init
struct ScopeBox(Copyable, ImplicitlyCopyable, Movable):
    """CGA-style oriented architectural scope box `(origin_bottom_center, size, yaw_rad)`."""
    var origin: Vec3
    var size: Vec3
    var yaw_rad: Float32

    def split_y(self, ratios: List[Float32]) -> List[ScopeBox]:
        """Splits this scope vertically along +Y according to positive `ratios`."""
        var out = List[ScopeBox]()
        var sum_r = Float32(0.0)
        for i in range(len(ratios)):
            sum_r += max(Float32(0.0), ratios[i])
        if sum_r <= Float32(1.0e-6):
            out.append(self)
            return out^
        var cur_y = self.origin.y
        for i in range(len(ratios)):
            var h = self.size.y * (max(Float32(0.0), ratios[i]) / sum_r)
            out.append(ScopeBox(Vec3(self.origin.x, cur_y, self.origin.z), Vec3(self.size.x, h, self.size.z), self.yaw_rad))
            cur_y += h
        return out^

    def repeat_x(self, bay_width: Float32) -> List[ScopeBox]:
        """Subdivides this scope horizontally along local X into equal bays."""
        var out = List[ScopeBox]()
        var count = max(1, Int(self.size.x / max(Float32(0.25), bay_width)))
        var w = self.size.x / Float32(count)
        var cy = det_cos(self.yaw_rad)
        var sy = det_sin(self.yaw_rad)
        for i in range(count):
            var lx = -self.size.x * Float32(0.5) + (Float32(i) + Float32(0.5)) * w
            var ox = self.origin.x + lx * cy
            var oz = self.origin.z - lx * sy
            out.append(ScopeBox(Vec3(ox, self.origin.y, oz), Vec3(w, self.size.y, self.size.z), self.yaw_rad))
        return out^


@fieldwise_init
struct BuildingStyle(Copyable, ImplicitlyCopyable, Movable):
    """Parametric style rules for `SplitGrammarBuilding`."""
    var stories: Int
    var story_height: Float32
    var plinth_depth: Float32
    var roof_pitch_height: Float32
    var use_arcade_ground: Bool
    var use_mullion_facade: Bool
    var add_rooftop_hvac: Bool
    var cornice_overhang: Float32

    def __init__(out self):
        self.stories = 2
        self.story_height = 3.6
        self.plinth_depth = 1.2
        self.roof_pitch_height = 1.6
        self.use_arcade_ground = False
        self.use_mullion_facade = True
        self.add_rooftop_hvac = False
        self.cornice_overhang = 0.28


struct BuildingMeshOutput(Copyable, Movable):
    """Synthesized building geometry, weathering splats, exclusion zone, and layout proxy."""
    var mesh: NativeMesh
    var weathering_splats: List[UInt32]
    var exclusion_zone: BiomeExclusionZone
    var layout_proxy: LayoutEntityProxy

    def __init__(out self):
        self.mesh = NativeMesh()
        self.weathering_splats = List[UInt32]()
        self.exclusion_zone = BiomeExclusionZone.aabb(Vec3(), Vec3())
        self.layout_proxy = LayoutEntityProxy(0)


def _make_pitched_roof_mesh(width: Float32, height: Float32, depth: Float32) -> NativeMesh:
    """Builds a watertight gable roof prism centered in XZ with base at `y = 0`."""
    var m = NativeMesh()
    var hw = width * Float32(0.5)
    var hd = depth * Float32(0.5)
    var verts = Array[Vec3, 6](fill=Vec3())
    verts[0] = Vec3(-hw, Float32(0.0), -hd)
    verts[1] = Vec3(hw, Float32(0.0), -hd)
    verts[2] = Vec3(Float32(0.0), height, -hd)
    verts[3] = Vec3(-hw, Float32(0.0), hd)
    verts[4] = Vec3(hw, Float32(0.0), hd)
    verts[5] = Vec3(Float32(0.0), height, hd)
    var tris = Array[Int, 24](fill=0)
    tris[0] = 0; tris[1] = 2; tris[2] = 1
    tris[3] = 3; tris[4] = 4; tris[5] = 5
    tris[6] = 0; tris[7] = 3; tris[8] = 5
    tris[9] = 0; tris[10] = 5; tris[11] = 2
    tris[12] = 1; tris[13] = 2; tris[14] = 5
    tris[15] = 1; tris[16] = 5; tris[17] = 4
    tris[18] = 0; tris[19] = 1; tris[20] = 4
    tris[21] = 0; tris[22] = 4; tris[23] = 3
    for t in range(8):
        var a = verts[tris[t * 3 + 0]]
        var b = verts[tris[t * 3 + 1]]
        var c = verts[tris[t * 3 + 2]]
        var n = (b - a).cross(c - a).normalized()
        var base_v = m.vertex_count()
        var pts = Array[Vec3, 3](fill=Vec3())
        pts[0] = a; pts[1] = b; pts[2] = c
        for k in range(3):
            m.positions.append(pts[k].x)
            m.positions.append(pts[k].y)
            m.positions.append(pts[k].z)
            m.normals.append(n.x)
            m.normals.append(n.y)
            m.normals.append(n.z)
            m.texcoords.append(pts[k].x * Float32(0.25))
            m.texcoords.append(pts[k].z * Float32(0.25))
            m.colors.append(UInt8(170))
            m.colors.append(UInt8(90))
            m.colors.append(UInt8(75))
            m.colors.append(UInt8(255))
            m.ao.append(UInt8(230))
        m.indices.append(base_v)
        m.indices.append(base_v + 1)
        m.indices.append(base_v + 2)
    m.ensure_bounds()
    return m^


def synthesize_split_grammar_building(
    scope: ScopeBox,
    style: BuildingStyle = BuildingStyle(),
    entity_id: Int = 1,
) -> BuildingMeshOutput:
    """Synthesizes a terrain-grounded multi-story building via split-grammar + `arch_kit`."""
    var out = BuildingMeshOutput()
    var parts = List[NativeMesh]()

    var w = max(Float32(1.5), scope.size.x)
    var d = max(Float32(1.5), scope.size.z)
    var stories = max(1, min(8, style.stories))
    var sh = max(Float32(2.2), style.story_height)
    var total_h = Float32(stories) * sh

    # 1. Stepped foundation plinth extending below origin.y so sloped sites never float
    if style.plinth_depth > Float32(0.05):
        var plinth = box(w + Float32(0.24), style.plinth_depth, d + Float32(0.24))
        _transform_mesh(plinth, Vec3(scope.origin.x, scope.origin.y - style.plinth_depth * Float32(0.5), scope.origin.z), scope.yaw_rad)
        parts.append(plinth^)

    # 2. Split stories vertically via ScopeBox.split_y
    var ratios = List[Float32](capacity=stories)
    for _ in range(stories):
        ratios.append(Float32(1.0))
    var body_scope = ScopeBox(scope.origin, Vec3(w, total_h, d), scope.yaw_rad)
    var floors = body_scope.split_y(ratios)

    for fl in range(len(floors)):
        var fs = floors[fl]
        if fl == 0 and style.use_arcade_ground:
            var bays = fs.repeat_x(max(Float32(2.2), w * Float32(0.5)))
            for bi in range(len(bays)):
                var b = bays[bi]
                var arcade = build_colonnade_arcade_bay(b.size.x, b.size.y, d * Float32(0.5))
                _transform_mesh(arcade, Vec3(b.origin.x, b.origin.y, b.origin.z), b.yaw_rad)
                parts.append(arcade^)
            var core = box(w * Float32(0.86), fs.size.y, d * Float32(0.86))
            _transform_mesh(core, Vec3(fs.origin.x, fs.origin.y + fs.size.y * Float32(0.5), fs.origin.z), fs.yaw_rad)
            parts.append(core^)
        else:
            var mass = box(w, fs.size.y, d)
            _transform_mesh(mass, Vec3(fs.origin.x, fs.origin.y + fs.size.y * Float32(0.5), fs.origin.z), fs.yaw_rad)
            parts.append(mass^)
            if style.use_mullion_facade:
                var fac = build_facade_mullion_spandrel_grid(w * Float32(0.92), fs.size.y * Float32(0.84), max(2, Int(w / Float32(1.6))), 1)
                var cy = det_cos(fs.yaw_rad)
                var sy = det_sin(fs.yaw_rad)
                var fz = d * Float32(0.5) + Float32(0.06)
                _transform_mesh(
                    fac,
                    Vec3(fs.origin.x + fz * sy, fs.origin.y + fs.size.y * Float32(0.08), fs.origin.z + fz * cy),
                    fs.yaw_rad,
                )
                parts.append(fac^)

        # Cornice ledge band between floors
        var cornice = box(w + style.cornice_overhang * Float32(2.0), Float32(0.22), d + style.cornice_overhang * Float32(2.0))
        _transform_mesh(cornice, Vec3(fs.origin.x, fs.origin.y + fs.size.y, fs.origin.z), fs.yaw_rad)
        parts.append(cornice^)

    # 3. Roof (pitched gable or flat + arch_kit rooftop HVAC)
    var roof_y = scope.origin.y + total_h + Float32(0.11)
    if style.roof_pitch_height > Float32(0.2):
        var roof = _make_pitched_roof_mesh(w + style.cornice_overhang * Float32(2.0), style.roof_pitch_height, d + style.cornice_overhang * Float32(2.0))
        _transform_mesh(roof, Vec3(scope.origin.x, roof_y, scope.origin.z), scope.yaw_rad)
        parts.append(roof^)
    elif style.add_rooftop_hvac:
        var hvac = build_rooftop_hvac_chiller()
        _transform_mesh(hvac, Vec3(scope.origin.x, roof_y, scope.origin.z), scope.yaw_rad, Vec3(0.65, 0.65, 0.65))
        parts.append(hvac^)

    out.mesh = merge(parts)
    out.mesh = recompute_normals(out.mesh)
    out.mesh.ensure_bounds()

    # 4. Bake weathering splats & emit exclusion/layout metadata
    var wcfg = WeatheringConfig.default(scope.origin.y)
    var w_an = analyze_mesh_weathering(out.mesh, wcfg)
    out.weathering_splats = w_an.to_splat_weights_u24()

    var lo = Vec3(scope.origin.x - w * Float32(0.55), scope.origin.y - style.plinth_depth, scope.origin.z - d * Float32(0.55))
    var hi = Vec3(scope.origin.x + w * Float32(0.55), roof_y + style.roof_pitch_height, scope.origin.z + d * Float32(0.55))
    out.exclusion_zone = BiomeExclusionZone.aabb(lo, hi)
    var he = (hi - lo) * Float32(0.5)
    out.layout_proxy = LayoutEntityProxy(
        entity_id=entity_id,
        name="building_" + String(entity_id),
        position=(lo + hi) * Float32(0.5),
        rotation=_yaw_quat(scope.yaw_rad),
        scale=Vec3(1.0, 1.0, 1.0),
        local_half_extents=he,
        movable=False,
    )
    return out^


def build_wfc_settlement_mesh(
    grid: WfcGrid3D,
    res: WfcSolveResult,
    origin: Vec3 = Vec3(),
    cell_size: Float32 = 6.0,
    story_height: Float32 = 4.0,
) -> NativeMesh:
    """Converts a solved `WfcGrid3D` settlement into a clean merged architectural `NativeMesh`."""
    var placements = grid.to_placements(res, origin, cell_size, story_height)
    var parts = List[NativeMesh]()
    for i in range(len(placements)):
        ref p = placements[i]
        if p.role == WFC_ROLE_STREET or p.role == WFC_ROLE_PLAZA:
            var slab = box(p.cell_size, Float32(0.24), p.cell_size)
            _transform_mesh(slab, Vec3(p.position.x, p.position.y - Float32(0.12), p.position.z), p.yaw_rad)
            parts.append(slab^)
        elif p.role == WFC_ROLE_HOUSE or p.role == WFC_ROLE_ARCADE:
            var st = BuildingStyle()
            st.stories = 1
            st.story_height = story_height
            st.plinth_depth = 0.8
            st.roof_pitch_height = 0.0
            st.use_arcade_ground = (p.role == WFC_ROLE_ARCADE)
            st.use_mullion_facade = True
            var b = synthesize_split_grammar_building(
                ScopeBox(p.position, Vec3(p.cell_size * Float32(0.84), story_height, p.cell_size * Float32(0.84)), p.yaw_rad),
                st,
                i + 1,
            )
            parts.append(b.mesh.copy())
        elif p.role == WFC_ROLE_TOWER:
            var st = BuildingStyle()
            st.stories = 1
            st.story_height = story_height
            st.plinth_depth = 0.0
            st.roof_pitch_height = 0.0
            st.use_mullion_facade = True
            var b = synthesize_split_grammar_building(
                ScopeBox(p.position, Vec3(p.cell_size * Float32(0.76), story_height, p.cell_size * Float32(0.76)), p.yaw_rad),
                st,
                i + 1,
            )
            parts.append(b.mesh.copy())
        elif p.role == WFC_ROLE_ROOF:
            var roof = _make_pitched_roof_mesh(p.cell_size * Float32(0.9), Float32(1.8), p.cell_size * Float32(0.9))
            _transform_mesh(roof, p.position, p.yaw_rad)
            parts.append(roof^)
    if len(parts) == 0:
        return NativeMesh()
    return merge(parts)


def build_wfc_settlement_mesh_on_terrain(
    grid: WfcGrid3D,
    res: WfcSolveResult,
    terrain: TerrainField,
    origin: Vec3 = Vec3(),
    cell_size: Float32 = 6.0,
    story_height: Float32 = 4.0,
    max_slope: Float32 = 0.72,
) -> NativeMesh:
    """Converts a solved `WfcGrid3D` into a terrain-conforming `NativeMesh` with adaptive
    sloped foundation plinth depths derived from local terrain elevation deltas."""
    var placements = grid.to_placements_on_terrain(res, terrain, origin, cell_size, story_height, max_slope)
    var parts = List[NativeMesh]()
    for i in range(len(placements)):
        ref p = placements[i]
        var half = p.cell_size * Float32(0.42)
        var h00 = terrain.sample_height(p.position.x - half, p.position.z - half)
        var h10 = terrain.sample_height(p.position.x + half, p.position.z - half)
        var h01 = terrain.sample_height(p.position.x - half, p.position.z + half)
        var h11 = terrain.sample_height(p.position.x + half, p.position.z + half)
        var min_corner = min(min(h00, h10), min(h01, h11))
        var plinth_d = max(Float32(0.8), (p.position.y - min_corner) + Float32(0.55))

        if p.role == WFC_ROLE_STREET or p.role == WFC_ROLE_PLAZA:
            var slab_h = max(Float32(0.28), plinth_d * Float32(0.65))
            var slab = box(p.cell_size, slab_h, p.cell_size)
            _transform_mesh(slab, Vec3(p.position.x, p.position.y - slab_h * Float32(0.45), p.position.z), p.yaw_rad)
            parts.append(slab^)
        elif p.role == WFC_ROLE_HOUSE or p.role == WFC_ROLE_ARCADE:
            var st = BuildingStyle()
            st.stories = 1
            st.story_height = story_height
            st.plinth_depth = plinth_d if p.grid_y == 0 else Float32(0.0)
            st.roof_pitch_height = 0.0
            st.use_arcade_ground = (p.role == WFC_ROLE_ARCADE)
            st.use_mullion_facade = True
            var b = synthesize_split_grammar_building(
                ScopeBox(p.position, Vec3(p.cell_size * Float32(0.84), story_height, p.cell_size * Float32(0.84)), p.yaw_rad),
                st,
                i + 1,
            )
            parts.append(b.mesh.copy())
        elif p.role == WFC_ROLE_TOWER:
            var st = BuildingStyle()
            st.stories = 1
            st.story_height = story_height
            st.plinth_depth = plinth_d if p.grid_y == 0 else Float32(0.0)
            st.roof_pitch_height = 0.0
            st.use_mullion_facade = True
            var b = synthesize_split_grammar_building(
                ScopeBox(p.position, Vec3(p.cell_size * Float32(0.76), story_height, p.cell_size * Float32(0.76)), p.yaw_rad),
                st,
                i + 1,
            )
            parts.append(b.mesh.copy())
        elif p.role == WFC_ROLE_ROOF:
            var roof = _make_pitched_roof_mesh(p.cell_size * Float32(0.9), Float32(1.8), p.cell_size * Float32(0.9))
            _transform_mesh(roof, p.position, p.yaw_rad)
            parts.append(roof^)
    if len(parts) == 0:
        return NativeMesh()
    return merge(parts)
