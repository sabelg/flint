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
from flint.assets.json import parse_json
from flint.assets.model import NativeMesh
from flint.procedural.shapes import box, merge, recompute_normals
from flint.procedural.arch_kit import (
    build_4sided_cga_facade_shell,
    build_colonnade_arcade_bay,
    build_facade_mullion_spandrel_grid,
    build_rooftop_hvac_chiller,
)
from flint.procedural.biome_scatter import BiomeExclusionZone
from flint.procedural.floorplan import (
    FloorplanSpec,
    PortalSpec,
    build_multistory_floorplan_mesh,
    floorplan_to_3d_mesh,
    generate_floorplan_for_footprint,
)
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


comptime WFC_MAX_TILES: Int = 256


@fieldwise_init
struct WfcBitset(Copyable, ImplicitlyCopyable, Movable):
    """Fixed-width 256-bit (4 x UInt64) tile domain bitset — removes the 64-tile WFC cap with zero heap allocs."""

    var w0: UInt64
    var w1: UInt64
    var w2: UInt64
    var w3: UInt64

    @staticmethod
    @always_inline
    def empty() -> Self:
        return Self(UInt64(0), UInt64(0), UInt64(0), UInt64(0))

    @staticmethod
    def all_first(n_tiles: Int) -> Self:
        var b = Self.empty()
        var lim = max(0, min(WFC_MAX_TILES, n_tiles))
        for i in range(lim):
            b.set(i)
        return b

    @staticmethod
    @always_inline
    def single(bit: Int) -> Self:
        var b = Self.empty()
        b.set(bit)
        return b

    @always_inline
    def is_empty(self) -> Bool:
        return (self.w0 | self.w1 | self.w2 | self.w3) == UInt64(0)

    @always_inline
    def equals(self, other: Self) -> Bool:
        return (
            self.w0 == other.w0
            and self.w1 == other.w1
            and self.w2 == other.w2
            and self.w3 == other.w3
        )

    @always_inline
    def test(self, bit: Int) -> Bool:
        if bit < 0 or bit >= WFC_MAX_TILES:
            return False
        var w = bit >> 6
        var s = UInt64(bit & 63)
        if w == 0:
            return ((self.w0 >> s) & UInt64(1)) != UInt64(0)
        if w == 1:
            return ((self.w1 >> s) & UInt64(1)) != UInt64(0)
        if w == 2:
            return ((self.w2 >> s) & UInt64(1)) != UInt64(0)
        return ((self.w3 >> s) & UInt64(1)) != UInt64(0)

    @always_inline
    def set(mut self, bit: Int):
        if bit < 0 or bit >= WFC_MAX_TILES:
            return
        var w = bit >> 6
        var m = UInt64(1) << UInt64(bit & 63)
        if w == 0:
            self.w0 |= m
        elif w == 1:
            self.w1 |= m
        elif w == 2:
            self.w2 |= m
        else:
            self.w3 |= m

    @always_inline
    def clear(mut self, bit: Int):
        if bit < 0 or bit >= WFC_MAX_TILES:
            return
        var w = bit >> 6
        var m = ~(UInt64(1) << UInt64(bit & 63))
        if w == 0:
            self.w0 &= m
        elif w == 1:
            self.w1 &= m
        elif w == 2:
            self.w2 &= m
        else:
            self.w3 &= m

    @always_inline
    def bit_and(self, other: Self) -> Self:
        return Self(self.w0 & other.w0, self.w1 & other.w1, self.w2 & other.w2, self.w3 & other.w3)

    @always_inline
    def bit_or(self, other: Self) -> Self:
        return Self(self.w0 | other.w0, self.w1 | other.w1, self.w2 | other.w2, self.w3 | other.w3)

    @always_inline
    def popcount(self) -> Int:
        return _popcount64(self.w0) + _popcount64(self.w1) + _popcount64(self.w2) + _popcount64(self.w3)

    def first_set_bit(self) -> Int:
        var words = Array[UInt64, 4](fill=UInt64(0))
        words[0] = self.w0; words[1] = self.w1; words[2] = self.w2; words[3] = self.w3
        for wi in range(4):
            var v = words[wi]
            if v != UInt64(0):
                var b = 0
                while (v & UInt64(1)) == UInt64(0):
                    v >>= UInt64(1)
                    b += 1
                return wi * 64 + b
        return -1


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
    """Oriented tile prototype with 6-face socket IDs, multi-cell `footprint_xz`, and structural rules."""
    var tile_id: Int
    var name: String
    var sockets: Array[Int, 6]
    var weight: Float32
    var walkable: Bool
    var requires_support: Bool
    var rot_y_steps: Int
    var role: Int
    var footprint_xz: Tuple[Int, Int]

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
        footprint_x: Int = 1,
        footprint_z: Int = 1,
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
            footprint_xz=(max(1, footprint_x), max(1, footprint_z)),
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
            footprint_xz=(self.footprint_xz[1], self.footprint_xz[0]),
        )


struct WfcTileSet(Copyable, Movable):
    """Uncapped multi-word tile catalog (up to 256 oriented prototypes) with precomputed bitset compatibility."""
    var tiles: List[WfcTileDef]
    var compat: List[Array[WfcBitset, 6]]

    def __init__(out self):
        self.tiles = List[WfcTileDef]()
        self.compat = List[Array[WfcBitset, 6]]()

    def add_tile(mut self, var tile: WfcTileDef, expand_rotations: Bool = False):
        if len(self.tiles) >= WFC_MAX_TILES:
            return
        tile.tile_id = len(self.tiles)
        var base = tile.copy()
        self.tiles.append(tile^)
        if expand_rotations:
            var cur = base.copy()
            for _ in range(3):
                if len(self.tiles) >= WFC_MAX_TILES:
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
            var masks = Array[WfcBitset, 6](fill=WfcBitset.empty())
            for f in range(6):
                var opp = opposite_face(f)
                var si = self.tiles[i].sockets[f]
                var m = WfcBitset.empty()
                for j in range(n):
                    if self.tiles[j].sockets[opp] == si:
                        m.set(j)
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
    var trail_undos: Int
    var cells: List[Int]
    var anchor_ids: List[Int]
    var walkable_connected: Bool
    var walkable_count: Int

    def __init__(out self, nx: Int = 0, ny: Int = 0, nz: Int = 0):
        self.solved = False
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.backtracks = 0
        self.trail_undos = 0
        self.cells = List[Int](length=max(0, nx * ny * nz), fill=-1)
        self.anchor_ids = List[Int](length=max(0, nx * ny * nz), fill=-1)
        self.walkable_connected = False
        self.walkable_count = 0

    @always_inline
    def at(self, x: Int, y: Int, z: Int) -> Int:
        return self.cells[(y * self.nz + z) * self.nx + x]

    @always_inline
    def anchor_at(self, x: Int, y: Int, z: Int) -> Int:
        var idx = (y * self.nz + z) * self.nx + x
        if idx < 0 or idx >= len(self.anchor_ids):
            return -1
        return self.anchor_ids[idx]


@fieldwise_init
struct _WfcTrailEntry(Copyable, ImplicitlyCopyable, Movable):
    var cell_idx: Int
    var prev_domain: WfcBitset
    var prev_anchor_id: Int


@fieldwise_init
struct _WfcDecisionFrame(Copyable, ImplicitlyCopyable, Movable):
    var trail_mark: Int
    var cell_idx: Int
    var tried_tile: Int


struct WfcGrid3D(Copyable, Movable):
    """Uncapped (256-tile) 3D Backtracking Wave Function Collapse solver with AC-3, multi-cell
    `footprint_xz` instance anchor IDs & undo-trail stack."""
    var nx: Int
    var ny: Int
    var nz: Int
    var tileset: WfcTileSet
    var domains: List[WfcBitset]
    var anchor_ids: List[Int]
    var last_result: WfcSolveResult
    var has_multicell_tiles: Bool

    def __init__(out self, nx: Int, ny: Int, nz: Int, tileset: WfcTileSet):
        self.nx = max(1, min(64, nx))
        self.ny = max(1, min(16, ny))
        self.nz = max(1, min(64, nz))
        self.tileset = tileset.copy()
        var n_cells = self.nx * self.ny * self.nz
        var n_tiles = min(WFC_MAX_TILES, len(self.tileset.tiles))
        var full_mask = WfcBitset.all_first(n_tiles)
        self.domains = List[WfcBitset](length=n_cells, fill=full_mask)
        self.anchor_ids = List[Int](length=n_cells, fill=-1)
        self.last_result = WfcSolveResult(self.nx, self.ny, self.nz)
        self.has_multicell_tiles = False
        for t in range(n_tiles):
            if self.tileset.tiles[t].footprint_xz[0] > 1 or self.tileset.tiles[t].footprint_xz[1] > 1:
                self.has_multicell_tiles = True
                break
        self._apply_vertical_ground_constraints()
        if self.has_multicell_tiles:
            self._apply_footprint_bounds_constraints()

    @always_inline
    def _idx(self, x: Int, y: Int, z: Int) -> Int:
        return (y * self.nz + z) * self.nx + x

    def _tile_has_valid_footprint_cover(self, x: Int, y: Int, z: Int, tid: Int) -> Bool:
        """True iff there exists an in-bounds, anchor-consistent `fx x fz` rectangle covering `(x, y, z)`
        where every cell allows `tid` without overlapping a distinct anchored multi-cell instance."""
        var fx = max(1, self.tileset.tiles[tid].footprint_xz[0])
        var fz = max(1, self.tileset.tiles[tid].footprint_xz[1])
        var ci = self._idx(x, y, z)
        if fx == 1 and fz == 1:
            return self.domains[ci].test(tid)
        var cur_aid = self.anchor_ids[ci]
        if cur_aid >= 0:
            var layer = self.nx * self.nz
            var ay = cur_aid // layer
            var arem = cur_aid % layer
            var az = arem // self.nx
            var ax = arem % self.nx
            if ay != y or x < ax or x >= ax + fx or z < az or z >= az + fz:
                return False
            if ax + fx > self.nx or az + fz > self.nz:
                return False
            for dz in range(fz):
                for dx in range(fx):
                    var fi = self._idx(ax + dx, y, az + dz)
                    if not self.domains[fi].test(tid):
                        return False
                    var faid = self.anchor_ids[fi]
                    if faid >= 0 and faid != cur_aid:
                        return False
            return True
        var ax_min = max(0, x - fx + 1)
        var ax_max = min(x, self.nx - fx)
        var az_min = max(0, z - fz + 1)
        var az_max = min(z, self.nz - fz)
        if ax_min > ax_max or az_min > az_max:
            return False
        for az in range(az_min, az_max + 1):
            for ax in range(ax_min, ax_max + 1):
                var ok = True
                for dz in range(fz):
                    for dx in range(fx):
                        var fi = self._idx(ax + dx, y, az + dz)
                        if not self.domains[fi].test(tid) or self.anchor_ids[fi] >= 0:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    return True
        return False

    def _apply_footprint_bounds_constraints(mut self):
        """Prunes multi-cell tiles from any cell that cannot belong to an in-bounds `fx x fz` footprint."""
        var n_tiles = min(WFC_MAX_TILES, len(self.tileset.tiles))
        for t in range(n_tiles):
            var fx = max(1, self.tileset.tiles[t].footprint_xz[0])
            var fz = max(1, self.tileset.tiles[t].footprint_xz[1])
            if fx <= 1 and fz <= 1:
                continue
            if fx > self.nx or fz > self.nz:
                for i in range(len(self.domains)):
                    self.domains[i].clear(t)

    def _apply_vertical_ground_constraints(mut self):
        """Ground layer `y == 0` requires `SOCK_GROUND` on `-Y`; upper layers disallow `SOCK_GROUND` on `-Y`."""
        var n_tiles = min(WFC_MAX_TILES, len(self.tileset.tiles))
        var ground_mask = WfcBitset.empty()
        var upper_mask = WfcBitset.empty()
        for t in range(n_tiles):
            var bot_sock = self.tileset.tiles[t].sockets[FACE_NEG_Y]
            if bot_sock == SOCK_GROUND:
                ground_mask.set(t)
            else:
                upper_mask.set(t)
        if ground_mask.is_empty():
            return
        for z in range(self.nz):
            for x in range(self.nx):
                var gi = self._idx(x, 0, z)
                self.domains[gi] = self.domains[gi].bit_and(ground_mask)
                for y in range(1, self.ny):
                    if not upper_mask.is_empty():
                        var ui = self._idx(x, y, z)
                        self.domains[ui] = self.domains[ui].bit_and(upper_mask)

    def pin_cell_tile(mut self, x: Int, y: Int, z: Int, tile_id: Int) -> Bool:
        if x < 0 or x >= self.nx or y < 0 or y >= self.ny or z < 0 or z >= self.nz:
            return False
        if tile_id < 0 or tile_id >= len(self.tileset.tiles) or tile_id >= WFC_MAX_TILES:
            return False
        var idx = self._idx(x, y, z)
        self.domains[idx] = WfcBitset.single(tile_id)
        var dummy_trail = List[_WfcTrailEntry]()
        return self._propagate_from(idx, dummy_trail, False)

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

    def _propagate_from(
        mut self,
        seed_idx: Int,
        mut trail: List[_WfcTrailEntry],
        record_trail: Bool,
    ) -> Bool:
        var queue = List[Int]()
        var in_q = List[Bool](length=len(self.domains), fill=False)
        queue.append(seed_idx)
        in_q[seed_idx] = True
        var head = 0
        var n_tiles = min(WFC_MAX_TILES, len(self.tileset.tiles))
        var layer = self.nx * self.nz

        while head < len(queue):
            var ci = queue[head]
            head += 1
            in_q[ci] = False
            var dom = self.domains[ci]
            if dom.is_empty():
                return False

            var cy = ci // layer
            var rem = ci % layer
            var cz = rem // self.nx
            var cx = rem % self.nx

            # 1. Multi-cell `WfcTileDef.footprint_xz` occupancy & instance anchor-ID propagation
            if self.has_multicell_tiles:
                if dom.popcount() == 1:
                    var tid = dom.first_set_bit()
                    if tid >= 0 and tid < n_tiles:
                        var fx = max(1, self.tileset.tiles[tid].footprint_xz[0])
                        var fz = max(1, self.tileset.tiles[tid].footprint_xz[1])
                        if fx > 1 or fz > 1:
                            var ax_sel = -1
                            var az_sel = -1
                            var cur_aid = self.anchor_ids[ci]
                            if cur_aid >= 0:
                                # Cell already belongs to a stamped multi-cell instance; verify its exact anchor
                                var ay_a = cur_aid // layer
                                var arem = cur_aid % layer
                                var az_a = arem // self.nx
                                var ax_a = arem % self.nx
                                if (
                                    ay_a != cy
                                    or cx < ax_a
                                    or cx >= ax_a + fx
                                    or cz < az_a
                                    or cz >= az_a + fz
                                    or ax_a + fx > self.nx
                                    or az_a + fz > self.nz
                                ):
                                    return False
                                for dz in range(fz):
                                    for dx in range(fx):
                                        var fi = self._idx(ax_a + dx, cy, az_a + dz)
                                        if not self.domains[fi].test(tid):
                                            return False
                                        var faid = self.anchor_ids[fi]
                                        if faid >= 0 and faid != cur_aid:
                                            return False
                                ax_sel = ax_a
                                az_sel = az_a
                            else:
                                var ax_min = max(0, cx - fx + 1)
                                var ax_max = min(cx, self.nx - fx)
                                var az_min = max(0, cz - fz + 1)
                                var az_max = min(cz, self.nz - fz)
                                # Prefer `(cx, cz)` as anchor if in bounds & all cells are unanchored and allow `tid`
                                if cx + fx <= self.nx and cz + fz <= self.nz:
                                    var all_ok = True
                                    for dz in range(fz):
                                        for dx in range(fx):
                                            var fi = self._idx(cx + dx, cy, cz + dz)
                                            if not self.domains[fi].test(tid) or self.anchor_ids[fi] >= 0:
                                                all_ok = False
                                                break
                                        if not all_ok:
                                            break
                                    if all_ok:
                                        ax_sel = cx
                                        az_sel = cz
                                if ax_sel < 0:
                                    for az in range(az_min, az_max + 1):
                                        for ax in range(ax_min, ax_max + 1):
                                            var all_ok = True
                                            for dz in range(fz):
                                                for dx in range(fx):
                                                    var fi = self._idx(ax + dx, cy, az + dz)
                                                    if not self.domains[fi].test(tid) or self.anchor_ids[fi] >= 0:
                                                        all_ok = False
                                                        break
                                                if not all_ok:
                                                    break
                                            if all_ok:
                                                ax_sel = ax
                                                az_sel = az
                                                break
                                        if ax_sel >= 0:
                                            break
                            if ax_sel < 0:
                                return False
                            # Stamp all cells in `[ax_sel..ax_sel+fx) x [az_sel..az_sel+fz)` with `tid` & `anchor_idx`
                            var anchor_idx = self._idx(ax_sel, cy, az_sel)
                            var single_tid = WfcBitset.single(tid)
                            for dz in range(fz):
                                for dx in range(fx):
                                    var fi = self._idx(ax_sel + dx, cy, az_sel + dz)
                                    var old_fd = self.domains[fi]
                                    var old_aid = self.anchor_ids[fi]
                                    if not old_fd.test(tid) or (old_aid >= 0 and old_aid != anchor_idx):
                                        return False
                                    if not old_fd.equals(single_tid) or old_aid != anchor_idx:
                                        if record_trail:
                                            trail.append(_WfcTrailEntry(fi, old_fd, old_aid))
                                        self.domains[fi] = single_tid
                                        self.anchor_ids[fi] = anchor_idx
                                        if not in_q[fi]:
                                            queue.append(fi)
                                            in_q[fi] = True

                # Reverse arc-consistency: for every multi-cell tile excluded from `ci` OR blocked by `ci`'s
                # stamped anchor_id, prune nearby unanchored cells that lost their last valid `fx x fz` cover
                var ci_aid_rev = self.anchor_ids[ci]
                for mt in range(n_tiles):
                    var mfx = max(1, self.tileset.tiles[mt].footprint_xz[0])
                    var mfz = max(1, self.tileset.tiles[mt].footprint_xz[1])
                    if mfx <= 1 and mfz <= 1:
                        continue
                    if dom.test(mt) and ci_aid_rev < 0:
                        continue
                    var qx0 = max(0, cx - mfx + 1)
                    var qx1 = min(self.nx - 1, cx + mfx - 1)
                    var qz0 = max(0, cz - mfz + 1)
                    var qz1 = min(self.nz - 1, cz + mfz - 1)
                    for qz in range(qz0, qz1 + 1):
                        for qx in range(qx0, qx1 + 1):
                            var qi = self._idx(qx, cy, qz)
                            if qi == ci or not self.domains[qi].test(mt):
                                continue
                            if ci_aid_rev >= 0 and self.anchor_ids[qi] == ci_aid_rev:
                                continue
                            if not self._tile_has_valid_footprint_cover(qx, cy, qz, mt):
                                var old_qd = self.domains[qi]
                                var new_qd = old_qd
                                new_qd.clear(mt)
                                if new_qd.is_empty():
                                    return False
                                if record_trail:
                                    trail.append(_WfcTrailEntry(qi, old_qd, self.anchor_ids[qi]))
                                self.domains[qi] = new_qd
                                if not in_q[qi]:
                                    queue.append(qi)
                                    in_q[qi] = True

            # 2. Standard 6-face AC-3 socket adjacency propagation (anchor-aware interior self-occupancy)
            dom = self.domains[ci]
            var ci_aid = self.anchor_ids[ci]
            var words = Array[UInt64, 4](fill=UInt64(0))
            words[0] = dom.w0; words[1] = dom.w1; words[2] = dom.w2; words[3] = dom.w3
            for f in range(6):
                var ni = self._neighbor(ci, f)
                if ni < 0:
                    continue
                var ni_aid = self.anchor_ids[ni]
                var allow_interior_self = (ci_aid >= 0 and ni_aid == ci_aid) or (ci_aid < 0 and ni_aid < 0)
                var allowed = WfcBitset.empty()
                for wi in range(4):
                    var tmp = words[wi]
                    if tmp == UInt64(0):
                        continue
                    var base = wi * 64
                    var b = 0
                    while tmp != UInt64(0) and (base + b) < n_tiles:
                        if (tmp & UInt64(1)) != UInt64(0):
                            var t_idx = base + b
                            allowed = allowed.bit_or(self.tileset.compat[t_idx][f])
                            if self.has_multicell_tiles and allow_interior_self:
                                var tfx = self.tileset.tiles[t_idx].footprint_xz[0]
                                var tfz = self.tileset.tiles[t_idx].footprint_xz[1]
                                if ((f == FACE_POS_X or f == FACE_NEG_X) and tfx > 1) or (
                                    (f == FACE_POS_Z or f == FACE_NEG_Z) and tfz > 1
                                ):
                                    allowed.set(t_idx)
                        tmp >>= UInt64(1)
                        b += 1
                var old_nd = self.domains[ni]
                var new_nd = old_nd.bit_and(allowed)
                if new_nd.is_empty():
                    return False
                if not new_nd.equals(old_nd):
                    if record_trail:
                        trail.append(_WfcTrailEntry(ni, old_nd, self.anchor_ids[ni]))
                    self.domains[ni] = new_nd
                    if not in_q[ni]:
                        queue.append(ni)
                        in_q[ni] = True
        return True

    def _pick_min_entropy_cell(self, mut rng: DetRng) -> Int:
        var best_idx = -1
        var best_score = Float32(1.0e30)
        var n_tiles = min(WFC_MAX_TILES, len(self.tileset.tiles))
        for i in range(len(self.domains)):
            var dom = self.domains[i]
            var cnt = dom.popcount()
            if cnt <= 1:
                continue
            var sum_w = Float32(0.0)
            var sum_wlogw = Float32(0.0)
            var words = Array[UInt64, 4](fill=UInt64(0))
            words[0] = dom.w0; words[1] = dom.w1; words[2] = dom.w2; words[3] = dom.w3
            for wi in range(4):
                var tmp = words[wi]
                if tmp == UInt64(0):
                    continue
                var base = wi * 64
                var b = 0
                while tmp != UInt64(0) and (base + b) < n_tiles:
                    if (tmp & UInt64(1)) != UInt64(0):
                        var w = self.tileset.tiles[base + b].weight
                        sum_w += w
                        sum_wlogw += w * log(max(Float32(1.0e-5), w))
                    tmp >>= UInt64(1)
                    b += 1
            var ent = log(max(Float32(1.0e-5), sum_w)) - sum_wlogw / max(Float32(1.0e-5), sum_w)
            var score = ent + rng.next_f32() * Float32(1.0e-4)
            if score < best_score:
                best_score = score
                best_idx = i
        return best_idx

    def _choose_weighted_tile(self, dom: WfcBitset, mut rng: DetRng) -> Int:
        var n_tiles = min(WFC_MAX_TILES, len(self.tileset.tiles))
        var words = Array[UInt64, 4](fill=UInt64(0))
        words[0] = dom.w0; words[1] = dom.w1; words[2] = dom.w2; words[3] = dom.w3
        var total_w = Float32(0.0)
        for wi in range(4):
            var tmp = words[wi]
            if tmp == UInt64(0):
                continue
            var base = wi * 64
            var b = 0
            while tmp != UInt64(0) and (base + b) < n_tiles:
                if (tmp & UInt64(1)) != UInt64(0):
                    total_w += self.tileset.tiles[base + b].weight
                tmp >>= UInt64(1)
                b += 1
        var pick = rng.next_f32() * total_w
        var acc = Float32(0.0)
        var last_valid = -1
        for wi in range(4):
            var tmp = words[wi]
            if tmp == UInt64(0):
                continue
            var base = wi * 64
            var b = 0
            while tmp != UInt64(0) and (base + b) < n_tiles:
                if (tmp & UInt64(1)) != UInt64(0):
                    last_valid = base + b
                    acc += self.tileset.tiles[base + b].weight
                    if acc >= pick:
                        return base + b
                tmp >>= UInt64(1)
                b += 1
        return last_valid

    def solve(mut self, seed: Int = 42, max_backtracks: Int = 512) -> WfcSolveResult:
        """Solves the 3D WFC grid deterministically with O(changed-cells) undo-trail backtracking."""
        var res = WfcSolveResult(self.nx, self.ny, self.nz)
        if len(self.tileset.tiles) == 0:
            return res^
        var rng = DetRng(UInt64(seed if seed != 0 else 1))
        var trail = List[_WfcTrailEntry]()
        var stack = List[_WfcDecisionFrame]()

        # Initial global AC-3 pass
        for i in range(len(self.domains)):
            if not self._propagate_from(i, trail, False):
                self.last_result = res.copy()
                return res^

        var steps = 0
        var max_steps = len(self.domains) * 8 + max_backtracks * 4
        while steps < max_steps:
            steps += 1
            var ci = self._pick_min_entropy_cell(rng)
            if ci < 0:
                res.solved = True
                break
            var chosen = self._choose_weighted_tile(self.domains[ci], rng)
            if chosen < 0:
                break
            var mark = len(trail)
            stack.append(_WfcDecisionFrame(mark, ci, chosen))
            trail.append(_WfcTrailEntry(ci, self.domains[ci], self.anchor_ids[ci]))
            self.domains[ci] = WfcBitset.single(chosen)
            if not self._propagate_from(ci, trail, True):
                # Unwind undo-trail stack without copying the full grid!
                var recovered = False
                while len(stack) > 0 and res.backtracks < max_backtracks:
                    res.backtracks += 1
                    var frame = stack.pop()
                    while len(trail) > frame.trail_mark:
                        var ent = trail.pop()
                        self.domains[ent.cell_idx] = ent.prev_domain
                        self.anchor_ids[ent.cell_idx] = ent.prev_anchor_id
                        res.trail_undos += 1
                    # Ban the failed choice (record on parent's trail if nested)
                    var old_c = self.domains[frame.cell_idx]
                    var next_c = old_c
                    next_c.clear(frame.tried_tile)
                    if len(stack) > 0:
                        trail.append(_WfcTrailEntry(frame.cell_idx, old_c, self.anchor_ids[frame.cell_idx]))
                    self.domains[frame.cell_idx] = next_c
                    if not next_c.is_empty() and self._propagate_from(frame.cell_idx, trail, len(stack) > 0):
                        recovered = True
                        break
                if not recovered:
                    self.last_result = res.copy()
                    return res^

        if res.solved:
            for i in range(len(self.domains)):
                var t = self.domains[i].first_set_bit()
                res.cells[i] = t if (t >= 0 and t < len(self.tileset.tiles)) else 0
                res.anchor_ids[i] = self.anchor_ids[i]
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
        """Verifies every pair of adjacent collapsed cells satisfies 6-face socket matching,
        using per-cell multi-cell `anchor_ids` so adjacent identical footprints never alias."""
        var n_cells = self.nx * self.ny * self.nz
        if not res.solved or len(res.cells) != n_cells:
            return False
        var use_res_anchors = len(res.anchor_ids) == n_cells
        var layer = self.nx * self.nz
        for y in range(self.ny):
            for z in range(self.nz):
                for x in range(self.nx):
                    var ci = self._idx(x, y, z)
                    var ta = res.cells[ci]
                    if ta < 0 or ta >= len(self.tileset.tiles):
                        return False
                    var aid_a = res.anchor_ids[ci] if use_res_anchors else self.anchor_ids[ci]
                    var tfx = max(1, self.tileset.tiles[ta].footprint_xz[0])
                    var tfz = max(1, self.tileset.tiles[ta].footprint_xz[1])
                    if tfx > 1 or tfz > 1:
                        if aid_a < 0 or aid_a >= n_cells:
                            return False
                        var ay_a = aid_a // layer
                        var arem = aid_a % layer
                        var az_a = arem // self.nx
                        var ax_a = arem % self.nx
                        if (
                            ay_a != y
                            or x < ax_a
                            or x >= ax_a + tfx
                            or z < az_a
                            or z >= az_a + tfz
                            or ax_a + tfx > self.nx
                            or az_a + tfz > self.nz
                        ):
                            return False
                        for dz in range(tfz):
                            for dx in range(tfx):
                                var fi = self._idx(ax_a + dx, y, az_a + dz)
                                var faid = res.anchor_ids[fi] if use_res_anchors else self.anchor_ids[fi]
                                if res.cells[fi] != ta or faid != aid_a:
                                    return False
                    for f in range(6):
                        var ni = self._neighbor(ci, f)
                        if ni < 0:
                            continue
                        var tb = res.cells[ni]
                        if tb < 0 or tb >= len(self.tileset.tiles):
                            return False
                        var aid_b = res.anchor_ids[ni] if use_res_anchors else self.anchor_ids[ni]
                        if ta == tb and aid_a >= 0 and aid_a == aid_b:
                            if ((f == FACE_POS_X or f == FACE_NEG_X) and tfx > 1) or (
                                (f == FACE_POS_Z or f == FACE_NEG_Z) and tfz > 1
                            ):
                                continue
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

    def split_x(self, ratios: List[Float32]) -> List[ScopeBox]:
        """Splits this scope horizontally along local X according to positive `ratios`."""
        var out = List[ScopeBox]()
        var sum_r = Float32(0.0)
        for i in range(len(ratios)):
            sum_r += max(Float32(0.0), ratios[i])
        if sum_r <= Float32(1.0e-6):
            out.append(self)
            return out^
        var cy = det_cos(self.yaw_rad)
        var sy = det_sin(self.yaw_rad)
        var cur_lx = -self.size.x * Float32(0.5)
        for i in range(len(ratios)):
            var w = self.size.x * (max(Float32(0.0), ratios[i]) / sum_r)
            var mid_lx = cur_lx + w * Float32(0.5)
            var ox = self.origin.x + mid_lx * cy
            var oz = self.origin.z - mid_lx * sy
            out.append(ScopeBox(Vec3(ox, self.origin.y, oz), Vec3(w, self.size.y, self.size.z), self.yaw_rad))
            cur_lx += w
        return out^

    def split_z(self, ratios: List[Float32]) -> List[ScopeBox]:
        """Splits this scope horizontally along local Z according to positive `ratios`."""
        var out = List[ScopeBox]()
        var sum_r = Float32(0.0)
        for i in range(len(ratios)):
            sum_r += max(Float32(0.0), ratios[i])
        if sum_r <= Float32(1.0e-6):
            out.append(self)
            return out^
        var cy = det_cos(self.yaw_rad)
        var sy = det_sin(self.yaw_rad)
        var cur_lz = -self.size.z * Float32(0.5)
        for i in range(len(ratios)):
            var d = self.size.z * (max(Float32(0.0), ratios[i]) / sum_r)
            var mid_lz = cur_lz + d * Float32(0.5)
            var ox = self.origin.x + mid_lz * sy
            var oz = self.origin.z + mid_lz * cy
            out.append(ScopeBox(Vec3(ox, self.origin.y, oz), Vec3(self.size.x, self.size.y, d), self.yaw_rad))
            cur_lz += d
        return out^

    def setback(self, inset_x: Float32, inset_z: Float32) -> ScopeBox:
        """Returns an inset `ScopeBox` shrunk along local X and Z (for upper-story tower setbacks)."""
        var nw = max(Float32(1.0), self.size.x - max(Float32(0.0), inset_x) * Float32(2.0))
        var nd = max(Float32(1.0), self.size.z - max(Float32(0.0), inset_z) * Float32(2.0))
        return ScopeBox(self.origin, Vec3(nw, self.size.y, nd), self.yaw_rad)

    def comp_side_faces(self, face_depth: Float32 = Float32(0.12)) -> List[ScopeBox]:
        """CGA `comp(f)` extraction returning all 4 oriented exterior side facade scopes (`+Z, +X, -Z, -X`)."""
        var out = List[ScopeBox](capacity=4)
        var cy = det_cos(self.yaw_rad)
        var sy = det_sin(self.yaw_rad)
        var hw = self.size.x * Float32(0.5)
        var hd = self.size.z * Float32(0.5)
        var fd = max(Float32(0.04), face_depth)
        comptime HALF_PI: Float32 = Float32(1.57079632679)
        comptime FULL_PI: Float32 = Float32(3.14159265359)

        # 0: +Z front face (local normal +Z, width = size.x)
        out.append(
            ScopeBox(
                Vec3(self.origin.x + hd * sy, self.origin.y, self.origin.z + hd * cy),
                Vec3(self.size.x, self.size.y, fd),
                self.yaw_rad,
            )
        )
        # 1: +X right face (local normal +X, width = size.z)
        out.append(
            ScopeBox(
                Vec3(self.origin.x + hw * cy, self.origin.y, self.origin.z - hw * sy),
                Vec3(self.size.z, self.size.y, fd),
                self.yaw_rad + HALF_PI,
            )
        )
        # 2: -Z back face (local normal -Z, width = size.x)
        out.append(
            ScopeBox(
                Vec3(self.origin.x - hd * sy, self.origin.y, self.origin.z - hd * cy),
                Vec3(self.size.x, self.size.y, fd),
                self.yaw_rad + FULL_PI,
            )
        )
        # 3: -X left face (local normal -X, width = size.z)
        out.append(
            ScopeBox(
                Vec3(self.origin.x - hw * cy, self.origin.y, self.origin.z + hw * sy),
                Vec3(self.size.z, self.size.y, fd),
                self.yaw_rad - HALF_PI,
            )
        )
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
    var bay_width: Float32

    def __init__(out self):
        self.stories = 2
        self.story_height = 3.6
        self.plinth_depth = 1.2
        self.roof_pitch_height = 1.6
        self.use_arcade_ground = False
        self.use_mullion_facade = True
        self.add_rooftop_hvac = False
        self.cornice_overhang = 0.28
        self.bay_width = 2.4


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
                var side_faces = fs.comp_side_faces(Float32(0.12))
                for sfi in range(len(side_faces)):
                    var sf = side_faces[sfi]
                    var fac = build_facade_mullion_spandrel_grid(
                        sf.size.x * Float32(0.92),
                        sf.size.y * Float32(0.84),
                        max(2, Int(sf.size.x / Float32(1.8))),
                        1,
                    )
                    var sf_cy = det_cos(sf.yaw_rad)
                    var sf_sy = det_sin(sf.yaw_rad)
                    var off_n = Float32(0.06)
                    _transform_mesh(
                        fac,
                        Vec3(sf.origin.x + off_n * sf_sy, sf.origin.y + sf.size.y * Float32(0.08), sf.origin.z + off_n * sf_cy),
                        sf.yaw_rad,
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


struct CgaBuildingWithInterior(Copyable, Movable):
    """Coupled portal-carved 4-sided `ScopeBox` CGA exterior facade + multi-story door-carved interior."""

    var exterior_mesh: NativeMesh
    var interior_mesh: NativeMesh
    var combined_mesh: NativeMesh
    var floorplan: FloorplanSpec
    var portals: List[PortalSpec]
    var facade_scopes: List[ScopeBox]
    var exclusion_zone: BiomeExclusionZone
    var layout_proxy: LayoutEntityProxy

    def __init__(out self):
        self.exterior_mesh = NativeMesh()
        self.interior_mesh = NativeMesh()
        self.combined_mesh = NativeMesh()
        self.floorplan = FloorplanSpec()
        self.portals = List[PortalSpec]()
        self.facade_scopes = List[ScopeBox]()
        self.exclusion_zone = BiomeExclusionZone.aabb(Vec3(), Vec3())
        self.layout_proxy = LayoutEntityProxy(0)


def load_cga_style_from_json(json_text: String) -> BuildingStyle:
    """Loads a CGA `BuildingStyle` rule specification from JSON text (data-driven CGA rule loader)."""
    var style = BuildingStyle()
    var raw = List[UInt8](capacity=json_text.byte_length())
    for b in json_text.as_bytes():
        raw.append(b)
    var doc = parse_json(raw)
    if not doc.valid or doc.root < 0:
        return style
    var r = doc.root
    var st = doc.integer(doc.object_get(r, "stories"), style.stories)
    style.stories = max(1, min(12, st))
    style.story_height = max(Float32(2.4), Float32(doc.number(doc.object_get(r, "story_height"), Float64(style.story_height))))
    style.plinth_depth = max(Float32(0.0), Float32(doc.number(doc.object_get(r, "plinth_depth"), Float64(style.plinth_depth))))
    style.roof_pitch_height = max(Float32(0.0), Float32(doc.number(doc.object_get(r, "roof_pitch_height"), Float64(style.roof_pitch_height))))
    style.bay_width = max(Float32(1.4), Float32(doc.number(doc.object_get(r, "bay_width"), Float64(style.bay_width))))
    style.use_arcade_ground = doc.boolean(doc.object_get(r, "use_arcade_ground"), style.use_arcade_ground)
    style.use_mullion_facade = doc.boolean(doc.object_get(r, "use_mullion_facade"), style.use_mullion_facade)
    return style


def eval_cga_program_json(
    json_text: String,
    scope: ScopeBox,
    include_interior: Bool = True,
    seed: Int = 42,
    entity_id: Int = 1,
) -> CgaBuildingWithInterior:
    """Data-driven CGA entry point: loads JSON CGA rules and evaluates portal-carved facades + interiors."""
    var style = load_cga_style_from_json(json_text)
    return eval_cga_building_facades(scope, style, include_interior, 5, seed, entity_id)


def eval_cga_building_facades(
    scope: ScopeBox,
    style: BuildingStyle = BuildingStyle(),
    include_interior: Bool = True,
    room_count: Int = 5,
    seed: Int = 42,
    entity_id: Int = 1,
) -> CgaBuildingWithInterior:
    """Evaluates a portal-carved 4-sided `ScopeBox` CGA split/repeat/setback facade grammar coupled to
    multi-story door-carved `FloorplanSpec` floorplates and stairwell cores."""
    var out = CgaBuildingWithInterior()
    var w = max(Float32(6.0), scope.size.x)
    var d = max(Float32(6.0), scope.size.z)
    var stories = max(1, min(10, style.stories))
    var sh = max(Float32(2.8), style.story_height)
    var total_h = Float32(stories) * sh
    var body_scope = ScopeBox(scope.origin, Vec3(w, total_h, d), scope.yaw_rad)
    out.facade_scopes = body_scope.comp_side_faces(Float32(0.16))

    # 1. Generate multi-story door-carved floorplates + stairwell core FIRST to extract exact PortalSpecs
    out.floorplan = generate_floorplan_for_footprint(
        "cga_interior_" + String(entity_id),
        max(Float32(5.2), w - Float32(0.4)),
        max(Float32(5.2), d - Float32(0.4)),
        sh,
        room_count,
        seed,
        front_entry_pos_z=True,
    )
    var ms = build_multistory_floorplan_mesh(
        out.floorplan, stories, min(Float32(2.2), sh - Float32(0.4)), include_stairwell=True
    )
    out.portals = ms[1].copy()

    # 2. Portal-carved 4-sided CGA facade shell + foundation plinth + upper setback + roof
    var ext_parts = List[NativeMesh]()
    if style.plinth_depth > Float32(0.05):
        var plinth = box(w + Float32(0.25), style.plinth_depth, d + Float32(0.25))
        _transform_mesh(plinth, Vec3(scope.origin.x, scope.origin.y - style.plinth_depth * Float32(0.5), scope.origin.z), scope.yaw_rad)
        ext_parts.append(plinth^)

    var bay_w = max(Float32(1.4), style.bay_width) if style.bay_width > Float32(0.5) else Float32(2.4)
    var shell = build_4sided_cga_facade_shell(
        w, total_h, d, stories, bay_w, True, Float32(1.8), out.portals
    )
    _transform_mesh(shell, scope.origin, scope.yaw_rad)
    ext_parts.append(shell^)

    if stories >= 3:
        var top_setback = body_scope.setback(w * Float32(0.14), d * Float32(0.14))
        var penthouse_h = sh * Float32(0.85)
        var pent = build_4sided_cga_facade_shell(
            top_setback.size.x, penthouse_h, top_setback.size.z, 1, Float32(2.2), False, Float32(1.2)
        )
        _transform_mesh(pent, Vec3(scope.origin.x, scope.origin.y + total_h, scope.origin.z), scope.yaw_rad)
        ext_parts.append(pent^)
        var pent_roof = box(top_setback.size.x + Float32(0.3), Float32(0.24), top_setback.size.z + Float32(0.3))
        _transform_mesh(
            pent_roof,
            Vec3(scope.origin.x, scope.origin.y + total_h + penthouse_h + Float32(0.12), scope.origin.z),
            scope.yaw_rad,
        )
        ext_parts.append(pent_roof^)
    else:
        var flat_roof = box(w + Float32(0.3), Float32(0.24), d + Float32(0.3))
        _transform_mesh(flat_roof, Vec3(scope.origin.x, scope.origin.y + total_h + Float32(0.12), scope.origin.z), scope.yaw_rad)
        ext_parts.append(flat_roof^)

    out.exterior_mesh = merge(ext_parts)
    out.exterior_mesh.ensure_bounds()

    if include_interior:
        var int_mesh = ms[0].copy()
        var nv = int_mesh.vertex_count()
        var half_fw = out.floorplan.footprint_w_m * Float32(0.5)
        var half_fh = out.floorplan.footprint_h_m * Float32(0.5)
        for vi in range(nv):
            int_mesh.positions[vi * 3] -= half_fw
            int_mesh.positions[vi * 3 + 2] -= half_fh
        _transform_mesh(int_mesh, scope.origin, scope.yaw_rad)
        out.interior_mesh = int_mesh^
        var comb = List[NativeMesh]()
        comb.append(out.exterior_mesh.copy())
        comb.append(out.interior_mesh.copy())
        out.combined_mesh = merge(comb)
    else:
        out.combined_mesh = out.exterior_mesh.copy()

    var lo = Vec3(scope.origin.x - w * Float32(0.55), scope.origin.y - style.plinth_depth, scope.origin.z - d * Float32(0.55))
    var hi = Vec3(scope.origin.x + w * Float32(0.55), scope.origin.y + total_h + sh, scope.origin.z + d * Float32(0.55))
    out.exclusion_zone = BiomeExclusionZone.aabb(lo, hi)
    out.layout_proxy = LayoutEntityProxy(
        entity_id=entity_id,
        name="cga_building_" + String(entity_id),
        position=(lo + hi) * Float32(0.5),
        rotation=_yaw_quat(scope.yaw_rad),
        scale=Vec3(1.0, 1.0, 1.0),
        local_half_extents=(hi - lo) * Float32(0.5),
        movable=False,
    )
    return out^


def _merge_wfc_building_rects(
    placements: List[WfcPlacement],
    grid: WfcGrid3D,
) -> List[Tuple[Int, Int, Int]]:
    """Greedily merges adjacent same-role/same-floor WFC building placements (and honors tile
    `footprint_xz` via `grid.anchor_ids` so adjacent identical multi-cell instances never alias)
    into multi-cell `(placement_idx, span_x, span_z)` building rects."""
    var n = len(placements)
    var used = List[Bool](length=n, fill=False)
    var out = List[Tuple[Int, Int, Int]]()
    var has_anchors = len(grid.anchor_ids) == grid.nx * grid.ny * grid.nz
    for i in range(n):
        if used[i]:
            continue
        ref p = placements[i]
        var is_bldg = p.role == WFC_ROLE_HOUSE or p.role == WFC_ROLE_ARCADE
        var fx = 1
        var fz = 1
        if p.tile_id >= 0 and p.tile_id < len(grid.tileset.tiles):
            fx = max(1, grid.tileset.tiles[p.tile_id].footprint_xz[0])
            fz = max(1, grid.tileset.tiles[p.tile_id].footprint_xz[1])
        var p_aid = -1
        if (
            has_anchors
            and p.grid_x >= 0 and p.grid_x < grid.nx
            and p.grid_y >= 0 and p.grid_y < grid.ny
            and p.grid_z >= 0 and p.grid_z < grid.nz
        ):
            p_aid = grid.anchor_ids[grid._idx(p.grid_x, p.grid_y, p.grid_z)]
        used[i] = True
        # Consume follower cells belonging to the exact same multi-cell tile instance `(p_aid)`
        if fx > 1 or fz > 1:
            if p_aid >= 0:
                var max_gx = p.grid_x
                var max_gz = p.grid_z
                for j in range(i + 1, n):
                    if used[j]:
                        continue
                    ref q = placements[j]
                    if (
                        q.grid_x >= 0 and q.grid_x < grid.nx
                        and q.grid_y >= 0 and q.grid_y < grid.ny
                        and q.grid_z >= 0 and q.grid_z < grid.nz
                    ):
                        var q_aid = grid.anchor_ids[grid._idx(q.grid_x, q.grid_y, q.grid_z)]
                        if q_aid == p_aid and q.tile_id == p.tile_id and q.grid_y == p.grid_y:
                            used[j] = True
                            if q.grid_x > max_gx:
                                max_gx = q.grid_x
                            if q.grid_z > max_gz:
                                max_gz = q.grid_z
                var span_x = max(1, min(fx, max_gx - p.grid_x + 1))
                var span_z = max(1, min(fz, max_gz - p.grid_z + 1))
                out.append((i, span_x, span_z))
            else:
                for j in range(i + 1, n):
                    if used[j]:
                        continue
                    ref q = placements[j]
                    if (
                        q.tile_id == p.tile_id
                        and q.grid_y == p.grid_y
                        and q.grid_x >= p.grid_x
                        and q.grid_x < p.grid_x + fx
                        and q.grid_z >= p.grid_z
                        and q.grid_z < p.grid_z + fz
                    ):
                        used[j] = True
                out.append((i, fx, fz))
            continue
        if not is_bldg:
            out.append((i, fx, fz))
            continue
        # Try extending along +X if an unused unanchored same-role placement sits at (grid_x + span_x, grid_y, grid_z)
        var span_x = fx
        var span_z = fz
        for j in range(i + 1, n):
            if used[j]:
                continue
            ref q = placements[j]
            var q_aid = -1
            if (
                has_anchors
                and q.grid_x >= 0 and q.grid_x < grid.nx
                and q.grid_y >= 0 and q.grid_y < grid.ny
                and q.grid_z >= 0 and q.grid_z < grid.nz
            ):
                q_aid = grid.anchor_ids[grid._idx(q.grid_x, q.grid_y, q.grid_z)]
            if (
                q_aid < 0
                and q.role == p.role
                and q.grid_y == p.grid_y
                and q.grid_z == p.grid_z
                and q.grid_x == p.grid_x + span_x
            ):
                used[j] = True
                span_x += 1
        out.append((i, span_x, span_z))
    return out^


@always_inline
def _is_wfc_building_role(role: Int) -> Bool:
    return role == WFC_ROLE_HOUSE or role == WFC_ROLE_ARCADE or role == WFC_ROLE_TOWER


def _group_wfc_building_stacks(
    placements: List[WfcPlacement],
    rects: List[Tuple[Int, Int, Int]],
) -> List[Tuple[Int, Int, Int, Int]]:
    """Groups vertically stacked `WFC_ROLE_HOUSE`/`WFC_ROLE_ARCADE`/`WFC_ROLE_TOWER` building rects
    into multi-story `(base_rect_idx, span_x, span_z, stories)` stacks for portal-carved CGA +
    `FloorplanSpec` interior synthesis (`#078`)."""
    var n = len(rects)
    var bldg_order = List[Int]()
    for ri in range(n):
        var p_idx = rects[ri][0]
        if _is_wfc_building_role(placements[p_idx].role):
            bldg_order.append(ri)

    # Insertion-sort building rects by ascending (grid_y, grid_z, grid_x)
    for i in range(1, len(bldg_order)):
        var key_ri = bldg_order[i]
        ref kp = placements[rects[key_ri][0]]
        var j = i - 1
        while j >= 0:
            ref jp = placements[rects[bldg_order[j]][0]]
            var gt = (
                jp.grid_y > kp.grid_y
                or (jp.grid_y == kp.grid_y and jp.grid_z > kp.grid_z)
                or (jp.grid_y == kp.grid_y and jp.grid_z == kp.grid_z and jp.grid_x > kp.grid_x)
            )
            if not gt:
                break
            bldg_order[j + 1] = bldg_order[j]
            j -= 1
        bldg_order[j + 1] = key_ri

    var consumed = List[Bool](length=n, fill=False)
    var stacks = List[Tuple[Int, Int, Int, Int]]()
    for oi in range(len(bldg_order)):
        var ri = bldg_order[oi]
        if consumed[ri]:
            continue
        consumed[ri] = True
        ref p = placements[rects[ri][0]]
        var sx = rects[ri][1]
        var sz = rects[ri][2]
        var max_gy = p.grid_y
        while True:
            var next_gy = max_gy + 1
            var found_upper = False
            for oj in range(oi + 1, len(bldg_order)):
                var rj = bldg_order[oj]
                if consumed[rj]:
                    continue
                ref q = placements[rects[rj][0]]
                if q.grid_y != next_gy:
                    continue
                var qsx = rects[rj][1]
                var qsz = rects[rj][2]
                var overlap_x = q.grid_x < (p.grid_x + sx) and (q.grid_x + qsx) > p.grid_x
                var overlap_z = q.grid_z < (p.grid_z + sz) and (q.grid_z + qsz) > p.grid_z
                if overlap_x and overlap_z:
                    consumed[rj] = True
                    found_upper = True
            if found_upper:
                max_gy = next_gy
            else:
                break
        var stories = max(1, max_gy - p.grid_y + 1)
        stacks.append((ri, sx, sz, stories))
    return stacks^


def build_wfc_settlement_mesh(
    grid: WfcGrid3D,
    res: WfcSolveResult,
    origin: Vec3 = Vec3(),
    cell_size: Float32 = 6.0,
    story_height: Float32 = 4.0,
    include_interiors: Bool = False,
) -> NativeMesh:
    """Converts a solved `WfcGrid3D` settlement with multi-cell `footprint_xz` merging into a clean `NativeMesh`.
    When `include_interiors=True`, groups stacked building footprints into multi-story `ScopeBox`es and
    dispatches them to `eval_cga_building_facades` + `FloorplanSpec` portal-carved interiors (`#078`)."""
    var placements = grid.to_placements(res, origin, cell_size, story_height)
    var rects = _merge_wfc_building_rects(placements, grid)
    var parts = List[NativeMesh]()
    if include_interiors:
        for ri in range(len(rects)):
            var i = rects[ri][0]
            ref p = placements[i]
            if p.role == WFC_ROLE_STREET or p.role == WFC_ROLE_PLAZA:
                var slab = box(p.cell_size, Float32(0.24), p.cell_size)
                _transform_mesh(slab, Vec3(p.position.x, p.position.y - Float32(0.12), p.position.z), p.yaw_rad)
                parts.append(slab^)
            elif p.role == WFC_ROLE_ROOF:
                var roof = _make_pitched_roof_mesh(p.cell_size * Float32(0.9), Float32(1.8), p.cell_size * Float32(0.9))
                _transform_mesh(roof, p.position, p.yaw_rad)
                parts.append(roof^)
        var stacks = _group_wfc_building_stacks(placements, rects)
        for si in range(len(stacks)):
            var ri = stacks[si][0]
            var sx = stacks[si][1]
            var sz = stacks[si][2]
            var n_stories = stacks[si][3]
            var i = rects[ri][0]
            ref p = placements[i]
            var center = Vec3(
                p.position.x + Float32(sx - 1) * p.cell_size * Float32(0.5),
                p.position.y,
                p.position.z + Float32(sz - 1) * p.cell_size * Float32(0.5),
            )
            var eff_sh = max(Float32(2.8), story_height)
            var bw = max(Float32(6.0), p.cell_size * (Float32(sx) - Float32(0.16)))
            var bd = max(Float32(6.0), p.cell_size * (Float32(sz) - Float32(0.16)))
            if p.role == WFC_ROLE_TOWER and sx == 1 and sz == 1:
                bw = max(Float32(6.0), p.cell_size * Float32(0.84))
                bd = max(Float32(6.0), p.cell_size * Float32(0.84))
            var st = BuildingStyle()
            st.stories = n_stories
            st.story_height = eff_sh
            st.plinth_depth = Float32(0.8) if p.grid_y == 0 else Float32(0.0)
            st.roof_pitch_height = Float32(0.0)
            st.use_arcade_ground = (p.role == WFC_ROLE_ARCADE)
            st.use_mullion_facade = True
            var yaw = p.yaw_rad if (sx == 1 and sz == 1) else Float32(0.0)
            var cga_seed = p.grid_x * 97 + p.grid_z * 31 + p.grid_y * 7 + si + 1
            var b = eval_cga_building_facades(
                ScopeBox(center, Vec3(bw, Float32(n_stories) * eff_sh, bd), yaw),
                st,
                include_interior=True,
                room_count=4,
                seed=cga_seed,
                entity_id=si + 1,
            )
            parts.append(b.combined_mesh.copy())
        if len(parts) == 0:
            return NativeMesh()
        return merge(parts)

    for ri in range(len(rects)):
        var i = rects[ri][0]
        var sx = rects[ri][1]
        var sz = rects[ri][2]
        ref p = placements[i]
        var center = Vec3(
            p.position.x + Float32(sx - 1) * p.cell_size * Float32(0.5),
            p.position.y,
            p.position.z + Float32(sz - 1) * p.cell_size * Float32(0.5),
        )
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
            var bw = p.cell_size * (Float32(sx) - Float32(0.16))
            var bd = p.cell_size * (Float32(sz) - Float32(0.16))
            var b = synthesize_split_grammar_building(
                ScopeBox(center, Vec3(bw, story_height, bd), p.yaw_rad if (sx == 1 and sz == 1) else Float32(0.0)),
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
    include_interiors: Bool = False,
) -> NativeMesh:
    """Converts a solved `WfcGrid3D` with multi-cell `footprint_xz` merging into a terrain-conforming `NativeMesh`.
    When `include_interiors=True`, groups stacked building footprints into multi-story `ScopeBox`es and
    dispatches them to `eval_cga_building_facades` + `FloorplanSpec` portal-carved interiors (`#078`)."""
    var placements = grid.to_placements_on_terrain(res, terrain, origin, cell_size, story_height, max_slope)
    var rects = _merge_wfc_building_rects(placements, grid)
    var parts = List[NativeMesh]()
    if include_interiors:
        for ri in range(len(rects)):
            var i = rects[ri][0]
            var sx = rects[ri][1]
            var sz = rects[ri][2]
            ref p = placements[i]
            if p.role == WFC_ROLE_STREET or p.role == WFC_ROLE_PLAZA:
                var center = Vec3(
                    p.position.x + Float32(sx - 1) * p.cell_size * Float32(0.5),
                    p.position.y,
                    p.position.z + Float32(sz - 1) * p.cell_size * Float32(0.5),
                )
                var half_x = p.cell_size * Float32(sx) * Float32(0.45)
                var half_z = p.cell_size * Float32(sz) * Float32(0.45)
                var h00 = terrain.sample_height(center.x - half_x, center.z - half_z)
                var h10 = terrain.sample_height(center.x + half_x, center.z - half_z)
                var h01 = terrain.sample_height(center.x - half_x, center.z + half_z)
                var h11 = terrain.sample_height(center.x + half_x, center.z + half_z)
                var min_corner = min(min(h00, h10), min(h01, h11))
                var plinth_d = max(Float32(0.8), (center.y - min_corner) + Float32(0.55))
                var slab_h = max(Float32(0.28), plinth_d * Float32(0.65))
                var slab = box(p.cell_size, slab_h, p.cell_size)
                _transform_mesh(slab, Vec3(p.position.x, p.position.y - slab_h * Float32(0.45), p.position.z), p.yaw_rad)
                parts.append(slab^)
            elif p.role == WFC_ROLE_ROOF:
                var roof = _make_pitched_roof_mesh(p.cell_size * Float32(0.9), Float32(1.8), p.cell_size * Float32(0.9))
                _transform_mesh(roof, p.position, p.yaw_rad)
                parts.append(roof^)
        var stacks = _group_wfc_building_stacks(placements, rects)
        for si in range(len(stacks)):
            var ri = stacks[si][0]
            var sx = stacks[si][1]
            var sz = stacks[si][2]
            var n_stories = stacks[si][3]
            var i = rects[ri][0]
            ref p = placements[i]
            var center = Vec3(
                p.position.x + Float32(sx - 1) * p.cell_size * Float32(0.5),
                p.position.y,
                p.position.z + Float32(sz - 1) * p.cell_size * Float32(0.5),
            )
            var half_x = p.cell_size * Float32(sx) * Float32(0.45)
            var half_z = p.cell_size * Float32(sz) * Float32(0.45)
            var h00 = terrain.sample_height(center.x - half_x, center.z - half_z)
            var h10 = terrain.sample_height(center.x + half_x, center.z - half_z)
            var h01 = terrain.sample_height(center.x - half_x, center.z + half_z)
            var h11 = terrain.sample_height(center.x + half_x, center.z + half_z)
            var min_corner = min(min(h00, h10), min(h01, h11))
            var plinth_d = max(Float32(0.8), (center.y - min_corner) + Float32(0.55))
            var eff_sh = max(Float32(2.8), story_height)
            var bw = max(Float32(6.0), p.cell_size * (Float32(sx) - Float32(0.16)))
            var bd = max(Float32(6.0), p.cell_size * (Float32(sz) - Float32(0.16)))
            if p.role == WFC_ROLE_TOWER and sx == 1 and sz == 1:
                bw = max(Float32(6.0), p.cell_size * Float32(0.84))
                bd = max(Float32(6.0), p.cell_size * Float32(0.84))
            var st = BuildingStyle()
            st.stories = n_stories
            st.story_height = eff_sh
            st.plinth_depth = plinth_d if p.grid_y == 0 else Float32(0.0)
            st.roof_pitch_height = Float32(0.0)
            st.use_arcade_ground = (p.role == WFC_ROLE_ARCADE)
            st.use_mullion_facade = True
            var yaw = p.yaw_rad if (sx == 1 and sz == 1) else Float32(0.0)
            var cga_seed = p.grid_x * 97 + p.grid_z * 31 + p.grid_y * 7 + si + 1
            var b = eval_cga_building_facades(
                ScopeBox(center, Vec3(bw, Float32(n_stories) * eff_sh, bd), yaw),
                st,
                include_interior=True,
                room_count=4,
                seed=cga_seed,
                entity_id=si + 1,
            )
            parts.append(b.combined_mesh.copy())
        if len(parts) == 0:
            return NativeMesh()
        return merge(parts)

    for ri in range(len(rects)):
        var i = rects[ri][0]
        var sx = rects[ri][1]
        var sz = rects[ri][2]
        ref p = placements[i]
        var center = Vec3(
            p.position.x + Float32(sx - 1) * p.cell_size * Float32(0.5),
            p.position.y,
            p.position.z + Float32(sz - 1) * p.cell_size * Float32(0.5),
        )
        var half_x = p.cell_size * Float32(sx) * Float32(0.45)
        var half_z = p.cell_size * Float32(sz) * Float32(0.45)
        var h00 = terrain.sample_height(center.x - half_x, center.z - half_z)
        var h10 = terrain.sample_height(center.x + half_x, center.z - half_z)
        var h01 = terrain.sample_height(center.x - half_x, center.z + half_z)
        var h11 = terrain.sample_height(center.x + half_x, center.z + half_z)
        var min_corner = min(min(h00, h10), min(h01, h11))
        var plinth_d = max(Float32(0.8), (center.y - min_corner) + Float32(0.55))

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
            var bw = p.cell_size * (Float32(sx) - Float32(0.16))
            var bd = p.cell_size * (Float32(sz) - Float32(0.16))
            var b = synthesize_split_grammar_building(
                ScopeBox(center, Vec3(bw, story_height, bd), p.yaw_rad if (sx == 1 and sz == 1) else Float32(0.0)),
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
