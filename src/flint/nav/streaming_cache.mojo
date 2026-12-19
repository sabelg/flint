"""Dynamic Streaming Destruction NavMesh Tile Cache (`flint.nav.streaming_cache`, v5).

Jobified 2D spatial-hash NavMesh tile cache reacting live in `< 2` frames to:
  - Voronoi `DestructibleComponent` wall/tower breach bounds (`NavDirtyBoundsEvent`)
  - Procedural spline bridge spans (`SplineBridgeSpan`)
  - Runtime/Studio SDF CSG brush edits (`notify_sdf_edit_bounds`)

On every budgeted rebuild (`max_tiles_per_frame`, dispatched across `JobPool` via
`run_parallel_ctx`), dirty tiles re-voxelize live `PhysicsWorld` geometry, synthesize
walkable breach polygons across newly opened gaps, automatically probe vault/mantle
`OffMeshLink`s via `ParkourSolver`, and splice stitched polygons + portals into the
live `NavMesh` while bumping `NavMesh.epoch` for instant enemy squad re-routing.

100% Pure Mojo 1.2 — zero C/C++ wrapper libraries, zero ML imports.
"""
from std.collections import Dict, List
from std.math import abs, floor, isfinite, max, min, sqrt
from flint.app.engine_app import Resource
from flint.core.jobs import JobPool, run_parallel_ctx
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import comp_hash64
from flint.nav.navmesh import (
    NAV_AREA_WALKABLE,
    NAV_FLAG_WALK,
    NavConvexVolume,
    NavMesh,
    NavMeshConfig,
    NavObstacle,
    NavPath,
    NavPoly,
    OFFMESH_CLIMB,
    OFFMESH_DROP,
    OFFMESH_JUMP,
    OffMeshLink,
)
from flint.nav.pathfollow import NavMeshSet
from flint.physics.character import CharacterController, CharacterControllerConfig
from flint.physics.destruction import (
    DestructibleComponent,
    DestructionQueueResource,
    NavDirtyBoundsEvent,
)
from flint.physics.shapes_v5 import COMPOUND_CHILD_BOX, COMPOUND_CHILD_CONVEX
from flint.physics.world import (
    BODY_MOTION_DYNAMIC,
    BODY_SHAPE_BOX,
    BODY_SHAPE_COMPOUND,
    BODY_SHAPE_CONVEX_HULL,
    BODY_SHAPE_HEIGHTFIELD,
    BODY_SHAPE_MESH_BVH8,
    PhysicsWorld,
)
from flint.traversal.parkour import (
    PARKOUR_LEDGE_MANTLE,
    PARKOUR_VAULT,
    ParkourConfig,
    ParkourSolver,
)

comptime FLNAVT_BLOB_TAG: UInt32 = fourcc("FLNT")
comptime FLNAVT_BLOB_VERSION: Int = 2

comptime TILE_PRIO_NORMAL: Int = 1
comptime TILE_PRIO_SDF_EDIT: Int = 2
comptime TILE_PRIO_BRIDGE: Int = 3
comptime TILE_PRIO_BREACH: Int = 4

# Area tag for dynamically opened Voronoi breach polygons and spline bridge decks
comptime NAV_AREA_BREACH: UInt8 = 2
comptime NAV_AREA_BRIDGE: UInt8 = 3

# Off-mesh link kinds aligned with NavMesh (`OFFMESH_JUMP=0`, `OFFMESH_DROP=1`, `OFFMESH_CLIMB=2`)
comptime OFFMESH_VAULT: UInt8 = OFFMESH_JUMP
comptime OFFMESH_MANTLE: UInt8 = OFFMESH_CLIMB


@always_inline
def _fin3(v: Vec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


@always_inline
def _tile_coord(x: Float32, tile_size_m: Float32) -> Int:
    if not isfinite(x) or not isfinite(tile_size_m) or tile_size_m <= Float32(1.0e-3):
        return 0
    return Int(floor(Float64(x) / Float64(tile_size_m)))


@always_inline
def _tile_key(tx: Int, tz: Int) -> Int64:
    """Packs signed `(tx, tz)` coordinates into a collision-free 64-bit hash key (`#087`)."""
    var ux = UInt64(Int64(tx)) & UInt64(0xFFFFFFFF)
    var uz = UInt64(Int64(tz)) & UInt64(0xFFFFFFFF)
    return Int64((ux << UInt64(32)) | uz)


@always_inline
def _aabb_overlap_xz(
    ax0: Float32, az0: Float32, ax1: Float32, az1: Float32,
    bx0: Float32, bz0: Float32, bx1: Float32, bz1: Float32,
) -> Bool:
    return ax0 <= bx1 and ax1 >= bx0 and az0 <= bz1 and az1 >= bz0


def _append_box_tris_local(
    pos: Vec3,
    rot: Quat,
    he: Vec3,
    mut tri_a: List[Vec3],
    mut tri_b: List[Vec3],
    mut tri_c: List[Vec3],
):
    var x = he.x
    var y = he.y
    var z = he.z
    var c0 = pos + rot.rotate(Vec3(-x, -y, -z))
    var c1 = pos + rot.rotate(Vec3(x, -y, -z))
    var c2 = pos + rot.rotate(Vec3(x, y, -z))
    var c3 = pos + rot.rotate(Vec3(-x, y, -z))
    var c4 = pos + rot.rotate(Vec3(-x, -y, z))
    var c5 = pos + rot.rotate(Vec3(x, -y, z))
    var c6 = pos + rot.rotate(Vec3(x, y, z))
    var c7 = pos + rot.rotate(Vec3(-x, y, z))

    # +Y top
    tri_a.append(c3); tri_b.append(c7); tri_c.append(c6)
    tri_a.append(c3); tri_b.append(c6); tri_c.append(c2)
    # -Y bottom
    tri_a.append(c0); tri_b.append(c1); tri_c.append(c5)
    tri_a.append(c0); tri_b.append(c5); tri_c.append(c4)
    # +X
    tri_a.append(c1); tri_b.append(c2); tri_c.append(c6)
    tri_a.append(c1); tri_b.append(c6); tri_c.append(c5)
    # -X
    tri_a.append(c0); tri_b.append(c4); tri_c.append(c7)
    tri_a.append(c0); tri_b.append(c7); tri_c.append(c3)
    # +Z
    tri_a.append(c4); tri_b.append(c5); tri_c.append(c6)
    tri_a.append(c4); tri_b.append(c6); tri_c.append(c7)
    # -Z
    tri_a.append(c0); tri_b.append(c3); tri_c.append(c2)
    tri_a.append(c0); tri_b.append(c2); tri_c.append(c1)


def _make_walkable_quad_poly(
    x0: Float32,
    z0: Float32,
    x1: Float32,
    z1: Float32,
    y: Float32,
    area: UInt8,
    region_id: Int32,
) -> NavPoly:
    var p = NavPoly()
    var lo_x = min(x0, x1)
    var hi_x = max(x0, x1)
    var lo_z = min(z0, z1)
    var hi_z = max(z0, z1)
    p.verts.append(Vec3(lo_x, y, lo_z))
    p.verts.append(Vec3(hi_x, y, lo_z))
    p.verts.append(Vec3(hi_x, y, hi_z))
    p.verts.append(Vec3(lo_x, y, hi_z))
    p.center = Vec3((lo_x + hi_x) * Float32(0.5), y, (lo_z + hi_z) * Float32(0.5))
    p.plane_n = Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
    p.plane_d = y
    p.area = area
    p.base_area = area
    p.area_cost = Float32(1.0)
    p.region_id = region_id
    return p^


@fieldwise_init
struct StreamingNavConfig(Copyable, ImplicitlyCopyable, Movable):
    """Configuration for `StreamingNavTileCache`."""
    var tile_world_size: Float32
    var cell_size: Float32
    var cell_height: Float32
    var stream_radius_m: Float32
    var max_cached_tiles: Int
    var max_tiles_per_frame: Int
    var tile_pad_m: Float32
    var auto_parkour_links: Bool
    var max_parkour_links_per_tile: Int
    var nav_cfg: NavMeshConfig
    var parkour_cfg: ParkourConfig

    def __init__(out self):
        self.tile_world_size = 8.0
        self.cell_size = 0.25
        self.cell_height = 0.10
        self.stream_radius_m = 48.0
        self.max_cached_tiles = 128
        self.max_tiles_per_frame = 2
        self.tile_pad_m = 1.0
        self.auto_parkour_links = True
        self.max_parkour_links_per_tile = 8
        self.nav_cfg = NavMeshConfig()
        self.nav_cfg.cell_size = 0.25
        self.nav_cfg.cell_height = 0.10
        self.nav_cfg.tile_size = 16
        self.parkour_cfg = ParkourConfig()


@fieldwise_init
struct BreachFootprint(Copyable, ImplicitlyCopyable, Movable):
    """World-space footprint of a Voronoi wall/structure breach or rubble zone."""
    var id: Int
    var bounds_min: Vec3
    var bounds_max: Vec3
    var floor_y: Float32
    var rubble_height: Float32
    var active: Bool


@fieldwise_init
struct SplineBridgeSpan(Copyable, ImplicitlyCopyable, Movable):
    """Walkable spline bridge deck span registered with `StreamingNavTileCache`."""
    var id: Int
    var start: Vec3
    var end: Vec3
    var half_width: Float32
    var arch_height: Float32
    var segments: Int
    var active: Bool


@fieldwise_init
struct SdfEditFootprint(Copyable, ImplicitlyCopyable, Movable):
    """World-space AABB of a runtime or Studio SDF brush modification."""
    var id: Int
    var bounds_min: Vec3
    var bounds_max: Vec3
    var active: Bool


struct StreamingNavTile(Copyable, Movable):
    """One cached `(tx, tz)` streaming NavMesh tile with breach polygons & auto-parkour links."""
    var tx: Int
    var tz: Int
    var world_min: Vec3
    var world_max: Vec3
    var dirty: Bool
    var priority: Int
    var last_used_frame: Int
    var build_epoch: Int
    var dirty_frame: Int
    var rebuild_latency_frames: Int
    var has_breach: Bool
    var has_bridge: Bool
    var has_sdf_edit: Bool
    var polys: List[NavPoly]
    var breach_poly_count: Int
    var auto_links: List[OffMeshLink]

    def __init__(out self, tx: Int = 0, tz: Int = 0, tile_world_size: Float32 = 8.0):
        self.tx = tx
        self.tz = tz
        var x0 = Float32(tx) * tile_world_size
        var z0 = Float32(tz) * tile_world_size
        self.world_min = Vec3(x0, Float32(-64.0), z0)
        self.world_max = Vec3(x0 + tile_world_size, Float32(64.0), z0 + tile_world_size)
        self.dirty = True
        self.priority = TILE_PRIO_NORMAL
        self.last_used_frame = 0
        self.build_epoch = 0
        self.dirty_frame = 0
        self.rebuild_latency_frames = 0
        self.has_breach = False
        self.has_bridge = False
        self.has_sdf_edit = False
        self.polys = List[NavPoly]()
        self.breach_poly_count = 0
        self.auto_links = List[OffMeshLink]()

    def write_blob(self, mut w: BlobWriter):
        """Serializes this tile to `.flnavt` binary format for instant open-world streaming."""
        w.begin(FLNAVT_BLOB_TAG, FLNAVT_BLOB_VERSION)
        w.integer(self.tx)
        w.integer(self.tz)
        w.vec3(self.world_min)
        w.vec3(self.world_max)
        w.integer(self.build_epoch)
        w.boolean(self.has_breach)
        w.boolean(self.has_bridge)
        w.boolean(self.has_sdf_edit)
        w.integer(self.breach_poly_count)
        w.integer(len(self.polys))
        for i in range(len(self.polys)):
            ref p = self.polys[i]
            w.integer(len(p.verts))
            for vi in range(len(p.verts)):
                w.vec3(p.verts[vi])
            w.vec3(p.center)
            w.vec3(p.plane_n)
            w.f32(p.plane_d)
            w.f32(p.area_cost)
            w.integer(Int(p.region_id))
            w.u8(p.area)
            w.u8(p.base_area)
        w.integer(len(self.auto_links))
        for i in range(len(self.auto_links)):
            ref l = self.auto_links[i]
            w.integer(l.id)
            w.vec3(l.start_pos)
            w.vec3(l.end_pos)
            w.f32(l.radius)
            w.u8(l.kind)
            w.boolean(l.bidirectional)
            w.f32(l.cost_scale)
        w.end()

    @staticmethod
    def read_blob(mut r: BlobReader) raises -> StreamingNavTile:
        """Restores a cached `.flnavt` tile blob (v1 and v2 with persisted `base_area`)."""
        var ver = r.enter(FLNAVT_BLOB_TAG, FLNAVT_BLOB_VERSION)
        var tx = r.integer()
        var tz = r.integer()
        var tile = StreamingNavTile(tx, tz)
        tile.world_min = r.vec3()
        tile.world_max = r.vec3()
        tile.build_epoch = r.integer()
        tile.has_breach = r.boolean()
        tile.has_bridge = r.boolean()
        tile.has_sdf_edit = r.boolean()
        tile.breach_poly_count = r.integer()
        var n_polys = r.integer()
        if r.failed or n_polys < 0 or n_polys > 65536:
            raise Error("StreamingNavTile.read_blob: invalid poly count")
        for _ in range(n_polys):
            var p = NavPoly()
            var nv = r.integer()
            if r.failed or nv < 0 or nv > 64:
                raise Error("StreamingNavTile.read_blob: invalid vert count")
            for _ in range(nv):
                p.verts.append(r.vec3())
            p.center = r.vec3()
            p.plane_n = r.vec3()
            p.plane_d = r.f32()
            p.area_cost = r.f32()
            p.region_id = Int32(r.integer())
            p.area = r.u8()
            p.base_area = r.u8() if ver >= 2 else p.area
            tile.polys.append(p^)
        var n_links = r.integer()
        if r.failed or n_links < 0 or n_links > 4096:
            raise Error("StreamingNavTile.read_blob: invalid link count")
        for _ in range(n_links):
            var lid = r.integer()
            var sp = r.vec3()
            var ep = r.vec3()
            var rad = r.f32()
            var kind = r.u8()
            var bidi = r.boolean()
            var cscale = r.f32()
            tile.auto_links.append(OffMeshLink(lid, sp, ep, rad, kind, bidi, cscale))
        tile.dirty = False
        r.leave()
        return tile^


struct _TileBuildJobItem(Copyable, Movable):
    var tile_slot: Int
    var tx: Int
    var tz: Int
    var x0: Float32
    var z0: Float32
    var x1: Float32
    var z1: Float32
    var tri_a: List[Vec3]
    var tri_b: List[Vec3]
    var tri_c: List[Vec3]
    var obstacles: List[NavObstacle]
    var area_volumes: List[NavConvexVolume]
    var out_polys: List[NavPoly]
    var out_breach_polys: Int
    var out_links: List[OffMeshLink]

    def __init__(out self, tile_slot: Int, tx: Int, tz: Int, x0: Float32, z0: Float32, x1: Float32, z1: Float32):
        self.tile_slot = tile_slot
        self.tx = tx
        self.tz = tz
        self.x0 = x0
        self.z0 = z0
        self.x1 = x1
        self.z1 = z1
        self.tri_a = List[Vec3]()
        self.tri_b = List[Vec3]()
        self.tri_c = List[Vec3]()
        self.obstacles = List[NavObstacle]()
        self.area_volumes = List[NavConvexVolume]()
        self.out_polys = List[NavPoly]()
        self.out_breach_polys = 0
        self.out_links = List[OffMeshLink]()


struct _TileRebuildCtx(Movable):
    var items_addr: Int
    var nav_cfg: NavMeshConfig
    var tile_pad: Float32

    def __init__(out self, items_addr: Int, nav_cfg: NavMeshConfig, tile_pad: Float32):
        self.items_addr = items_addr
        self.nav_cfg = nav_cfg
        self.tile_pad = tile_pad


def _rebuild_tile_item(mut item: _TileBuildJobItem, nav_cfg: NavMeshConfig):
    """Rebuilds one tile's voxel heightfield, applies overlapping `NavConvexVolume` area marks
    and active `NavObstacle` span carving for true sub-polygon contour carving (`#087`), and
    extracts the tile's owned walkable polygons."""
    if len(item.tri_a) == 0:
        return
    var local_nav = NavMesh.build_from_triangle_lists(item.tri_a, item.tri_b, item.tri_c, nav_cfg)
    # Apply overlapping area volumes & active dynamic obstacles at voxel-span resolution
    # BEFORE extracting polygons so obstacles carve true sub-polygon contours (`#087`).
    for vi in range(len(item.area_volumes)):
        _ = local_nav.mark_area(item.area_volumes[vi].copy())
    for oi in range(len(item.obstacles)):
        if item.obstacles[oi].active:
            _ = local_nav.add_obstacle(item.obstacles[oi])
    var eps = Float32(0.05)
    for pi in range(len(local_nav.polys)):
        ref p = local_nav.polys[pi]
        # Keep polygons whose center lies within this tile's owned XZ footprint
        if (
            p.center.x >= item.x0 - eps
            and p.center.x <= item.x1 + eps
            and p.center.z >= item.z0 - eps
            and p.center.z <= item.z1 + eps
        ):
            var cp = p.copy()
            cp.neighbors.clear()
            cp.portal_left.clear()
            cp.portal_right.clear()
            item.out_polys.append(cp^)


def _worker_rebuild_tile(ctx_addr: Int, chunk_idx: Int):
    ref ctx = Pointer[_TileRebuildCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref items = Pointer[List[_TileBuildJobItem], MutAnyOrigin](unsafe_from_address=ctx.items_addr)[unsafe_offset=0]
    if chunk_idx < 0 or chunk_idx >= len(items):
        return
    _rebuild_tile_item(items[chunk_idx], ctx.nav_cfg)


def _probe_tile_parkour_links(
    physics: PhysicsWorld,
    tile_x0: Float32,
    tile_z0: Float32,
    tile_x1: Float32,
    tile_z1: Float32,
    polys: List[NavPoly],
    breaches: List[BreachFootprint],
    parkour_cfg: ParkourConfig,
    max_links: Int,
    mut next_link_id: Int,
) -> List[OffMeshLink]:
    """Probes obstacle lips, wall breaches, and ledges using `ParkourSolver` to synthesize
    `OFFMESH_VAULT` and `OFFMESH_MANTLE` `OffMeshLink`s automatically."""
    var links = List[OffMeshLink]()
    if max_links <= 0:
        return links^

    var solver = ParkourSolver(parkour_cfg)
    var dirs = List[Vec3](capacity=4)
    dirs.append(Vec3(Float32(1.0), Float32(0.0), Float32(0.0)))
    dirs.append(Vec3(Float32(-1.0), Float32(0.0), Float32(0.0)))
    dirs.append(Vec3(Float32(0.0), Float32(0.0), Float32(1.0)))
    dirs.append(Vec3(Float32(0.0), Float32(0.0), Float32(-1.0)))

    var kcc_cfg = CharacterControllerConfig()
    kcc_cfg.radius = Float32(0.32)
    kcc_cfg.half_height = Float32(0.58)

    # 1. Probe from walkable polygon centers & perimeter midpoints against PhysicsWorld
    var sample_pts = List[Vec3]()
    for pi in range(len(polys)):
        sample_pts.append(polys[pi].center)
        if len(sample_pts) >= 24:
            break

    # Also sample around every breach footprint perimeter so low rubble/wall lips emit vault links
    for bi in range(len(breaches)):
        ref br = breaches[bi]
        if not br.active:
            continue
        if not _aabb_overlap_xz(
            tile_x0, tile_z0, tile_x1, tile_z1,
            br.bounds_min.x - Float32(1.5), br.bounds_min.z - Float32(1.5),
            br.bounds_max.x + Float32(1.5), br.bounds_max.z + Float32(1.5),
        ):
            continue
        var cx = (br.bounds_min.x + br.bounds_max.x) * Float32(0.5)
        var cz = (br.bounds_min.z + br.bounds_max.z) * Float32(0.5)
        var sx = max(Float32(0.6), (br.bounds_max.x - br.bounds_min.x) * Float32(0.5) + Float32(0.75))
        var sz = max(Float32(0.6), (br.bounds_max.z - br.bounds_min.z) * Float32(0.5) + Float32(0.75))
        sample_pts.append(Vec3(cx - sx, br.floor_y, cz))
        sample_pts.append(Vec3(cx + sx, br.floor_y, cz))
        sample_pts.append(Vec3(cx, br.floor_y, cz - sz))
        sample_pts.append(Vec3(cx, br.floor_y, cz + sz))

    var cap_off = kcc_cfg.half_height + kcc_cfg.radius
    for si in range(len(sample_pts)):
        if len(links) >= max_links:
            break
        var foot = sample_pts[si]
        var kcc = CharacterController(foot + Vec3(Float32(0.0), cap_off, Float32(0.0)), kcc_cfg)
        kcc.grounded = True
        for di in range(len(dirs)):
            if len(links) >= max_links:
                break
            var pr = solver.probe_environment(physics, kcc, dirs[di])
            if not pr.detected:
                continue
            if pr.action != PARKOUR_VAULT and pr.action != PARKOUR_LEDGE_MANTLE:
                continue
            var sp = pr.start_pos - Vec3(Float32(0.0), cap_off, Float32(0.0))
            var ep = pr.end_pos - Vec3(Float32(0.0), cap_off, Float32(0.0))
            if (ep - sp).length_squared() < Float32(0.16):
                continue
            # Deduplicate near-identical links
            var dup = False
            for li in range(len(links)):
                if (links[li].start_pos - sp).length_squared() < Float32(0.64) and (
                    links[li].end_pos - ep
                ).length_squared() < Float32(0.64):
                    dup = True
                    break
            if dup:
                continue
            var kind = OFFMESH_VAULT if pr.action == PARKOUR_VAULT else OFFMESH_MANTLE
            var cost = Float32(1.15) if pr.action == PARKOUR_VAULT else Float32(1.35)
            var bidi = (pr.action == PARKOUR_VAULT)
            links.append(OffMeshLink(next_link_id, sp, ep, Float32(0.65), kind, bidi, cost))
            next_link_id += 1

    # 2. Synthesize guaranteed rubble-vault links across breach footprints when rubble is waist-high
    for bi in range(len(breaches)):
        if len(links) >= max_links:
            break
        ref br = breaches[bi]
        if not br.active:
            continue
        if not _aabb_overlap_xz(
            tile_x0, tile_z0, tile_x1, tile_z1,
            br.bounds_min.x, br.bounds_min.z, br.bounds_max.x, br.bounds_max.z,
        ):
            continue
        if br.rubble_height >= parkour_cfg.min_vault_height and br.rubble_height <= parkour_cfg.max_vault_height:
            var cx = (br.bounds_min.x + br.bounds_max.x) * Float32(0.5)
            var cz = (br.bounds_min.z + br.bounds_max.z) * Float32(0.5)
            var dx = br.bounds_max.x - br.bounds_min.x
            var dz = br.bounds_max.z - br.bounds_min.z
            var sp: Vec3
            var ep: Vec3
            if dz <= dx:
                var span = min(parkour_cfg.max_vault_depth + Float32(0.6), dz * Float32(0.5) + Float32(0.55))
                sp = Vec3(cx, br.floor_y, cz - span)
                ep = Vec3(cx, br.floor_y, cz + span)
            else:
                var span = min(parkour_cfg.max_vault_depth + Float32(0.6), dx * Float32(0.5) + Float32(0.55))
                sp = Vec3(cx - span, br.floor_y, cz)
                ep = Vec3(cx + span, br.floor_y, cz)
            links.append(OffMeshLink(next_link_id, sp, ep, Float32(0.75), OFFMESH_VAULT, True, Float32(1.1)))
            next_link_id += 1

    return links^


def _poly_aabb_xz(p: NavPoly) -> Tuple[Float32, Float32, Float32, Float32]:
    if len(p.verts) == 0:
        return (p.center.x, p.center.z, p.center.x, p.center.z)
    var x0 = p.verts[0].x
    var z0 = p.verts[0].z
    var x1 = x0
    var z1 = z0
    for i in range(1, len(p.verts)):
        var v = p.verts[i]
        x0 = min(x0, v.x); z0 = min(z0, v.z)
        x1 = max(x1, v.x); z1 = max(z1, v.z)
    return (x0, z0, x1, z1)


def _edge_portal_match(
    a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3, max_dy: Float32, tol: Float32
) -> Tuple[Bool, Vec3, Vec3]:
    """Checks if two polygon edges lie on the same border (collinear overlapping or close)
    and returns `(matched, portal_left, portal_right)`."""
    if abs(a0.y - b0.y) > max_dy and abs(a1.y - b1.y) > max_dy:
        return (False, Vec3(), Vec3())
    var ab = Vec3(a1.x - a0.x, Float32(0.0), a1.z - a0.z)
    var ab_len = ab.length()
    if ab_len <= Float32(1.0e-4):
        return (False, Vec3(), Vec3())
    var dir = ab * (Float32(1.0) / ab_len)
    var nrm = Vec3(-dir.z, Float32(0.0), dir.x)

    # Perpendicular distance of b0 and b1 to line (a0, a1)
    var d0 = abs((b0.x - a0.x) * nrm.x + (b0.z - a0.z) * nrm.z)
    var d1 = abs((b1.x - a0.x) * nrm.x + (b1.z - a0.z) * nrm.z)
    if d0 > tol or d1 > tol:
        return (False, Vec3(), Vec3())

    var t0 = (b0.x - a0.x) * dir.x + (b0.z - a0.z) * dir.z
    var t1 = (b1.x - a0.x) * dir.x + (b1.z - a0.z) * dir.z
    var lo = max(Float32(0.0), min(t0, t1))
    var hi = min(ab_len, max(t0, t1))
    if hi - lo < Float32(0.08):
        return (False, Vec3(), Vec3())

    var y_avg = (a0.y + a1.y + b0.y + b1.y) * Float32(0.25)
    var p_l = Vec3(a0.x + dir.x * lo, y_avg, a0.z + dir.z * lo)
    var p_r = Vec3(a0.x + dir.x * hi, y_avg, a0.z + dir.z * hi)
    return (True, p_l, p_r)


@fieldwise_init
struct _TrackedObstacleState(Copyable, ImplicitlyCopyable, Movable):
    """Snapshot of a dynamic `NavObstacle`'s world pose & AABB for dirty-tile tracking (`#087`)."""
    var id: Int
    var active: Bool
    var shape: UInt8
    var pos: Vec3
    var half_extents: Vec3
    var radius: Float32
    var half_height: Float32
    var rot: Quat
    var bmin: Vec3
    var bmax: Vec3


struct StreamingNavTileCache(Resource, Copyable, Movable):
    """Jobified dynamic streaming 2D NavMesh tile cache with live Voronoi breach,
    spline bridge, SDF brush edit, dynamic obstacle dirty-tile tracking, and automatic
    `ParkourSolver` `OffMeshLink` support."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.nav.StreamingNavTileCache")

    var cfg: StreamingNavConfig
    var tiles: List[StreamingNavTile]
    var tile_index: Dict[Int64, Int]
    var breaches: List[BreachFootprint]
    var bridges: List[SplineBridgeSpan]
    var sdf_edits: List[SdfEditFootprint]
    var frame_index: Int
    var epoch: Int
    var next_breach_id: Int
    var next_bridge_id: Int
    var next_sdf_id: Int
    var next_link_id: Int
    var total_tiles_rebuilt: Int
    var total_breach_rebuilds: Int
    var max_breach_rebuild_frames: Int
    var last_rebuilt_this_frame: Int
    var tile_poly_ids: List[List[Int]]
    var _evicted_poly_ids: List[Int]
    var _auto_link_ids: List[Int]
    var incremental_patch_count: Int
    var last_stitch_pair_checks: Int
    var _tracked_obstacles: List[_TrackedObstacleState]
    var _tracked_volume_count: Int
    var obstacle_dirty_events: Int

    def __init__(out self, cfg: StreamingNavConfig = StreamingNavConfig()):
        self.cfg = cfg
        self.tiles = List[StreamingNavTile]()
        self.tile_index = Dict[Int64, Int]()
        self.breaches = List[BreachFootprint]()
        self.bridges = List[SplineBridgeSpan]()
        self.sdf_edits = List[SdfEditFootprint]()
        self.frame_index = 0
        self.epoch = 0
        self.next_breach_id = 1
        self.next_bridge_id = 1
        self.next_sdf_id = 1
        self.next_link_id = 1000
        self.total_tiles_rebuilt = 0
        self.total_breach_rebuilds = 0
        self.max_breach_rebuild_frames = 0
        self.last_rebuilt_this_frame = 0
        self.tile_poly_ids = List[List[Int]]()
        self._evicted_poly_ids = List[Int]()
        self._auto_link_ids = List[Int]()
        self.incremental_patch_count = 0
        self.last_stitch_pair_checks = 0
        self._tracked_obstacles = List[_TrackedObstacleState]()
        self._tracked_volume_count = 0
        self.obstacle_dirty_events = 0

    def tile_count(self) -> Int:
        return len(self.tiles)

    def dirty_tile_count(self) -> Int:
        var cnt = 0
        for i in range(len(self.tiles)):
            if self.tiles[i].dirty:
                cnt += 1
        return cnt

    def auto_link_count(self) -> Int:
        var cnt = 0
        for i in range(len(self.tiles)):
            cnt += len(self.tiles[i].auto_links)
        return cnt

    def find_tile(self, tx: Int, tz: Int) -> Int:
        """O(1) `(tx, tz)` lookup via `tile_index` (`#087`)."""
        var hit = self.tile_index.get(_tile_key(tx, tz))
        if hit:
            var idx = hit.value()
            if idx >= 0 and idx < len(self.tiles) and self.tiles[idx].tx == tx and self.tiles[idx].tz == tz:
                return idx
        return -1

    def ensure_tile(mut self, tx: Int, tz: Int, priority: Int = TILE_PRIO_NORMAL) -> Int:
        var idx = self.find_tile(tx, tz)
        if idx >= 0:
            self.tiles[idx].last_used_frame = self.frame_index
            if priority > self.tiles[idx].priority:
                self.tiles[idx].priority = priority
            return idx
        # LRU eviction if cache is at capacity
        if len(self.tiles) >= max(4, self.cfg.max_cached_tiles):
            var evict_idx = -1
            var oldest_frame = self.frame_index + 1
            for i in range(len(self.tiles)):
                if not self.tiles[i].has_breach and self.tiles[i].last_used_frame < oldest_frame:
                    oldest_frame = self.tiles[i].last_used_frame
                    evict_idx = i
            if evict_idx >= 0:
                var old_key = _tile_key(self.tiles[evict_idx].tx, self.tiles[evict_idx].tz)
                _ = self.tile_index.pop(old_key, -1)
                if evict_idx < len(self.tile_poly_ids):
                    for pi in range(len(self.tile_poly_ids[evict_idx])):
                        self._evicted_poly_ids.append(self.tile_poly_ids[evict_idx][pi])
                    self.tile_poly_ids[evict_idx].clear()
                self.tiles[evict_idx] = StreamingNavTile(tx, tz, self.cfg.tile_world_size)
                self.tiles[evict_idx].priority = priority
                self.tiles[evict_idx].last_used_frame = self.frame_index
                self.tiles[evict_idx].dirty_frame = self.frame_index
                self.tile_index[_tile_key(tx, tz)] = evict_idx
                return evict_idx

        var tile = StreamingNavTile(tx, tz, self.cfg.tile_world_size)
        tile.priority = priority
        tile.last_used_frame = self.frame_index
        tile.dirty_frame = self.frame_index
        var new_idx = len(self.tiles)
        self.tiles.append(tile^)
        self.tile_index[_tile_key(tx, tz)] = new_idx
        if len(self.tile_poly_ids) > 0 and len(self.tile_poly_ids) == new_idx:
            self.tile_poly_ids.append(List[Int]())
        return new_idx

    def seed_from_navmesh(mut self, nav: NavMesh) -> Int:
        """Seeds `tiles`, `tile_index`, and `tile_poly_ids` directly from a baked `NavMesh`
        so the first `DestructionQueueResource` event splices incrementally without ever wiping out
        unmodified baked `nav.polys` (`#087`). Returns seeded tile count."""
        self.tiles.clear()
        self.tile_index.clear()
        self.tile_poly_ids.clear()
        self._evicted_poly_ids.clear()
        self.cfg.nav_cfg = nav.cfg
        var n_polys = len(nav.polys)
        if n_polys == 0:
            return 0
        var ts = max(Float32(1.0), self.cfg.tile_world_size)
        var seed_epoch = max(1, nav.epoch)
        for pi in range(n_polys):
            ref p = nav.polys[pi]
            if len(p.verts) < 3:
                continue
            var tx = _tile_coord(p.center.x, ts)
            var tz = _tile_coord(p.center.z, ts)
            var slot = self.find_tile(tx, tz)
            if slot < 0:
                var tile = StreamingNavTile(tx, tz, ts)
                tile.dirty = False
                tile.priority = TILE_PRIO_NORMAL
                tile.last_used_frame = self.frame_index
                tile.build_epoch = seed_epoch
                slot = len(self.tiles)
                self.tiles.append(tile^)
                self.tile_index[_tile_key(tx, tz)] = slot
                self.tile_poly_ids.append(List[Int]())
            self.tiles[slot].polys.append(p.copy())
            self.tile_poly_ids[slot].append(pi)
        if len(self.tiles) + 16 > self.cfg.max_cached_tiles:
            self.cfg.max_cached_tiles = len(self.tiles) + 16
        self.epoch = max(self.epoch, seed_epoch)
        return len(self.tiles)

    def hydrate_untracked_from_navmesh(
        mut self,
        nav: NavMesh,
        skip_slots: List[Int] = List[Int](),
    ) -> Int:
        """Hydrates pre-existing baked `nav.polys` into `tiles`/`tile_index`/`tile_poly_ids` if
        `DestructionQueueResource` or `step_rebuild` ran before `seed_from_navmesh` (`#087`)."""
        if len(self.tile_poly_ids) > 0 or len(nav.polys) == 0:
            return 0
        if len(self.tiles) == 0:
            return self.seed_from_navmesh(nav)
        var ts = max(Float32(1.0), self.cfg.tile_world_size)
        var seed_epoch = max(1, nav.epoch)
        for _ in range(len(self.tiles)):
            self.tile_poly_ids.append(List[Int]())
        for pi in range(len(nav.polys)):
            ref p = nav.polys[pi]
            if len(p.verts) < 3:
                continue
            var tx = _tile_coord(p.center.x, ts)
            var tz = _tile_coord(p.center.z, ts)
            var slot = self.find_tile(tx, tz)
            if slot < 0:
                var tile = StreamingNavTile(tx, tz, ts)
                tile.dirty = False
                tile.priority = TILE_PRIO_NORMAL
                tile.last_used_frame = self.frame_index
                tile.build_epoch = seed_epoch
                slot = len(self.tiles)
                self.tiles.append(tile^)
                self.tile_index[_tile_key(tx, tz)] = slot
                self.tile_poly_ids.append(List[Int]())
            self.tile_poly_ids[slot].append(pi)
            var is_skipped = self.tiles[slot].dirty
            if not is_skipped:
                for si in range(len(skip_slots)):
                    if skip_slots[si] == slot:
                        is_skipped = True
                        break
            if not is_skipped:
                self.tiles[slot].polys.append(p.copy())
        if len(self.tiles) + 16 > self.cfg.max_cached_tiles:
            self.cfg.max_cached_tiles = len(self.tiles) + 16
        return len(self.tiles)

    def update_anchors(mut self, anchors: List[Vec3]) -> Int:
        """Streams in tiles within `cfg.stream_radius_m` around `anchors` and marks them LRU-fresh."""
        var ts = max(Float32(1.0), self.cfg.tile_world_size)
        var ring = max(1, Int(floor(Float64(self.cfg.stream_radius_m) / Float64(ts))))
        var added = 0
        for ai in range(len(anchors)):
            var a = anchors[ai]
            if not _fin3(a):
                continue
            var cx = _tile_coord(a.x, ts)
            var cz = _tile_coord(a.z, ts)
            for dz in range(-ring, ring + 1):
                for dx in range(-ring, ring + 1):
                    var dist_m = sqrt(Float32(dx * dx + dz * dz)) * ts
                    if dist_m > self.cfg.stream_radius_m + ts:
                        continue
                    var tx = cx + dx
                    var tz = cz + dz
                    var existed = self.find_tile(tx, tz) >= 0
                    _ = self.ensure_tile(tx, tz, TILE_PRIO_NORMAL)
                    if not existed:
                        added += 1
        return added

    def mark_bounds_dirty(
        mut self,
        bmin: Vec3,
        bmax: Vec3,
        priority: Int = TILE_PRIO_NORMAL,
        is_breach: Bool = False,
        is_bridge: Bool = False,
        is_sdf_edit: Bool = False,
    ) -> Int:
        """Marks all tiles intersecting `[bmin, bmax]` (with `tile_pad_m` margin) dirty."""
        var ts = max(Float32(1.0), self.cfg.tile_world_size)
        var pad = max(Float32(0.25), self.cfg.tile_pad_m)
        var tx0 = _tile_coord(min(bmin.x, bmax.x) - pad, ts)
        var tx1 = _tile_coord(max(bmin.x, bmax.x) + pad, ts)
        var tz0 = _tile_coord(min(bmin.z, bmax.z) - pad, ts)
        var tz1 = _tile_coord(max(bmin.z, bmax.z) + pad, ts)
        var marked = 0
        for tz in range(tz0, tz1 + 1):
            for tx in range(tx0, tx1 + 1):
                var slot = self.ensure_tile(tx, tz, priority)
                self.tiles[slot].dirty = True
                self.tiles[slot].dirty_frame = self.frame_index
                if priority > self.tiles[slot].priority:
                    self.tiles[slot].priority = priority
                if is_breach:
                    self.tiles[slot].has_breach = True
                if is_bridge:
                    self.tiles[slot].has_bridge = True
                if is_sdf_edit:
                    self.tiles[slot].has_sdf_edit = True
                marked += 1
        return marked

    def notify_breach_bounds(
        mut self,
        bmin: Vec3,
        bmax: Vec3,
        floor_y: Float32 = 0.0,
        rubble_height: Float32 = 0.75,
    ) -> Int:
        """Registers a Voronoi destruction breach footprint and marks overlapping tiles dirty
        with `TILE_PRIO_BREACH` for `< 2`-frame rebuild."""
        var bid = self.next_breach_id
        self.next_breach_id += 1
        var lo = Vec3(min(bmin.x, bmax.x), min(bmin.y, bmax.y), min(bmin.z, bmax.z))
        var hi = Vec3(max(bmin.x, bmax.x), max(bmin.y, bmax.y), max(bmin.z, bmax.z))
        self.breaches.append(BreachFootprint(bid, lo, hi, floor_y, rubble_height, True))
        _ = self.mark_bounds_dirty(lo, hi, TILE_PRIO_BREACH, is_breach=True)
        return bid

    def notify_destructible_breach(
        mut self,
        comp: DestructibleComponent,
        world_center: Vec3,
        rubble_height: Float32 = 0.75,
    ) -> Int:
        """Reacts directly to a shattered `DestructibleComponent` at `world_center`."""
        var lo = world_center - comp.half_extents
        var hi = world_center + comp.half_extents
        return self.notify_breach_bounds(lo, hi, floor_y=lo.y, rubble_height=rubble_height)

    def consume_destruction_queue(mut self, mut dq: DestructionQueueResource) -> Int:
        """Consumes pending `NavDirtyBoundsEvent`s emitted by `DestructibleComponent` collapses."""
        var n = len(dq.nav_dirty_bounds)
        for i in range(n):
            ref ev = dq.nav_dirty_bounds[i]
            var fy = min(ev.bounds_min.y, ev.bounds_max.y)
            _ = self.notify_breach_bounds(ev.bounds_min, ev.bounds_max, floor_y=fy, rubble_height=Float32(0.75))
            dq.total_nav_invalidations += 1
        dq.nav_dirty_bounds.clear()
        return n

    def notify_spline_bridge(
        mut self,
        start: Vec3,
        end: Vec3,
        half_width: Float32 = 2.0,
        arch_height: Float32 = 0.6,
        segments: Int = 6,
    ) -> Int:
        """Registers a walkable spline bridge span and marks overlapping tiles dirty."""
        var id = self.next_bridge_id
        self.next_bridge_id += 1
        var hw = max(Float32(0.5), half_width)
        var segs = max(2, min(24, segments))
        self.bridges.append(SplineBridgeSpan(id, start, end, hw, arch_height, segs, True))
        var lo = Vec3(min(start.x, end.x) - hw, min(start.y, end.y) - Float32(1.0), min(start.z, end.z) - hw)
        var hi = Vec3(max(start.x, end.x) + hw, max(start.y, end.y) + arch_height + Float32(1.0), max(start.z, end.z) + hw)
        _ = self.mark_bounds_dirty(lo, hi, TILE_PRIO_BRIDGE, is_bridge=True)
        return id

    def notify_sdf_edit_bounds(mut self, bmin: Vec3, bmax: Vec3) -> Int:
        """Reacts to Studio or runtime SDF CSG brush edits within `[bmin, bmax]`."""
        var id = self.next_sdf_id
        self.next_sdf_id += 1
        var lo = Vec3(min(bmin.x, bmax.x), min(bmin.y, bmax.y), min(bmin.z, bmax.z))
        var hi = Vec3(max(bmin.x, bmax.x), max(bmin.y, bmax.y), max(bmin.z, bmax.z))
        self.sdf_edits.append(SdfEditFootprint(id, lo, hi, True))
        return self.mark_bounds_dirty(lo, hi, TILE_PRIO_SDF_EDIT, is_sdf_edit=True)

    def _extract_tile_triangles(
        self,
        physics: PhysicsWorld,
        x0: Float32,
        z0: Float32,
        x1: Float32,
        z1: Float32,
        mut tri_a: List[Vec3],
        mut tri_b: List[Vec3],
        mut tri_c: List[Vec3],
    ):
        var pad = max(Float32(0.5), self.cfg.tile_pad_m)
        var px0 = x0 - pad
        var pz0 = z0 - pad
        var px1 = x1 + pad
        var pz1 = z1 + pad

        # 1. Static / kinematic active PhysicsWorld bodies overlapping this tile
        for i in range(len(physics.bodies)):
            ref b = physics.bodies[i]
            if not b.active or b.motion_mode == BODY_MOTION_DYNAMIC:
                continue
            var bx0 = b.pos.x - b.half_extents.x - Float32(2.0)
            var bz0 = b.pos.z - b.half_extents.z - Float32(2.0)
            var bx1 = b.pos.x + b.half_extents.x + Float32(2.0)
            var bz1 = b.pos.z + b.half_extents.z + Float32(2.0)
            if b.shape == BODY_SHAPE_BOX:
                if not _aabb_overlap_xz(px0, pz0, px1, pz1, bx0, bz0, bx1, bz1):
                    continue
                _append_box_tris_local(b.pos, b.rot, b.half_extents, tri_a, tri_b, tri_c)
            elif b.shape == BODY_SHAPE_CONVEX_HULL and b.shape_index >= 0 and b.shape_index < len(physics.hulls):
                if not _aabb_overlap_xz(px0, pz0, px1, pz1, bx0, bz0, bx1, bz1):
                    continue
                ref h = physics.hulls[b.shape_index]
                if len(h.indices) >= 12:
                    var nt = len(h.indices) // 3
                    for t in range(nt):
                        tri_a.append(b.pos + b.rot.rotate(h.vertices[Int(h.indices[t * 3 + 0])]))
                        tri_b.append(b.pos + b.rot.rotate(h.vertices[Int(h.indices[t * 3 + 1])]))
                        tri_c.append(b.pos + b.rot.rotate(h.vertices[Int(h.indices[t * 3 + 2])]))
                else:
                    _append_box_tris_local(b.pos, b.rot, b.half_extents, tri_a, tri_b, tri_c)
            elif b.shape == BODY_SHAPE_MESH_BVH8 and b.shape_index >= 0 and b.shape_index < len(physics.meshes):
                ref mesh = physics.meshes[b.shape_index]
                for t in range(len(mesh.triangles)):
                    ref mt = mesh.triangles[t]
                    var v0 = b.pos + b.rot.rotate(mt.v0)
                    var v1 = b.pos + b.rot.rotate(mt.v1)
                    var v2 = b.pos + b.rot.rotate(mt.v2)
                    var tx0 = min(v0.x, min(v1.x, v2.x))
                    var tx1 = max(v0.x, max(v1.x, v2.x))
                    var tz0 = min(v0.z, min(v1.z, v2.z))
                    var tz1 = max(v0.z, max(v1.z, v2.z))
                    if _aabb_overlap_xz(px0, pz0, px1, pz1, tx0, tz0, tx1, tz1):
                        tri_a.append(v0); tri_b.append(v1); tri_c.append(v2)
            elif b.shape == BODY_SHAPE_HEIGHTFIELD and b.shape_index >= 0 and b.shape_index < len(physics.heightfields):
                ref hf = physics.heightfields[b.shape_index]
                for cz in range(hf.nz - 1):
                    for cx in range(hf.nx - 1):
                        var ct = hf.cell_triangles(cx, cz)
                        var v0 = b.pos + b.rot.rotate(ct[0].v0)
                        var v1 = b.pos + b.rot.rotate(ct[0].v1)
                        var v2 = b.pos + b.rot.rotate(ct[0].v2)
                        var tx0 = min(v0.x, min(v1.x, v2.x))
                        var tx1 = max(v0.x, max(v1.x, v2.x))
                        var tz0 = min(v0.z, min(v1.z, v2.z))
                        var tz1 = max(v0.z, max(v1.z, v2.z))
                        if _aabb_overlap_xz(px0, pz0, px1, pz1, tx0, tz0, tx1, tz1):
                            tri_a.append(v0); tri_b.append(v1); tri_c.append(v2)
                            tri_a.append(b.pos + b.rot.rotate(ct[1].v0))
                            tri_b.append(b.pos + b.rot.rotate(ct[1].v1))
                            tri_c.append(b.pos + b.rot.rotate(ct[1].v2))
            elif b.shape == BODY_SHAPE_COMPOUND and b.shape_index >= 0 and b.shape_index < len(physics.compounds):
                ref cmp = physics.compounds[b.shape_index]
                for ci in range(len(cmp.children)):
                    ref ch = cmp.children[ci]
                    var wp_wr = ch.world_pose(b.pos, b.rot)
                    if ch.shape == COMPOUND_CHILD_BOX:
                        _append_box_tris_local(wp_wr[0], wp_wr[1], ch.half_extents, tri_a, tri_b, tri_c)
                    elif ch.shape == COMPOUND_CHILD_CONVEX and len(ch.hull.indices) >= 12:
                        var nt = len(ch.hull.indices) // 3
                        for t in range(nt):
                            tri_a.append(wp_wr[0] + wp_wr[1].rotate(ch.hull.vertices[Int(ch.hull.indices[t * 3 + 0])]))
                            tri_b.append(wp_wr[0] + wp_wr[1].rotate(ch.hull.vertices[Int(ch.hull.indices[t * 3 + 1])]))
                            tri_c.append(wp_wr[0] + wp_wr[1].rotate(ch.hull.vertices[Int(ch.hull.indices[t * 3 + 2])]))

        # 2. Spline bridge deck triangles overlapping this tile
        for bi in range(len(self.bridges)):
            ref br = self.bridges[bi]
            if not br.active:
                continue
            var dir = br.end - br.start
            var horiz = Vec3(dir.x, Float32(0.0), dir.z)
            var hlen = horiz.length()
            if hlen < Float32(0.1):
                continue
            var side = Vec3(-horiz.z / hlen, Float32(0.0), horiz.x / hlen) * br.half_width
            for s in range(br.segments):
                var t0 = Float32(s) / Float32(br.segments)
                var t1 = Float32(s + 1) / Float32(br.segments)
                var a0 = Float32(4.0) * t0 * (Float32(1.0) - t0) * br.arch_height
                var a1 = Float32(4.0) * t1 * (Float32(1.0) - t1) * br.arch_height
                var c0 = br.start + dir * t0 + Vec3(Float32(0.0), a0, Float32(0.0))
                var c1 = br.start + dir * t1 + Vec3(Float32(0.0), a1, Float32(0.0))
                var p0 = c0 - side
                var p1 = c0 + side
                var p2 = c1 + side
                var p3 = c1 - side
                var qx0 = min(min(p0.x, p1.x), min(p2.x, p3.x))
                var qx1 = max(max(p0.x, p1.x), max(p2.x, p3.x))
                var qz0 = min(min(p0.z, p1.z), min(p2.z, p3.z))
                var qz1 = max(max(p0.z, p1.z), max(p2.z, p3.z))
                if _aabb_overlap_xz(px0, pz0, px1, pz1, qx0, qz0, qx1, qz1):
                    # +Y walkable upward winding
                    tri_a.append(p0); tri_b.append(p3); tri_c.append(p2)
                    tri_a.append(p0); tri_b.append(p2); tri_c.append(p1)

    def _select_dirty_tiles(self, budget: Int) -> List[Int]:
        var picked = List[Int]()
        var cap = max(1, budget)
        for _ in range(cap):
            var best_i = -1
            var best_prio = -1
            var best_dirty_frame = 1 << 30
            for i in range(len(self.tiles)):
                if not self.tiles[i].dirty:
                    continue
                var already = False
                for pi in range(len(picked)):
                    if picked[pi] == i:
                        already = True
                        break
                if already:
                    continue
                var p = self.tiles[i].priority
                var df = self.tiles[i].dirty_frame
                if p > best_prio or (p == best_prio and df < best_dirty_frame):
                    best_prio = p
                    best_dirty_frame = df
                    best_i = i
            if best_i < 0:
                break
            picked.append(best_i)
        return picked^

    @staticmethod
    def _try_link_poly_pair(
        mut nav: NavMesh,
        i: Int,
        j: Int,
        max_dy: Float32,
        edge_tol: Float32,
    ):
        if i == j or len(nav.polys[i].verts) < 3 or len(nav.polys[j].verts) < 3:
            return
        # Avoid duplicate neighbor entries
        for k in range(len(nav.polys[i].neighbors)):
            if nav.polys[i].neighbors[k] == j:
                return
        var ai = _poly_aabb_xz(nav.polys[i])
        var aj = _poly_aabb_xz(nav.polys[j])
        if not _aabb_overlap_xz(
            ai[0] - edge_tol, ai[1] - edge_tol, ai[2] + edge_tol, ai[3] + edge_tol,
            aj[0], aj[1], aj[2], aj[3],
        ):
            return
        var linked = False
        var ni = len(nav.polys[i].verts)
        var nj = len(nav.polys[j].verts)
        for ei in range(ni):
            if linked:
                break
            var a0 = nav.polys[i].verts[ei]
            var a1 = nav.polys[i].verts[(ei + 1) % ni]
            for ej in range(nj):
                var b0 = nav.polys[j].verts[ej]
                var b1 = nav.polys[j].verts[(ej + 1) % nj]
                var m = _edge_portal_match(a0, a1, b0, b1, max_dy, edge_tol)
                if m[0]:
                    nav.polys[i].neighbors.append(j)
                    nav.polys[i].portal_left.append(m[1])
                    nav.polys[i].portal_right.append(m[2])
                    nav.polys[j].neighbors.append(i)
                    nav.polys[j].portal_left.append(m[2])
                    nav.polys[j].portal_right.append(m[1])
                    linked = True
                    break
        if not linked and (
            nav.polys[i].area == NAV_AREA_BREACH
            or nav.polys[j].area == NAV_AREA_BREACH
            or nav.polys[i].area == NAV_AREA_BRIDGE
            or nav.polys[j].area == NAV_AREA_BRIDGE
        ):
            if abs(nav.polys[i].center.y - nav.polys[j].center.y) <= max_dy:
                var ox0 = max(ai[0], aj[0])
                var oz0 = max(ai[1], aj[1])
                var ox1 = min(ai[2], aj[2])
                var oz1 = min(ai[3], aj[3])
                if ox1 >= ox0 - edge_tol and oz1 >= oz0 - edge_tol:
                    var y_mid = (nav.polys[i].center.y + nav.polys[j].center.y) * Float32(0.5)
                    var pl = Vec3(min(ox0, ox1), y_mid, min(oz0, oz1))
                    var pr = Vec3(max(ox0, ox1), y_mid, max(oz0, oz1))
                    if (pr - pl).length_squared() < Float32(0.01):
                        var mid = (nav.polys[i].center + nav.polys[j].center) * Float32(0.5)
                        pl = mid + Vec3(Float32(-0.3), Float32(0.0), Float32(0.0))
                        pr = mid + Vec3(Float32(0.3), Float32(0.0), Float32(0.0))
                    nav.polys[i].neighbors.append(j)
                    nav.polys[i].portal_left.append(pl)
                    nav.polys[i].portal_right.append(pr)
                    nav.polys[j].neighbors.append(i)
                    nav.polys[j].portal_left.append(pr)
                    nav.polys[j].portal_right.append(pl)

    @staticmethod
    def _unlink_neighbor(mut p: NavPoly, dead_poly: Int):
        var k = 0
        while k < len(p.neighbors):
            if p.neighbors[k] == dead_poly:
                var last = len(p.neighbors) - 1
                p.neighbors[k] = p.neighbors[last]
                _ = p.neighbors.pop()
                if k < len(p.portal_left) and last < len(p.portal_left):
                    p.portal_left[k] = p.portal_left[last]
                    _ = p.portal_left.pop()
                if k < len(p.portal_right) and last < len(p.portal_right):
                    p.portal_right[k] = p.portal_right[last]
                    _ = p.portal_right.pop()
            else:
                k += 1

    def _neighbor_tile_slots(self, slot: Int) -> List[Int]:
        var out = List[Int]()
        if slot < 0 or slot >= len(self.tiles):
            return out^
        var tx = self.tiles[slot].tx
        var tz = self.tiles[slot].tz
        var dxs = [-1, 1, 0, 0]
        var dzs = [0, 0, -1, 1]
        for k in range(4):
            var nb = self.find_tile(tx + dxs[k], tz + dzs[k])
            if nb >= 0:
                out.append(nb)
        return out^

    def _splice_dirty_tiles_into_navmesh(
        mut self,
        dirty_slots: List[Int],
        mut nav: NavMesh,
    ):
        """Incremental O(dirty_tiles) portal splicing: updates ONLY `dirty_slots` polygons
        and re-stitches portals solely between each dirty tile and its <= 4 cardinal neighbors,
        preserving intact tiles and `NavMesh.tiles` spatial indexing."""
        if len(self.tile_poly_ids) == 0 and len(nav.polys) > 0:
            _ = self.hydrate_untracked_from_navmesh(nav, dirty_slots)
        var n_tiles = len(self.tiles)
        while len(nav.poly_owner_tile) < len(nav.polys):
            nav.poly_owner_tile.append(-1)
        var max_dy = nav.cfg.walkable_climb + Float32(0.55)
        var edge_tol = max(Float32(0.35), nav.cfg.cell_size * Float32(1.75))

        var can_incremental = (
            len(nav.polys) > 0
            and len(self.tile_poly_ids) == n_tiles
            and len(dirty_slots) > 0
            and len(dirty_slots) < n_tiles
        )
        var pair_checks = 0

        if can_incremental:
            var free_slots = List[Int]()
            # 0. Unlink any LRU-evicted polygon IDs from ALL nav polygons and recycle their slots
            if len(self._evicted_poly_ids) > 0:
                for ei in range(len(self._evicted_poly_ids)):
                    var dead_id = self._evicted_poly_ids[ei]
                    if dead_id >= 0 and dead_id < len(nav.polys):
                        # Remove back-references from neighbors of the evicted polygon
                        var old_nbs = nav.polys[dead_id].neighbors.copy()
                        for ni in range(len(old_nbs)):
                            var nb_pid = old_nbs[ni]
                            if nb_pid >= 0 and nb_pid < len(nav.polys):
                                Self._unlink_neighbor(nav.polys[nb_pid], dead_id)
                        nav.polys[dead_id] = NavPoly()
                        if dead_id < len(nav.poly_owner_tile):
                            nav.poly_owner_tile[dead_id] = -1
                        free_slots.append(dead_id)
                self._evicted_poly_ids.clear()

            # 1. Unlink stale polygons of dirty tiles from their <= 4 neighbor tiles and recycle slots
            for di in range(len(dirty_slots)):
                var slot = dirty_slots[di]
                if slot < 0 or slot >= n_tiles:
                    continue
                var nbs = self._neighbor_tile_slots(slot)
                ref old_ids = self.tile_poly_ids[slot]
                for oi in range(len(old_ids)):
                    var dead_id = old_ids[oi]
                    if dead_id >= 0 and dead_id < len(nav.polys):
                        # Remove back-references from all recorded neighbors + cardinal neighbor tiles
                        var old_nbs = nav.polys[dead_id].neighbors.copy()
                        for ni in range(len(old_nbs)):
                            var nb_pid = old_nbs[ni]
                            if nb_pid >= 0 and nb_pid < len(nav.polys):
                                Self._unlink_neighbor(nav.polys[nb_pid], dead_id)
                        for ni in range(len(nbs)):
                            ref nb_ids = self.tile_poly_ids[nbs[ni]]
                            for npi in range(len(nb_ids)):
                                var n_pid = nb_ids[npi]
                                if n_pid >= 0 and n_pid < len(nav.polys):
                                    Self._unlink_neighbor(nav.polys[n_pid], dead_id)
                        nav.polys[dead_id] = NavPoly()
                        nav.poly_owner_tile[dead_id] = -1
                        free_slots.append(dead_id)
                self.tile_poly_ids[slot].clear()

            # 2. Insert new polygons for dirty tiles reusing recycled slots first
            for di in range(len(dirty_slots)):
                var slot = dirty_slots[di]
                if slot < 0 or slot >= n_tiles:
                    continue
                ref tile = self.tiles[slot]
                for pi in range(len(tile.polys)):
                    var p = tile.polys[pi].copy()
                    p.neighbors.clear()
                    p.portal_left.clear()
                    p.portal_right.clear()
                    var pid: Int
                    if len(free_slots) > 0:
                        pid = free_slots.pop()
                        nav.polys[pid] = p^
                        nav.poly_owner_tile[pid] = slot
                    else:
                        pid = len(nav.polys)
                        nav.polys.append(p^)
                        nav.poly_owner_tile.append(slot)
                    self.tile_poly_ids[slot].append(pid)

            # 3. Stitch ONLY intra-tile pairs and dirty-tile <-> <=4 cardinal neighbor pairs
            for di in range(len(dirty_slots)):
                var slot = dirty_slots[di]
                if slot < 0 or slot >= n_tiles:
                    continue
                ref ids = self.tile_poly_ids[slot]
                for a in range(len(ids)):
                    for b in range(a + 1, len(ids)):
                        pair_checks += 1
                        Self._try_link_poly_pair(nav, ids[a], ids[b], max_dy, edge_tol)
                var nbs = self._neighbor_tile_slots(slot)
                for ni in range(len(nbs)):
                    ref nb_ids = self.tile_poly_ids[nbs[ni]]
                    for a in range(len(ids)):
                        for b in range(len(nb_ids)):
                            pair_checks += 1
                            Self._try_link_poly_pair(nav, ids[a], nb_ids[b], max_dy, edge_tol)
            self.incremental_patch_count += 1
        else:
            # Initial tile-indexed stitch (O(N) cardinal-neighbor stitching instead of O(N^2))
            self._evicted_poly_ids.clear()
            nav.polys.clear()
            nav.poly_owner_tile.clear()
            self.tile_poly_ids.clear()
            for ti in range(n_tiles):
                self.tile_poly_ids.append(List[Int]())
                ref tile = self.tiles[ti]
                for pi in range(len(tile.polys)):
                    var p = tile.polys[pi].copy()
                    p.neighbors.clear()
                    p.portal_left.clear()
                    p.portal_right.clear()
                    var pid = len(nav.polys)
                    nav.polys.append(p^)
                    nav.poly_owner_tile.append(ti)
                    self.tile_poly_ids[ti].append(pid)
            for ti in range(n_tiles):
                ref ids = self.tile_poly_ids[ti]
                for a in range(len(ids)):
                    for b in range(a + 1, len(ids)):
                        pair_checks += 1
                        Self._try_link_poly_pair(nav, ids[a], ids[b], max_dy, edge_tol)
                var nbs = self._neighbor_tile_slots(ti)
                for ni in range(len(nbs)):
                    if nbs[ni] <= ti:
                        continue
                    ref nb_ids = self.tile_poly_ids[nbs[ni]]
                    for a in range(len(ids)):
                        for b in range(len(nb_ids)):
                            pair_checks += 1
                            Self._try_link_poly_pair(nav, ids[a], nb_ids[b], max_dy, edge_tol)

        # Synchronize sparse `(tx, tz)` hash table on `nav` so `find_nearest_poly` stays O(1)
        # without allocating dense `gx * gz` empty tiles across wide streamed open worlds.
        var ts = max(Float32(1.0), self.cfg.tile_world_size)
        var cs_cfg = max(Float32(0.05), nav.cfg.cell_size)
        var t_cells = max(1, Int(Float32(ts / cs_cfg) + Float32(0.5)))
        nav.tile_size = t_cells
        nav.chf.cell_size = ts / Float32(t_cells)
        nav.clear_sparse_tiles(ts)
        if n_tiles > 0:
            var min_tx = self.tiles[0].tx
            var max_tx = self.tiles[0].tx
            var min_tz = self.tiles[0].tz
            var max_tz = self.tiles[0].tz
            for ti in range(n_tiles):
                var txi = self.tiles[ti].tx
                var tzi = self.tiles[ti].tz
                if txi < min_tx: min_tx = txi
                if txi > max_tx: max_tx = txi
                if tzi < min_tz: min_tz = tzi
                if tzi > max_tz: max_tz = tzi
                nav.set_sparse_tile(txi, tzi, self.tile_poly_ids[ti])
            nav.chf.origin = Vec3(Float32(min_tx) * ts, nav.chf.origin.y, Float32(min_tz) * ts)
            nav.tiles_x = max(1, max_tx - min_tx + 1)
            nav.tiles_z = max(1, max_tz - min_tz + 1)

        # Stable ID-keyed auto OffMeshLink sync (`#087`): never clears or shifts user-authored links,
        # removes stale auto-link IDs cleanly, and upserts active tile auto-links with zero duplication.
        for ai in range(len(self._auto_link_ids)):
            _ = nav.remove_off_mesh_link_by_id(self._auto_link_ids[ai])
        self._auto_link_ids.clear()
        for ti in range(n_tiles):
            ref links = self.tiles[ti].auto_links
            for li in range(len(links)):
                var lk = links[li].copy()
                self._auto_link_ids.append(lk.id)
                _ = nav.upsert_off_mesh_link(lk^)
        nav._rebind_off_mesh_links()

        nav.area_flags[Int(NAV_AREA_BREACH)] = NAV_FLAG_WALK
        nav.area_flags[Int(NAV_AREA_BRIDGE)] = NAV_FLAG_WALK
        self.last_stitch_pair_checks = pair_checks
        nav.epoch += 1

    def _stitch_into_navmesh(mut self, mut nav: NavMesh):
        """Full tile-aware stitch fallback (delegates to `_splice_dirty_tiles_into_navmesh`)."""
        var all_slots = List[Int](capacity=len(self.tiles))
        for ti in range(len(self.tiles)):
            all_slots.append(ti)
        self._splice_dirty_tiles_into_navmesh(all_slots, nav)

    def _finish_rebuilt_items(
        mut self,
        physics: PhysicsWorld,
        mut items: List[_TileBuildJobItem],
        mut nav: NavMesh,
    ) -> Int:
        var rebuilt = 0
        for ii in range(len(items)):
            var slot = items[ii].tile_slot
            ref item = items[ii]
            var new_polys = item.out_polys.copy()
            var breach_cnt = 0

            # Generate explicit walkable breach polygons for active Voronoi breaches in this tile
            for bi in range(len(self.breaches)):
                ref br = self.breaches[bi]
                if not br.active:
                    continue
                if not _aabb_overlap_xz(
                    item.x0, item.z0, item.x1, item.z1,
                    br.bounds_min.x, br.bounds_min.z, br.bounds_max.x, br.bounds_max.z,
                ):
                    continue
                var bx0 = max(item.x0, br.bounds_min.x - Float32(0.65))
                var bz0 = max(item.z0, br.bounds_min.z - Float32(0.65))
                var bx1 = min(item.x1, br.bounds_max.x + Float32(0.65))
                var bz1 = min(item.z1, br.bounds_max.z + Float32(0.65))
                if bx1 - bx0 >= Float32(0.25) and bz1 - bz0 >= Float32(0.25):
                    new_polys.append(
                        _make_walkable_quad_poly(
                            bx0, bz0, bx1, bz1, br.floor_y, NAV_AREA_BREACH, Int32(10000 + br.id)
                        )
                    )
                    breach_cnt += 1

            # Generate walkable spline bridge quads overlapping this tile
            for bri in range(len(self.bridges)):
                ref brg = self.bridges[bri]
                if not brg.active:
                    continue
                var dir = brg.end - brg.start
                var horiz = Vec3(dir.x, Float32(0.0), dir.z)
                var hlen = horiz.length()
                if hlen < Float32(0.1):
                    continue
                for s in range(brg.segments):
                    var t0 = Float32(s) / Float32(brg.segments)
                    var t1 = Float32(s + 1) / Float32(brg.segments)
                    var tm = (t0 + t1) * Float32(0.5)
                    var am = Float32(4.0) * tm * (Float32(1.0) - tm) * brg.arch_height
                    var p0 = brg.start + dir * t0
                    var p1 = brg.start + dir * t1
                    var qx0 = min(p0.x, p1.x) - brg.half_width
                    var qx1 = max(p0.x, p1.x) + brg.half_width
                    var qz0 = min(p0.z, p1.z) - brg.half_width
                    var qz1 = max(p0.z, p1.z) + brg.half_width
                    if not _aabb_overlap_xz(item.x0, item.z0, item.x1, item.z1, qx0, qz0, qx1, qz1):
                        continue
                    var cx0 = max(item.x0, qx0)
                    var cx1 = min(item.x1, qx1)
                    var cz0 = max(item.z0, qz0)
                    var cz1 = min(item.z1, qz1)
                    if cx1 - cx0 >= Float32(0.25) and cz1 - cz0 >= Float32(0.25):
                        var ym = (p0.y + p1.y) * Float32(0.5) + am
                        new_polys.append(
                            _make_walkable_quad_poly(
                                cx0, cz0, cx1, cz1, ym, NAV_AREA_BRIDGE, Int32(20000 + brg.id * 32 + s)
                            )
                        )

            var auto_links = List[OffMeshLink]()
            if self.cfg.auto_parkour_links:
                auto_links = _probe_tile_parkour_links(
                    physics,
                    item.x0,
                    item.z0,
                    item.x1,
                    item.z1,
                    new_polys,
                    self.breaches,
                    self.cfg.parkour_cfg,
                    self.cfg.max_parkour_links_per_tile,
                    self.next_link_id,
                )

            var latency = max(1, self.frame_index - self.tiles[slot].dirty_frame)
            var was_breach = self.tiles[slot].has_breach and self.tiles[slot].priority >= TILE_PRIO_BREACH
            self.tiles[slot].polys = new_polys^
            self.tiles[slot].breach_poly_count = breach_cnt
            self.tiles[slot].auto_links = auto_links^
            self.tiles[slot].dirty = False
            self.tiles[slot].priority = TILE_PRIO_NORMAL
            self.tiles[slot].build_epoch = self.epoch + 1
            self.tiles[slot].rebuild_latency_frames = latency
            self.total_tiles_rebuilt += 1
            if was_breach:
                self.total_breach_rebuilds += 1
                if latency > self.max_breach_rebuild_frames:
                    self.max_breach_rebuild_frames = latency
            rebuilt += 1

        if rebuilt > 0:
            self.epoch += 1
            var dirty_slots = List[Int](capacity=len(items))
            for ii in range(len(items)):
                dirty_slots.append(items[ii].tile_slot)
            self._splice_dirty_tiles_into_navmesh(dirty_slots, nav)
        self.last_rebuilt_this_frame = rebuilt
        return rebuilt

    def _collect_tile_carvers(self, nav: NavMesh, mut item: _TileBuildJobItem):
        """Populates `item.obstacles` and `item.area_volumes` with active carvers overlapping
        this tile's padded XZ footprint for true sub-polygon contour carving (`#087`)."""
        var pad = self.cfg.tile_pad_m + self.cfg.nav_cfg.walkable_radius
        var px0 = item.x0 - pad
        var pz0 = item.z0 - pad
        var px1 = item.x1 + pad
        var pz1 = item.z1 + pad
        for oi in range(len(nav.obstacles)):
            ref obs = nav.obstacles[oi]
            if not obs.active:
                continue
            var ab = obs.world_aabb(self.cfg.nav_cfg.walkable_radius)
            if _aabb_overlap_xz(px0, pz0, px1, pz1, ab[0].x, ab[0].z, ab[1].x, ab[1].z):
                item.obstacles.append(obs)
        for vi in range(len(nav.area_volumes)):
            ref vol = nav.area_volumes[vi]
            var ab = vol.world_aabb()
            if _aabb_overlap_xz(px0, pz0, px1, pz1, ab[0].x, ab[0].z, ab[1].x, ab[1].z):
                item.area_volumes.append(vol.copy())

    def register_tiles_in_aabb(mut self, lo: Vec3, hi: Vec3, mark_dirty: Bool = True) -> Int:
        """Ensures all `(tx, tz)` tiles overlapping `[lo, hi]` exist in the cache."""
        var ts = max(Float32(1.0), self.cfg.tile_world_size)
        var tx0 = _tile_coord(min(lo.x, hi.x), ts)
        var tx1 = _tile_coord(max(lo.x, hi.x), ts)
        var tz0 = _tile_coord(min(lo.z, hi.z), ts)
        var tz1 = _tile_coord(max(lo.z, hi.z), ts)
        var count = 0
        for tz in range(tz0, tz1 + 1):
            for tx in range(tx0, tx1 + 1):
                var slot = self.ensure_tile(tx, tz, TILE_PRIO_NORMAL)
                if mark_dirty:
                    self.tiles[slot].dirty = True
                    self.tiles[slot].dirty_frame = self.frame_index
                count += 1
        return count

    def invalidate_aabb(mut self, lo: Vec3, hi: Vec3, priority: Int = TILE_PRIO_NORMAL) -> Int:
        """Marks ONLY existing cached tiles overlapping `[lo, hi]` (with walkable/pad margin) dirty
        in O(affected_tiles) via `tile_index` without spawning out-of-range tiles (`#087`)."""
        var pad = max(Float32(0.25), self.cfg.tile_pad_m) + self.cfg.nav_cfg.walkable_radius
        var ax0 = min(lo.x, hi.x) - pad
        var az0 = min(lo.z, hi.z) - pad
        var ax1 = max(lo.x, hi.x) + pad
        var az1 = max(lo.z, hi.z) + pad
        var ts = max(Float32(1.0), self.cfg.tile_world_size)
        var tx0 = _tile_coord(ax0 - Float32(1.0e-4), ts)
        var tx1 = _tile_coord(ax1 + Float32(1.0e-4), ts)
        var tz0 = _tile_coord(az0 - Float32(1.0e-4), ts)
        var tz1 = _tile_coord(az1 + Float32(1.0e-4), ts)
        var span_x = tx1 - tx0 + 1
        var span_z = tz1 - tz0 + 1
        var marked = 0
        if (
            span_x > 0
            and span_z > 0
            and span_x <= 1024
            and span_z <= 1024
            and span_x * span_z <= len(self.tiles) * 2 + 16
        ):
            for tz in range(tz0, tz1 + 1):
                for tx in range(tx0, tx1 + 1):
                    var i = self.find_tile(tx, tz)
                    if i < 0:
                        continue
                    if _aabb_overlap_xz(
                        self.tiles[i].world_min.x,
                        self.tiles[i].world_min.z,
                        self.tiles[i].world_max.x,
                        self.tiles[i].world_max.z,
                        ax0,
                        az0,
                        ax1,
                        az1,
                    ):
                        self.tiles[i].dirty = True
                        self.tiles[i].dirty_frame = self.frame_index
                        if priority > self.tiles[i].priority:
                            self.tiles[i].priority = priority
                        marked += 1
            return marked
        for i in range(len(self.tiles)):
            if _aabb_overlap_xz(
                self.tiles[i].world_min.x,
                self.tiles[i].world_min.z,
                self.tiles[i].world_max.x,
                self.tiles[i].world_max.z,
                ax0,
                az0,
                ax1,
                az1,
            ):
                self.tiles[i].dirty = True
                self.tiles[i].dirty_frame = self.frame_index
                if priority > self.tiles[i].priority:
                    self.tiles[i].priority = priority
                marked += 1
        return marked

    def _find_tracked_obstacle(self, oid: Int) -> Int:
        for i in range(len(self._tracked_obstacles)):
            if self._tracked_obstacles[i].id == oid:
                return i
        return -1

    def track_obstacle(mut self, obs: NavObstacle) -> Int:
        """Tracks dynamic `NavObstacle` spawn/move/resize/deactivate bounding boxes and marks
        ONLY affected existing cached tiles dirty for live voxel contour carving (`#087`)."""
        var ab = obs.world_aabb(self.cfg.nav_cfg.walkable_radius)
        var idx = self._find_tracked_obstacle(obs.id)
        if idx < 0:
            if not obs.active:
                return 0
            self._tracked_obstacles.append(
                _TrackedObstacleState(
                    obs.id,
                    obs.active,
                    obs.shape,
                    obs.pos,
                    obs.half_extents,
                    obs.radius,
                    obs.half_height,
                    obs.rot,
                    ab[0],
                    ab[1],
                )
            )
            var marked = self.invalidate_aabb(ab[0], ab[1], TILE_PRIO_SDF_EDIT)
            if marked > 0:
                self.obstacle_dirty_events += 1
            return marked

        var prev = self._tracked_obstacles[idx]
        if not obs.active:
            var marked = self.invalidate_aabb(prev.bmin, prev.bmax, TILE_PRIO_SDF_EDIT)
            var last = len(self._tracked_obstacles) - 1
            if idx != last:
                self._tracked_obstacles[idx] = self._tracked_obstacles[last]
            _ = self._tracked_obstacles.pop()
            if marked > 0:
                self.obstacle_dirty_events += 1
            return marked

        var pos_d2 = (prev.pos - obs.pos).length_squared()
        var he_d2 = (prev.half_extents - obs.half_extents).length_squared()
        var rot_dot = abs(
            prev.rot.x * obs.rot.x
            + prev.rot.y * obs.rot.y
            + prev.rot.z * obs.rot.z
            + prev.rot.w * obs.rot.w
        )
        var changed = (
            prev.shape != obs.shape
            or pos_d2 > Float32(1.0e-5)
            or he_d2 > Float32(1.0e-5)
            or abs(prev.radius - obs.radius) > Float32(1.0e-4)
            or abs(prev.half_height - obs.half_height) > Float32(1.0e-4)
            or rot_dot < Float32(0.9999)
        )
        if not changed:
            return 0
        self._tracked_obstacles[idx] = _TrackedObstacleState(
            obs.id,
            obs.active,
            obs.shape,
            obs.pos,
            obs.half_extents,
            obs.radius,
            obs.half_height,
            obs.rot,
            ab[0],
            ab[1],
        )
        var marked_old = self.invalidate_aabb(prev.bmin, prev.bmax, TILE_PRIO_SDF_EDIT)
        var marked_new = self.invalidate_aabb(ab[0], ab[1], TILE_PRIO_SDF_EDIT)
        var marked = marked_old + marked_new
        if marked > 0:
            self.obstacle_dirty_events += 1
        return marked

    def untrack_obstacle(mut self, obstacle_id: Int) -> Int:
        """Handles `NavObstacle` de-spawn by removing its tracked snapshot and marking previously
        overlapped tiles dirty so the carved cutout is cleanly restored on rebuild (`#087`)."""
        var idx = self._find_tracked_obstacle(obstacle_id)
        if idx < 0:
            return 0
        var prev = self._tracked_obstacles[idx]
        var last = len(self._tracked_obstacles) - 1
        if idx != last:
            self._tracked_obstacles[idx] = self._tracked_obstacles[last]
        _ = self._tracked_obstacles.pop()
        var marked = self.invalidate_aabb(prev.bmin, prev.bmax, TILE_PRIO_SDF_EDIT)
        if marked > 0:
            self.obstacle_dirty_events += 1
        return marked

    def sync_obstacles_from_nav(mut self, nav: NavMesh) -> Int:
        """Diffs `nav.obstacles` & `nav.area_volumes` against tracked snapshots, automatically
        marking tiles affected by obstacle spawn/move/de-spawn dirty so `_rebuild_tile_item`
        performs exact voxel contour carving without redundant whole-poly carving (`#087`)."""
        var total_marked = 0
        # 1. Detect de-spawned obstacles (present in `_tracked_obstacles`, absent from `nav.obstacles`)
        var ti = 0
        while ti < len(self._tracked_obstacles):
            var tid = self._tracked_obstacles[ti].id
            var still_present = False
            for oi in range(len(nav.obstacles)):
                if nav.obstacles[oi].id == tid:
                    still_present = True
                    break
            if not still_present:
                var prev = self._tracked_obstacles[ti]
                var last = len(self._tracked_obstacles) - 1
                if ti != last:
                    self._tracked_obstacles[ti] = self._tracked_obstacles[last]
                _ = self._tracked_obstacles.pop()
                var mk = self.invalidate_aabb(prev.bmin, prev.bmax, TILE_PRIO_SDF_EDIT)
                if mk > 0:
                    self.obstacle_dirty_events += 1
                total_marked += mk
            else:
                ti += 1

        # 2. Detect spawned / moved / resized / deactivated obstacles
        for oi in range(len(nav.obstacles)):
            total_marked += self.track_obstacle(nav.obstacles[oi])

        # 3. Detect newly added or removed `NavConvexVolume` area volumes
        var cur_vols = len(nav.area_volumes)
        if cur_vols != self._tracked_volume_count:
            if cur_vols > self._tracked_volume_count:
                for vi in range(self._tracked_volume_count, cur_vols):
                    var ab = nav.area_volumes[vi].world_aabb()
                    total_marked += self.invalidate_aabb(ab[0], ab[1], TILE_PRIO_SDF_EDIT)
            else:
                # Volume removed: mark all cached tiles dirty so removed area markings clear cleanly
                for i in range(len(self.tiles)):
                    self.tiles[i].dirty = True
                    self.tiles[i].dirty_frame = self.frame_index
                    total_marked += 1
            self._tracked_volume_count = cur_vols
        return total_marked

    def step_rebuild(
        mut self,
        physics: PhysicsWorld,
        mut nav: NavMesh,
        mut pool: JobPool,
        max_tiles_override: Int = 0,
    ) -> Int:
        """Advances one frame: reconciles dynamic obstacle dirty bounds, dispatches up to
        `max_tiles_per_frame` highest-priority dirty tiles across `pool` (`run_parallel_ctx`),
        generates voxel-carved polygons, breach polygons & `ParkourSolver` `OffMeshLink`s,
        and stitches rebuilt tiles into `nav`."""
        self.frame_index += 1
        if len(self.tile_poly_ids) == 0 and len(nav.polys) > 0:
            _ = self.hydrate_untracked_from_navmesh(nav)
        _ = self.sync_obstacles_from_nav(nav)
        var budget = max_tiles_override if max_tiles_override > 0 else self.cfg.max_tiles_per_frame
        var picked = self._select_dirty_tiles(budget)
        if len(picked) == 0:
            self.last_rebuilt_this_frame = 0
            return 0

        var items = List[_TileBuildJobItem](capacity=len(picked))
        for i in range(len(picked)):
            var slot = picked[i]
            ref t = self.tiles[slot]
            var item = _TileBuildJobItem(
                slot, t.tx, t.tz, t.world_min.x, t.world_min.z, t.world_max.x, t.world_max.z
            )
            self._extract_tile_triangles(
                physics, item.x0, item.z0, item.x1, item.z1, item.tri_a, item.tri_b, item.tri_c
            )
            self._collect_tile_carvers(nav, item)
            items.append(item^)

        if len(items) > 1:
            var ctx = _TileRebuildCtx(Int(Pointer(to=items)), self.cfg.nav_cfg, self.cfg.tile_pad_m)
            run_parallel_ctx(pool, len(items), ctx, _worker_rebuild_tile)
            _ = ctx.items_addr
        elif len(items) == 1:
            _rebuild_tile_item(items[0], self.cfg.nav_cfg)

        return self._finish_rebuilt_items(physics, items, nav)

    def step_rebuild_sync(
        mut self,
        physics: PhysicsWorld,
        mut nav: NavMesh,
        max_tiles_override: Int = 0,
    ) -> Int:
        """Deterministic single-threaded rebuild step (useful for tests or headless frames without a `JobPool`)."""
        self.frame_index += 1
        if len(self.tile_poly_ids) == 0 and len(nav.polys) > 0:
            _ = self.hydrate_untracked_from_navmesh(nav)
        _ = self.sync_obstacles_from_nav(nav)
        var budget = max_tiles_override if max_tiles_override > 0 else self.cfg.max_tiles_per_frame
        var picked = self._select_dirty_tiles(budget)
        if len(picked) == 0:
            self.last_rebuilt_this_frame = 0
            return 0

        var items = List[_TileBuildJobItem](capacity=len(picked))
        for i in range(len(picked)):
            var slot = picked[i]
            ref t = self.tiles[slot]
            var item = _TileBuildJobItem(
                slot, t.tx, t.tz, t.world_min.x, t.world_min.z, t.world_max.x, t.world_max.z
            )
            self._extract_tile_triangles(
                physics, item.x0, item.z0, item.x1, item.z1, item.tri_a, item.tri_b, item.tri_c
            )
            self._collect_tile_carvers(nav, item)
            items.append(item^)

        for i in range(len(items)):
            _rebuild_tile_item(items[i], self.cfg.nav_cfg)

        return self._finish_rebuilt_items(physics, items, nav)

    def rebuild_all_dirty(
        mut self,
        physics: PhysicsWorld,
        mut nav: NavMesh,
        mut pool: JobPool,
    ) -> Int:
        """Rebuilds all currently dirty tiles (initial world bake or obstacle sync)."""
        _ = self.sync_obstacles_from_nav(nav)
        var n_dirty = self.dirty_tile_count()
        if n_dirty == 0:
            return 0
        return self.step_rebuild(physics, nav, pool, max_tiles_override=n_dirty)

    def query_breach_path(
        self,
        nav: NavMesh,
        start: Vec3,
        goal: Vec3,
        max_search_dist: Float32 = 12.0,
    ) -> NavPath:
        """Queries a dynamic path through the live stitched `NavMesh` (honoring breach polygons
        and auto-generated `ParkourSolver` `OffMeshLink`s)."""
        return nav.find_path(start, goal, max_search_dist)


struct StreamingNavTileCacheSet(Resource, Copyable, Movable):
    """Per-radius `StreamingNavTileCache` array synchronized 1:1 with `NavMeshSet.meshes`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.nav.StreamingNavTileCacheSet")

    var radii: List[Float32]
    var caches: List[StreamingNavTileCache]

    def __init__(out self):
        self.radii = List[Float32]()
        self.caches = List[StreamingNavTileCache]()

    def __init__(out self, *, copy: Self):
        self.radii = copy.radii.copy()
        self.caches = copy.caches.copy()

    def count(self) -> Int:
        return len(self.caches)

    def configure_for_nav_set(
        mut self,
        nav_set: NavMeshSet,
        base_cfg: StreamingNavConfig = StreamingNavConfig(),
    ):
        """Creates one `StreamingNavTileCache` per radius profile in `nav_set`."""
        self.radii.clear()
        self.caches.clear()
        for i in range(nav_set.count()):
            var cfg = base_cfg.copy()
            cfg.nav_cfg = nav_set.meshes[i].cfg
            cfg.nav_cfg.walkable_radius = nav_set.radii[i]
            self.radii.append(nav_set.radii[i])
            self.caches.append(StreamingNavTileCache(cfg))

    def seed_from_nav_set(
        mut self,
        nav_set: NavMeshSet,
        base_cfg: StreamingNavConfig = StreamingNavConfig(),
    ) -> Int:
        """Configures and seeds every per-radius `StreamingNavTileCache` directly from `nav_set`
        so destruction splices never wipe out baked multi-radius polygons (`#087`)."""
        self.configure_for_nav_set(nav_set, base_cfg)
        var total = 0
        for i in range(min(len(self.caches), nav_set.count())):
            total += self.caches[i].seed_from_navmesh(nav_set.meshes[i])
        return total

    def ensure_synced(mut self, nav_set: NavMeshSet, base_cfg: StreamingNavConfig = StreamingNavConfig()):
        if len(self.caches) != nav_set.count():
            self.configure_for_nav_set(nav_set, base_cfg)
            return
        for i in range(nav_set.count()):
            if abs(self.radii[i] - nav_set.radii[i]) > Float32(1.0e-4):
                self.configure_for_nav_set(nav_set, base_cfg)
                return

    def register_tiles_in_aabb(mut self, lo: Vec3, hi: Vec3, mark_dirty: Bool = True) -> Int:
        var total = 0
        for i in range(len(self.caches)):
            total += self.caches[i].register_tiles_in_aabb(lo, hi, mark_dirty)
        return total

    def invalidate_aabb(mut self, lo: Vec3, hi: Vec3, priority: Int = TILE_PRIO_NORMAL) -> Int:
        var total = 0
        for i in range(len(self.caches)):
            total += self.caches[i].invalidate_aabb(lo, hi, priority)
        return total

    def notify_sdf_edit_bounds(mut self, lo: Vec3, hi: Vec3) -> Int:
        var total = 0
        for i in range(len(self.caches)):
            total += self.caches[i].notify_sdf_edit_bounds(lo, hi)
        return total

    def consume_destruction_queue(mut self, mut dq: DestructionQueueResource) -> Int:
        """Consumes pending `NavDirtyBoundsEvent`s across ALL radius caches in the set (`#087`)."""
        var n = len(dq.nav_dirty_bounds)
        if n == 0:
            return 0
        var n_caches = len(self.caches)
        for i in range(n):
            ref ev = dq.nav_dirty_bounds[i]
            var fy = min(ev.bounds_min.y, ev.bounds_max.y)
            for ci in range(n_caches):
                _ = self.caches[ci].notify_breach_bounds(
                    ev.bounds_min, ev.bounds_max, floor_y=fy, rubble_height=Float32(0.75)
                )
            dq.total_nav_invalidations += 1
        dq.nav_dirty_bounds.clear()
        return n

    def dirty_tile_count(self) -> Int:
        var total = 0
        for i in range(len(self.caches)):
            total += self.caches[i].dirty_tile_count()
        return total

    def sync_obstacles_from_nav_set(mut self, nav_set: NavMeshSet) -> Int:
        """Reconciles dynamic obstacle dirty bounds across all radius caches in `nav_set` (`#087`)."""
        var n = min(len(self.caches), nav_set.count())
        var marked = 0
        for i in range(n):
            marked += self.caches[i].sync_obstacles_from_nav(nav_set.meshes[i])
        return marked

    def step_rebuild_set(
        mut self,
        physics: PhysicsWorld,
        mut nav_set: NavMeshSet,
        mut pool: JobPool,
        max_tiles_override: Int = 0,
    ) -> Int:
        """Advances one budgeted streaming tile rebuild across all radius profiles in `nav_set`."""
        var n = min(len(self.caches), nav_set.count())
        var rebuilt = 0
        for i in range(n):
            rebuilt += self.caches[i].step_rebuild(physics, nav_set.meshes[i], pool, max_tiles_override)
        return rebuilt

    def step_rebuild_set_sync(
        mut self,
        physics: PhysicsWorld,
        mut nav_set: NavMeshSet,
        max_tiles_override: Int = 0,
    ) -> Int:
        """Deterministic single-threaded rebuild across all radius profiles in `nav_set`."""
        var n = min(len(self.caches), nav_set.count())
        var rebuilt = 0
        for i in range(n):
            rebuilt += self.caches[i].step_rebuild_sync(physics, nav_set.meshes[i], max_tiles_override)
        return rebuilt
