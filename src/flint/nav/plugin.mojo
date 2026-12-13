"""Flint v5 Navigation Plugin & ECS Component Schemas (`flint.nav.plugin`).

Provides:
- `NavPluginStateResource`: `Resource` owning `NavMesh`, `CrowdSimulator`,
  `CrowdNavBridge`, `baked`, `draw_debug`, `last_poly_count`, and entity-to-bridge map.
- 2 POD `SerializableComponent` ECS schemas:
  `NavMeshComponent` (`"NAVM"`) and `NavAgentComponent` (`"NAVA"`).
- `register_nav_components(mut world: World)` & `register_nav_codecs(mut reg: ComponentRegistry)`.
- `bake_from_physics(mut world: World, cfg: NavMeshConfig = NavMeshConfig()) -> Int`.
- `NavPlugin(draw_debug=True)`: registers nav components, `NavPluginStateResource`,
  `STAGE_FIXED_UPDATE` ORCA/NavMesh crowd stepping (`flint.nav.crowd_step`), and
  `STAGE_POST_UPDATE` wireframe polygon extraction to `RenderWorld.overlay_lines`
  (`flint.nav.debug_extract`) before `RenderPlugin` draws `STAGE_LAST`.
"""
from std.collections import Dict, List
from std.math import abs, floor, isfinite, max, min
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FixedTime,
    Resource,
    Resources,
    STAGE_FIXED_UPDATE,
    STAGE_POST_UPDATE,
)
from flint.assets.json import JsonDocument
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import (
    Component,
    Entity,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.nav.navmesh import (
    NAV_AREA_NULL,
    NAV_AREA_WALKABLE,
    OBSTACLE_BOX,
    OBSTACLE_CYLINDER,
    OFFMESH_JUMP,
    NavConvexVolume,
    NavMesh,
    NavMeshConfig,
    NavObstacle,
    OffMeshLink,
)
from flint.nav.orca import CrowdNavBridge, CrowdSimulator
from flint.nav.pathfollow import NavMeshSet, NavPathFollower
from flint.nav.streaming_cache import StreamingNavTileCache, StreamingNavTileCacheSet
from flint.physics.destruction import DestructionQueueResource
from flint.physics.narrowphase import ConvexHull
from flint.physics.plugin import ColliderComponent, RigidBodyComponent
from flint.physics.world import (
    BODY_MOTION_DYNAMIC,
    BODY_SHAPE_BOX,
    BODY_SHAPE_CAPSULE,
    BODY_SHAPE_COMPOUND,
    BODY_SHAPE_CONVEX_HULL,
    BODY_SHAPE_HEIGHTFIELD,
    BODY_SHAPE_SPHERE,
    PhysicsWorld,
)
from flint.render.render_world import RenderWorld
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    Parent,
    SerializableComponent,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@always_inline
def _f32_s(v: Float32) -> String:
    return String(Float64(v))


def _vec3_json(v: Vec3) -> String:
    return "[" + _f32_s(v.x) + ", " + _f32_s(v.y) + ", " + _f32_s(v.z) + "]"


def _read_vec3_json(doc: JsonDocument, node: Int, fallback: Vec3 = Vec3()) -> Vec3:
    if doc.array_size(node) < 3:
        return fallback
    return Vec3(
        Float32(doc.number(doc.at(node, 0), Float64(fallback.x))),
        Float32(doc.number(doc.at(node, 1), Float64(fallback.y))),
        Float32(doc.number(doc.at(node, 2), Float64(fallback.z))),
    )


# ---------------------------------------------------------------------------
# Resource
# ---------------------------------------------------------------------------

struct NavPluginStateResource(Resource, Movable):
    """Owns runtime `NavMesh`, multi-radius `NavMeshSet`, `CrowdSimulator`, `CrowdNavBridge`, and debug overlay state."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.nav.NavPluginStateResource")
    var navmesh: NavMesh
    var nav_set: NavMeshSet
    var crowd: CrowdSimulator
    var bridge: CrowdNavBridge
    var baked: Bool
    var draw_debug: Bool
    var last_poly_count: Int
    var entity_to_bridge: Dict[UInt64, Int]
    var entity_to_obstacle: Dict[UInt64, Int]
    var entity_obstacle_cache: Dict[UInt64, NavObstacle]
    var entity_to_offmesh: Dict[UInt64, Int]
    var next_obstacle_id: Int
    var max_repaths_per_frame: Int

    def __init__(out self, draw_debug: Bool = True, max_repaths_per_frame: Int = 32):
        self.navmesh = NavMesh()
        self.nav_set = NavMeshSet()
        self.crowd = CrowdSimulator()
        self.bridge = CrowdNavBridge()
        self.bridge.max_repaths_per_frame = max_repaths_per_frame
        self.baked = False
        self.draw_debug = draw_debug
        self.last_poly_count = 0
        self.entity_to_bridge = Dict[UInt64, Int]()
        self.entity_to_obstacle = Dict[UInt64, Int]()
        self.entity_obstacle_cache = Dict[UInt64, NavObstacle]()
        self.entity_to_offmesh = Dict[UInt64, Int]()
        self.next_obstacle_id = 1
        self.max_repaths_per_frame = max_repaths_per_frame

    def bake_from_physics(
        mut self,
        pw: PhysicsWorld,
        cfg: NavMeshConfig = NavMeshConfig(),
    ) -> Int:
        self.navmesh = NavMesh.build_from_physics(pw, cfg)
        self.crowd = CrowdSimulator()
        self.bridge = CrowdNavBridge()
        self.bridge.max_repaths_per_frame = self.max_repaths_per_frame
        self.entity_to_bridge.clear()
        self.entity_to_obstacle.clear()
        self.entity_obstacle_cache.clear()
        self.entity_to_offmesh.clear()
        self.last_poly_count = self.navmesh.poly_count()
        self.baked = self.last_poly_count > 0
        return self.last_poly_count

    def bake_set_from_physics(
        mut self,
        pw: PhysicsWorld,
        cfg: NavMeshConfig,
        radii: List[Float32],
    ) -> Int:
        """Bakes a multi-radius `NavMeshSet` (and syncs default `self.navmesh` to the first profile)."""
        self.nav_set = NavMeshSet.build_from_physics(pw, cfg, radii)
        if self.nav_set.count() > 0:
            self.navmesh = self.nav_set.meshes[0].copy()
        self.crowd = CrowdSimulator()
        self.bridge = CrowdNavBridge()
        self.bridge.max_repaths_per_frame = self.max_repaths_per_frame
        self.entity_to_bridge.clear()
        self.entity_to_obstacle.clear()
        self.entity_obstacle_cache.clear()
        self.entity_to_offmesh.clear()
        self.last_poly_count = self.navmesh.poly_count()
        self.baked = self.last_poly_count > 0
        return self.nav_set.count()

    def nav_index_for_radius(self, radius: Float32) -> Int:
        return self.nav_set.mesh_index_for_radius(radius)

    def has_nav_set(self) -> Bool:
        return self.nav_set.count() > 0

    def total_poly_count(self) -> Int:
        if self.nav_set.count() > 0:
            var total = 0
            for i in range(self.nav_set.count()):
                total += self.nav_set.meshes[i].poly_count()
            return total
        return self.navmesh.poly_count()


# ---------------------------------------------------------------------------
# 2 Serializable ECS Nav Components
# ---------------------------------------------------------------------------

struct NavMeshComponent(SerializableComponent, ImplicitlyCopyable):
    """NavMesh bake settings and debug visualization toggle."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.nav.NavMeshComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "NavMeshComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("NAVM")
    comptime SCHEMA_VERSION: Int = 1

    var cell_size: Float32
    var cell_height: Float32
    var walkable_slope_deg: Float32
    var walkable_height: Float32
    var walkable_climb: Float32
    var walkable_radius: Float32
    var max_edge_len: Float32
    var max_simplification_error: Float32
    var min_region_cells: Int
    var tile_size: Int
    var max_verts_per_poly: Int
    var enabled: Bool
    var draw_debug: Bool
    var auto_bake: Bool

    def __init__(
        out self,
        cell_size: Float32 = 0.25,
        cell_height: Float32 = 0.10,
        walkable_slope_deg: Float32 = 46.0,
        walkable_height: Float32 = 1.80,
        walkable_climb: Float32 = 0.40,
        walkable_radius: Float32 = 0.35,
        max_edge_len: Float32 = 6.0,
        max_simplification_error: Float32 = 0.35,
        min_region_cells: Int = 3,
        tile_size: Int = 16,
        max_verts_per_poly: Int = 6,
        enabled: Bool = True,
        draw_debug: Bool = True,
        auto_bake: Bool = False,
    ):
        self.cell_size = cell_size
        self.cell_height = cell_height
        self.walkable_slope_deg = walkable_slope_deg
        self.walkable_height = walkable_height
        self.walkable_climb = walkable_climb
        self.walkable_radius = walkable_radius
        self.max_edge_len = max_edge_len
        self.max_simplification_error = max_simplification_error
        self.min_region_cells = min_region_cells
        self.tile_size = tile_size
        self.max_verts_per_poly = max_verts_per_poly
        self.enabled = enabled
        self.draw_debug = draw_debug
        self.auto_bake = auto_bake

    def to_config(self) -> NavMeshConfig:
        var c = NavMeshConfig()
        c.cell_size = max(Float32(0.05), self.cell_size) if isfinite(self.cell_size) else Float32(0.25)
        c.cell_height = max(Float32(0.02), self.cell_height) if isfinite(self.cell_height) else Float32(0.10)
        c.walkable_slope_deg = self.walkable_slope_deg if isfinite(self.walkable_slope_deg) else Float32(46.0)
        c.walkable_height = self.walkable_height if isfinite(self.walkable_height) else Float32(1.80)
        c.walkable_climb = self.walkable_climb if isfinite(self.walkable_climb) else Float32(0.40)
        c.walkable_radius = self.walkable_radius if isfinite(self.walkable_radius) else Float32(0.35)
        c.max_edge_len = self.max_edge_len if isfinite(self.max_edge_len) else Float32(6.0)
        c.max_simplification_error = (
            self.max_simplification_error if isfinite(self.max_simplification_error) else Float32(0.35)
        )
        c.min_region_cells = max(1, self.min_region_cells)
        c.tile_size = max(8, self.tile_size)
        c.max_verts_per_poly = max(3, self.max_verts_per_poly)
        return c

    def write_bin(self, mut out: BlobWriter):
        out.f32(self.cell_size)
        out.f32(self.cell_height)
        out.f32(self.walkable_slope_deg)
        out.f32(self.walkable_height)
        out.f32(self.walkable_climb)
        out.f32(self.walkable_radius)
        out.f32(self.max_edge_len)
        out.f32(self.max_simplification_error)
        out.integer(self.min_region_cells)
        out.integer(self.tile_size)
        out.integer(self.max_verts_per_poly)
        out.boolean(self.enabled)
        out.boolean(self.draw_debug)
        out.boolean(self.auto_bake)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var cs = reader.f32()
        var ch = reader.f32()
        var ws = reader.f32()
        var wh = reader.f32()
        var wc = reader.f32()
        var wr = reader.f32()
        var mel = reader.f32()
        var mse = reader.f32()
        var mrc = reader.integer()
        var ts = reader.integer()
        var mvp = reader.integer()
        var en = reader.boolean()
        var dd = reader.boolean()
        var ab = reader.boolean()
        if reader.failed:
            raise Error("NavMeshComponent: truncated blob")
        return Self(cs, ch, ws, wh, wc, wr, mel, mse, mrc, ts, mvp, en, dd, ab)

    def write_json(self) -> String:
        return (
            "{\"cell_size\": " + _f32_s(self.cell_size)
            + ", \"cell_height\": " + _f32_s(self.cell_height)
            + ", \"walkable_slope_deg\": " + _f32_s(self.walkable_slope_deg)
            + ", \"walkable_height\": " + _f32_s(self.walkable_height)
            + ", \"walkable_climb\": " + _f32_s(self.walkable_climb)
            + ", \"walkable_radius\": " + _f32_s(self.walkable_radius)
            + ", \"max_edge_len\": " + _f32_s(self.max_edge_len)
            + ", \"max_simplification_error\": " + _f32_s(self.max_simplification_error)
            + ", \"min_region_cells\": " + String(self.min_region_cells)
            + ", \"tile_size\": " + String(self.tile_size)
            + ", \"max_verts_per_poly\": " + String(self.max_verts_per_poly)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"draw_debug\": " + ("true" if self.draw_debug else "false")
            + ", \"auto_bake\": " + ("true" if self.auto_bake else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var cs = Float32(doc.number(doc.object_get(node, "cell_size"), 0.25))
        var ch = Float32(doc.number(doc.object_get(node, "cell_height"), 0.10))
        var ws = Float32(doc.number(doc.object_get(node, "walkable_slope_deg"), 46.0))
        var wh = Float32(doc.number(doc.object_get(node, "walkable_height"), 1.80))
        var wc = Float32(doc.number(doc.object_get(node, "walkable_climb"), 0.40))
        var wr = Float32(doc.number(doc.object_get(node, "walkable_radius"), 0.35))
        var mel = Float32(doc.number(doc.object_get(node, "max_edge_len"), 6.0))
        var mse = Float32(doc.number(doc.object_get(node, "max_simplification_error"), 0.35))
        var mrc = doc.integer(doc.object_get(node, "min_region_cells"), 3)
        var ts = doc.integer(doc.object_get(node, "tile_size"), 16)
        var mvp = doc.integer(doc.object_get(node, "max_verts_per_poly"), 6)
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        var dd = doc.boolean(doc.object_get(node, "draw_debug"), True)
        var ab = doc.boolean(doc.object_get(node, "auto_bake"), False)
        return Self(cs, ch, ws, wh, wc, wr, mel, mse, mrc, ts, mvp, en, dd, ab)


struct NavAgentComponent(SerializableComponent, ImplicitlyCopyable):
    """Autonomous crowd steering agent synchronized via `CrowdNavBridge`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.nav.NavAgentComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "NavAgentComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("NAVA")
    comptime SCHEMA_VERSION: Int = 1

    var goal: Vec3
    var has_goal: Bool
    var max_speed: Float32
    var radius: Float32
    var arrival_radius: Float32
    var waypoint_radius: Float32
    var enabled: Bool
    var agent_id: Int
    var bridge_idx: Int

    def __init__(
        out self,
        goal: Vec3 = Vec3(),
        has_goal: Bool = False,
        max_speed: Float32 = 3.5,
        radius: Float32 = 0.35,
        arrival_radius: Float32 = 0.45,
        waypoint_radius: Float32 = 0.65,
        enabled: Bool = True,
        agent_id: Int = -1,
        bridge_idx: Int = -1,
    ):
        self.goal = goal
        self.has_goal = has_goal
        self.max_speed = max_speed
        self.radius = radius
        self.arrival_radius = arrival_radius
        self.waypoint_radius = waypoint_radius
        self.enabled = enabled
        self.agent_id = agent_id
        self.bridge_idx = bridge_idx

    def write_bin(self, mut out: BlobWriter):
        out.vec3(self.goal)
        out.boolean(self.has_goal)
        out.f32(self.max_speed)
        out.f32(self.radius)
        out.f32(self.arrival_radius)
        out.f32(self.waypoint_radius)
        out.boolean(self.enabled)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var gl = reader.vec3()
        var hg = reader.boolean()
        var ms = reader.f32()
        var rad = reader.f32()
        var ar = reader.f32()
        var wr = reader.f32()
        var en = reader.boolean()
        if reader.failed:
            raise Error("NavAgentComponent: truncated blob")
        return Self(gl, hg, ms, rad, ar, wr, en, -1, -1)

    def write_json(self) -> String:
        return (
            "{\"goal\": " + _vec3_json(self.goal)
            + ", \"has_goal\": " + ("true" if self.has_goal else "false")
            + ", \"max_speed\": " + _f32_s(self.max_speed)
            + ", \"radius\": " + _f32_s(self.radius)
            + ", \"arrival_radius\": " + _f32_s(self.arrival_radius)
            + ", \"waypoint_radius\": " + _f32_s(self.waypoint_radius)
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var gl = _read_vec3_json(doc, doc.object_get(node, "goal"), Vec3())
        var hg = doc.boolean(doc.object_get(node, "has_goal"), False)
        var ms = Float32(doc.number(doc.object_get(node, "max_speed"), 3.5))
        var rad = Float32(doc.number(doc.object_get(node, "radius"), 0.35))
        var ar = Float32(doc.number(doc.object_get(node, "arrival_radius"), 0.45))
        var wr = Float32(doc.number(doc.object_get(node, "waypoint_radius"), 0.65))
        var en = doc.boolean(doc.object_get(node, "enabled"), True)
        return Self(gl, hg, ms, rad, ar, wr, en, -1, -1)


struct NavObstacleComponent(SerializableComponent, ImplicitlyCopyable):
    """Dynamic NavMesh carving obstacle synced automatically to `NavMesh.add_obstacle`/`update_obstacle`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.nav.NavObstacleComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "NavObstacleComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("NAVO")
    comptime SCHEMA_VERSION: Int = 1

    var shape: UInt8
    var half_extents: Vec3
    var radius: Float32
    var half_height: Float32
    var active: Bool
    var obstacle_id: Int

    def __init__(
        out self,
        shape: UInt8 = OBSTACLE_BOX,
        half_extents: Vec3 = Vec3(0.5, 0.5, 0.5),
        radius: Float32 = 0.5,
        half_height: Float32 = 0.5,
        active: Bool = True,
        obstacle_id: Int = -1,
    ):
        self.shape = shape
        self.half_extents = half_extents
        self.radius = radius
        self.half_height = half_height
        self.active = active
        self.obstacle_id = obstacle_id

    @staticmethod
    def box(half_extents: Vec3 = Vec3(0.5, 0.5, 0.5), active: Bool = True) -> Self:
        return Self(OBSTACLE_BOX, half_extents, half_extents.length(), half_extents.y, active, -1)

    @staticmethod
    def cylinder(radius: Float32 = 0.5, half_height: Float32 = 0.75, active: Bool = True) -> Self:
        return Self(OBSTACLE_CYLINDER, Vec3(radius, half_height, radius), radius, half_height, active, -1)

    def write_bin(self, mut out: BlobWriter):
        out.u8(self.shape)
        out.vec3(self.half_extents)
        out.f32(self.radius)
        out.f32(self.half_height)
        out.boolean(self.active)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var sh = reader.u8()
        var he = reader.vec3()
        var rad = reader.f32()
        var hh = reader.f32()
        var act = reader.boolean()
        if reader.failed:
            raise Error("NavObstacleComponent: truncated blob")
        return Self(sh, he, rad, hh, act, -1)

    def write_json(self) -> String:
        return (
            "{\"shape\": " + String(Int(self.shape))
            + ", \"half_extents\": " + _vec3_json(self.half_extents)
            + ", \"radius\": " + _f32_s(self.radius)
            + ", \"half_height\": " + _f32_s(self.half_height)
            + ", \"active\": " + ("true" if self.active else "false")
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var sh = UInt8(max(0, doc.integer(doc.object_get(node, "shape"), Int(OBSTACLE_BOX))))
        var he = _read_vec3_json(doc, doc.object_get(node, "half_extents"), Vec3(0.5, 0.5, 0.5))
        var rad = Float32(doc.number(doc.object_get(node, "radius"), 0.5))
        var hh = Float32(doc.number(doc.object_get(node, "half_height"), 0.5))
        var act = doc.boolean(doc.object_get(node, "active"), True)
        return Self(sh, he, rad, hh, act, -1)


struct NavPathFollowerComponent(Component, Copyable, Movable):
    """Unified ECS path-follower component routed through `CrowdNavBridge` + `NavMeshSet`
    (string-pulled corridor + off-mesh traversal + ORCA avoidance + budgeted repath)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.nav.NavPathFollowerComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var follower: NavPathFollower
    var goal: Vec3
    var has_goal: Bool
    var enabled: Bool
    var goal_applied: Bool
    var radius: Float32
    var bridge_idx: Int
    var agent_id: Int

    def __init__(
        out self,
        max_speed: Float32 = 3.5,
        arrival_radius: Float32 = 0.25,
        goal: Vec3 = Vec3(),
        has_goal: Bool = False,
        enabled: Bool = True,
        radius: Float32 = 0.35,
    ):
        self.follower = NavPathFollower(max_speed=max_speed, arrival_radius=arrival_radius)
        self.goal = goal
        self.has_goal = has_goal
        self.enabled = enabled
        self.goal_applied = False
        self.radius = max(Float32(0.05), radius)
        self.bridge_idx = -1
        self.agent_id = -1

    def __init__(out self, *, copy: Self):
        self.follower = copy.follower.copy()
        self.goal = copy.goal
        self.has_goal = copy.has_goal
        self.enabled = copy.enabled
        self.goal_applied = copy.goal_applied
        self.radius = copy.radius
        self.bridge_idx = copy.bridge_idx
        self.agent_id = copy.agent_id

    def set_goal(mut self, target: Vec3):
        self.goal = target
        self.has_goal = True
        self.goal_applied = False


struct OffMeshLinkComponent(Component, Copyable, ImplicitlyCopyable, Movable):
    """Authorable off-mesh jump/ladder/portal link synced into `NavPluginStateResource.navmesh`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.nav.OffMeshLinkComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var start_offset: Vec3
    var end_offset: Vec3
    var radius: Float32
    var kind: UInt8
    var bidirectional: Bool
    var cost_scale: Float32
    var enabled: Bool
    var registered_slot: Int

    def __init__(
        out self,
        start_offset: Vec3 = Vec3(),
        end_offset: Vec3 = Vec3(0.0, 0.0, 2.0),
        radius: Float32 = 0.6,
        kind: UInt8 = OFFMESH_JUMP,
        bidirectional: Bool = True,
        cost_scale: Float32 = 1.2,
        enabled: Bool = True,
    ):
        self.start_offset = start_offset
        self.end_offset = end_offset
        self.radius = radius
        self.kind = kind
        self.bidirectional = bidirectional
        self.cost_scale = cost_scale
        self.enabled = enabled
        self.registered_slot = -1


# ---------------------------------------------------------------------------
# Registration & Bake Helpers
# ---------------------------------------------------------------------------

def register_nav_components(mut world: World):
    """Idempotently registers all navigation components on `world`."""
    _ = world.register_component[NavMeshComponent]()
    _ = world.register_component[NavAgentComponent]()
    _ = world.register_component[NavObstacleComponent]()
    _ = world.register_component[NavPathFollowerComponent]()
    _ = world.register_component[OffMeshLinkComponent]()


def register_nav_codecs(mut reg: ComponentRegistry):
    """Registers `NavMeshComponent`, `NavAgentComponent`, and `NavObstacleComponent` codecs on `ComponentRegistry`."""
    reg.register[NavMeshComponent]()
    reg.register[NavAgentComponent]()
    reg.register[NavObstacleComponent]()


def _build_physics_world_from_ecs(mut world: World) -> PhysicsWorld:
    var pw = PhysicsWorld(gravity=0.0)
    pw.begin_body_batch()
    var col_mask = world.bit_for[ColliderComponent]()
    var col_ents = world.query_entities(col_mask)
    for i in range(len(col_ents)):
        var e = col_ents[i]
        var col_opt = world.get_ptr[ColliderComponent](e)
        if not col_opt:
            continue
        ref col = col_opt.value()[unsafe_offset=0]
        if col.is_trigger:
            continue
        var rb_opt = world.get_ptr[RigidBodyComponent](e)
        if rb_opt:
            ref rb = rb_opt.value()[unsafe_offset=0]
            if not rb.active or rb.motion_mode == BODY_MOTION_DYNAMIC:
                continue
        var pos = Vec3()
        var rot = Quat.identity()
        var gt_opt = world.get_ptr[GlobalTransform](e)
        if gt_opt:
            pos = gt_opt.value()[unsafe_offset=0].translation
            rot = gt_opt.value()[unsafe_offset=0].rotation
        else:
            var lt_opt = world.get_ptr[LocalTransform](e)
            if lt_opt:
                pos = lt_opt.value()[unsafe_offset=0].translation
                rot = lt_opt.value()[unsafe_offset=0].rotation
        var w_pos = pos + rot.rotate(col.local_offset)
        var w_rot = (rot * col.local_rot).normalized()
        if col.shape == BODY_SHAPE_SPHERE:
            _ = pw.add_sphere(w_pos, col.radius, Float32(0.0), w_rot)
        elif col.shape == BODY_SHAPE_CAPSULE:
            _ = pw.add_capsule(w_pos, col.radius, col.half_height, Float32(0.0), w_rot)
        elif col.shape == BODY_SHAPE_CONVEX_HULL and len(col.points) >= 4:
            var hull = ConvexHull.build_quickhull(col.points)
            _ = pw.add_convex_hull(w_pos, hull, Float32(0.0), w_rot)
        elif col.shape == BODY_SHAPE_COMPOUND and len(col.compound_shape.children) > 0:
            _ = pw.add_compound(w_pos, col.compound_shape, Float32(0.0), w_rot)
        elif col.shape == BODY_SHAPE_HEIGHTFIELD and col.heightfield_collider.nx >= 2 and col.heightfield_collider.nz >= 2:
            _ = pw.add_heightfield(col.heightfield_collider, w_pos, w_rot)
        elif col.shape == BODY_SHAPE_BOX:
            _ = pw.add_box(w_pos, col.half_extents, Float32(0.0), w_rot)
    pw.end_body_batch()
    return pw^


def bake_from_physics(
    mut world: World,
    cfg: NavMeshConfig = NavMeshConfig(),
) -> Int:
    """Builds a `NavMesh` from static/kinematic `ColliderComponent` entities in `world`
    and returns the resulting polygon count."""
    var pw = _build_physics_world_from_ecs(world)
    var nm = NavMesh.build_from_physics(pw, cfg)
    return nm.poly_count()


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------

@always_inline
def _pack_cache_tile_key(tx: Int, tz: Int) -> Int64:
    return (Int64(tx) << 32) ^ (Int64(tz) & Int64(0xFFFFFFFF))


def _apply_sparse_carve_to_cache_tiles(
    mut cache: StreamingNavTileCache,
    nav: NavMesh,
    lo: Vec3,
    hi: Vec3,
) -> Int:
    """Applies voxel-level `base_area`-preserving carving of active `nav.area_volumes` and
    `nav.obstacles` onto overlapping sparse `StreamingNavTileCache.tiles` using O(1) tile lookup."""
    var n_tiles = len(cache.tiles)
    if n_tiles == 0:
        return 0
    var tile_lookup = Dict[Int64, Int]()
    for i in range(n_tiles):
        tile_lookup[_pack_cache_tile_key(cache.tiles[i].tx, cache.tiles[i].tz)] = i
    var tw = max(Float32(1.0e-3), cache.cfg.tile_world_size)
    var inv_tw64 = 1.0 / Float64(tw)
    var tx0 = Int(floor(Float64(lo.x) * inv_tw64))
    var tx1 = Int(floor(Float64(hi.x) * inv_tw64))
    var tz0 = Int(floor(Float64(lo.z) * inv_tw64))
    var tz1 = Int(floor(Float64(hi.z) * inv_tw64))
    var pad = max(Float32(0.0), nav.cfg.walkable_radius * Float32(0.5))
    var cs = max(Float32(0.15), nav.cfg.cell_size)
    var touched_polys = 0
    for tz in range(tz0, tz1 + 1):
        for tx in range(tx0, tx1 + 1):
            var slot_opt = tile_lookup.get(_pack_cache_tile_key(tx, tz))
            if not slot_opt:
                continue
            var slot = slot_opt.value()
            if slot < 0 or slot >= n_tiles:
                continue
            ref tile = cache.tiles[slot]
            for pi in range(len(tile.polys)):
                ref p = tile.polys[pi]
                if p.base_area == NAV_AREA_NULL and p.area != NAV_AREA_NULL:
                    p.base_area = p.area
                var eff = p.base_area if p.base_area != NAV_AREA_NULL else NAV_AREA_WALKABLE
                for vi in range(len(nav.area_volumes)):
                    if nav.area_volumes[vi].contains_point(p.center):
                        eff = nav.area_volumes[vi].area
                var nv = len(p.verts)
                var min_x = p.center.x
                var max_x = p.center.x
                var min_z = p.center.z
                var max_z = p.center.z
                for vi in range(nv):
                    min_x = min(min_x, p.verts[vi].x)
                    max_x = max(max_x, p.verts[vi].x)
                    min_z = min(min_z, p.verts[vi].z)
                    max_z = max(max_z, p.verts[vi].z)
                for oi in range(len(nav.obstacles)):
                    ref o = nav.obstacles[oi]
                    if not o.active:
                        continue
                    var oab = o.world_aabb(pad)
                    if oab[1].x < min_x or oab[0].x > max_x or oab[1].z < min_z or oab[0].z > max_z:
                        continue
                    if o.overlaps_point(p.center, pad):
                        eff = NAV_AREA_NULL
                        break
                    var nx = max(1, min(16, Int(floor(Float64((max_x - min_x) / cs))) + 1))
                    var nz = max(1, min(16, Int(floor(Float64((max_z - min_z) / cs))) + 1))
                    var dx = (max_x - min_x) / Float32(nx)
                    var dz = (max_z - min_z) / Float32(nz)
                    var total_vox = 0
                    var blocked_vox = 0
                    for iz in range(nz):
                        var vz = min_z + (Float32(iz) + Float32(0.5)) * dz
                        for ix in range(nx):
                            var vx = min_x + (Float32(ix) + Float32(0.5)) * dx
                            var vpt = Vec3(vx, p.sample_y(vx, vz), vz)
                            if p.contains_xz(vpt, Float32(1.0e-3)):
                                total_vox += 1
                                if o.overlaps_point(vpt, pad):
                                    blocked_vox += 1
                    if total_vox > 0 and blocked_vox * 2 >= total_vox:
                        eff = NAV_AREA_NULL
                        break
                    var inside_v = 0
                    for k in range(nv):
                        if o.overlaps_point(p.verts[k], Float32(0.0)):
                            inside_v += 1
                    if nv > 0 and inside_v * 2 >= nv:
                        eff = NAV_AREA_NULL
                        break
                if p.area != eff:
                    p.area = eff
                    touched_polys += 1
    return touched_polys


def carve_obstacle_on_streaming_cache(
    mut cache: StreamingNavTileCache,
    mut nav: NavMesh,
    obs: NavObstacle,
) -> Int:
    """Dynamically carves (or updates) a `NavObstacle` directly on sparse `StreamingNavTileCache`
    tiles and its backing `sparse_tile_mode` `NavMesh` without full-grid rebuilds."""
    var old_ab = obs.world_aabb(nav.cfg.walkable_radius)
    var found = False
    for i in range(len(nav.obstacles)):
        if nav.obstacles[i].id == obs.id:
            old_ab = nav.obstacles[i].world_aabb(nav.cfg.walkable_radius)
            found = True
            break
    if found:
        nav.update_obstacle(obs)
    else:
        _ = nav.add_obstacle(obs)
    var new_ab = obs.world_aabb(nav.cfg.walkable_radius)
    var u_lo = Vec3(min(old_ab[0].x, new_ab[0].x), min(old_ab[0].y, new_ab[0].y), min(old_ab[0].z, new_ab[0].z))
    var u_hi = Vec3(max(old_ab[1].x, new_ab[1].x), max(old_ab[1].y, new_ab[1].y), max(old_ab[1].z, new_ab[1].z))
    return _apply_sparse_carve_to_cache_tiles(cache, nav, u_lo, u_hi)


def mark_convex_volume_on_streaming_cache(
    mut cache: StreamingNavTileCache,
    mut nav: NavMesh,
    var vol: NavConvexVolume,
) -> Int:
    """Dynamically stamps a `NavConvexVolume` area directly onto overlapping sparse
    `StreamingNavTileCache` tiles and its backing `sparse_tile_mode` `NavMesh`."""
    var ab = vol.world_aabb()
    _ = nav.mark_area(vol^)
    return _apply_sparse_carve_to_cache_tiles(cache, nav, ab[0], ab[1])


def _sys_nav_crowd_step(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr_mut[NavPluginStateResource]()
    if not st_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]

    if not state.baked:
        var nm_mask = world.bit_for[NavMeshComponent]()
        var nm_ents = world.query_entities(nm_mask)
        for i in range(len(nm_ents)):
            var nm_opt = world.get_ptr[NavMeshComponent](nm_ents[i])
            if not nm_opt:
                continue
            ref nmc = nm_opt.value()[unsafe_offset=0]
            if nmc.enabled and nmc.auto_bake:
                var pw_opt = resources.get_ptr[PhysicsWorld]()
                if pw_opt:
                    _ = state.bake_from_physics(pw_opt.value()[unsafe_offset=0], nmc.to_config())
                else:
                    var ecs_pw = _build_physics_world_from_ecs(world)
                    _ = state.bake_from_physics(ecs_pw, nmc.to_config())
                break

    # Drain destruction nav-dirty bounds into per-radius StreamingNavTileCacheSet,
    # single StreamingNavTileCache, or active NavMeshSet / NavMesh.
    var cache_set_opt = resources.get_ptr_mut[StreamingNavTileCacheSet]()
    var cache_opt = resources.get_ptr_mut[StreamingNavTileCache]()
    var dq_opt = resources.get_ptr_mut[DestructionQueueResource]()
    var use_set = state.nav_set.count() > 0

    if cache_set_opt and use_set and cache_set_opt.value()[unsafe_offset=0].count() > 0:
        ref cache_set = cache_set_opt.value()[unsafe_offset=0]
        if dq_opt and len(dq_opt.value()[unsafe_offset=0].nav_dirty_bounds) > 0:
            ref dq = dq_opt.value()[unsafe_offset=0]
            var n_caches = len(cache_set.caches)
            for i in range(len(dq.nav_dirty_bounds)):
                var ev = dq.nav_dirty_bounds[i]
                var obs_opt = state.entity_to_obstacle.get(ev.parent_entity_bits)
                if obs_opt:
                    var oid_d = obs_opt.value()
                    state.navmesh.remove_obstacle(oid_d)
                    state.nav_set.remove_obstacle(oid_d)
                    _ = state.entity_to_obstacle.pop(ev.parent_entity_bits, -1)
                    try:
                        _ = state.entity_obstacle_cache.pop(ev.parent_entity_bits)
                    except:
                        pass
                var fy = min(ev.bounds_min.y, ev.bounds_max.y)
                for ci in range(n_caches - 1):
                    _ = cache_set.caches[ci].notify_breach_bounds(
                        ev.bounds_min, ev.bounds_max, floor_y=fy, rubble_height=Float32(0.75)
                    )
            if n_caches > 0:
                _ = cache_set.caches[n_caches - 1].consume_destruction_queue(dq)
            else:
                dq.nav_dirty_bounds.clear()
        if cache_set.dirty_tile_count() > 0:
            var pw_opt = resources.get_ptr[PhysicsWorld]()
            var rebuilt = 0
            if pw_opt:
                if Int(pool_ptr) != 0:
                    rebuilt = cache_set.step_rebuild_set(
                        pw_opt.value()[unsafe_offset=0], state.nav_set, pool_ptr[unsafe_offset=0]
                    )
                else:
                    rebuilt = cache_set.step_rebuild_set_sync(pw_opt.value()[unsafe_offset=0], state.nav_set)
            else:
                var ecs_pw = _build_physics_world_from_ecs(world)
                if Int(pool_ptr) != 0:
                    rebuilt = cache_set.step_rebuild_set(ecs_pw, state.nav_set, pool_ptr[unsafe_offset=0])
                else:
                    rebuilt = cache_set.step_rebuild_set_sync(ecs_pw, state.nav_set)
            if rebuilt > 0:
                for mi in range(state.nav_set.count()):
                    if state.nav_set.meshes[mi].sparse_tile_mode:
                        _ = state.nav_set.meshes[mi].carve_sparse_all()
                if state.nav_set.count() > 0:
                    state.navmesh = state.nav_set.meshes[0].copy()
                state.last_poly_count = state.total_poly_count()
                if state.last_poly_count > 0:
                    state.baked = True
    elif cache_opt and (
        cache_opt.value()[unsafe_offset=0].tile_count() > 0
        or (dq_opt and len(dq_opt.value()[unsafe_offset=0].nav_dirty_bounds) > 0)
    ):
        ref cache = cache_opt.value()[unsafe_offset=0]
        if dq_opt and len(dq_opt.value()[unsafe_offset=0].nav_dirty_bounds) > 0:
            ref dq = dq_opt.value()[unsafe_offset=0]
            for i in range(len(dq.nav_dirty_bounds)):
                var ev = dq.nav_dirty_bounds[i]
                var obs_opt = state.entity_to_obstacle.get(ev.parent_entity_bits)
                if obs_opt:
                    var oid_d = obs_opt.value()
                    state.navmesh.remove_obstacle(oid_d)
                    if use_set:
                        state.nav_set.remove_obstacle(oid_d)
                    _ = state.entity_to_obstacle.pop(ev.parent_entity_bits, -1)
                    try:
                        _ = state.entity_obstacle_cache.pop(ev.parent_entity_bits)
                    except:
                        pass
            _ = cache.consume_destruction_queue(dq)
        if cache.dirty_tile_count() > 0:
            var pw_opt = resources.get_ptr[PhysicsWorld]()
            var rebuilt = 0
            if pw_opt:
                if Int(pool_ptr) != 0:
                    rebuilt = cache.step_rebuild(
                        pw_opt.value()[unsafe_offset=0], state.navmesh, pool_ptr[unsafe_offset=0]
                    )
                else:
                    rebuilt = cache.step_rebuild_sync(pw_opt.value()[unsafe_offset=0], state.navmesh)
            else:
                var ecs_pw = _build_physics_world_from_ecs(world)
                if Int(pool_ptr) != 0:
                    rebuilt = cache.step_rebuild(ecs_pw, state.navmesh, pool_ptr[unsafe_offset=0])
                else:
                    rebuilt = cache.step_rebuild_sync(ecs_pw, state.navmesh)
            if rebuilt > 0:
                if state.navmesh.sparse_tile_mode:
                    _ = state.navmesh.carve_sparse_all()
                state.last_poly_count = state.navmesh.poly_count()
                if state.last_poly_count > 0:
                    state.baked = True
    elif dq_opt and len(dq_opt.value()[unsafe_offset=0].nav_dirty_bounds) > 0:
        if state.baked or state.navmesh.poly_count() > 0 or use_set or len(state.entity_to_obstacle) > 0:
            ref dq = dq_opt.value()[unsafe_offset=0]
            for i in range(len(dq.nav_dirty_bounds)):
                var ev = dq.nav_dirty_bounds[i]
                var obs_opt = state.entity_to_obstacle.get(ev.parent_entity_bits)
                if obs_opt:
                    var oid_d = obs_opt.value()
                    state.navmesh.remove_obstacle(oid_d)
                    if use_set:
                        state.nav_set.remove_obstacle(oid_d)
                    _ = state.entity_to_obstacle.pop(ev.parent_entity_bits, -1)
                    try:
                        _ = state.entity_obstacle_cache.pop(ev.parent_entity_bits)
                    except:
                        pass
                state.navmesh.epoch += 1
                for mi in range(state.nav_set.count()):
                    state.nav_set.meshes[mi].epoch += 1
                dq.total_nav_invalidations += 1
            dq.nav_dirty_bounds.clear()

    # Reconcile unified bridge slots across both NavAgentComponent and NavPathFollowerComponent
    var released = List[UInt64]()
    for bits in state.entity_to_bridge.keys():
        var e = Entity.from_bits(bits)
        var ac = world.get_ptr_mut[NavAgentComponent](e)
        var pf = world.get_ptr_mut[NavPathFollowerComponent](e)
        var keep_ac = Bool(ac) and ac.value()[].enabled
        var keep_pf = Bool(pf) and pf.value()[].enabled
        if (keep_ac or keep_pf) and world.has[LocalTransform](e):
            continue
        if ac:
            ac.value()[].bridge_idx = -1
            ac.value()[].agent_id = -1
        if pf:
            pf.value()[].bridge_idx = -1
            pf.value()[].agent_id = -1
        released.append(bits)
    for bits in released:
        var idx = state.entity_to_bridge.pop(bits, -1)
        state.bridge.remove_agent(idx, state.crowd)

    use_set = state.nav_set.count() > 0
    if not state.baked or (not use_set and state.navmesh.poly_count() == 0):
        return

    # Reconcile dynamic NavObstacleComponent carving across `nav_set` and `navmesh`
    var obs_removed = List[UInt64]()
    for bits in state.entity_to_obstacle.keys():
        var e = Entity.from_bits(bits)
        var oc = world.get_ptr_mut[NavObstacleComponent](e)
        if oc and oc.value()[].active and world.is_alive(e):
            continue
        if oc:
            oc.value()[].obstacle_id = -1
        obs_removed.append(bits)
    for bits in obs_removed:
        var oid = state.entity_to_obstacle.pop(bits, -1)
        var prev_o = state.entity_obstacle_cache.pop(bits, NavObstacle.box(-1, Vec3(), Vec3(0.5, 0.5, 0.5)))
        if oid >= 0:
            state.navmesh.remove_obstacle(oid)
            if use_set:
                state.nav_set.remove_obstacle(oid)
            var ab_r = prev_o.world_aabb(state.navmesh.cfg.walkable_radius)
            if cache_opt and cache_opt.value()[unsafe_offset=0].tile_count() > 0:
                _ = _apply_sparse_carve_to_cache_tiles(cache_opt.value()[unsafe_offset=0], state.navmesh, ab_r[0], ab_r[1])
            if cache_set_opt and use_set:
                ref cset = cache_set_opt.value()[unsafe_offset=0]
                for ci in range(min(len(cset.caches), state.nav_set.count())):
                    _ = _apply_sparse_carve_to_cache_tiles(cset.caches[ci], state.nav_set.meshes[ci], ab_r[0], ab_r[1])

    var obs_mask = world.bit_for[NavObstacleComponent]()
    var obs_ents = world.query_entities(obs_mask)
    for oi in range(len(obs_ents)):
        var oe = obs_ents[oi]
        var oc_opt = world.get_ptr_mut[NavObstacleComponent](oe)
        if not oc_opt:
            continue
        ref oc = oc_opt.value()[unsafe_offset=0]
        if not oc.active:
            continue
        var bits = oe.to_bits()
        var opos = Vec3()
        var orot = Quat.identity()
        var gt_opt = world.get_ptr[GlobalTransform](oe)
        if gt_opt:
            opos = gt_opt.value()[unsafe_offset=0].translation
            orot = gt_opt.value()[unsafe_offset=0].rotation
        else:
            var lt_opt = world.get_ptr[LocalTransform](oe)
            if lt_opt:
                opos = lt_opt.value()[unsafe_offset=0].translation
                orot = lt_opt.value()[unsafe_offset=0].rotation
        var existing_id = state.entity_to_obstacle.get(bits)
        var oid: Int
        var is_new = False
        if existing_id:
            oid = existing_id.value()
        else:
            oid = state.next_obstacle_id
            state.next_obstacle_id += 1
            state.entity_to_obstacle[bits] = oid
            is_new = True
        oc.obstacle_id = oid
        var obs: NavObstacle
        if oc.shape == OBSTACLE_CYLINDER:
            obs = NavObstacle.cylinder(
                oid,
                opos,
                max(Float32(0.05), oc.radius if isfinite(oc.radius) else Float32(0.5)),
                max(Float32(0.05), oc.half_height if isfinite(oc.half_height) else Float32(0.5)),
            )
        else:
            var he = Vec3(
                max(Float32(0.05), oc.half_extents.x if isfinite(oc.half_extents.x) else Float32(0.5)),
                max(Float32(0.05), oc.half_extents.y if isfinite(oc.half_extents.y) else Float32(0.5)),
                max(Float32(0.05), oc.half_extents.z if isfinite(oc.half_extents.z) else Float32(0.5)),
            )
            obs = NavObstacle.box(oid, opos, he, orot)
        obs.active = oc.active
        if is_new:
            _ = state.navmesh.add_obstacle(obs)
            if use_set:
                state.nav_set.add_obstacle(obs)
            state.entity_obstacle_cache[bits] = obs
            var ab_n = obs.world_aabb(state.navmesh.cfg.walkable_radius)
            if cache_opt and cache_opt.value()[unsafe_offset=0].tile_count() > 0:
                _ = _apply_sparse_carve_to_cache_tiles(cache_opt.value()[unsafe_offset=0], state.navmesh, ab_n[0], ab_n[1])
            if cache_set_opt and use_set:
                ref cset = cache_set_opt.value()[unsafe_offset=0]
                for ci in range(min(len(cset.caches), state.nav_set.count())):
                    _ = _apply_sparse_carve_to_cache_tiles(cset.caches[ci], state.nav_set.meshes[ci], ab_n[0], ab_n[1])
        else:
            var cached = state.entity_obstacle_cache.get(bits)
            var dirty_obs = True
            var prev_ab = obs.world_aabb(state.navmesh.cfg.walkable_radius)
            if cached:
                var prev = cached.value()
                prev_ab = prev.world_aabb(state.navmesh.cfg.walkable_radius)
                var pos_d2 = (prev.pos - obs.pos).length_squared()
                var he_d2 = (prev.half_extents - obs.half_extents).length_squared()
                var rot_dot = abs(prev.rot.x * obs.rot.x + prev.rot.y * obs.rot.y + prev.rot.z * obs.rot.z + prev.rot.w * obs.rot.w)
                dirty_obs = (
                    prev.active != obs.active
                    or prev.shape != obs.shape
                    or pos_d2 > Float32(1.0e-5)
                    or he_d2 > Float32(1.0e-5)
                    or abs(prev.radius - obs.radius) > Float32(1.0e-4)
                    or abs(prev.half_height - obs.half_height) > Float32(1.0e-4)
                    or rot_dot < Float32(0.9999)
                )
            if dirty_obs:
                state.navmesh.update_obstacle(obs)
                if use_set:
                    for mi in range(state.nav_set.count()):
                        state.nav_set.meshes[mi].update_obstacle(obs)
                state.entity_obstacle_cache[bits] = obs
                var new_ab = obs.world_aabb(state.navmesh.cfg.walkable_radius)
                var u_lo = Vec3(min(prev_ab[0].x, new_ab[0].x), min(prev_ab[0].y, new_ab[0].y), min(prev_ab[0].z, new_ab[0].z))
                var u_hi = Vec3(max(prev_ab[1].x, new_ab[1].x), max(prev_ab[1].y, new_ab[1].y), max(prev_ab[1].z, new_ab[1].z))
                if cache_opt and cache_opt.value()[unsafe_offset=0].tile_count() > 0:
                    _ = _apply_sparse_carve_to_cache_tiles(cache_opt.value()[unsafe_offset=0], state.navmesh, u_lo, u_hi)
                if cache_set_opt and use_set:
                    ref cset = cache_set_opt.value()[unsafe_offset=0]
                    for ci in range(min(len(cset.caches), state.nav_set.count())):
                        _ = _apply_sparse_carve_to_cache_tiles(cset.caches[ci], state.nav_set.meshes[ci], u_lo, u_hi)

    # Bidirectional sync of OffMeshLinkComponent entities <-> `state.navmesh` & `state.nav_set`
    var om_reap = List[UInt64]()
    for bits in state.entity_to_offmesh.keys():
        var e_chk = Entity.from_bits(bits)
        if not world.is_alive(e_chk) or not world.has[OffMeshLinkComponent](e_chk):
            om_reap.append(bits)
    for bits in om_reap:
        var dead_slot = state.entity_to_offmesh.pop(bits, -1)
        if dead_slot >= 0:
            _ = state.navmesh.set_off_mesh_link_enabled(dead_slot, False)
            if use_set:
                for mi in range(state.nav_set.count()):
                    _ = state.nav_set.meshes[mi].set_off_mesh_link_enabled(dead_slot, False)

    var om_mask = world.bit_for[OffMeshLinkComponent]()
    var om_ents = world.query_entities(om_mask)
    for i in range(len(om_ents)):
        var e = om_ents[i]
        var om_opt = world.get_ptr_mut[OffMeshLinkComponent](e)
        if not om_opt:
            continue
        ref om = om_opt.value()[unsafe_offset=0]
        var bits = e.to_bits()
        var base_pos = Vec3()
        var gt_opt = world.get_ptr[GlobalTransform](e)
        if gt_opt:
            base_pos = gt_opt.value()[unsafe_offset=0].translation
        else:
            var lt_opt = world.get_ptr[LocalTransform](e)
            if lt_opt:
                base_pos = lt_opt.value()[unsafe_offset=0].translation
        var existing_slot = state.entity_to_offmesh.get(bits)
        if existing_slot:
            om.registered_slot = existing_slot.value()
        if om.registered_slot < 0 or om.registered_slot >= len(state.navmesh.off_mesh_links):
            if om.enabled:
                var link_id = len(state.navmesh.off_mesh_links) + 1
                var link = OffMeshLink(
                    link_id,
                    base_pos + om.start_offset,
                    base_pos + om.end_offset,
                    om.radius,
                    om.kind,
                    om.bidirectional,
                    om.cost_scale,
                )
                link.enabled = om.enabled
                var slot = state.navmesh.add_off_mesh_link(link.copy())
                om.registered_slot = slot
                state.entity_to_offmesh[bits] = slot
                if use_set:
                    for mi in range(state.nav_set.count()):
                        _ = state.nav_set.meshes[mi].add_off_mesh_link(link.copy())
        else:
            var slot = om.registered_slot
            var link_id = state.navmesh.off_mesh_links[slot].id
            var link = OffMeshLink(
                link_id,
                base_pos + om.start_offset,
                base_pos + om.end_offset,
                om.radius,
                om.kind,
                om.bidirectional,
                om.cost_scale,
            )
            link.enabled = om.enabled
            _ = state.navmesh.update_off_mesh_link(slot, link)
            if use_set:
                for mi in range(state.nav_set.count()):
                    _ = state.nav_set.meshes[mi].update_off_mesh_link(slot, link)
            # Sync resolved state back to component bidirectionally
            om.enabled = state.navmesh.off_mesh_links[slot].enabled

    var dt = Float32(1.0 / 60.0)
    var fix_opt = resources.get_ptr[FixedTime]()
    if fix_opt and fix_opt.value()[unsafe_offset=0].dt > Float32(1.0e-5):
        dt = fix_opt.value()[unsafe_offset=0].dt

    # Register & sync NavAgentComponent entities into unified CrowdNavBridge (using NavMeshSet when present)
    var ag_mask = world.bit_for[NavAgentComponent]().union(world.bit_for[LocalTransform]())
    var ag_ents = world.query_entities(ag_mask)
    for i in range(len(ag_ents)):
        var e = ag_ents[i]
        var ac_opt = world.get_ptr_mut[NavAgentComponent](e)
        var lt_opt = world.get_ptr[LocalTransform](e)
        if not ac_opt or not lt_opt:
            continue
        ref ac = ac_opt.value()[unsafe_offset=0]
        if not ac.enabled:
            continue
        var bits = e.to_bits()
        var pos = lt_opt.value()[unsafe_offset=0].translation
        var gt_opt = world.get_ptr[GlobalTransform](e)
        if gt_opt:
            pos = gt_opt.value()[unsafe_offset=0].translation

        var b_found = state.entity_to_bridge.get(bits)
        if b_found:
            ac.bridge_idx = b_found.value()
        else:
            ac.bridge_idx = -1

        if ac.bridge_idx < 0 or ac.bridge_idx >= state.bridge.agent_count():
            var tgt = ac.goal if ac.has_goal else pos
            var b_idx = (
                state.bridge.add_agent_set(
                    state.crowd,
                    state.nav_set,
                    pos,
                    tgt,
                    ac.radius,
                    ac.max_speed,
                    ac.arrival_radius,
                    ac.waypoint_radius,
                )
                if use_set
                else state.bridge.add_agent(
                    state.crowd,
                    state.navmesh,
                    pos,
                    tgt,
                    ac.radius,
                    ac.max_speed,
                    ac.arrival_radius,
                    ac.waypoint_radius,
                )
            )
            ac.bridge_idx = b_idx
            ac.agent_id = state.bridge.agent_id_at(b_idx)
            if b_idx >= 0:
                state.entity_to_bridge[bits] = b_idx
        else:
            ac.agent_id = state.bridge.agent_id_at(ac.bridge_idx)
            if ac.has_goal:
                ref bag = state.bridge.followers[ac.bridge_idx]
                if (bag.goal - ac.goal).length_squared() > Float32(1.0e-6):
                    if use_set:
                        state.bridge.set_goal_set(ac.bridge_idx, state.crowd, state.nav_set, ac.goal)
                    else:
                        state.bridge.set_goal(ac.bridge_idx, state.crowd, state.navmesh, ac.goal)

    # Unify NavPathFollowerComponent entities directly into the same CrowdNavBridge + NavMeshSet!
    var pf_mask = world.bit_for[NavPathFollowerComponent]().union(world.bit_for[LocalTransform]())
    var pf_ents = world.query_entities(pf_mask)
    for i in range(len(pf_ents)):
        var e = pf_ents[i]
        # Skip if already driven by an enabled NavAgentComponent on the same entity
        var existing_ac = world.get_ptr[NavAgentComponent](e)
        if existing_ac and existing_ac.value()[unsafe_offset=0].enabled:
            continue
        var pf_opt = world.get_ptr_mut[NavPathFollowerComponent](e)
        var lt_opt = world.get_ptr[LocalTransform](e)
        if not pf_opt or not lt_opt:
            continue
        ref pf = pf_opt.value()[unsafe_offset=0]
        if not pf.enabled or not pf.has_goal:
            continue
        var bits = e.to_bits()
        var pos = lt_opt.value()[unsafe_offset=0].translation
        var gt_opt = world.get_ptr[GlobalTransform](e)
        if gt_opt:
            pos = gt_opt.value()[unsafe_offset=0].translation
        var b_found = state.entity_to_bridge.get(bits)
        if b_found:
            pf.bridge_idx = b_found.value()
        else:
            pf.bridge_idx = -1
        if pf.bridge_idx < 0 or pf.bridge_idx >= state.bridge.agent_count():
            var b_idx = (
                state.bridge.add_agent_set(
                    state.crowd,
                    state.nav_set,
                    pos,
                    pf.goal,
                    pf.radius,
                    pf.follower.max_speed,
                    pf.follower.arrival_radius,
                    pf.follower.corner_radius,
                )
                if use_set
                else state.bridge.add_agent(
                    state.crowd,
                    state.navmesh,
                    pos,
                    pf.goal,
                    pf.radius,
                    pf.follower.max_speed,
                    pf.follower.arrival_radius,
                    pf.follower.corner_radius,
                )
            )
            pf.bridge_idx = b_idx
            pf.agent_id = state.bridge.agent_id_at(b_idx)
            if b_idx >= 0:
                state.bridge.followers[b_idx].filter = pf.follower.filter
                state.entity_to_bridge[bits] = b_idx
                pf.goal_applied = True
        else:
            pf.agent_id = state.bridge.agent_id_at(pf.bridge_idx)
            # Bidirectional sync: push user mutations from `pf.follower` -> `state.bridge.followers` & `crowd`
            state.bridge.followers[pf.bridge_idx].filter = pf.follower.filter
            state.bridge.followers[pf.bridge_idx].max_speed = pf.follower.max_speed
            state.bridge.followers[pf.bridge_idx].arrival_radius = pf.follower.arrival_radius
            state.bridge.followers[pf.bridge_idx].corner_radius = pf.follower.corner_radius
            if pf.agent_id >= 0 and pf.agent_id < len(state.crowd.max_speed):
                state.crowd.max_speed[pf.agent_id] = max(Float32(0.0), pf.follower.max_speed)
            if pf.goal_applied and (pf.follower.goal - state.bridge.followers[pf.bridge_idx].goal).length_squared() > Float32(1.0e-6):
                # User directly updated `pf.follower.goal` — propagate back to `pf.goal`
                pf.goal = pf.follower.goal
            if (not pf.goal_applied) or (state.bridge.followers[pf.bridge_idx].goal - pf.goal).length_squared() > Float32(1.0e-6):
                if use_set:
                    state.bridge.set_goal_set(pf.bridge_idx, state.crowd, state.nav_set, pf.goal)
                else:
                    state.bridge.set_goal(pf.bridge_idx, state.crowd, state.navmesh, pf.goal)
                pf.goal_applied = True

    if state.bridge.agent_count() > 0:
        if use_set:
            state.bridge.update_and_step_set(state.crowd, state.nav_set, dt, Int(pool_ptr))
        else:
            state.bridge.update_and_step(state.crowd, state.navmesh, dt, Int(pool_ptr))
        for i in range(len(ag_ents)):
            var e = ag_ents[i]
            var ac_opt = world.get_ptr[NavAgentComponent](e)
            if not ac_opt or not ac_opt.value()[unsafe_offset=0].enabled:
                continue
            var aid = ac_opt.value()[unsafe_offset=0].agent_id
            if aid < 0 or aid >= state.crowd.count:
                continue
            var new_pos = state.crowd.agent_position(aid)
            var lt_mut = world.get_ptr_mut[LocalTransform](e)
            if lt_mut and not world.has[Parent](e):
                lt_mut.value()[unsafe_offset=0].translation = new_pos
                var gt_mut = world.get_ptr_mut[GlobalTransform](e)
                if gt_mut:
                    gt_mut.value()[unsafe_offset=0].translation = new_pos
        for i in range(len(pf_ents)):
            var e = pf_ents[i]
            var existing_ac = world.get_ptr[NavAgentComponent](e)
            if existing_ac and existing_ac.value()[unsafe_offset=0].enabled:
                continue
            var pf_opt = world.get_ptr_mut[NavPathFollowerComponent](e)
            if not pf_opt or not pf_opt.value()[unsafe_offset=0].enabled:
                continue
            ref pf = pf_opt.value()[unsafe_offset=0]
            if pf.bridge_idx >= 0 and pf.bridge_idx < state.bridge.agent_count():
                pf.follower = state.bridge.followers[pf.bridge_idx].copy()
            var aid = pf.agent_id
            if aid < 0 or aid >= state.crowd.count:
                continue
            var new_pos = state.crowd.agent_position(aid)
            var lt_mut = world.get_ptr_mut[LocalTransform](e)
            if lt_mut and not world.has[Parent](e):
                lt_mut.value()[unsafe_offset=0].translation = new_pos
                var gt_mut = world.get_ptr_mut[GlobalTransform](e)
                if gt_mut:
                    gt_mut.value()[unsafe_offset=0].translation = new_pos


def _sys_nav_debug_extract(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr[NavPluginStateResource]()
    var rw_opt = resources.get_ptr_mut[RenderWorld]()
    if not st_opt or not rw_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]
    var should_draw = state.draw_debug
    var nm_mask = world.bit_for[NavMeshComponent]()
    var nm_ents = world.query_entities(nm_mask)
    for i in range(len(nm_ents)):
        var nm_opt = world.get_ptr[NavMeshComponent](nm_ents[i])
        if nm_opt and nm_opt.value()[unsafe_offset=0].enabled:
            should_draw = should_draw and nm_opt.value()[unsafe_offset=0].draw_debug
            break
    if not should_draw:
        return

    ref ol = rw_opt.value()[unsafe_offset=0].overlay_lines
    if state.nav_set.count() > 0:
        for mi in range(state.nav_set.count()):
            ref nm_m = state.nav_set.meshes[mi]
            var lift = Vec3(0.0, Float32(0.03) + Float32(mi) * Float32(0.015), 0.0)
            var mod = mi & 3
            var edge_col = UInt32(0xFF38E898)
            if mod == 1:
                edge_col = UInt32(0xFF44B8FF)
            elif mod == 2:
                edge_col = UInt32(0xFFFFB844)
            elif mod == 3:
                edge_col = UInt32(0xFFE066FF)
            for pi in range(len(nm_m.polys)):
                ref poly = nm_m.polys[pi]
                var nv = len(poly.verts)
                if nv < 2:
                    continue
                for vi in range(nv):
                    var a = poly.verts[vi] + lift
                    var b = poly.verts[(vi + 1) % nv] + lift
                    ol.add_line(a, b, edge_col, Float32(1.5))
        return

    if len(state.navmesh.polys) == 0:
        return
    var lift = Vec3(0.0, 0.03, 0.0)
    var edge_col = UInt32(0xFF38E898)
    for pi in range(len(state.navmesh.polys)):
        ref poly = state.navmesh.polys[pi]
        var nv = len(poly.verts)
        if nv < 2:
            continue
        for vi in range(nv):
            var a = poly.verts[vi] + lift
            var b = poly.verts[(vi + 1) % nv] + lift
            ol.add_line(a, b, edge_col, Float32(1.5))


def _has_nav_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


# ---------------------------------------------------------------------------
# Plugin
# ---------------------------------------------------------------------------

struct NavPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `NavMeshComponent`, `NavAgentComponent`, `NavPluginStateResource`,
    crowd stepping in `STAGE_FIXED_UPDATE`, and NavMesh debug overlay extraction."""
    var draw_debug: Bool

    def __init__(out self, draw_debug: Bool = True):
        self.draw_debug = draw_debug

    def build(self, mut app: EngineApp):
        register_nav_components(app.world)
        if not app.resources.has[NavPluginStateResource]():
            app.insert_resource[NavPluginStateResource](NavPluginStateResource(self.draw_debug))
        if not app.resources.has[StreamingNavTileCache]():
            app.insert_resource[StreamingNavTileCache](StreamingNavTileCache())
        if not app.resources.has[StreamingNavTileCacheSet]():
            app.insert_resource[StreamingNavTileCacheSet](StreamingNavTileCacheSet())

        var b_lt = app.world.bit_for[LocalTransform]()
        var b_gt = app.world.bit_for[GlobalTransform]()
        var b_nm = app.world.bit_for[NavMeshComponent]()
        var b_ag = app.world.bit_for[NavAgentComponent]()
        var b_ob = app.world.bit_for[NavObstacleComponent]()
        var b_pf = app.world.bit_for[NavPathFollowerComponent]()
        var b_om = app.world.bit_for[OffMeshLinkComponent]()
        var b_col = app.world.bit_for[ColliderComponent]()
        var b_rb = app.world.bit_for[RigidBodyComponent]()
        var b_par = app.world.bit_for[Parent]()

        if not _has_nav_system(app, STAGE_FIXED_UPDATE, "flint.nav.crowd_step"):
            var nav_r_reads = List[UInt64]()
            nav_r_reads.append(FixedTime.RESOURCE_ID)
            nav_r_reads.append(PhysicsWorld.RESOURCE_ID)
            var nav_r_writes = List[UInt64]()
            nav_r_writes.append(NavPluginStateResource.RESOURCE_ID)
            nav_r_writes.append(StreamingNavTileCache.RESOURCE_ID)
            nav_r_writes.append(StreamingNavTileCacheSet.RESOURCE_ID)
            nav_r_writes.append(DestructionQueueResource.RESOURCE_ID)
            _ = app.add_system(
                STAGE_FIXED_UPDATE,
                "flint.nav.crowd_step",
                _sys_nav_crowd_step,
                reads=b_nm.union(b_col).union(b_rb).union(b_par),
                writes=b_ag.union(b_ob).union(b_pf).union(b_om).union(b_lt).union(b_gt),
                exclusive=False,
                res_reads=nav_r_reads,
                res_writes=nav_r_writes,
            )
        if not _has_nav_system(app, STAGE_POST_UPDATE, "flint.nav.debug_extract"):
            var dbg_r_reads = List[UInt64]()
            dbg_r_reads.append(NavPluginStateResource.RESOURCE_ID)
            var dbg_r_writes = List[UInt64]()
            dbg_r_writes.append(RenderWorld.RESOURCE_ID)
            _ = app.add_system(
                STAGE_POST_UPDATE,
                "flint.nav.debug_extract",
                _sys_nav_debug_extract,
                reads=b_nm,
                exclusive=False,
                res_reads=dbg_r_reads,
                res_writes=dbg_r_writes,
            )
