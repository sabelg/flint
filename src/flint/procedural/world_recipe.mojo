"""Cached Deterministic Non-Destructive World-Recipe PCG DAG (`flint.procedural.world_recipe`).

Orchestrates Flint's complete Living Worlds PCG pipeline in one deterministic,
content-addressed DAG:
  `terrain` -> `spline_carve` -> `sdf_prop` -> `wfc_settlement` -> `biome_scatter` -> `weathering`

Features:
  - Content-addressed node caching via `hash_list` (editing a downstream parameter
    re-cooks only dirty nodes and their dependents while reusing upstream cache hits).
  - Live F6 `TweakPanel` parameter binding (`bind_to_tweak_panel` / `sync_from_tweak_panel`).
  - Deterministic JSON (`.flrecipe`) and versioned binary (`BlobWriter`/`BlobReader`)
    parameter serialization.
"""
from std.benchmark import keep
from std.collections import List
from std.math import abs, isfinite, max, min
from flint.core.math import Quat, Vec3
from flint.core.lz4 import hash_list
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.assets.model import NativeMesh
from flint.assets.json import JsonDocument, parse_json
from flint.devtools.tweaks import TweakPanel
from flint.nav.navmesh import NavMesh, NavMeshConfig
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.shapes_v5 import CompoundShape, HeightfieldCollider
from flint.physics.world import PhysicsWorld
from flint.procedural.sdf import (
    SdfDcConfig,
    SdfGraph,
    SdfNode,
    contour_sdf,
    decompose_sdf_convex_hulls,
)
from flint.procedural.biome_scatter import (
    BiomeExclusionZone,
    BiomeLayerRule,
    BiomeScatterGraph,
    BiomeScatterResult,
)
from flint.procedural.weathering import (
    WeatheringAnalysis,
    WeatheringConfig,
    analyze_mesh_weathering,
)
from flint.procedural.terrain_graph import (
    HydraulicErosionConfig,
    PagedTerrainAtlas,
    PagedTerrainStreamer,
    SplineCarveResult,
    SplineNetworkGraph,
    TerrainField,
    TerrainSpline,
    ThermalErosionConfig,
)
from flint.procedural.geology import StrataColumn
from flint.procedural.foliage import EcologyBatchRenderer
from flint.procedural.forest_succession import ForestSuccessionResult
from flint.procedural.brush_level import (
    BrushLevel,
    BrushPlane,
    BrushSolid,
    LevelEntity,
    compile_level_meshes_by_material,
)
from flint.procedural.city_building import (
    cga_building_to_city_program_json,
    compile_city_program_to_mesh,
)
from flint.procedural.layout_solver import (
    CONSTRAINT_DROP_TO_SURFACE,
    CONSTRAINT_KEEP_WALKABLE_CORRIDOR,
    CONSTRAINT_LINE_OF_SIGHT,
    CONSTRAINT_ON_TOP_OF,
    LayoutArrangement,
    LayoutConstraint,
    LayoutEntityProxy,
    LayoutSolveResult,
    solve_layout,
)
from flint.procedural.urban_twilight import UrbanBlockOutput, build_cga_urban_block, build_cga_urban_block_on_terrain
from flint.procedural.grammar_wfc import (
    BuildingStyle,
    ScopeBox,
    WfcGrid3D,
    WfcSolveResult,
    WfcTileDef,
    WfcTileSet,
    build_wfc_settlement_mesh,
    build_wfc_settlement_mesh_on_terrain,
)

comptime RECIPE_OP_TERRAIN: Int = 0
comptime RECIPE_OP_SPLINE_CARVE: Int = 1
comptime RECIPE_OP_SDF_PROP: Int = 2
comptime RECIPE_OP_WFC_SETTLEMENT: Int = 3
comptime RECIPE_OP_BIOME_SCATTER: Int = 4
comptime RECIPE_OP_WEATHERING: Int = 5
comptime RECIPE_OP_BRUSH_LEVEL: Int = 6
comptime RECIPE_OP_LAYOUT_SOLVE: Int = 7
comptime RECIPE_OP_PAGED_TERRAIN: Int = 8
comptime RECIPE_OP_ECOLOGY: Int = 9
comptime RECIPE_OP_URBAN_BLOCK: Int = 10
comptime RECIPE_OP_CITY_PROGRAM: Int = 11

comptime RECIPE_BLOB_TAG: UInt32 = fourcc("WRCP")
comptime RECIPE_BLOB_VERSION: Int = 1
comptime RECIPE_BLOB_VERSION_V2: Int = 2  # Includes per-node RecipeNodePayload serialization
comptime RECIPE_BLOB_VERSION_V3: Int = 3  # Includes full Valve 220 BrushPlane UVs, face_color, entities & city_program_json
comptime RECIPE_BLOB_VERSION_V4: Int = 4  # Full LayoutConstraint + LayoutArrangement + LayoutEntityProxy + BrushLevel.entities + city_program_json


@always_inline
def _fin_f32(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


def _escape_json_str(s: String) -> String:
    var out = String('"')
    for b in s.as_bytes():
        if b == 34:
            out += '\\"'
        elif b == 92:
            out += "\\\\"
        elif b == 10:
            out += "\\n"
        elif b == 13:
            out += "\\r"
        elif b == 9:
            out += "\\t"
        else:
            out += chr(Int(b))
    out += '"'
    return out


def recipe_op_name(op_kind: Int) -> String:
    if op_kind == RECIPE_OP_TERRAIN:
        return "terrain"
    if op_kind == RECIPE_OP_SPLINE_CARVE:
        return "spline_carve"
    if op_kind == RECIPE_OP_SDF_PROP:
        return "sdf_prop"
    if op_kind == RECIPE_OP_WFC_SETTLEMENT:
        return "wfc_settlement"
    if op_kind == RECIPE_OP_BIOME_SCATTER:
        return "biome_scatter"
    if op_kind == RECIPE_OP_WEATHERING:
        return "weathering"
    if op_kind == RECIPE_OP_BRUSH_LEVEL:
        return "brush_level"
    if op_kind == RECIPE_OP_LAYOUT_SOLVE:
        return "layout_solve"
    if op_kind == RECIPE_OP_PAGED_TERRAIN:
        return "paged_terrain"
    if op_kind == RECIPE_OP_ECOLOGY:
        return "ecology"
    if op_kind == RECIPE_OP_URBAN_BLOCK:
        return "urban_block"
    if op_kind == RECIPE_OP_CITY_PROGRAM:
        return "city_program"
    return "unknown"


@fieldwise_init
struct RecipeParam(Copyable, Movable):
    """Named float parameter bound to F6 `TweakPanel` sliders and JSON serialization."""
    var name: String
    var value: Float32
    var min_val: Float32
    var max_val: Float32
    var step: Float32

    @staticmethod
    def make(
        name: String,
        value: Float32,
        min_val: Float32 = 0.0,
        max_val: Float32 = 100.0,
        step: Float32 = 0.0,
    ) -> Self:
        var lo = min(min_val, max_val)
        var hi = max(min_val, max_val)
        var v = max(lo, min(hi, _fin_f32(value, lo)))
        return Self(name, v, lo, hi, max(Float32(0.0), _fin_f32(step, 0.0)))


struct RecipeNodePayload(Copyable, Movable):
    """Typed per-node payload eliminating global graph-level data bottlenecks."""

    var has_brush_level: Bool
    var brush_level: BrushLevel
    var has_layout: Bool
    var layout_proxies: List[LayoutEntityProxy]
    var layout_constraints: List[LayoutConstraint]
    var layout_arrangement: LayoutArrangement
    var biome_name: String
    var strata_volcanic: Bool
    var urban_include_interiors: Bool
    var city_program_json: String

    def __init__(out self):
        self.has_brush_level = False
        self.brush_level = BrushLevel("node_brush")
        self.has_layout = False
        self.layout_proxies = List[LayoutEntityProxy]()
        self.layout_constraints = List[LayoutConstraint]()
        self.layout_arrangement = LayoutArrangement()
        self.biome_name = "temperate"
        self.strata_volcanic = False
        self.urban_include_interiors = True
        self.city_program_json = ""

    def content_hash(self) -> UInt64:
        var bw = BlobWriter()
        bw.boolean(self.has_brush_level)
        if self.has_brush_level:
            bw.text(self.brush_level.name)
            bw.integer(len(self.brush_level.brushes))
            for bi in range(len(self.brush_level.brushes)):
                ref br = self.brush_level.brushes[bi]
                bw.integer(br.brush_id)
                bw.text(br.entity_class)
                bw.u32(br.color)
                bw.boolean(br.is_solid)
                bw.integer(len(br.planes))
                for pi in range(len(br.planes)):
                    ref pl = br.planes[pi]
                    bw.f32(pl.normal.x); bw.f32(pl.normal.y); bw.f32(pl.normal.z)
                    bw.f32(pl.dist)
                    bw.text(pl.material)
                    bw.f32(pl.u_axis.x); bw.f32(pl.u_axis.y); bw.f32(pl.u_axis.z)
                    bw.f32(pl.u_offset)
                    bw.f32(pl.v_axis.x); bw.f32(pl.v_axis.y); bw.f32(pl.v_axis.z)
                    bw.f32(pl.v_offset)
                    bw.f32(pl.uv_rot_deg)
                    bw.f32(pl.u_scale); bw.f32(pl.v_scale)
                    bw.boolean(pl.has_explicit_uv)
                    bw.u32(pl.face_color)
            bw.integer(len(self.brush_level.entities))
            for ei in range(len(self.brush_level.entities)):
                ref ent = self.brush_level.entities[ei]
                bw.text(ent.kind); bw.text(ent.name)
                bw.f32(ent.pos.x); bw.f32(ent.pos.y); bw.f32(ent.pos.z)
                bw.f32(ent.yaw_deg)
        bw.boolean(self.has_layout)
        if self.has_layout:
            bw.integer(len(self.layout_proxies))
            for i in range(len(self.layout_proxies)):
                ref pr = self.layout_proxies[i]
                bw.integer(pr.entity_id)
                bw.text(pr.name)
                bw.f32(pr.position.x); bw.f32(pr.position.y); bw.f32(pr.position.z)
                bw.f32(pr.rotation.x); bw.f32(pr.rotation.y); bw.f32(pr.rotation.z); bw.f32(pr.rotation.w)
                bw.f32(pr.scale.x); bw.f32(pr.scale.y); bw.f32(pr.scale.z)
                bw.f32(pr.local_half_extents.x); bw.f32(pr.local_half_extents.y); bw.f32(pr.local_half_extents.z)
                bw.f32(pr.mass)
                bw.boolean(pr.movable)
            bw.integer(len(self.layout_constraints))
            for i in range(len(self.layout_constraints)):
                ref c = self.layout_constraints[i]
                bw.integer(c.kind)
                bw.integer(c.subject_entity_id)
                bw.integer(c.target_entity_id)
                bw.f32(c.target_pos.x); bw.f32(c.target_pos.y); bw.f32(c.target_pos.z)
                bw.boolean(c.has_target_pos)
                bw.f32(c.start_pos.x); bw.f32(c.start_pos.y); bw.f32(c.start_pos.z)
                bw.f32(c.goal_pos.x); bw.f32(c.goal_pos.y); bw.f32(c.goal_pos.z)
                bw.integer(c.face)
                bw.f32(c.min_m); bw.f32(c.max_m); bw.f32(c.margin_m); bw.f32(c.width_m)
                bw.boolean(c.align_normal); bw.boolean(c.want_visible); bw.boolean(c.yaw_only)
            ref arr = self.layout_arrangement
            bw.integer(arr.kind)
            bw.integer(arr.target_entity_id)
            bw.f32(arr.center.x); bw.f32(arr.center.y); bw.f32(arr.center.z)
            bw.boolean(arr.has_center)
            bw.f32(arr.radius_m); bw.f32(arr.start_angle_deg); bw.boolean(arr.face_inward)
            bw.integer(arr.cols); bw.integer(arr.rows)
            bw.f32(arr.spacing_x); bw.f32(arr.spacing_z); bw.f32(arr.margin_m)
            bw.integer(len(arr.waypoints))
            for wi in range(len(arr.waypoints)):
                bw.f32(arr.waypoints[wi].x); bw.f32(arr.waypoints[wi].y); bw.f32(arr.waypoints[wi].z)
            bw.boolean(arr.align_tangent); bw.f32(arr.min_dist); bw.boolean(arr.align_normal)
            bw.f32(arr.scale_min); bw.f32(arr.scale_max); bw.f32(arr.yaw_jitter)
        bw.text(self.biome_name)
        bw.boolean(self.strata_volcanic)
        bw.boolean(self.urban_include_interiors)
        bw.text(self.city_program_json)
        return hash_list(bw.data)


struct WorldRecipeNode(Copyable, Movable):
    """Single typed operator node with its own typed payload inside `WorldRecipeGraph`."""
    var id: Int
    var name: String
    var op_kind: Int
    var version: Int
    var seed: Int
    var enabled: Bool
    var inputs: List[Int]
    var params: List[RecipeParam]
    var payload: RecipeNodePayload

    def __init__(
        out self,
        id: Int,
        name: String,
        op_kind: Int,
        seed: Int = 1337,
        version: Int = 1,
    ):
        self.id = id
        self.name = name
        self.op_kind = op_kind
        self.version = version
        self.seed = seed
        self.enabled = True
        self.inputs = List[Int]()
        self.params = List[RecipeParam]()
        self.payload = RecipeNodePayload()

    def set_param(
        mut self,
        name: String,
        value: Float32,
        min_val: Float32 = -1.0e6,
        max_val: Float32 = 1.0e6,
        step: Float32 = 0.0,
    ):
        for i in range(len(self.params)):
            if self.params[i].name == name:
                var lo = self.params[i].min_val
                var hi = self.params[i].max_val
                self.params[i].value = max(lo, min(hi, _fin_f32(value, lo)))
                return
        self.params.append(RecipeParam.make(name, value, min_val, max_val, step))

    def get_param(self, name: String, default: Float32 = 0.0) -> Float32:
        for i in range(len(self.params)):
            if self.params[i].name == name:
                return self.params[i].value
        return default

    def compute_content_hash(self, input_hashes: List[UInt64]) -> UInt64:
        """Deterministically hashes `(op_kind, version, seed, enabled, sorted params, input_hashes)`."""
        # Insertion-sort parameter indices by name so insertion order does not alter cache keys
        var order = List[Int](capacity=len(self.params))
        for i in range(len(self.params)):
            order.append(i)
        for i in range(1, len(order)):
            var key_idx = order[i]
            var j = i - 1
            while j >= 0 and self.params[order[j]].name > self.params[key_idx].name:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = key_idx

        var bw = BlobWriter()
        bw.integer(self.op_kind)
        bw.integer(self.version)
        bw.integer(self.seed)
        bw.boolean(self.enabled)
        bw.integer(len(order))
        for k in range(len(order)):
            ref p = self.params[order[k]]
            bw.text(p.name)
            bw.f32(p.value)
        bw.integer(len(input_hashes))
        for k in range(len(input_hashes)):
            bw.u64(input_hashes[k])
        bw.u64(self.payload.content_hash())
        return hash_list(bw.data)


struct RecipeNodeArtifact(Copyable, Movable):
    """Cached output payload for a single evaluated recipe node."""
    var valid: Bool
    var content_hash: UInt64
    var mesh: NativeMesh
    var terrain: TerrainField
    var spline_result: SplineCarveResult
    var heightfield: HeightfieldCollider
    var sdf_hulls: CompoundShape
    var wfc_result: WfcSolveResult
    var scatter_result: BiomeScatterResult
    var splat_u24: List[UInt32]
    var exclusion_zones: List[BiomeExclusionZone]
    var paged_atlas: PagedTerrainAtlas
    var terrain_streamer: PagedTerrainStreamer
    var ecology_result: ForestSuccessionResult
    var ecology_batches: EcologyBatchRenderer
    var layout_result: LayoutSolveResult
    var urban_block: UrbanBlockOutput
    var brush_level_material_names: List[String]
    var brush_level_material_meshes: List[NativeMesh]
    var brush_level_entities: List[LevelEntity]

    def __init__(out self):
        self.valid = False
        self.content_hash = UInt64(0)
        self.mesh = NativeMesh()
        self.terrain = TerrainField(4, 4, 2.0)
        self.spline_result = SplineCarveResult()
        self.heightfield = HeightfieldCollider()
        self.sdf_hulls = CompoundShape()
        self.wfc_result = WfcSolveResult()
        self.scatter_result = BiomeScatterResult()
        self.splat_u24 = List[UInt32]()
        self.exclusion_zones = List[BiomeExclusionZone]()
        self.paged_atlas = PagedTerrainAtlas(1, 1, 8, 1, 4.0)
        self.terrain_streamer = PagedTerrainStreamer()
        self.ecology_result = ForestSuccessionResult()
        self.ecology_batches = EcologyBatchRenderer()
        self.layout_result = LayoutSolveResult()
        self.urban_block = UrbanBlockOutput()
        self.brush_level_material_names = List[String]()
        self.brush_level_material_meshes = List[NativeMesh]()
        self.brush_level_entities = List[LevelEntity]()


struct RecipeCache(Copyable, Movable):
    """Per-node content-addressed artifact cache tracking hit/miss statistics."""
    var entries: List[RecipeNodeArtifact]
    var cache_hits: Int
    var cache_misses: Int
    var last_eval_hits: Int
    var last_eval_misses: Int

    def __init__(out self):
        self.entries = List[RecipeNodeArtifact]()
        self.cache_hits = 0
        self.cache_misses = 0
        self.last_eval_hits = 0
        self.last_eval_misses = 0

    def ensure_capacity(mut self, n: Int):
        while len(self.entries) < n:
            self.entries.append(RecipeNodeArtifact())

    def invalidate_all(mut self):
        for i in range(len(self.entries)):
            self.entries[i].valid = False


struct WorldRecipeOutput(Copyable, Movable):
    """Aggregated living-world outputs produced by `WorldRecipeGraph.evaluate`."""
    var terrain_mesh: NativeMesh
    var terrain_field: TerrainField
    var road_mesh: NativeMesh
    var river_mesh: NativeMesh
    var bridge_mesh: NativeMesh
    var sdf_prop_mesh: NativeMesh
    var settlement_mesh: NativeMesh
    var heightfield: HeightfieldCollider
    var sdf_hulls: CompoundShape
    var scatter_result: BiomeScatterResult
    var weathering_splats: List[UInt32]
    var terrain_splats: List[UInt32]
    var sdf_splats: List[UInt32]
    var settlement_splats: List[UInt32]
    var exclusion_zones: List[BiomeExclusionZone]
    var eval_order: List[Int]
    var nodes_recomputed: Int
    var nodes_cached: Int
    var bridge_count: Int
    var brush_level_mesh: NativeMesh
    var brush_level_material_names: List[String]
    var brush_level_material_meshes: List[NativeMesh]
    var brush_level_entities: List[LevelEntity]
    var paged_terrain_atlas: PagedTerrainAtlas
    var terrain_streamer: PagedTerrainStreamer
    var ecology_result: ForestSuccessionResult
    var ecology_batches: EcologyBatchRenderer
    var layout_result: LayoutSolveResult
    var urban_block_mesh: NativeMesh
    var urban_block: UrbanBlockOutput
    var city_program_mesh: NativeMesh

    def __init__(out self):
        self.terrain_mesh = NativeMesh()
        self.terrain_field = TerrainField()
        self.road_mesh = NativeMesh()
        self.river_mesh = NativeMesh()
        self.bridge_mesh = NativeMesh()
        self.sdf_prop_mesh = NativeMesh()
        self.settlement_mesh = NativeMesh()
        self.heightfield = HeightfieldCollider()
        self.sdf_hulls = CompoundShape()
        self.scatter_result = BiomeScatterResult()
        self.weathering_splats = List[UInt32]()
        self.terrain_splats = List[UInt32]()
        self.sdf_splats = List[UInt32]()
        self.settlement_splats = List[UInt32]()
        self.exclusion_zones = List[BiomeExclusionZone]()
        self.eval_order = List[Int]()
        self.nodes_recomputed = 0
        self.nodes_cached = 0
        self.bridge_count = 0
        self.brush_level_mesh = NativeMesh()
        self.brush_level_material_names = List[String]()
        self.brush_level_material_meshes = List[NativeMesh]()
        self.brush_level_entities = List[LevelEntity]()
        self.paged_terrain_atlas = PagedTerrainAtlas(1, 1, 8, 1, 4.0)
        self.terrain_streamer = PagedTerrainStreamer()
        self.ecology_result = ForestSuccessionResult()
        self.ecology_batches = EcologyBatchRenderer()
        self.layout_result = LayoutSolveResult()
        self.urban_block_mesh = NativeMesh()
        self.urban_block = UrbanBlockOutput()
        self.city_program_mesh = NativeMesh()


struct WorldRecipeGraph(Copyable, Movable):
    """Non-destructive content-hashed PCG DAG linking terrain, splines, SDF props, WFC,
    biome scatter, and weathering."""
    var nodes: List[WorldRecipeNode]
    var cache: RecipeCache
    var splines: SplineNetworkGraph
    var sdf_graph: SdfGraph
    var biome_layers: List[BiomeLayerRule]
    var wfc_tileset: WfcTileSet
    var extra_content_salt: UInt64

    def __init__(out self):
        self.nodes = List[WorldRecipeNode]()
        self.cache = RecipeCache()
        self.splines = SplineNetworkGraph()
        self.sdf_graph = SdfGraph()
        self.biome_layers = List[BiomeLayerRule]()
        self.wfc_tileset = WfcTileSet.settlement_preset()
        self.extra_content_salt = UInt64(0)

    def add_node(
        mut self,
        name: String,
        op_kind: Int,
        seed: Int = 1337,
        inputs: List[Int] = List[Int](),
    ) -> Int:
        var nid = len(self.nodes)
        var node = WorldRecipeNode(nid, name, op_kind, seed)
        for i in range(len(inputs)):
            node.inputs.append(inputs[i])
        self.nodes.append(node^)
        self.cache.ensure_capacity(len(self.nodes))
        return nid

    def add_brush_level_node(
        mut self,
        name: String,
        var level: BrushLevel,
        seed: Int = 1337,
        inputs: List[Int] = List[Int](),
    ) -> Int:
        """Adds a `RECIPE_OP_BRUSH_LEVEL` node carrying its own typed `BrushLevel` CSG payload."""
        var nid = self.add_node(name, RECIPE_OP_BRUSH_LEVEL, seed, inputs)
        self.nodes[nid].payload.has_brush_level = True
        self.nodes[nid].payload.brush_level = level^
        self.nodes[nid].set_param("uv_scale", Float32(0.5), Float32(0.05), Float32(4.0))
        return nid

    def add_layout_solve_node(
        mut self,
        name: String,
        var proxies: List[LayoutEntityProxy],
        var constraints: List[LayoutConstraint],
        seed: Int = 1337,
        inputs: List[Int] = List[Int](),
    ) -> Int:
        """Adds a `RECIPE_OP_LAYOUT_SOLVE` node carrying its own typed layout proxies & constraints."""
        var nid = self.add_node(name, RECIPE_OP_LAYOUT_SOLVE, seed, inputs)
        self.nodes[nid].payload.has_layout = True
        self.nodes[nid].payload.layout_proxies = proxies^
        self.nodes[nid].payload.layout_constraints = constraints^
        self.nodes[nid].set_param("ground_y", Float32(0.0), Float32(-1000.0), Float32(1000.0))
        self.nodes[nid].set_param("max_iterations", Float32(24.0), Float32(1.0), Float32(128.0))
        return nid

    def add_paged_terrain_node(
        mut self,
        name: String,
        tiles_x: Int = 2,
        tiles_z: Int = 2,
        tile_core: Int = 32,
        cell_size: Float32 = Float32(4.0),
        height_scale: Float32 = Float32(90.0),
        erosion_passes: Int = 1,
        volcanic_strata: Bool = False,
        seed: Int = 1337,
    ) -> Int:
        """Adds a `RECIPE_OP_PAGED_TERRAIN` node generating a halo-tiled CDLOD `PagedTerrainAtlas`."""
        var nid = self.add_node(name, RECIPE_OP_PAGED_TERRAIN, seed)
        self.nodes[nid].payload.strata_volcanic = volcanic_strata
        self.nodes[nid].set_param("tiles_x", Float32(max(1, tiles_x)), Float32(1.0), Float32(64.0))
        self.nodes[nid].set_param("tiles_z", Float32(max(1, tiles_z)), Float32(1.0), Float32(64.0))
        self.nodes[nid].set_param("tile_core", Float32(max(8, tile_core)), Float32(8.0), Float32(256.0))
        self.nodes[nid].set_param("cell_size", cell_size, Float32(0.5), Float32(64.0))
        self.nodes[nid].set_param("height_scale", height_scale, Float32(1.0), Float32(1000.0))
        self.nodes[nid].set_param("erosion_passes", Float32(max(0, erosion_passes)), Float32(0.0), Float32(8.0))
        return nid

    def add_ecology_node(
        mut self,
        name: String,
        biome_name: String = "temperate",
        generations: Int = 4,
        max_plants: Int = 256,
        seed: Int = 1337,
        inputs: List[Int] = List[Int](),
    ) -> Int:
        """Adds a `RECIPE_OP_ECOLOGY` node running competitive forest succession -> `BiomeScatterGraph`."""
        var nid = self.add_node(name, RECIPE_OP_ECOLOGY, seed, inputs)
        self.nodes[nid].payload.biome_name = biome_name
        self.nodes[nid].set_param("generations", Float32(max(1, generations)), Float32(1.0), Float32(12.0))
        self.nodes[nid].set_param("max_plants", Float32(max(16, max_plants)), Float32(16.0), Float32(4096.0))
        return nid

    def add_urban_block_node(
        mut self,
        name: String,
        block_w: Float32 = Float32(48.0),
        block_d: Float32 = Float32(36.0),
        include_interiors: Bool = True,
        seed: Int = 2026,
        inputs: List[Int] = List[Int](),
    ) -> Int:
        """Adds a `RECIPE_OP_URBAN_BLOCK` node synthesizing a 4-sided CGA block + interior floorplans."""
        var nid = self.add_node(name, RECIPE_OP_URBAN_BLOCK, seed, inputs)
        self.nodes[nid].payload.urban_include_interiors = include_interiors
        self.nodes[nid].set_param("block_w", block_w, Float32(12.0), Float32(256.0))
        self.nodes[nid].set_param("block_d", block_d, Float32(12.0), Float32(256.0))
        self.nodes[nid].set_param("origin_x", Float32(0.0), Float32(-1.0e5), Float32(1.0e5))
        self.nodes[nid].set_param("origin_z", Float32(0.0), Float32(-1.0e5), Float32(1.0e5))
        return nid

    def add_city_program_node(
        mut self,
        name: String,
        program_json: String = "",
        seed: Int = 2026,
        inputs: List[Int] = List[Int](),
    ) -> Int:
        """Adds a `RECIPE_OP_CITY_PROGRAM` node compiling a semantic city parts program via `compile_city_program_to_mesh`."""
        var nid = self.add_node(name, RECIPE_OP_CITY_PROGRAM, seed, inputs)
        self.nodes[nid].payload.city_program_json = program_json
        self.nodes[nid].set_param("width_m", Float32(14.0), Float32(4.0), Float32(120.0))
        self.nodes[nid].set_param("depth_m", Float32(12.0), Float32(4.0), Float32(120.0))
        self.nodes[nid].set_param("stories", Float32(3.0), Float32(1.0), Float32(12.0))
        self.nodes[nid].set_param("origin_x", Float32(0.0), Float32(-1.0e5), Float32(1.0e5))
        self.nodes[nid].set_param("origin_z", Float32(0.0), Float32(-1.0e5), Float32(1.0e5))
        return nid

    def set_param(
        mut self,
        node_id: Int,
        param_name: String,
        value: Float32,
        min_val: Float32 = -1.0e6,
        max_val: Float32 = 1.0e6,
        step: Float32 = 0.0,
    ) -> Bool:
        if node_id < 0 or node_id >= len(self.nodes):
            return False
        self.nodes[node_id].set_param(param_name, value, min_val, max_val, step)
        return True

    def get_param(self, node_id: Int, param_name: String, default: Float32 = 0.0) -> Float32:
        if node_id < 0 or node_id >= len(self.nodes):
            return default
        return self.nodes[node_id].get_param(param_name, default)

    def topological_order(self) -> List[Int]:
        """Kahn's deterministic topological sort of the recipe DAG (breaks cycles gracefully)."""
        var n = len(self.nodes)
        var indeg = List[Int](length=n, fill=0)
        for i in range(n):
            for k in range(len(self.nodes[i].inputs)):
                var src = self.nodes[i].inputs[k]
                if src >= 0 and src < n and src != i:
                    indeg[i] += 1
        var order = List[Int](capacity=n)
        var used = List[Bool](length=n, fill=False)
        for _ in range(n):
            var picked = -1
            for i in range(n):
                if not used[i] and indeg[i] == 0:
                    picked = i
                    break
            if picked < 0:
                break
            used[picked] = True
            order.append(picked)
            for j in range(n):
                if not used[j]:
                    for k in range(len(self.nodes[j].inputs)):
                        if self.nodes[j].inputs[k] == picked:
                            indeg[j] -= 1
        return order^

    def bind_to_tweak_panel(self, mut panel: TweakPanel, prefix: String = "world."):
        """Registers every node parameter in Flint's F6 `TweakPanel` as live sliders."""
        for i in range(len(self.nodes)):
            ref nd = self.nodes[i]
            for p_idx in range(len(nd.params)):
                ref p = nd.params[p_idx]
                var key = prefix + nd.name + "." + p.name
                _ = panel.number(key, p.value, p.min_val, p.max_val, p.step)

    def sync_from_tweak_panel(mut self, panel: TweakPanel, prefix: String = "world.") -> Int:
        """Pulls updated slider values from `TweakPanel` back into recipe parameters.
        Returns the number of modified parameters."""
        var changed_count = 0
        for i in range(len(self.nodes)):
            for p_idx in range(len(self.nodes[i].params)):
                var key = prefix + self.nodes[i].name + "." + self.nodes[i].params[p_idx].name
                var ti = panel.find(key)
                if ti >= 0:
                    var new_v = panel.get(key)
                    if abs(new_v - self.nodes[i].params[p_idx].value) > Float32(1.0e-6):
                        self.nodes[i].params[p_idx].value = new_v
                        changed_count += 1
        return changed_count

    def _geometry_salt_for_op(self, op_kind: Int) -> UInt64:
        var bw = BlobWriter()
        bw.u64(self.extra_content_salt)
        if op_kind == RECIPE_OP_SPLINE_CARVE:
            bw.integer(len(self.splines.splines))
            for i in range(len(self.splines.splines)):
                ref sp = self.splines.splines[i]
                bw.integer(sp.kind)
                bw.f32(sp.half_width)
                bw.f32(sp.carve_depth)
                bw.integer(len(sp.control_points))
                for k in range(len(sp.control_points)):
                    bw.vec3(sp.control_points[k])
        elif op_kind == RECIPE_OP_SDF_PROP:
            bw.integer(len(self.sdf_graph.nodes))
            bw.integer(self.sdf_graph.root)
            for i in range(len(self.sdf_graph.nodes)):
                ref sn = self.sdf_graph.nodes[i]
                bw.integer(sn.kind)
                bw.vec3(sn.p0)
                bw.vec3(sn.p1)
                bw.f32(sn.s0)
                bw.f32(sn.s1)
        elif op_kind == RECIPE_OP_BIOME_SCATTER:
            bw.integer(len(self.biome_layers))
            for i in range(len(self.biome_layers)):
                ref lr = self.biome_layers[i]
                bw.integer(lr.species_id)
                bw.integer(lr.target_count)
                bw.f32(lr.exclusion_radius)
        elif op_kind == RECIPE_OP_WFC_SETTLEMENT:
            bw.integer(len(self.wfc_tileset.tiles))
            for i in range(len(self.wfc_tileset.tiles)):
                ref td = self.wfc_tileset.tiles[i]
                bw.integer(td.tile_id)
                bw.integer(td.role)
                bw.f32(td.weight)
                for f in range(6):
                    bw.integer(td.sockets[f])
        return hash_list(bw.data)

    def _find_upstream_op(self, node: WorldRecipeNode, target_op: Int) -> Int:
        for i in range(len(node.inputs)):
            var src = node.inputs[i]
            if src >= 0 and src < len(self.nodes) and self.nodes[src].op_kind == target_op:
                return src
        return -1

    def _find_upstream_surface(self, nid: Int, node: WorldRecipeNode) -> Int:
        """Resolves the highest-priority upstream world surface node (`SPLINE_CARVE`, `PAGED_TERRAIN`,
        `TERRAIN`, or `BRUSH_LEVEL`), checking explicit DAG inputs first and earlier cached nodes as fallback."""
        var s = self._find_upstream_op(node, RECIPE_OP_SPLINE_CARVE)
        if s >= 0:
            return s
        s = self._find_upstream_op(node, RECIPE_OP_PAGED_TERRAIN)
        if s >= 0:
            return s
        s = self._find_upstream_op(node, RECIPE_OP_TERRAIN)
        if s >= 0:
            return s
        s = self._find_upstream_op(node, RECIPE_OP_BRUSH_LEVEL)
        if s >= 0:
            return s
        # Fallback: latest evaluated surface node before `nid`
        var best = -1
        for ci in range(nid):
            if self.cache.entries[ci].valid:
                var k = self.nodes[ci].op_kind
                if k == RECIPE_OP_SPLINE_CARVE or k == RECIPE_OP_PAGED_TERRAIN or k == RECIPE_OP_TERRAIN or k == RECIPE_OP_BRUSH_LEVEL:
                    best = ci
        return best

    def _sample_surface_height(self, surf_src: Int, wx: Float32, wz: Float32, fallback_y: Float32 = Float32(0.0)) -> Float32:
        """Globally samples elevation at `(wx, wz)` across an upstream `PAGED_TERRAIN`, `TERRAIN`,
        `SPLINE_CARVE`, or `BRUSH_LEVEL` artifact."""
        if surf_src < 0 or surf_src >= len(self.cache.entries) or not self.cache.entries[surf_src].valid:
            return fallback_y
        ref ent = self.cache.entries[surf_src]
        if len(ent.paged_atlas.tiles) > 0:
            return ent.paged_atlas.sample_height(wx, wz)
        if ent.terrain.nx >= 2 and ent.terrain.nz >= 2:
            return ent.terrain.sample_height(wx, wz)
        if ent.mesh.vertex_count() > 0:
            # Nearest-vertex XZ elevation fallback for BRUSH_LEVEL surfaces
            var best_d2 = Float32(1.0e30)
            var best_y = fallback_y
            var nv = len(ent.mesh.positions) // 3
            for vi in range(nv):
                var px = ent.mesh.positions[vi * 3 + 0]
                var py = ent.mesh.positions[vi * 3 + 1]
                var pz = ent.mesh.positions[vi * 3 + 2]
                var d2 = (px - wx) * (px - wx) + (pz - wz) * (pz - wz)
                if d2 < best_d2:
                    best_d2 = d2
                    best_y = py
            return best_y
        return fallback_y

    def evaluate(mut self) -> WorldRecipeOutput:
        """Evaluates the DAG in topological order, reusing cached outputs whenever a node's
        content hash (including upstream hashes) matches its cached artifact."""
        var out = WorldRecipeOutput()
        var n = len(self.nodes)
        self.cache.ensure_capacity(n)
        self.cache.last_eval_hits = 0
        self.cache.last_eval_misses = 0

        var order = self.topological_order()
        out.eval_order = order.copy()
        var hashes = List[UInt64](length=n, fill=UInt64(0))

        for ord_i in range(len(order)):
            var nid = order[ord_i]
            var in_hashes = List[UInt64](capacity=len(self.nodes[nid].inputs) + 1)
            for k in range(len(self.nodes[nid].inputs)):
                var src = self.nodes[nid].inputs[k]
                if src >= 0 and src < n:
                    in_hashes.append(hashes[src])
            in_hashes.append(self._geometry_salt_for_op(self.nodes[nid].op_kind))
            var h = self.nodes[nid].compute_content_hash(in_hashes)
            hashes[nid] = h

            if self.cache.entries[nid].valid and self.cache.entries[nid].content_hash == h:
                self.cache.cache_hits += 1
                self.cache.last_eval_hits += 1
                out.nodes_cached += 1
            else:
                self.cache.cache_misses += 1
                self.cache.last_eval_misses += 1
                out.nodes_recomputed += 1
                self._cook_node(nid, h)

            # Collect latest outputs into aggregated WorldRecipeOutput
            var op = self.nodes[nid].op_kind
            if op == RECIPE_OP_TERRAIN:
                out.terrain_mesh = self.cache.entries[nid].mesh.copy()
                out.terrain_field = self.cache.entries[nid].terrain.copy()
                out.heightfield = self.cache.entries[nid].heightfield.copy()
                out.terrain_splats = self.cache.entries[nid].splat_u24.copy()
                if len(out.weathering_splats) == 0:
                    out.weathering_splats = self.cache.entries[nid].splat_u24.copy()
            elif op == RECIPE_OP_SPLINE_CARVE:
                out.terrain_mesh = self.cache.entries[nid].mesh.copy()
                out.terrain_field = self.cache.entries[nid].terrain.copy()
                if len(self.cache.entries[nid].paged_atlas.tiles) > 0:
                    out.paged_terrain_atlas = self.cache.entries[nid].paged_atlas.copy()
                    out.terrain_streamer = self.cache.entries[nid].terrain_streamer.copy()
                out.road_mesh = self.cache.entries[nid].spline_result.road_mesh.copy()
                out.river_mesh = self.cache.entries[nid].spline_result.river_water_mesh.copy()
                out.bridge_mesh = self.cache.entries[nid].spline_result.bridge_mesh.copy()
                out.bridge_count = self.cache.entries[nid].spline_result.bridge_count
                out.heightfield = self.cache.entries[nid].heightfield.copy()
                out.terrain_splats = self.cache.entries[nid].splat_u24.copy()
                for z_i in range(len(self.cache.entries[nid].exclusion_zones)):
                    out.exclusion_zones.append(self.cache.entries[nid].exclusion_zones[z_i].copy())
            elif op == RECIPE_OP_SDF_PROP:
                out.sdf_prop_mesh = self.cache.entries[nid].mesh.copy()
                out.sdf_hulls = self.cache.entries[nid].sdf_hulls.copy()
                if len(self.cache.entries[nid].splat_u24) > 0:
                    out.sdf_splats = self.cache.entries[nid].splat_u24.copy()
            elif op == RECIPE_OP_WFC_SETTLEMENT:
                out.settlement_mesh = self.cache.entries[nid].mesh.copy()
                if len(self.cache.entries[nid].splat_u24) > 0:
                    out.settlement_splats = self.cache.entries[nid].splat_u24.copy()
                for z_i in range(len(self.cache.entries[nid].exclusion_zones)):
                    out.exclusion_zones.append(self.cache.entries[nid].exclusion_zones[z_i].copy())
            elif op == RECIPE_OP_BIOME_SCATTER:
                out.scatter_result = self.cache.entries[nid].scatter_result.copy()
            elif op == RECIPE_OP_WEATHERING:
                out.weathering_splats = self.cache.entries[nid].splat_u24.copy()
                # Also tag matching target-specific splats without overwriting terrain_splats
                for k in range(len(self.nodes[nid].inputs)):
                    var src = self.nodes[nid].inputs[k]
                    if src >= 0 and src < n:
                        if self.nodes[src].op_kind == RECIPE_OP_SDF_PROP:
                            out.sdf_splats = self.cache.entries[nid].splat_u24.copy()
                        elif self.nodes[src].op_kind == RECIPE_OP_WFC_SETTLEMENT:
                            out.settlement_splats = self.cache.entries[nid].splat_u24.copy()
            elif op == RECIPE_OP_BRUSH_LEVEL:
                out.brush_level_mesh = self.cache.entries[nid].mesh.copy()
                out.brush_level_material_names = self.cache.entries[nid].brush_level_material_names.copy()
                out.brush_level_material_meshes = self.cache.entries[nid].brush_level_material_meshes.copy()
                out.brush_level_entities = self.cache.entries[nid].brush_level_entities.copy()
                for z_i in range(len(self.cache.entries[nid].exclusion_zones)):
                    out.exclusion_zones.append(self.cache.entries[nid].exclusion_zones[z_i].copy())
            elif op == RECIPE_OP_LAYOUT_SOLVE:
                out.layout_result = self.cache.entries[nid].layout_result.copy()
            elif op == RECIPE_OP_PAGED_TERRAIN:
                out.paged_terrain_atlas = self.cache.entries[nid].paged_atlas.copy()
                out.terrain_streamer = self.cache.entries[nid].terrain_streamer.copy()
                out.terrain_mesh = self.cache.entries[nid].mesh.copy()
                out.terrain_field = self.cache.entries[nid].terrain.copy()
                out.heightfield = self.cache.entries[nid].heightfield.copy()
            elif op == RECIPE_OP_ECOLOGY:
                out.ecology_result = self.cache.entries[nid].ecology_result.copy()
                out.ecology_batches = self.cache.entries[nid].ecology_batches.copy()
                out.scatter_result = self.cache.entries[nid].scatter_result.copy()
            elif op == RECIPE_OP_URBAN_BLOCK:
                out.urban_block_mesh = self.cache.entries[nid].mesh.copy()
                out.urban_block = self.cache.entries[nid].urban_block.copy()
                for z_i in range(len(self.cache.entries[nid].exclusion_zones)):
                    out.exclusion_zones.append(self.cache.entries[nid].exclusion_zones[z_i].copy())
            elif op == RECIPE_OP_CITY_PROGRAM:
                out.city_program_mesh = self.cache.entries[nid].mesh.copy()
                for z_i in range(len(self.cache.entries[nid].exclusion_zones)):
                    out.exclusion_zones.append(self.cache.entries[nid].exclusion_zones[z_i].copy())

        return out^

    def _cook_node(mut self, nid: Int, content_hash: UInt64):
        var art = RecipeNodeArtifact()
        art.valid = True
        art.content_hash = content_hash
        var nd = self.nodes[nid].copy()
        if not nd.enabled:
            self.cache.entries[nid] = art^
            return

        if nd.op_kind == RECIPE_OP_TERRAIN:
            var nx = max(8, Int(nd.get_param("grid_size", 24.0)))
            var cell_size = max(Float32(0.5), nd.get_param("cell_size", 2.0))
            var height_scale = nd.get_param("height_scale", 10.0)
            var freq = nd.get_param("frequency", 0.03)
            var droplets = max(0, Int(nd.get_param("erosion_droplets", 400.0)))
            var thermal_iters = max(0, Int(nd.get_param("thermal_iters", 4.0)))
            var ox = nd.get_param("origin_x", 0.0)
            var oy = nd.get_param("origin_y", 0.0)
            var oz = nd.get_param("origin_z", 0.0)
            var tf = TerrainField.from_procedural_noise(
                nx, nx, cell_size, height_scale, freq, 0.35, nd.seed, Vec3(ox, oy, oz)
            )
            if droplets > 0:
                var hcfg = HydraulicErosionConfig()
                hcfg.num_droplets = droplets
                hcfg.seed = nd.seed
                _ = tf.erode_hydraulic(hcfg)
            if thermal_iters > 0:
                var tcfg = ThermalErosionConfig()
                tcfg.iterations = thermal_iters
                _ = tf.erode_thermal(tcfg)
            art.mesh = tf.to_native_mesh()
            art.heightfield = tf.to_heightfield_collider()
            art.splat_u24 = tf.splat_u24.copy()
            art.terrain = tf^

        elif nd.op_kind == RECIPE_OP_SPLINE_CARVE:
            var paged_src = self._find_upstream_op(nd, RECIPE_OP_PAGED_TERRAIN)
            if paged_src >= 0 and len(self.cache.entries[paged_src].paged_atlas.tiles) > 0:
                var atlas = self.cache.entries[paged_src].paged_atlas.copy()
                var carved = atlas.carve_splines(self.splines)
                var cam = Vec3(atlas.world_size_x_m() * Float32(0.5), Float32(80.0), atlas.world_size_z_m() * Float32(0.5))
                var streamer = PagedTerrainStreamer()
                _ = streamer.update(atlas, cam, Float32(3.0))
                art.mesh = streamer.build_combined_mesh()
                var tf_global = atlas.to_global_terrain_field(96)
                art.heightfield = tf_global.to_heightfield_collider()
                art.exclusion_zones = carved.exclusion_zones.copy()
                art.splat_u24 = tf_global.splat_u24.copy()
                art.spline_result = carved^
                art.terrain = tf_global^
                art.terrain_streamer = streamer^
                art.paged_atlas = atlas^
            else:
                var src = self._find_upstream_op(nd, RECIPE_OP_TERRAIN)
                var tf = self.cache.entries[src].terrain.copy() if src >= 0 else TerrainField(16, 16, 2.0)
                var carved = self.splines.carve(tf)
                art.mesh = tf.to_native_mesh()
                art.heightfield = carved.heightfield.copy()
                art.exclusion_zones = carved.exclusion_zones.copy()
                art.splat_u24 = tf.splat_u24.copy()
                art.spline_result = carved^
                art.terrain = tf^

        elif nd.op_kind == RECIPE_OP_SDF_PROP:
            var res_n = max(8, min(40, Int(nd.get_param("resolution", 14.0))))
            var radius = max(Float32(0.4), nd.get_param("radius", 1.5))
            var g = self.sdf_graph.copy()
            if len(g.nodes) == 0:
                var a = g.round_box(Vec3(radius, radius * Float32(0.8), radius), Float32(0.18), Vec3(0.0, radius, 0.0))
                var b = g.sphere(radius * Float32(0.75), Vec3(0.0, radius, 0.0))
                _ = g.smooth_subtract(a, b, Float32(0.15))
            var dc = SdfDcConfig.default(
                Vec3(-radius * Float32(1.4), Float32(-0.4), -radius * Float32(1.4)),
                Vec3(radius * Float32(1.4), radius * Float32(2.4), radius * Float32(1.4)),
                res_n,
            )
            var m = contour_sdf(g, dc)
            art.sdf_hulls = decompose_sdf_convex_hulls(m, max_hulls=4, voxel_res=10)
            var w_an = analyze_mesh_weathering(m, WeatheringConfig.default(0.0))
            art.splat_u24 = w_an.to_splat_weights_u24()
            art.mesh = m^

        elif nd.op_kind == RECIPE_OP_WFC_SETTLEMENT:
            var gx = max(2, min(12, Int(nd.get_param("grid_x", 4.0))))
            var gy = max(1, min(4, Int(nd.get_param("grid_y", 2.0))))
            var gz = max(2, min(12, Int(nd.get_param("grid_z", 4.0))))
            var cs = max(Float32(2.0), nd.get_param("cell_size", 5.0))
            var sh = max(Float32(2.2), nd.get_param("story_height", 3.6))
            var ox = nd.get_param("origin_x", 0.0)
            var oz = nd.get_param("origin_z", 0.0)
            var max_slope = nd.get_param("max_slope", 0.85)
            var include_interiors = nd.get_param("include_interiors", 0.0) >= Float32(0.5)
            var wfc = WfcGrid3D(gx, gy, gz, self.wfc_tileset)
            var wres = wfc.solve(nd.seed, 256)
            # Sample upstream carved/eroded/paged terrain elevation & slope globally when available!
            var terrain_src = self._find_upstream_surface(nid, nd)
            if terrain_src >= 0 and self.cache.entries[terrain_src].terrain.nx >= 4:
                ref tf = self.cache.entries[terrain_src].terrain
                var settle_orig = Vec3(ox, tf.origin.y, oz)
                art.mesh = build_wfc_settlement_mesh_on_terrain(
                    wfc, wres, tf, settle_orig, cs, sh, max_slope, include_interiors
                )
                art.exclusion_zones = wfc.to_exclusion_zones_on_terrain(wres, tf, settle_orig, cs, sh, max_slope)
            else:
                var base_y = self._sample_surface_height(terrain_src, ox, oz, Float32(0.0))
                art.mesh = build_wfc_settlement_mesh(wfc, wres, Vec3(ox, base_y, oz), cs, sh, include_interiors)
                art.exclusion_zones = wfc.to_exclusion_zones(wres, Vec3(ox, base_y, oz), cs, sh)
            if art.mesh.vertex_count() > 0:
                var sw = analyze_mesh_weathering(art.mesh, WeatheringConfig.default(0.0))
                art.splat_u24 = sw.to_splat_weights_u24()
            art.wfc_result = wres^

        elif nd.op_kind == RECIPE_OP_BIOME_SCATTER:
            # Find upstream global surface mesh (SPLINE_CARVE / PAGED_TERRAIN / TERRAIN / BRUSH_LEVEL)
            var surf_src = self._find_upstream_surface(nid, nd)
            var bg = BiomeScatterGraph(nd.seed)
            var density_mul = max(Float32(0.1), nd.get_param("density_scale", 1.0))
            if len(self.biome_layers) == 0:
                var l0 = BiomeLayerRule.make("trees", 0, max(4, Int(Float32(32) * density_mul)), 1.8)
                l0.max_slope_deg = 42.0
                _ = bg.add_layer(l0^)
            else:
                for i in range(len(self.biome_layers)):
                    var lr = self.biome_layers[i].copy()
                    lr.target_count = max(1, Int(Float32(lr.target_count) * density_mul))
                    _ = bg.add_layer(lr^)
            # Feed all upstream exclusion zones (roads, rivers, settlements) into BiomeScatterGraph
            for k in range(len(nd.inputs)):
                var src = nd.inputs[k]
                if src >= 0 and src < len(self.cache.entries):
                    for z_i in range(len(self.cache.entries[src].exclusion_zones)):
                        bg.add_exclusion(self.cache.entries[src].exclusion_zones[z_i].copy())
            if surf_src >= 0 and self.cache.entries[surf_src].mesh.triangle_count() > 0:
                art.scatter_result = bg.evaluate(self.cache.entries[surf_src].mesh)

        elif nd.op_kind == RECIPE_OP_WEATHERING:
            var target_src = -1
            for k in range(len(nd.inputs)):
                var src = nd.inputs[k]
                if src >= 0 and src < len(self.cache.entries) and self.cache.entries[src].mesh.vertex_count() > 0:
                    target_src = src
                    break
            if target_src >= 0:
                var wcfg = WeatheringConfig.default(nd.get_param("ground_y", 0.0))
                wcfg.cavity_gain = max(Float32(0.0), nd.get_param("moss_strength", 0.75)) * Float32(2.0)
                wcfg.edge_wear_gain = max(Float32(0.0), nd.get_param("edge_wear", 0.7)) * Float32(2.0)
                var w_an = analyze_mesh_weathering(self.cache.entries[target_src].mesh, wcfg)
                art.splat_u24 = w_an.to_splat_weights_u24()

        elif nd.op_kind == RECIPE_OP_BRUSH_LEVEL:
            var uv_scale = max(Float32(0.05), nd.get_param("uv_scale", Float32(0.5)))
            var by_mat = compile_level_meshes_by_material(nd.payload.brush_level, uv_scale)
            art.brush_level_material_names.clear()
            art.brush_level_material_meshes.clear()
            for mi in range(len(by_mat)):
                art.brush_level_material_names.append(by_mat[mi][0])
                art.brush_level_material_meshes.append(by_mat[mi][1].copy())
            art.brush_level_entities = nd.payload.brush_level.entities.copy()
            var mesh = nd.payload.brush_level.build_mesh(uv_scale)
            var bnds = nd.payload.brush_level.compute_bounds()
            art.exclusion_zones.append(BiomeExclusionZone.aabb(bnds[0], bnds[1]))
            art.mesh = mesh^

        elif nd.op_kind == RECIPE_OP_LAYOUT_SOLVE:
            var surf_src = self._find_upstream_surface(nid, nd)
            var ground_y = nd.get_param("ground_y", Float32(0.0))
            var max_it = max(1, Int(nd.get_param("max_iterations", Float32(24.0))))
            var settle_ticks = max(0, min(120, Int(nd.get_param("settle_ticks", Float32(0.0)))))
            var proxies = nd.payload.layout_proxies.copy()
            var surf_mesh_ptr = 0
            var surf_mesh_hold = NativeMesh()
            var layout_phys = PhysicsWorld()
            var phys_ptr = 0
            var layout_nav = NavMesh()
            var nav_ptr = 0
            var want_nav = False
            for ci in range(len(nd.payload.layout_constraints)):
                if nd.payload.layout_constraints[ci].kind == CONSTRAINT_KEEP_WALKABLE_CORRIDOR:
                    want_nav = True
                    break
            if surf_src >= 0 and self.cache.entries[surf_src].mesh.triangle_count() > 0:
                surf_mesh_hold = self.cache.entries[surf_src].mesh.copy()
                surf_mesh_ptr = Int(Pointer(to=surf_mesh_hold))
                # Build BVH8 static mesh collider (and heightfield when present) for exact physics raycasts & settling
                var n_verts = surf_mesh_hold.vertex_count()
                if n_verts >= 3 and len(surf_mesh_hold.indices) >= 3:
                    var bvh_verts = List[Vec3](capacity=n_verts)
                    for vi in range(n_verts):
                        bvh_verts.append(
                            Vec3(
                                surf_mesh_hold.positions[vi * 3],
                                surf_mesh_hold.positions[vi * 3 + 1],
                                surf_mesh_hold.positions[vi * 3 + 2],
                            )
                        )
                    var bvh_idx = List[Int32](capacity=len(surf_mesh_hold.indices))
                    for ii in range(len(surf_mesh_hold.indices)):
                        bvh_idx.append(Int32(surf_mesh_hold.indices[ii]))
                    var bvh = Bvh8MeshCollider.build(bvh_verts, bvh_idx)
                    if len(bvh.triangles) > 0:
                        _ = layout_phys.add_static_mesh(bvh)
                        phys_ptr = Int(Pointer(to=layout_phys))
                if self.cache.entries[surf_src].heightfield.nx >= 2 and self.cache.entries[surf_src].heightfield.nz >= 2:
                    _ = layout_phys.add_heightfield(self.cache.entries[surf_src].heightfield)
                    phys_ptr = Int(Pointer(to=layout_phys))
                if want_nav and surf_mesh_hold.triangle_count() <= 16000:
                    var nav_cfg = NavMeshConfig()
                    nav_cfg.cell_size = max(Float32(0.4), nd.get_param("nav_cell_size", Float32(0.75)))
                    var tri_a = List[Vec3]()
                    var tri_b = List[Vec3]()
                    var tri_c = List[Vec3]()
                    var n_tris = len(surf_mesh_hold.indices) // 3
                    tri_a.reserve(n_tris); tri_b.reserve(n_tris); tri_c.reserve(n_tris)
                    for ti in range(n_tris):
                        var i0 = surf_mesh_hold.indices[ti * 3]
                        var i1 = surf_mesh_hold.indices[ti * 3 + 1]
                        var i2 = surf_mesh_hold.indices[ti * 3 + 2]
                        if i0 >= 0 and i1 >= 0 and i2 >= 0 and i0 < n_verts and i1 < n_verts and i2 < n_verts:
                            tri_a.append(Vec3(surf_mesh_hold.positions[i0 * 3], surf_mesh_hold.positions[i0 * 3 + 1], surf_mesh_hold.positions[i0 * 3 + 2]))
                            tri_b.append(Vec3(surf_mesh_hold.positions[i1 * 3], surf_mesh_hold.positions[i1 * 3 + 1], surf_mesh_hold.positions[i1 * 3 + 2]))
                            tri_c.append(Vec3(surf_mesh_hold.positions[i2 * 3], surf_mesh_hold.positions[i2 * 3 + 1], surf_mesh_hold.positions[i2 * 3 + 2]))
                    if len(tri_a) > 0:
                        layout_nav = NavMesh.build_from_triangle_lists(tri_a, tri_b, tri_c, nav_cfg)
                        if layout_nav.poly_count() > 0:
                            nav_ptr = Int(Pointer(to=layout_nav))
                if len(proxies) > 0:
                    var y_acc = Float32(0.0)
                    for pi in range(len(proxies)):
                        y_acc += self._sample_surface_height(
                            surf_src, proxies[pi].position.x, proxies[pi].position.z, ground_y
                        )
                    ground_y = y_acc / Float32(len(proxies))
            var lres = solve_layout(
                proxies,
                nd.payload.layout_constraints,
                nd.payload.layout_arrangement,
                nd.seed,
                settle_ticks,
                max_it,
                ground_y,
                True,
                Float32(-9.81),
                phys_ptr,
                nav_ptr,
                surf_mesh_ptr,
            )
            keep(layout_phys)
            keep(layout_nav)
            keep(surf_mesh_hold)
            # Only snap unconstrained proxies onto upstream terrain when no vertical constraints were authored
            var has_vertical_constraint = False
            for ci in range(len(nd.payload.layout_constraints)):
                var ck = nd.payload.layout_constraints[ci].kind
                if ck == CONSTRAINT_ON_TOP_OF or ck == CONSTRAINT_DROP_TO_SURFACE:
                    has_vertical_constraint = True
                    break
            if surf_src >= 0 and not has_vertical_constraint:
                for pi in range(len(lres.transforms)):
                    var p = lres.transforms[pi].position
                    var sy = self._sample_surface_height(surf_src, p.x, p.z, p.y)
                    var half_y = lres.transforms[pi].half_extents.y
                    lres.transforms[pi].position = Vec3(p.x, sy + half_y, p.z)
            art.layout_result = lres^

        elif nd.op_kind == RECIPE_OP_PAGED_TERRAIN:
            var tx = max(1, min(16, Int(nd.get_param("tiles_x", Float32(2.0)))))
            var tz = max(1, min(16, Int(nd.get_param("tiles_z", Float32(2.0)))))
            var tc = max(8, min(128, Int(nd.get_param("tile_core", Float32(32.0)))))
            var cs = max(Float32(0.5), nd.get_param("cell_size", Float32(4.0)))
            var hs = max(Float32(1.0), nd.get_param("height_scale", Float32(90.0)))
            var passes = max(0, min(6, Int(nd.get_param("erosion_passes", Float32(1.0)))))
            var atlas = PagedTerrainAtlas.generate_km_world(tx, tz, tc, 2, cs, hs, Float32(0.002), Float32(0.42), nd.seed)
            if nd.payload.strata_volcanic:
                atlas.strata = StrataColumn.volcanic_basalt(UInt32(max(1, nd.seed)))
            if passes > 0:
                _ = atlas.erode_paged_atlas(passes, 2, 120, nd.seed)
            var cam = Vec3(atlas.world_size_x_m() * Float32(0.5), hs, atlas.world_size_z_m() * Float32(0.5))
            var streamer = PagedTerrainStreamer(Float32(320.0), Float32(256.0))
            _ = streamer.update(atlas, cam, Float32(3.0))
            art.mesh = streamer.build_combined_mesh()
            var tf_global = atlas.to_global_terrain_field(96)
            art.heightfield = tf_global.to_heightfield_collider()
            art.splat_u24 = tf_global.splat_u24.copy()
            art.terrain = tf_global^
            art.terrain_streamer = streamer^
            art.paged_atlas = atlas^

        elif nd.op_kind == RECIPE_OP_ECOLOGY:
            var surf_src = self._find_upstream_surface(nid, nd)
            var gens = max(1, min(10, Int(nd.get_param("generations", Float32(4.0)))))
            var max_p = max(16, min(2048, Int(nd.get_param("max_plants", Float32(256.0)))))
            var mesh_dist = max(Float32(20.0), nd.get_param("lod_mesh_dist", Float32(80.0)))
            var diss_dist = max(mesh_dist + Float32(10.0), nd.get_param("lod_dissolve_dist", Float32(120.0)))
            var bg = BiomeScatterGraph(nd.seed)
            for k in range(len(nd.inputs)):
                var src = nd.inputs[k]
                if src >= 0 and src < len(self.cache.entries):
                    for z_i in range(len(self.cache.entries[src].exclusion_zones)):
                        bg.add_exclusion(self.cache.entries[src].exclusion_zones[z_i].copy())
            if surf_src >= 0 and self.cache.entries[surf_src].mesh.triangle_count() > 0:
                ref src_tf = self.cache.entries[surf_src].terrain
                var eco = bg.evaluate_with_succession(
                    self.cache.entries[surf_src].mesh,
                    nd.payload.biome_name,
                    gens,
                    max_p,
                    24,
                    src_tf.nx,
                    src_tf.nz,
                    src_tf.origin,
                    src_tf.cell_size,
                    src_tf.wetness,
                    src_tf.river_mask,
                )
                art.scatter_result = eco[0].copy()
                art.ecology_result = eco[1].copy()
                var cam_pos = Vec3(
                    src_tf.origin.x + Float32(src_tf.nx) * src_tf.cell_size * Float32(0.5),
                    Float32(10.0),
                    src_tf.origin.z + Float32(src_tf.nz) * src_tf.cell_size * Float32(0.5),
                )
                # Build LOD batches from the exclusion-filtered `BiomeScatterResult` (retaining species_role/age/tint)
                _ = art.ecology_batches.build_batches(
                    art.scatter_result,
                    nd.payload.biome_name,
                    cam_pos,
                    mesh_dist,
                    diss_dist,
                    nd.seed,
                    False,
                )

        elif nd.op_kind == RECIPE_OP_URBAN_BLOCK:
            var bw = max(Float32(12.0), nd.get_param("block_w", Float32(48.0)))
            var bd = max(Float32(12.0), nd.get_param("block_d", Float32(36.0)))
            var ox = nd.get_param("origin_x", Float32(0.0))
            var oz = nd.get_param("origin_z", Float32(0.0))
            var yaw = nd.get_param("block_yaw_rad", Float32(0.0))
            var surf_src = self._find_upstream_surface(nid, nd)
            var blk: UrbanBlockOutput
            if surf_src >= 0 and self.cache.entries[surf_src].terrain.nx >= 2:
                blk = build_cga_urban_block_on_terrain(
                    self.cache.entries[surf_src].terrain,
                    Vec3(ox, Float32(0.0), oz),
                    bw,
                    bd,
                    nd.payload.urban_include_interiors,
                    nd.seed,
                    yaw,
                    True,
                )
            else:
                var base_y = self._sample_surface_height(surf_src, ox + bw * Float32(0.5), oz + bd * Float32(0.5), Float32(0.0))
                blk = build_cga_urban_block(
                    Vec3(ox, base_y, oz),
                    bw,
                    bd,
                    nd.payload.urban_include_interiors,
                    nd.seed,
                    yaw,
                    True,
                )
            for bi in range(len(blk.buildings)):
                art.exclusion_zones.append(blk.buildings[bi].exclusion_zone.copy())
            art.mesh = blk.combined_mesh.copy()
            art.urban_block = blk^

        elif nd.op_kind == RECIPE_OP_CITY_PROGRAM:
            var ox = nd.get_param("origin_x", Float32(0.0))
            var oz = nd.get_param("origin_z", Float32(0.0))
            var bw = max(Float32(4.0), nd.get_param("width_m", Float32(14.0)))
            var bd = max(Float32(4.0), nd.get_param("depth_m", Float32(12.0)))
            var stories = max(1, min(12, Int(nd.get_param("stories", Float32(3.0)))))
            var surf_src = self._find_upstream_surface(nid, nd)
            var base_y = self._sample_surface_height(surf_src, ox, oz, Float32(0.0))
            var prog_txt = nd.payload.city_program_json
            if prog_txt.byte_length() == 0:
                var st = BuildingStyle()
                st.stories = stories
                st.story_height = Float32(3.4)
                prog_txt = cga_building_to_city_program_json(
                    ScopeBox(Vec3(ox, base_y, oz), Vec3(bw, Float32(stories) * st.story_height, bd), Float32(0.0)),
                    st,
                    nd.name,
                )
            var raw_json = List[UInt8](capacity=prog_txt.byte_length())
            for b in prog_txt.as_bytes():
                raw_json.append(b)
            var doc = parse_json(raw_json)
            try:
                var mesh = compile_city_program_to_mesh(doc)
                mesh.ensure_bounds()
                var r = max(Float32(1.0), mesh.bounds_radius)
                var c = mesh.bounds_center
                art.exclusion_zones.append(
                    BiomeExclusionZone.aabb(Vec3(c.x - r, c.y - r, c.z - r), Vec3(c.x + r, c.y + r, c.z + r))
                )
                art.mesh = mesh^
            except:
                art.mesh = NativeMesh()

        self.cache.entries[nid] = art^

    # ------------------------------------------------------------------
    # Lossless JSON (.flrecipe) & Versioned Binary Serialization
    # ------------------------------------------------------------------

    def to_json(self) -> String:
        def _v3j(v: Vec3) -> String:
            return "[" + String(Float64(v.x)) + "," + String(Float64(v.y)) + "," + String(Float64(v.z)) + "]"

        var out = String('{"flint_recipe":4,"extra_content_salt":') + String(self.extra_content_salt) + ',"nodes":['
        for i in range(len(self.nodes)):
            if i > 0:
                out += ","
            ref nd = self.nodes[i]
            out += '{"id":' + String(nd.id)
            out += ',"name":' + _escape_json_str(nd.name)
            out += ',"op_kind":' + String(nd.op_kind)
            out += ',"version":' + String(nd.version)
            out += ',"seed":' + String(nd.seed)
            out += ',"enabled":' + ("true" if nd.enabled else "false")
            out += ',"inputs":['
            for k in range(len(nd.inputs)):
                if k > 0:
                    out += ","
                out += String(nd.inputs[k])
            out += '],"params":['
            for p_idx in range(len(nd.params)):
                if p_idx > 0:
                    out += ","
                ref p = nd.params[p_idx]
                out += '{"name":' + _escape_json_str(p.name)
                out += ',"value":' + String(Float64(p.value))
                out += ',"min":' + String(Float64(p.min_val))
                out += ',"max":' + String(Float64(p.max_val))
                out += ',"step":' + String(Float64(p.step)) + "}"
            # Serialize typed RecipeNodePayload (brush_level, layout proxies/constraints, biome/strata/urban flags)
            ref pl = nd.payload
            out += '],"payload":{"has_brush_level":' + ("true" if pl.has_brush_level else "false")
            out += ',"biome_name":' + _escape_json_str(pl.biome_name)
            out += ',"strata_volcanic":' + ("true" if pl.strata_volcanic else "false")
            out += ',"urban_include_interiors":' + ("true" if pl.urban_include_interiors else "false")
            out += ',"city_program_json":' + _escape_json_str(pl.city_program_json)
            out += ',"has_layout":' + ("true" if pl.has_layout else "false")
            if pl.has_brush_level:
                out += ',"brush_level":{"name":' + _escape_json_str(pl.brush_level.name) + ',"brushes":['
                for bi in range(len(pl.brush_level.brushes)):
                    if bi > 0:
                        out += ","
                    ref br = pl.brush_level.brushes[bi]
                    out += '{"brush_id":' + String(br.brush_id)
                    out += ',"entity_class":' + _escape_json_str(br.entity_class)
                    out += ',"color":' + String(Int(br.color))
                    out += ',"is_solid":' + ("true" if br.is_solid else "false")
                    out += ',"planes":['
                    for pi in range(len(br.planes)):
                        if pi > 0:
                            out += ","
                        ref bpl = br.planes[pi]
                        out += '{"normal":' + _v3j(bpl.normal)
                        out += ',"dist":' + String(Float64(bpl.dist))
                        out += ',"material":' + _escape_json_str(bpl.material)
                        out += ',"u_axis":' + _v3j(bpl.u_axis)
                        out += ',"u_offset":' + String(Float64(bpl.u_offset))
                        out += ',"v_axis":' + _v3j(bpl.v_axis)
                        out += ',"v_offset":' + String(Float64(bpl.v_offset))
                        out += ',"uv_rot_deg":' + String(Float64(bpl.uv_rot_deg))
                        out += ',"u_scale":' + String(Float64(bpl.u_scale))
                        out += ',"v_scale":' + String(Float64(bpl.v_scale))
                        out += ',"has_explicit_uv":' + ("true" if bpl.has_explicit_uv else "false")
                        out += ',"face_color":' + String(Int(bpl.face_color)) + "}"
                    out += "]}"
                out += '],"entities":['
                for ei in range(len(pl.brush_level.entities)):
                    if ei > 0:
                        out += ","
                    ref ent = pl.brush_level.entities[ei]
                    out += '{"kind":' + _escape_json_str(ent.kind)
                    out += ',"name":' + _escape_json_str(ent.name)
                    out += ',"pos":' + _v3j(ent.pos)
                    out += ',"yaw_deg":' + String(Float64(ent.yaw_deg)) + "}"
                out += "]}"
            if pl.has_layout:
                out += ',"layout_proxies":['
                for lpi in range(len(pl.layout_proxies)):
                    if lpi > 0:
                        out += ","
                    ref lp = pl.layout_proxies[lpi]
                    out += '{"entity_id":' + String(lp.entity_id)
                    out += ',"name":' + _escape_json_str(lp.name)
                    out += ',"pos":' + _v3j(lp.position)
                    out += ',"rot":[' + String(Float64(lp.rotation.x)) + "," + String(Float64(lp.rotation.y)) + "," + String(Float64(lp.rotation.z)) + "," + String(Float64(lp.rotation.w)) + "]"
                    out += ',"half_extents":' + _v3j(lp.local_half_extents)
                    out += ',"scale":' + _v3j(lp.scale)
                    out += ',"mass":' + String(Float64(lp.mass))
                    out += ',"movable":' + ("true" if lp.movable else "false") + "}"
                out += '],"layout_constraints":['
                for lci in range(len(pl.layout_constraints)):
                    if lci > 0:
                        out += ","
                    ref lc = pl.layout_constraints[lci]
                    out += '{"kind":' + String(lc.kind)
                    out += ',"subject":' + String(lc.subject_entity_id)
                    out += ',"target":' + String(lc.target_entity_id)
                    out += ',"target_pos":' + _v3j(lc.target_pos)
                    out += ',"has_target_pos":' + ("true" if lc.has_target_pos else "false")
                    out += ',"start_pos":' + _v3j(lc.start_pos)
                    out += ',"goal_pos":' + _v3j(lc.goal_pos)
                    out += ',"min_m":' + String(Float64(lc.min_m))
                    out += ',"max_m":' + String(Float64(lc.max_m))
                    out += ',"margin_m":' + String(Float64(lc.margin_m))
                    out += ',"width_m":' + String(Float64(lc.width_m))
                    out += ',"align_normal":' + ("true" if lc.align_normal else "false")
                    out += ',"want_visible":' + ("true" if lc.want_visible else "false")
                    out += ',"yaw_only":' + ("true" if lc.yaw_only else "false")
                    out += ',"face":' + String(lc.face) + "}"
                ref la = pl.layout_arrangement
                out += '],"layout_arrangement":{"kind":' + String(la.kind)
                out += ',"target_entity_id":' + String(la.target_entity_id)
                out += ',"center":' + _v3j(la.center)
                out += ',"has_center":' + ("true" if la.has_center else "false")
                out += ',"radius_m":' + String(Float64(la.radius_m))
                out += ',"start_angle_deg":' + String(Float64(la.start_angle_deg))
                out += ',"face_inward":' + ("true" if la.face_inward else "false")
                out += ',"cols":' + String(la.cols)
                out += ',"rows":' + String(la.rows)
                out += ',"spacing_x":' + String(Float64(la.spacing_x))
                out += ',"spacing_z":' + String(Float64(la.spacing_z))
                out += ',"margin_m":' + String(Float64(la.margin_m))
                out += ',"waypoints":['
                for wi in range(len(la.waypoints)):
                    if wi > 0:
                        out += ","
                    out += _v3j(la.waypoints[wi])
                out += '],"align_tangent":' + ("true" if la.align_tangent else "false")
                out += ',"min_dist":' + String(Float64(la.min_dist))
                out += ',"align_normal":' + ("true" if la.align_normal else "false")
                out += ',"scale_min":' + String(Float64(la.scale_min))
                out += ',"scale_max":' + String(Float64(la.scale_max))
                out += ',"yaw_jitter":' + String(Float64(la.yaw_jitter)) + "}"
            out += "}}"

        # Serialize SplineNetworkGraph
        out += '],"splines":['
        for i in range(len(self.splines.splines)):
            if i > 0:
                out += ","
            ref sp = self.splines.splines[i]
            out += '{"id":' + String(sp.id)
            out += ',"kind":' + String(sp.kind)
            out += ',"half_width":' + String(Float64(sp.half_width))
            out += ',"shoulder_width":' + String(Float64(sp.shoulder_width))
            out += ',"carve_depth":' + String(Float64(sp.carve_depth))
            out += ',"bank_angle_rad":' + String(Float64(sp.bank_angle_rad))
            out += ',"bridge_clearance":' + String(Float64(sp.bridge_clearance))
            out += ',"subdivisions":' + String(sp.subdivisions)
            out += ',"control_points":['
            for k in range(len(sp.control_points)):
                if k > 0:
                    out += ","
                out += _v3j(sp.control_points[k])
            out += "]}"

        # Serialize SdfGraph
        out += '],"sdf_graph":{"root":' + String(self.sdf_graph.root) + ',"nodes":['
        for i in range(len(self.sdf_graph.nodes)):
            if i > 0:
                out += ","
            ref sn = self.sdf_graph.nodes[i]
            out += '{"kind":' + String(sn.kind)
            out += ',"child_a":' + String(sn.child_a)
            out += ',"child_b":' + String(sn.child_b)
            out += ',"p0":' + _v3j(sn.p0)
            out += ',"p1":' + _v3j(sn.p1)
            out += ',"rot_inv":[' + String(Float64(sn.rot_inv.x)) + "," + String(Float64(sn.rot_inv.y)) + "," + String(Float64(sn.rot_inv.z)) + "," + String(Float64(sn.rot_inv.w)) + "]"
            out += ',"s0":' + String(Float64(sn.s0))
            out += ',"s1":' + String(Float64(sn.s1))
            out += ',"s2":' + String(Float64(sn.s2))
            out += ',"i0":' + String(sn.i0)
            out += ',"i1":' + String(sn.i1)
            out += ',"material_id":' + String(sn.material_id)
            out += ',"color":' + _v3j(sn.color) + "}"

        # Serialize BiomeLayerRule list
        out += ']},"biome_layers":['
        for i in range(len(self.biome_layers)):
            if i > 0:
                out += ","
            ref lr = self.biome_layers[i]
            out += '{"name":' + _escape_json_str(lr.name)
            out += ',"species_id":' + String(lr.species_id)
            out += ',"target_count":' + String(lr.target_count)
            out += ',"parent_layer_id":' + String(lr.parent_layer_id)
            out += ',"children_per_parent_min":' + String(lr.children_per_parent_min)
            out += ',"children_per_parent_max":' + String(lr.children_per_parent_max)
            out += ',"cluster_radius_min":' + String(Float64(lr.cluster_radius_min))
            out += ',"cluster_radius_max":' + String(Float64(lr.cluster_radius_max))
            out += ',"require_parent_shade":' + ("true" if lr.require_parent_shade else "false")
            out += ',"exclusion_radius":' + String(Float64(lr.exclusion_radius))
            out += ',"canopy_radius":' + String(Float64(lr.canopy_radius))
            out += ',"blocks_other_layers":' + ("true" if lr.blocks_other_layers else "false")
            out += ',"min_altitude":' + String(Float64(lr.min_altitude))
            out += ',"max_altitude":' + String(Float64(lr.max_altitude))
            out += ',"min_slope_deg":' + String(Float64(lr.min_slope_deg))
            out += ',"max_slope_deg":' + String(Float64(lr.max_slope_deg))
            out += ',"use_aspect_mask":' + ("true" if lr.use_aspect_mask else "false")
            out += ',"preferred_aspect_deg":' + String(Float64(lr.preferred_aspect_deg))
            out += ',"aspect_tolerance_deg":' + String(Float64(lr.aspect_tolerance_deg))
            out += ',"moisture_min":' + String(Float64(lr.moisture_min))
            out += ',"moisture_max":' + String(Float64(lr.moisture_max))
            out += ',"noise_scale":' + String(Float64(lr.noise_scale))
            out += ',"noise_octaves":' + String(lr.noise_octaves)
            out += ',"noise_seed_offset":' + String(lr.noise_seed_offset)
            out += ',"min_curvature":' + String(Float64(lr.min_curvature))
            out += ',"max_curvature":' + String(Float64(lr.max_curvature))
            out += ',"align_normal":' + ("true" if lr.align_normal else "false")
            out += ',"normal_align_strength":' + String(Float64(lr.normal_align_strength))
            out += ',"yaw_jitter_deg":' + String(Float64(lr.yaw_jitter_deg))
            out += ',"tilt_max_deg":' + String(Float64(lr.tilt_max_deg))
            out += ',"scale_min":' + String(Float64(lr.scale_min))
            out += ',"scale_max":' + String(Float64(lr.scale_max))
            out += ',"vertical_scale_jitter":' + String(Float64(lr.vertical_scale_jitter))
            out += ',"tint_min":' + _v3j(lr.tint_min)
            out += ',"tint_max":' + _v3j(lr.tint_max) + "}"

        # Serialize WfcTileSet
        out += '],"wfc_tileset":['
        for i in range(len(self.wfc_tileset.tiles)):
            if i > 0:
                out += ","
            ref td = self.wfc_tileset.tiles[i]
            out += '{"tile_id":' + String(td.tile_id)
            out += ',"name":' + _escape_json_str(td.name)
            out += ',"sockets":['
            for f in range(6):
                if f > 0:
                    out += ","
                out += String(td.sockets[f])
            out += '],"weight":' + String(Float64(td.weight))
            out += ',"walkable":' + ("true" if td.walkable else "false")
            out += ',"requires_support":' + ("true" if td.requires_support else "false")
            out += ',"rot_y_steps":' + String(td.rot_y_steps)
            out += ',"role":' + String(td.role) + "}"
        out += "]}"
        return out

    @staticmethod
    def from_json(json_text: String) raises -> Self:
        def _read_v3(d: JsonDocument, n: Int, fb: Vec3 = Vec3()) -> Vec3:
            if n < 0 or d.array_size(n) < 3:
                return fb
            return Vec3(
                Float32(d.number(d.at(n, 0), Float64(fb.x))),
                Float32(d.number(d.at(n, 1), Float64(fb.y))),
                Float32(d.number(d.at(n, 2), Float64(fb.z))),
            )

        var raw = List[UInt8](capacity=json_text.byte_length())
        for b in json_text.as_bytes():
            raw.append(b)
        var doc = parse_json(raw)
        if not doc.valid:
            raise Error("Invalid WorldRecipeGraph JSON")
        var g = Self()
        g.extra_content_salt = doc.u64(doc.object_get(doc.root, "extra_content_salt"), UInt64(0))

        var nodes_arr = doc.object_get(doc.root, "nodes")
        var n_nodes = doc.array_size(nodes_arr)
        for i in range(n_nodes):
            var n_obj = doc.at(nodes_arr, i)
            var nid = doc.integer(doc.object_get(n_obj, "id"), i)
            var name = doc.text(doc.object_get(n_obj, "name"), "node_" + String(i))
            var op_kind = doc.integer(doc.object_get(n_obj, "op_kind"), 0)
            var ver = doc.integer(doc.object_get(n_obj, "version"), 1)
            var seed = doc.integer(doc.object_get(n_obj, "seed"), 1337)
            var enabled = doc.boolean(doc.object_get(n_obj, "enabled"), True)
            var nd = WorldRecipeNode(nid, name, op_kind, seed, ver)
            nd.enabled = enabled
            var inp_arr = doc.object_get(n_obj, "inputs")
            for k in range(doc.array_size(inp_arr)):
                nd.inputs.append(doc.integer(doc.at(inp_arr, k), -1))
            var p_arr = doc.object_get(n_obj, "params")
            for k in range(doc.array_size(p_arr)):
                var po = doc.at(p_arr, k)
                var pname = doc.text(doc.object_get(po, "name"), "")
                var pval = Float32(doc.number(doc.object_get(po, "value"), 0.0))
                var pmin = Float32(doc.number(doc.object_get(po, "min"), -1.0e6))
                var pmax = Float32(doc.number(doc.object_get(po, "max"), 1.0e6))
                var pstep = Float32(doc.number(doc.object_get(po, "step"), 0.0))
                if pname.byte_length() > 0:
                    nd.params.append(RecipeParam.make(pname, pval, pmin, pmax, pstep))
            # Restore typed RecipeNodePayload when present
            var pl_obj = doc.object_get(n_obj, "payload")
            if pl_obj >= 0:
                nd.payload.has_brush_level = doc.boolean(doc.object_get(pl_obj, "has_brush_level"), False)
                nd.payload.biome_name = doc.text(doc.object_get(pl_obj, "biome_name"), "temperate")
                nd.payload.strata_volcanic = doc.boolean(doc.object_get(pl_obj, "strata_volcanic"), False)
                nd.payload.urban_include_interiors = doc.boolean(doc.object_get(pl_obj, "urban_include_interiors"), True)
                nd.payload.city_program_json = doc.text(doc.object_get(pl_obj, "city_program_json"), "")
                nd.payload.has_layout = doc.boolean(doc.object_get(pl_obj, "has_layout"), False)
                var bl_obj = doc.object_get(pl_obj, "brush_level")
                if nd.payload.has_brush_level and bl_obj >= 0:
                    var bl = BrushLevel(doc.text(doc.object_get(bl_obj, "name"), "node_brush"))
                    var br_arr = doc.object_get(bl_obj, "brushes")
                    for bi in range(doc.array_size(br_arr)):
                        var bro = doc.at(br_arr, bi)
                        var bs = BrushSolid(
                            brush_id=doc.integer(doc.object_get(bro, "brush_id"), bi),
                            entity_class=doc.text(doc.object_get(bro, "entity_class"), "worldspawn"),
                            color=UInt32(doc.integer(doc.object_get(bro, "color"), Int(0xFFD2CCC0))),
                            is_solid=doc.boolean(doc.object_get(bro, "is_solid"), True),
                        )
                        var bp_arr = doc.object_get(bro, "planes")
                        for pi in range(doc.array_size(bp_arr)):
                            var bpo = doc.at(bp_arr, pi)
                            var bn = _read_v3(doc, doc.object_get(bpo, "normal"), Vec3(0.0, 1.0, 0.0))
                            var bd = Float32(doc.number(doc.object_get(bpo, "dist"), 0.0))
                            var bm = doc.text(doc.object_get(bpo, "material"), "stone")
                            var u_ax = _read_v3(doc, doc.object_get(bpo, "u_axis"), Vec3())
                            var u_off = Float32(doc.number(doc.object_get(bpo, "u_offset"), 0.0))
                            var v_ax = _read_v3(doc, doc.object_get(bpo, "v_axis"), Vec3())
                            var v_off = Float32(doc.number(doc.object_get(bpo, "v_offset"), 0.0))
                            var uv_rot = Float32(doc.number(doc.object_get(bpo, "uv_rot_deg"), 0.0))
                            var u_sc = Float32(doc.number(doc.object_get(bpo, "u_scale"), 1.0))
                            var v_sc = Float32(doc.number(doc.object_get(bpo, "v_scale"), 1.0))
                            var has_uv = doc.boolean(doc.object_get(bpo, "has_explicit_uv"), False)
                            var fcol = UInt32(doc.integer(doc.object_get(bpo, "face_color"), 0))
                            bs.planes.append(
                                BrushPlane(bn, bd, bm, u_ax, u_off, v_ax, v_off, uv_rot, u_sc, v_sc, has_uv, fcol)
                            )
                        bl.brushes.append(bs^)
                    var ent_arr = doc.object_get(bl_obj, "entities")
                    if ent_arr >= 0:
                        for ei in range(doc.array_size(ent_arr)):
                            var eo = doc.at(ent_arr, ei)
                            var ek = doc.text(doc.object_get(eo, "kind"), "info_player_start")
                            var en = doc.text(doc.object_get(eo, "name"), ek)
                            var ep = _read_v3(doc, doc.object_get(eo, "pos"))
                            var ey = Float32(doc.number(doc.object_get(eo, "yaw_deg"), 0.0))
                            bl.entities.append(LevelEntity(ek, ep, en, ey))
                    nd.payload.brush_level = bl^
                var lp_arr = doc.object_get(pl_obj, "layout_proxies")
                if nd.payload.has_layout and lp_arr >= 0:
                    for lpi in range(doc.array_size(lp_arr)):
                        var lpo = doc.at(lp_arr, lpi)
                        var q_rot = Quat.identity()
                        var rot_a = doc.object_get(lpo, "rot")
                        if rot_a >= 0 and doc.array_size(rot_a) >= 4:
                            q_rot = Quat(
                                Float32(doc.number(doc.at(rot_a, 0), 0.0)),
                                Float32(doc.number(doc.at(rot_a, 1), 0.0)),
                                Float32(doc.number(doc.at(rot_a, 2), 0.0)),
                                Float32(doc.number(doc.at(rot_a, 3), 1.0)),
                            )
                        nd.payload.layout_proxies.append(
                            LayoutEntityProxy(
                                entity_id=doc.integer(doc.object_get(lpo, "entity_id"), lpi),
                                name=doc.text(doc.object_get(lpo, "name"), ""),
                                position=_read_v3(doc, doc.object_get(lpo, "pos")),
                                rotation=q_rot,
                                scale=_read_v3(doc, doc.object_get(lpo, "scale"), Vec3(1.0, 1.0, 1.0)),
                                local_half_extents=_read_v3(doc, doc.object_get(lpo, "half_extents"), Vec3(0.5, 0.5, 0.5)),
                                mass=Float32(doc.number(doc.object_get(lpo, "mass"), 0.0)),
                                movable=doc.boolean(doc.object_get(lpo, "movable"), False),
                            )
                        )
                var lc_arr = doc.object_get(pl_obj, "layout_constraints")
                if nd.payload.has_layout and lc_arr >= 0:
                    for lci in range(doc.array_size(lc_arr)):
                        var lco = doc.at(lc_arr, lci)
                        var lc = LayoutConstraint(doc.integer(doc.object_get(lco, "kind"), 0))
                        lc.subject_entity_id = doc.integer(doc.object_get(lco, "subject"), -1)
                        lc.target_entity_id = doc.integer(doc.object_get(lco, "target"), -1)
                        lc.target_pos = _read_v3(doc, doc.object_get(lco, "target_pos"))
                        lc.has_target_pos = doc.boolean(doc.object_get(lco, "has_target_pos"), False)
                        lc.start_pos = _read_v3(doc, doc.object_get(lco, "start_pos"))
                        lc.goal_pos = _read_v3(doc, doc.object_get(lco, "goal_pos"))
                        lc.min_m = Float32(doc.number(doc.object_get(lco, "min_m"), 0.0))
                        lc.max_m = Float32(doc.number(doc.object_get(lco, "max_m"), 100.0))
                        lc.margin_m = Float32(doc.number(doc.object_get(lco, "margin_m"), 0.0))
                        lc.width_m = Float32(doc.number(doc.object_get(lco, "width_m"), 1.2))
                        lc.align_normal = doc.boolean(doc.object_get(lco, "align_normal"), False)
                        lc.want_visible = doc.boolean(doc.object_get(lco, "want_visible"), True)
                        lc.yaw_only = doc.boolean(doc.object_get(lco, "yaw_only"), True)
                        lc.face = doc.integer(doc.object_get(lco, "face"), 0)
                        nd.payload.layout_constraints.append(lc^)
                var la_obj = doc.object_get(pl_obj, "layout_arrangement")
                if nd.payload.has_layout and la_obj >= 0:
                    var la = LayoutArrangement(doc.integer(doc.object_get(la_obj, "kind"), 0))
                    la.target_entity_id = doc.integer(doc.object_get(la_obj, "target_entity_id"), -1)
                    la.center = _read_v3(doc, doc.object_get(la_obj, "center"))
                    la.has_center = doc.boolean(doc.object_get(la_obj, "has_center"), False)
                    la.radius_m = Float32(doc.number(doc.object_get(la_obj, "radius_m"), 3.0))
                    la.start_angle_deg = Float32(doc.number(doc.object_get(la_obj, "start_angle_deg"), 0.0))
                    la.face_inward = doc.boolean(doc.object_get(la_obj, "face_inward"), True)
                    la.cols = doc.integer(doc.object_get(la_obj, "cols"), 0)
                    la.rows = doc.integer(doc.object_get(la_obj, "rows"), 0)
                    la.spacing_x = Float32(doc.number(doc.object_get(la_obj, "spacing_x"), 2.0))
                    la.spacing_z = Float32(doc.number(doc.object_get(la_obj, "spacing_z"), 2.0))
                    la.margin_m = Float32(doc.number(doc.object_get(la_obj, "margin_m"), 0.0))
                    var wp_arr = doc.object_get(la_obj, "waypoints")
                    if wp_arr >= 0:
                        for wi in range(doc.array_size(wp_arr)):
                            la.waypoints.append(_read_v3(doc, doc.at(wp_arr, wi)))
                    la.align_tangent = doc.boolean(doc.object_get(la_obj, "align_tangent"), True)
                    la.min_dist = Float32(doc.number(doc.object_get(la_obj, "min_dist"), 1.0))
                    la.align_normal = doc.boolean(doc.object_get(la_obj, "align_normal"), False)
                    la.scale_min = Float32(doc.number(doc.object_get(la_obj, "scale_min"), 1.0))
                    la.scale_max = Float32(doc.number(doc.object_get(la_obj, "scale_max"), 1.0))
                    la.yaw_jitter = Float32(doc.number(doc.object_get(la_obj, "yaw_jitter"), 0.0))
                    nd.payload.layout_arrangement = la^
            g.nodes.append(nd^)

        # Restore SplineNetworkGraph
        var sp_arr = doc.object_get(doc.root, "splines")
        if sp_arr >= 0:
            g.splines.splines.clear()
            for i in range(doc.array_size(sp_arr)):
                var so = doc.at(sp_arr, i)
                var cps = List[Vec3]()
                var cp_arr = doc.object_get(so, "control_points")
                for k in range(doc.array_size(cp_arr)):
                    cps.append(_read_v3(doc, doc.at(cp_arr, k)))
                g.splines.splines.append(
                    TerrainSpline(
                        id=doc.integer(doc.object_get(so, "id"), i),
                        kind=doc.integer(doc.object_get(so, "kind"), 0),
                        control_points=cps^,
                        half_width=Float32(doc.number(doc.object_get(so, "half_width"), 2.5)),
                        shoulder_width=Float32(doc.number(doc.object_get(so, "shoulder_width"), 2.0)),
                        carve_depth=Float32(doc.number(doc.object_get(so, "carve_depth"), 0.0)),
                        bank_angle_rad=Float32(doc.number(doc.object_get(so, "bank_angle_rad"), 0.0)),
                        bridge_clearance=Float32(doc.number(doc.object_get(so, "bridge_clearance"), 1.4)),
                        subdivisions=doc.integer(doc.object_get(so, "subdivisions"), 10),
                    )
                )

        # Restore SdfGraph
        var sdf_obj = doc.object_get(doc.root, "sdf_graph")
        if sdf_obj >= 0:
            g.sdf_graph = SdfGraph()
            g.sdf_graph.root = doc.integer(doc.object_get(sdf_obj, "root"), -1)
            var sn_arr = doc.object_get(sdf_obj, "nodes")
            for i in range(doc.array_size(sn_arr)):
                var sno = doc.at(sn_arr, i)
                var rq = Quat.identity()
                var qn = doc.object_get(sno, "rot_inv")
                if qn >= 0 and doc.array_size(qn) >= 4:
                    rq = Quat(
                        Float32(doc.number(doc.at(qn, 0), 0.0)),
                        Float32(doc.number(doc.at(qn, 1), 0.0)),
                        Float32(doc.number(doc.at(qn, 2), 0.0)),
                        Float32(doc.number(doc.at(qn, 3), 1.0)),
                    )
                g.sdf_graph.nodes.append(
                    SdfNode(
                        kind=doc.integer(doc.object_get(sno, "kind"), 0),
                        child_a=doc.integer(doc.object_get(sno, "child_a"), -1),
                        child_b=doc.integer(doc.object_get(sno, "child_b"), -1),
                        p0=_read_v3(doc, doc.object_get(sno, "p0")),
                        p1=_read_v3(doc, doc.object_get(sno, "p1")),
                        rot_inv=rq,
                        s0=Float32(doc.number(doc.object_get(sno, "s0"), 0.0)),
                        s1=Float32(doc.number(doc.object_get(sno, "s1"), 0.0)),
                        s2=Float32(doc.number(doc.object_get(sno, "s2"), 0.0)),
                        i0=doc.integer(doc.object_get(sno, "i0"), 0),
                        i1=doc.integer(doc.object_get(sno, "i1"), 0),
                        material_id=doc.integer(doc.object_get(sno, "material_id"), 0),
                        color=_read_v3(doc, doc.object_get(sno, "color"), Vec3(0.7, 0.7, 0.7)),
                    )
                )

        # Restore BiomeLayerRule list
        var bl_arr = doc.object_get(doc.root, "biome_layers")
        if bl_arr >= 0:
            g.biome_layers.clear()
            for i in range(doc.array_size(bl_arr)):
                var bo = doc.at(bl_arr, i)
                var lr = BiomeLayerRule.make(
                    doc.text(doc.object_get(bo, "name"), "layer_" + String(i)),
                    doc.integer(doc.object_get(bo, "species_id"), i),
                    doc.integer(doc.object_get(bo, "target_count"), 32),
                    Float32(doc.number(doc.object_get(bo, "exclusion_radius"), 1.0)),
                )
                lr.parent_layer_id = doc.integer(doc.object_get(bo, "parent_layer_id"), -1)
                lr.children_per_parent_min = doc.integer(doc.object_get(bo, "children_per_parent_min"), 2)
                lr.children_per_parent_max = doc.integer(doc.object_get(bo, "children_per_parent_max"), 5)
                lr.cluster_radius_min = Float32(doc.number(doc.object_get(bo, "cluster_radius_min"), 0.5))
                lr.cluster_radius_max = Float32(doc.number(doc.object_get(bo, "cluster_radius_max"), 3.0))
                lr.require_parent_shade = doc.boolean(doc.object_get(bo, "require_parent_shade"), False)
                lr.canopy_radius = Float32(doc.number(doc.object_get(bo, "canopy_radius"), 0.0))
                lr.blocks_other_layers = doc.boolean(doc.object_get(bo, "blocks_other_layers"), False)
                lr.min_altitude = Float32(doc.number(doc.object_get(bo, "min_altitude"), -1e6))
                lr.max_altitude = Float32(doc.number(doc.object_get(bo, "max_altitude"), 1e6))
                lr.min_slope_deg = Float32(doc.number(doc.object_get(bo, "min_slope_deg"), 0.0))
                lr.max_slope_deg = Float32(doc.number(doc.object_get(bo, "max_slope_deg"), 45.0))
                lr.use_aspect_mask = doc.boolean(doc.object_get(bo, "use_aspect_mask"), False)
                lr.preferred_aspect_deg = Float32(doc.number(doc.object_get(bo, "preferred_aspect_deg"), 0.0))
                lr.aspect_tolerance_deg = Float32(doc.number(doc.object_get(bo, "aspect_tolerance_deg"), 180.0))
                lr.moisture_min = Float32(doc.number(doc.object_get(bo, "moisture_min"), 0.0))
                lr.moisture_max = Float32(doc.number(doc.object_get(bo, "moisture_max"), 1.0))
                lr.noise_scale = Float32(doc.number(doc.object_get(bo, "noise_scale"), 0.1))
                lr.noise_octaves = doc.integer(doc.object_get(bo, "noise_octaves"), 3)
                lr.noise_seed_offset = doc.integer(doc.object_get(bo, "noise_seed_offset"), 0)
                lr.min_curvature = Float32(doc.number(doc.object_get(bo, "min_curvature"), -100.0))
                lr.max_curvature = Float32(doc.number(doc.object_get(bo, "max_curvature"), 100.0))
                lr.align_normal = doc.boolean(doc.object_get(bo, "align_normal"), False)
                lr.normal_align_strength = Float32(doc.number(doc.object_get(bo, "normal_align_strength"), 0.0))
                lr.yaw_jitter_deg = Float32(doc.number(doc.object_get(bo, "yaw_jitter_deg"), 360.0))
                lr.tilt_max_deg = Float32(doc.number(doc.object_get(bo, "tilt_max_deg"), 4.0))
                lr.scale_min = Float32(doc.number(doc.object_get(bo, "scale_min"), 0.85))
                lr.scale_max = Float32(doc.number(doc.object_get(bo, "scale_max"), 1.15))
                lr.vertical_scale_jitter = Float32(doc.number(doc.object_get(bo, "vertical_scale_jitter"), 0.0))
                lr.tint_min = _read_v3(doc, doc.object_get(bo, "tint_min"), Vec3(0.9, 0.9, 0.9))
                lr.tint_max = _read_v3(doc, doc.object_get(bo, "tint_max"), Vec3(1.1, 1.1, 1.1))
                g.biome_layers.append(lr^)

        # Restore WfcTileSet
        var wt_arr = doc.object_get(doc.root, "wfc_tileset")
        if wt_arr >= 0 and doc.array_size(wt_arr) > 0:
            var ts = WfcTileSet()
            for i in range(doc.array_size(wt_arr)):
                var to = doc.at(wt_arr, i)
                var sk = doc.object_get(to, "sockets")
                var s0 = doc.integer(doc.at(sk, 0), 0) if doc.array_size(sk) >= 6 else 0
                var s1 = doc.integer(doc.at(sk, 1), 0) if doc.array_size(sk) >= 6 else 0
                var s2 = doc.integer(doc.at(sk, 2), 0) if doc.array_size(sk) >= 6 else 0
                var s3 = doc.integer(doc.at(sk, 3), 0) if doc.array_size(sk) >= 6 else 0
                var s4 = doc.integer(doc.at(sk, 4), 0) if doc.array_size(sk) >= 6 else 0
                var s5 = doc.integer(doc.at(sk, 5), 0) if doc.array_size(sk) >= 6 else 0
                ts.add_tile(
                    WfcTileDef.make(
                        doc.integer(doc.object_get(to, "tile_id"), i),
                        doc.text(doc.object_get(to, "name"), "tile_" + String(i)),
                        s0, s1, s2, s3, s4, s5,
                        Float32(doc.number(doc.object_get(to, "weight"), 1.0)),
                        doc.boolean(doc.object_get(to, "walkable"), False),
                        doc.boolean(doc.object_get(to, "requires_support"), False),
                        doc.integer(doc.object_get(to, "rot_y_steps"), 0),
                        doc.integer(doc.object_get(to, "role"), 0),
                    ),
                    expand_rotations=False,
                )
            ts.rebuild_compatibility()
            g.wfc_tileset = ts^

        g.cache.ensure_capacity(len(g.nodes))
        return g^

    def write_bin(self, mut out: BlobWriter):
        out.begin(RECIPE_BLOB_TAG, RECIPE_BLOB_VERSION_V4)
        out.integer(len(self.nodes))
        for i in range(len(self.nodes)):
            ref nd = self.nodes[i]
            out.integer(nd.id)
            out.text(nd.name)
            out.integer(nd.op_kind)
            out.integer(nd.version)
            out.integer(nd.seed)
            out.boolean(nd.enabled)
            out.integer(len(nd.inputs))
            for k in range(len(nd.inputs)):
                out.integer(nd.inputs[k])
            out.integer(len(nd.params))
            for k in range(len(nd.params)):
                ref p = nd.params[k]
                out.text(p.name)
                out.f32(p.value)
                out.f32(p.min_val)
                out.f32(p.max_val)
                out.f32(p.step)
            # Per-node RecipeNodePayload (v2/v3)
            ref pl = nd.payload
            out.boolean(pl.has_brush_level)
            out.text(pl.biome_name)
            out.boolean(pl.strata_volcanic)
            out.boolean(pl.urban_include_interiors)
            out.boolean(pl.has_layout)
            out.text(pl.city_program_json)
            if pl.has_brush_level:
                out.text(pl.brush_level.name)
                out.integer(len(pl.brush_level.brushes))
                for bi in range(len(pl.brush_level.brushes)):
                    ref br = pl.brush_level.brushes[bi]
                    out.integer(br.brush_id)
                    out.text(br.entity_class)
                    out.u32(br.color)
                    out.boolean(br.is_solid)
                    out.integer(len(br.planes))
                    for pi in range(len(br.planes)):
                        ref bpl = br.planes[pi]
                        out.vec3(bpl.normal)
                        out.f32(bpl.dist)
                        out.text(bpl.material)
                        out.vec3(bpl.u_axis)
                        out.f32(bpl.u_offset)
                        out.vec3(bpl.v_axis)
                        out.f32(bpl.v_offset)
                        out.f32(bpl.uv_rot_deg)
                        out.f32(bpl.u_scale)
                        out.f32(bpl.v_scale)
                        out.boolean(bpl.has_explicit_uv)
                        out.u32(bpl.face_color)
                out.integer(len(pl.brush_level.entities))
                for ei in range(len(pl.brush_level.entities)):
                    ref ent = pl.brush_level.entities[ei]
                    out.text(ent.kind)
                    out.text(ent.name)
                    out.vec3(ent.pos)
                    out.f32(ent.yaw_deg)
            if pl.has_layout:
                out.integer(len(pl.layout_proxies))
                for lpi in range(len(pl.layout_proxies)):
                    ref lp = pl.layout_proxies[lpi]
                    out.integer(lp.entity_id)
                    out.text(lp.name)
                    out.vec3(lp.position)
                    out.vec3(lp.local_half_extents)
                    out.vec3(lp.scale)
                    out.boolean(lp.movable)
                    out.f32(lp.rotation.x); out.f32(lp.rotation.y); out.f32(lp.rotation.z); out.f32(lp.rotation.w)
                    out.f32(lp.mass)
                out.integer(len(pl.layout_constraints))
                for lci in range(len(pl.layout_constraints)):
                    ref lc = pl.layout_constraints[lci]
                    out.integer(lc.kind)
                    out.integer(lc.subject_entity_id)
                    out.integer(lc.target_entity_id)
                    out.vec3(lc.target_pos)
                    out.boolean(lc.has_target_pos)
                    out.f32(lc.min_m)
                    out.f32(lc.max_m)
                    out.f32(lc.margin_m)
                    out.integer(lc.face)
                    out.vec3(lc.start_pos)
                    out.vec3(lc.goal_pos)
                    out.f32(lc.width_m)
                    out.boolean(lc.align_normal)
                    out.boolean(lc.want_visible)
                    out.boolean(lc.yaw_only)
                ref la = pl.layout_arrangement
                out.integer(la.kind)
                out.integer(la.target_entity_id)
                out.vec3(la.center)
                out.boolean(la.has_center)
                out.f32(la.radius_m)
                out.f32(la.start_angle_deg)
                out.boolean(la.face_inward)
                out.integer(la.cols)
                out.integer(la.rows)
                out.f32(la.spacing_x)
                out.f32(la.spacing_z)
                out.f32(la.margin_m)
                out.integer(len(la.waypoints))
                for wi in range(len(la.waypoints)):
                    out.vec3(la.waypoints[wi])
                out.boolean(la.align_tangent)
                out.f32(la.min_dist)
                out.boolean(la.align_normal)
                out.f32(la.scale_min)
                out.f32(la.scale_max)
                out.f32(la.yaw_jitter)

        # Lossless binary tail: salt, splines, sdf_graph, biome_layers, wfc_tileset
        out.u64(self.extra_content_salt)
        out.integer(len(self.splines.splines))
        for i in range(len(self.splines.splines)):
            ref sp = self.splines.splines[i]
            out.integer(sp.id)
            out.integer(sp.kind)
            out.f32(sp.half_width)
            out.f32(sp.shoulder_width)
            out.f32(sp.carve_depth)
            out.f32(sp.bank_angle_rad)
            out.f32(sp.bridge_clearance)
            out.integer(sp.subdivisions)
            out.integer(len(sp.control_points))
            for k in range(len(sp.control_points)):
                out.vec3(sp.control_points[k])

        out.integer(self.sdf_graph.root)
        out.integer(len(self.sdf_graph.nodes))
        for i in range(len(self.sdf_graph.nodes)):
            ref sn = self.sdf_graph.nodes[i]
            out.integer(sn.kind)
            out.integer(sn.child_a)
            out.integer(sn.child_b)
            out.vec3(sn.p0)
            out.vec3(sn.p1)
            out.f32(sn.rot_inv.x); out.f32(sn.rot_inv.y); out.f32(sn.rot_inv.z); out.f32(sn.rot_inv.w)
            out.f32(sn.s0); out.f32(sn.s1); out.f32(sn.s2)
            out.integer(sn.i0); out.integer(sn.i1); out.integer(sn.material_id)
            out.vec3(sn.color)

        out.integer(len(self.biome_layers))
        for i in range(len(self.biome_layers)):
            ref lr = self.biome_layers[i]
            out.text(lr.name)
            out.integer(lr.species_id)
            out.integer(lr.target_count)
            out.integer(lr.parent_layer_id)
            out.integer(lr.children_per_parent_min)
            out.integer(lr.children_per_parent_max)
            out.f32(lr.cluster_radius_min)
            out.f32(lr.cluster_radius_max)
            out.boolean(lr.require_parent_shade)
            out.f32(lr.exclusion_radius)
            out.f32(lr.canopy_radius)
            out.boolean(lr.blocks_other_layers)
            out.f32(lr.min_altitude)
            out.f32(lr.max_altitude)
            out.f32(lr.min_slope_deg)
            out.f32(lr.max_slope_deg)
            out.boolean(lr.use_aspect_mask)
            out.f32(lr.preferred_aspect_deg)
            out.f32(lr.aspect_tolerance_deg)
            out.f32(lr.moisture_min)
            out.f32(lr.moisture_max)
            out.f32(lr.noise_scale)
            out.integer(lr.noise_octaves)
            out.integer(lr.noise_seed_offset)
            out.f32(lr.min_curvature)
            out.f32(lr.max_curvature)
            out.boolean(lr.align_normal)
            out.f32(lr.normal_align_strength)
            out.f32(lr.yaw_jitter_deg)
            out.f32(lr.tilt_max_deg)
            out.f32(lr.scale_min)
            out.f32(lr.scale_max)
            out.f32(lr.vertical_scale_jitter)
            out.vec3(lr.tint_min)
            out.vec3(lr.tint_max)

        out.integer(len(self.wfc_tileset.tiles))
        for i in range(len(self.wfc_tileset.tiles)):
            ref td = self.wfc_tileset.tiles[i]
            out.integer(td.tile_id)
            out.text(td.name)
            for f in range(6):
                out.integer(td.sockets[f])
            out.f32(td.weight)
            out.boolean(td.walkable)
            out.boolean(td.requires_support)
            out.integer(td.rot_y_steps)
            out.integer(td.role)
        out.end()

    @staticmethod
    def read_bin(mut reader: BlobReader) raises -> Self:
        var blob_ver = reader.enter(RECIPE_BLOB_TAG, RECIPE_BLOB_VERSION_V4)
        var g = Self()
        var n_nodes = reader.integer()
        for _ in range(max(0, n_nodes)):
            var nid = reader.integer()
            var name = reader.text()
            var op_kind = reader.integer()
            var ver = reader.integer()
            var seed = reader.integer()
            var enabled = reader.boolean()
            var nd = WorldRecipeNode(nid, name, op_kind, seed, ver)
            nd.enabled = enabled
            var n_in = reader.integer()
            for _ in range(max(0, n_in)):
                nd.inputs.append(reader.integer())
            var n_p = reader.integer()
            for _ in range(max(0, n_p)):
                var pname = reader.text()
                var pv = reader.f32()
                var pmin = reader.f32()
                var pmax = reader.f32()
                var pstep = reader.f32()
                nd.params.append(RecipeParam.make(pname, pv, pmin, pmax, pstep))
            if blob_ver >= RECIPE_BLOB_VERSION_V2:
                nd.payload.has_brush_level = reader.boolean()
                nd.payload.biome_name = reader.text()
                nd.payload.strata_volcanic = reader.boolean()
                nd.payload.urban_include_interiors = reader.boolean()
                nd.payload.has_layout = reader.boolean()
                if blob_ver >= RECIPE_BLOB_VERSION_V3:
                    nd.payload.city_program_json = reader.text()
                if nd.payload.has_brush_level:
                    var bl = BrushLevel(reader.text())
                    var n_br = reader.integer()
                    for _ in range(max(0, n_br)):
                        var bid = reader.integer()
                        var ecls = reader.text()
                        var bcol = reader.u32()
                        var bsol = reader.boolean()
                        var bs = BrushSolid(bid, ecls, bcol, bsol)
                        var n_pl = reader.integer()
                        for _ in range(max(0, n_pl)):
                            var bn = reader.vec3()
                            var bd = reader.f32()
                            var bm = reader.text()
                            if blob_ver >= RECIPE_BLOB_VERSION_V3:
                                var u_ax = reader.vec3()
                                var u_off = reader.f32()
                                var v_ax = reader.vec3()
                                var v_off = reader.f32()
                                var uv_rot = reader.f32()
                                var u_sc = reader.f32()
                                var v_sc = reader.f32()
                                var has_uv = reader.boolean()
                                var fcol = reader.u32()
                                bs.planes.append(
                                    BrushPlane(bn, bd, bm, u_ax, u_off, v_ax, v_off, uv_rot, u_sc, v_sc, has_uv, fcol)
                                )
                            else:
                                bs.planes.append(BrushPlane(bn, bd, bm))
                        bl.brushes.append(bs^)
                    if blob_ver >= RECIPE_BLOB_VERSION_V3:
                        var n_ent = reader.integer()
                        for _ in range(max(0, n_ent)):
                            var ek = reader.text()
                            var en = reader.text()
                            var ep = reader.vec3()
                            var ey = reader.f32()
                            bl.entities.append(LevelEntity(ek, ep, en, ey))
                    nd.payload.brush_level = bl^
                if nd.payload.has_layout:
                    var n_lp = reader.integer()
                    for _ in range(max(0, n_lp)):
                        var eid = reader.integer()
                        var lname = reader.text()
                        var lpos = reader.vec3()
                        var lhe = reader.vec3()
                        var lsc = reader.vec3()
                        var lmov = reader.boolean()
                        var lrot = Quat.identity()
                        var lmass = Float32(0.0)
                        if blob_ver >= RECIPE_BLOB_VERSION_V4:
                            lrot = Quat(reader.f32(), reader.f32(), reader.f32(), reader.f32())
                            lmass = reader.f32()
                        nd.payload.layout_proxies.append(
                            LayoutEntityProxy(
                                entity_id=eid,
                                name=lname,
                                position=lpos,
                                rotation=lrot,
                                scale=lsc,
                                local_half_extents=lhe,
                                mass=lmass,
                                movable=lmov,
                            )
                        )
                    var n_lc = reader.integer()
                    for _ in range(max(0, n_lc)):
                        var lc = LayoutConstraint(reader.integer())
                        lc.subject_entity_id = reader.integer()
                        lc.target_entity_id = reader.integer()
                        lc.target_pos = reader.vec3()
                        lc.has_target_pos = reader.boolean()
                        lc.min_m = reader.f32()
                        lc.max_m = reader.f32()
                        lc.margin_m = reader.f32()
                        lc.face = reader.integer()
                        if blob_ver >= RECIPE_BLOB_VERSION_V4:
                            lc.start_pos = reader.vec3()
                            lc.goal_pos = reader.vec3()
                            lc.width_m = reader.f32()
                            lc.align_normal = reader.boolean()
                            lc.want_visible = reader.boolean()
                            lc.yaw_only = reader.boolean()
                        nd.payload.layout_constraints.append(lc^)
                    if blob_ver >= RECIPE_BLOB_VERSION_V4:
                        var la = LayoutArrangement(reader.integer())
                        la.target_entity_id = reader.integer()
                        la.center = reader.vec3()
                        la.has_center = reader.boolean()
                        la.radius_m = reader.f32()
                        la.start_angle_deg = reader.f32()
                        la.face_inward = reader.boolean()
                        la.cols = reader.integer()
                        la.rows = reader.integer()
                        la.spacing_x = reader.f32()
                        la.spacing_z = reader.f32()
                        la.margin_m = reader.f32()
                        var n_wp = reader.integer()
                        for _ in range(max(0, n_wp)):
                            la.waypoints.append(reader.vec3())
                        la.align_tangent = reader.boolean()
                        la.min_dist = reader.f32()
                        la.align_normal = reader.boolean()
                        la.scale_min = reader.f32()
                        la.scale_max = reader.f32()
                        la.yaw_jitter = reader.f32()
                        nd.payload.layout_arrangement = la^
            g.nodes.append(nd^)

        if reader.remaining() >= 16:
            g.extra_content_salt = reader.u64()
            var n_sp = reader.integer()
            g.splines.splines.clear()
            for _ in range(max(0, n_sp)):
                var sid = reader.integer()
                var sk = reader.integer()
                var hw = reader.f32()
                var sw = reader.f32()
                var cd = reader.f32()
                var ba = reader.f32()
                var bc = reader.f32()
                var sub = reader.integer()
                var ncp = reader.integer()
                var cps = List[Vec3](capacity=max(0, ncp))
                for _ in range(max(0, ncp)):
                    cps.append(reader.vec3())
                g.splines.splines.append(TerrainSpline(sid, sk, cps^, hw, sw, cd, ba, bc, sub))

            g.sdf_graph = SdfGraph()
            g.sdf_graph.root = reader.integer()
            var n_sn = reader.integer()
            for _ in range(max(0, n_sn)):
                var kind = reader.integer()
                var ca = reader.integer()
                var cb = reader.integer()
                var p0 = reader.vec3()
                var p1 = reader.vec3()
                var qx = reader.f32(); var qy = reader.f32(); var qz = reader.f32(); var qw = reader.f32()
                var s0 = reader.f32(); var s1 = reader.f32(); var s2 = reader.f32()
                var i0 = reader.integer(); var i1 = reader.integer(); var mid = reader.integer()
                var col = reader.vec3()
                g.sdf_graph.nodes.append(
                    SdfNode(kind, ca, cb, p0, p1, Quat(qx, qy, qz, qw), s0, s1, s2, i0, i1, mid, col)
                )

            var n_bl = reader.integer()
            g.biome_layers.clear()
            for _ in range(max(0, n_bl)):
                var lname = reader.text()
                var spid = reader.integer()
                var tcnt = reader.integer()
                var plid = reader.integer()
                var cmin = reader.integer()
                var cmax = reader.integer()
                var crmin = reader.f32()
                var crmax = reader.f32()
                var rps = reader.boolean()
                var erad = reader.f32()
                var crad = reader.f32()
                var bol = reader.boolean()
                var min_a = reader.f32()
                var max_a = reader.f32()
                var min_s = reader.f32()
                var max_s = reader.f32()
                var uam = reader.boolean()
                var pad = reader.f32()
                var atd = reader.f32()
                var mmin = reader.f32()
                var mmax = reader.f32()
                var nscl = reader.f32()
                var noct = reader.integer()
                var nso = reader.integer()
                var minc = reader.f32()
                var maxc = reader.f32()
                var aln = reader.boolean()
                var nas = reader.f32()
                var yj = reader.f32()
                var tm = reader.f32()
                var smin = reader.f32()
                var smax = reader.f32()
                var vsj = reader.f32()
                var tmin = reader.vec3()
                var tmax = reader.vec3()
                var lr = BiomeLayerRule.make(lname, spid, tcnt, erad)
                lr.parent_layer_id = plid
                lr.children_per_parent_min = cmin
                lr.children_per_parent_max = cmax
                lr.cluster_radius_min = crmin
                lr.cluster_radius_max = crmax
                lr.require_parent_shade = rps
                lr.canopy_radius = crad
                lr.blocks_other_layers = bol
                lr.min_altitude = min_a
                lr.max_altitude = max_a
                lr.min_slope_deg = min_s
                lr.max_slope_deg = max_s
                lr.use_aspect_mask = uam
                lr.preferred_aspect_deg = pad
                lr.aspect_tolerance_deg = atd
                lr.moisture_min = mmin
                lr.moisture_max = mmax
                lr.noise_scale = nscl
                lr.noise_octaves = noct
                lr.noise_seed_offset = nso
                lr.min_curvature = minc
                lr.max_curvature = maxc
                lr.align_normal = aln
                lr.normal_align_strength = nas
                lr.yaw_jitter_deg = yj
                lr.tilt_max_deg = tm
                lr.scale_min = smin
                lr.scale_max = smax
                lr.vertical_scale_jitter = vsj
                lr.tint_min = tmin
                lr.tint_max = tmax
                g.biome_layers.append(lr^)

            var n_wt = reader.integer()
            if n_wt > 0:
                var ts = WfcTileSet()
                for _ in range(n_wt):
                    var tid = reader.integer()
                    var tname = reader.text()
                    var s0 = reader.integer()
                    var s1 = reader.integer()
                    var s2 = reader.integer()
                    var s3 = reader.integer()
                    var s4 = reader.integer()
                    var s5 = reader.integer()
                    var wt = reader.f32()
                    var wk = reader.boolean()
                    var rs = reader.boolean()
                    var ry = reader.integer()
                    var rl = reader.integer()
                    ts.add_tile(WfcTileDef.make(tid, tname, s0, s1, s2, s3, s4, s5, wt, wk, rs, ry, rl), expand_rotations=False)
                ts.rebuild_compatibility()
                g.wfc_tileset = ts^

        reader.leave()
        g.cache.ensure_capacity(len(g.nodes))
        return g^
