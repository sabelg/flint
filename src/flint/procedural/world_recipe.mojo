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
from std.collections import List
from std.math import abs, isfinite, max, min
from flint.core.math import Vec3
from flint.core.lz4 import hash_list
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.assets.model import NativeMesh
from flint.assets.json import JsonDocument, parse_json
from flint.devtools.tweaks import TweakPanel
from flint.physics.shapes_v5 import CompoundShape, HeightfieldCollider
from flint.procedural.sdf import (
    SdfDcConfig,
    SdfGraph,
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
    SplineCarveResult,
    SplineNetworkGraph,
    TerrainField,
    ThermalErosionConfig,
)
from flint.procedural.grammar_wfc import (
    WfcGrid3D,
    WfcSolveResult,
    WfcTileSet,
    build_wfc_settlement_mesh,
)

comptime RECIPE_OP_TERRAIN: Int = 0
comptime RECIPE_OP_SPLINE_CARVE: Int = 1
comptime RECIPE_OP_SDF_PROP: Int = 2
comptime RECIPE_OP_WFC_SETTLEMENT: Int = 3
comptime RECIPE_OP_BIOME_SCATTER: Int = 4
comptime RECIPE_OP_WEATHERING: Int = 5

comptime RECIPE_BLOB_TAG: UInt32 = fourcc("WRCP")
comptime RECIPE_BLOB_VERSION: Int = 1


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


struct WorldRecipeNode(Copyable, Movable):
    """Single typed operator node inside `WorldRecipeGraph`."""
    var id: Int
    var name: String
    var op_kind: Int
    var version: Int
    var seed: Int
    var enabled: Bool
    var inputs: List[Int]
    var params: List[RecipeParam]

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
    var road_mesh: NativeMesh
    var river_mesh: NativeMesh
    var bridge_mesh: NativeMesh
    var sdf_prop_mesh: NativeMesh
    var settlement_mesh: NativeMesh
    var heightfield: HeightfieldCollider
    var sdf_hulls: CompoundShape
    var scatter_result: BiomeScatterResult
    var weathering_splats: List[UInt32]
    var exclusion_zones: List[BiomeExclusionZone]
    var eval_order: List[Int]
    var nodes_recomputed: Int
    var nodes_cached: Int
    var bridge_count: Int

    def __init__(out self):
        self.terrain_mesh = NativeMesh()
        self.road_mesh = NativeMesh()
        self.river_mesh = NativeMesh()
        self.bridge_mesh = NativeMesh()
        self.sdf_prop_mesh = NativeMesh()
        self.settlement_mesh = NativeMesh()
        self.heightfield = HeightfieldCollider()
        self.sdf_hulls = CompoundShape()
        self.scatter_result = BiomeScatterResult()
        self.weathering_splats = List[UInt32]()
        self.exclusion_zones = List[BiomeExclusionZone]()
        self.eval_order = List[Int]()
        self.nodes_recomputed = 0
        self.nodes_cached = 0
        self.bridge_count = 0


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
        return hash_list(bw.data)

    def _find_upstream_op(self, node: WorldRecipeNode, target_op: Int) -> Int:
        for i in range(len(node.inputs)):
            var src = node.inputs[i]
            if src >= 0 and src < len(self.nodes) and self.nodes[src].op_kind == target_op:
                return src
        return -1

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
                out.heightfield = self.cache.entries[nid].heightfield.copy()
                out.weathering_splats = self.cache.entries[nid].splat_u24.copy()
            elif op == RECIPE_OP_SPLINE_CARVE:
                out.terrain_mesh = self.cache.entries[nid].mesh.copy()
                out.road_mesh = self.cache.entries[nid].spline_result.road_mesh.copy()
                out.river_mesh = self.cache.entries[nid].spline_result.river_water_mesh.copy()
                out.bridge_mesh = self.cache.entries[nid].spline_result.bridge_mesh.copy()
                out.bridge_count = self.cache.entries[nid].spline_result.bridge_count
                out.heightfield = self.cache.entries[nid].heightfield.copy()
                for z_i in range(len(self.cache.entries[nid].exclusion_zones)):
                    out.exclusion_zones.append(self.cache.entries[nid].exclusion_zones[z_i].copy())
            elif op == RECIPE_OP_SDF_PROP:
                out.sdf_prop_mesh = self.cache.entries[nid].mesh.copy()
                out.sdf_hulls = self.cache.entries[nid].sdf_hulls.copy()
            elif op == RECIPE_OP_WFC_SETTLEMENT:
                out.settlement_mesh = self.cache.entries[nid].mesh.copy()
                for z_i in range(len(self.cache.entries[nid].exclusion_zones)):
                    out.exclusion_zones.append(self.cache.entries[nid].exclusion_zones[z_i].copy())
            elif op == RECIPE_OP_BIOME_SCATTER:
                out.scatter_result = self.cache.entries[nid].scatter_result.copy()
            elif op == RECIPE_OP_WEATHERING:
                out.weathering_splats = self.cache.entries[nid].splat_u24.copy()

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
            var tf = TerrainField.from_procedural_noise(nx, nx, cell_size, height_scale, freq, 0.35, nd.seed)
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
            art.mesh = m^

        elif nd.op_kind == RECIPE_OP_WFC_SETTLEMENT:
            var gx = max(2, min(12, Int(nd.get_param("grid_x", 4.0))))
            var gy = max(1, min(4, Int(nd.get_param("grid_y", 2.0))))
            var gz = max(2, min(12, Int(nd.get_param("grid_z", 4.0))))
            var cs = max(Float32(2.0), nd.get_param("cell_size", 5.0))
            var wfc = WfcGrid3D(gx, gy, gz, self.wfc_tileset)
            var wres = wfc.solve(nd.seed, 256)
            art.mesh = build_wfc_settlement_mesh(wfc, wres, Vec3(), cs, 3.6)
            art.exclusion_zones = wfc.to_exclusion_zones(wres, Vec3(), cs, 3.6)
            art.wfc_result = wres^

        elif nd.op_kind == RECIPE_OP_BIOME_SCATTER:
            # Find upstream surface mesh (prefer spline-carved terrain, fallback to raw terrain)
            var surf_src = self._find_upstream_op(nd, RECIPE_OP_SPLINE_CARVE)
            if surf_src < 0:
                surf_src = self._find_upstream_op(nd, RECIPE_OP_TERRAIN)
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

        self.cache.entries[nid] = art^

    # ------------------------------------------------------------------
    # JSON (.flrecipe) & Versioned Binary Serialization
    # ------------------------------------------------------------------

    def to_json(self) -> String:
        var out = String('{"flint_recipe":1,"nodes":[')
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
            out += "]}"
        out += "]}"
        return out

    @staticmethod
    def from_json(json_text: String) raises -> Self:
        var raw = List[UInt8](capacity=json_text.byte_length())
        for b in json_text.as_bytes():
            raw.append(b)
        var doc = parse_json(raw)
        if not doc.valid:
            raise Error("Invalid WorldRecipeGraph JSON")
        var g = Self()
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
            g.nodes.append(nd^)
        g.cache.ensure_capacity(len(g.nodes))
        return g^

    def write_bin(self, mut out: BlobWriter):
        out.begin(RECIPE_BLOB_TAG, RECIPE_BLOB_VERSION)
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
        out.end()

    @staticmethod
    def read_bin(mut reader: BlobReader) raises -> Self:
        _ = reader.enter(RECIPE_BLOB_TAG, RECIPE_BLOB_VERSION)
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
            g.nodes.append(nd^)
        reader.leave()
        g.cache.ensure_capacity(len(g.nodes))
        return g^
