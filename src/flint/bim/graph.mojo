"""Living Semantic Building Graph, Honest Provenance & Reversible Scene Authority (`flint.bim.graph`).

Clean-room 100% Pure Mojo 1.3 implementation inspired by `pascalorg/editor` (MIT):
  - **43 Semantic AECO / MEP / Scan-to-BIM Node Types**: `site`, `building`, `level`, `zone`,
    `wall`, `slab`, `ceiling`, `roof`, `roof_segment`, `dormer`, `skylight`, `column`, `beam`,
    `structural_grid`, `stair`, `stair_segment`, `elevator`, `door`, `window`, `floor_opening`,
    `cabinet`, `shelf`, `hvac_equipment`, `duct_segment`, `duct_fitting`, `duct_terminal`,
    `pipe_segment`, `pipe_fitting`, `pipe_trap`, `lineset`, `solar_panel`, `gutter`, `downspout`,
    `chimney`, `fence`, `tree`, `hedge`, `lawn`, `robot`, `scan`, `guide`, `measurement`,
    `construction_dimension`.
  - **Honest Provenance Separation**: `PROVENANCE_MEASURED`, `PROVENANCE_INFERRED`,
    `PROVENANCE_UNKNOWN`, `PROVENANCE_PROPOSED` with per-node confidence, author attribution
    (`human` / `agent` / `map_anything`), and optional scan reference ID.
  - **Unified Scene Authority (`BimSceneAuthority`)**: Every manual and MCP agent edit passes
    through the same transaction journal with full attributable `undo()` / `redo()`, spatial
    AABB queries, and durable local-first JSON serialization.
"""

from std.collections import Dict, List
from std.math import abs, cos, max, min, sin, sqrt
from flint.core.json import parse_json

# Honest provenance tiers (never silently conflate measured scans with inferred/proposed geometry)
comptime PROVENANCE_MEASURED: Int = 0
comptime PROVENANCE_INFERRED: Int = 1
comptime PROVENANCE_UNKNOWN: Int = 2
comptime PROVENANCE_PROPOSED: Int = 3

# Transaction operation codes
comptime TX_CREATE: Int = 0
comptime TX_UPDATE: Int = 1
comptime TX_DELETE: Int = 2

# 43 Semantic AECO / MEP / Scan-to-BIM node kinds
comptime NODE_SITE: Int = 0
comptime NODE_BUILDING: Int = 1
comptime NODE_LEVEL: Int = 2
comptime NODE_ZONE: Int = 3
comptime NODE_WALL: Int = 4
comptime NODE_SLAB: Int = 5
comptime NODE_CEILING: Int = 6
comptime NODE_ROOF: Int = 7
comptime NODE_ROOF_SEGMENT: Int = 8
comptime NODE_DORMER: Int = 9
comptime NODE_SKYLIGHT: Int = 10
comptime NODE_COLUMN: Int = 11
comptime NODE_BEAM: Int = 12
comptime NODE_STRUCTURAL_GRID: Int = 13
comptime NODE_STAIR: Int = 14
comptime NODE_STAIR_SEGMENT: Int = 15
comptime NODE_ELEVATOR: Int = 16
comptime NODE_DOOR: Int = 17
comptime NODE_WINDOW: Int = 18
comptime NODE_FLOOR_OPENING: Int = 19
comptime NODE_CABINET: Int = 20
comptime NODE_SHELF: Int = 21
comptime NODE_HVAC_EQUIPMENT: Int = 22
comptime NODE_DUCT_SEGMENT: Int = 23
comptime NODE_DUCT_FITTING: Int = 24
comptime NODE_DUCT_TERMINAL: Int = 25
comptime NODE_PIPE_SEGMENT: Int = 26
comptime NODE_PIPE_FITTING: Int = 27
comptime NODE_PIPE_TRAP: Int = 28
comptime NODE_LINESET: Int = 29
comptime NODE_SOLAR_PANEL: Int = 30
comptime NODE_GUTTER: Int = 31
comptime NODE_DOWNSPOUT: Int = 32
comptime NODE_CHIMNEY: Int = 33
comptime NODE_FENCE: Int = 34
comptime NODE_TREE: Int = 35
comptime NODE_HEDGE: Int = 36
comptime NODE_LAWN: Int = 37
comptime NODE_ROBOT: Int = 38
comptime NODE_SCAN: Int = 39
comptime NODE_GUIDE: Int = 40
comptime NODE_MEASUREMENT: Int = 41
comptime NODE_CONSTRUCTION_DIMENSION: Int = 42
comptime NODE_KIND_COUNT: Int = 43


def provenance_name(p: Int) -> String:
    if p == PROVENANCE_MEASURED:
        return "measured"
    if p == PROVENANCE_INFERRED:
        return "inferred"
    if p == PROVENANCE_UNKNOWN:
        return "unknown"
    return "proposed"


def provenance_from_name(s: String) -> Int:
    if s == "measured":
        return PROVENANCE_MEASURED
    if s == "inferred":
        return PROVENANCE_INFERRED
    if s == "unknown":
        return PROVENANCE_UNKNOWN
    return PROVENANCE_PROPOSED


def node_kind_name(k: Int) -> String:
    if k == NODE_SITE: return "site"
    if k == NODE_BUILDING: return "building"
    if k == NODE_LEVEL: return "level"
    if k == NODE_ZONE: return "zone"
    if k == NODE_WALL: return "wall"
    if k == NODE_SLAB: return "slab"
    if k == NODE_CEILING: return "ceiling"
    if k == NODE_ROOF: return "roof"
    if k == NODE_ROOF_SEGMENT: return "roof_segment"
    if k == NODE_DORMER: return "dormer"
    if k == NODE_SKYLIGHT: return "skylight"
    if k == NODE_COLUMN: return "column"
    if k == NODE_BEAM: return "beam"
    if k == NODE_STRUCTURAL_GRID: return "structural_grid"
    if k == NODE_STAIR: return "stair"
    if k == NODE_STAIR_SEGMENT: return "stair_segment"
    if k == NODE_ELEVATOR: return "elevator"
    if k == NODE_DOOR: return "door"
    if k == NODE_WINDOW: return "window"
    if k == NODE_FLOOR_OPENING: return "floor_opening"
    if k == NODE_CABINET: return "cabinet"
    if k == NODE_SHELF: return "shelf"
    if k == NODE_HVAC_EQUIPMENT: return "hvac_equipment"
    if k == NODE_DUCT_SEGMENT: return "duct_segment"
    if k == NODE_DUCT_FITTING: return "duct_fitting"
    if k == NODE_DUCT_TERMINAL: return "duct_terminal"
    if k == NODE_PIPE_SEGMENT: return "pipe_segment"
    if k == NODE_PIPE_FITTING: return "pipe_fitting"
    if k == NODE_PIPE_TRAP: return "pipe_trap"
    if k == NODE_LINESET: return "lineset"
    if k == NODE_SOLAR_PANEL: return "solar_panel"
    if k == NODE_GUTTER: return "gutter"
    if k == NODE_DOWNSPOUT: return "downspout"
    if k == NODE_CHIMNEY: return "chimney"
    if k == NODE_FENCE: return "fence"
    if k == NODE_TREE: return "tree"
    if k == NODE_HEDGE: return "hedge"
    if k == NODE_LAWN: return "lawn"
    if k == NODE_ROBOT: return "robot"
    if k == NODE_SCAN: return "scan"
    if k == NODE_GUIDE: return "guide"
    if k == NODE_MEASUREMENT: return "measurement"
    if k == NODE_CONSTRUCTION_DIMENSION: return "construction_dimension"
    return "unknown"


def node_kind_from_name(name: String) -> Int:
    for k in range(NODE_KIND_COUNT):
        if node_kind_name(k) == name:
            return k
    return -1


def is_mep_kind(k: Int) -> Bool:
    return (
        k == NODE_HVAC_EQUIPMENT
        or k == NODE_DUCT_SEGMENT
        or k == NODE_DUCT_FITTING
        or k == NODE_DUCT_TERMINAL
        or k == NODE_PIPE_SEGMENT
        or k == NODE_PIPE_FITTING
        or k == NODE_PIPE_TRAP
        or k == NODE_LINESET
    )


def is_structural_kind(k: Int) -> Bool:
    return (
        k == NODE_WALL
        or k == NODE_SLAB
        or k == NODE_COLUMN
        or k == NODE_BEAM
        or k == NODE_ROOF
        or k == NODE_ROOF_SEGMENT
    )


struct BimAabb(Copyable, Movable):
    var min_x: Float32
    var min_y: Float32
    var min_z: Float32
    var max_x: Float32
    var max_y: Float32
    var max_z: Float32

    def __init__(
        out self,
        min_x: Float32 = 0.0,
        min_y: Float32 = 0.0,
        min_z: Float32 = 0.0,
        max_x: Float32 = 0.0,
        max_y: Float32 = 0.0,
        max_z: Float32 = 0.0,
    ):
        self.min_x = min_x; self.min_y = min_y; self.min_z = min_z
        self.max_x = max_x; self.max_y = max_y; self.max_z = max_z

    def intersects(self, o: BimAabb, tol: Float32 = 0.005) -> Bool:
        return (
            self.min_x + tol < o.max_x and self.max_x - tol > o.min_x
            and self.min_y + tol < o.max_y and self.max_y - tol > o.min_y
            and self.min_z + tol < o.max_z and self.max_z - tol > o.min_z
        )

    def volume(self) -> Float32:
        var dx = max(self.max_x - self.min_x, Float32(0.0))
        var dy = max(self.max_y - self.min_y, Float32(0.0))
        var dz = max(self.max_z - self.min_z, Float32(0.0))
        return dx * dy * dz


struct BimNode(Copyable, Movable):
    """Semantic building graph node with geometry, provenance, and attribution."""

    var id: Int
    var kind: Int
    var name: String
    var parent_id: Int         # -1 for root site
    var host_id: Int           # Wall/slab host for openings (door/window/skylight), -1 if none
    var level_id: Int          # Associated NODE_LEVEL id, -1 if site/building

    # Metric 3D placement (Flint Y-up meters: X=east, Y=up, Z=south)
    var x: Float32
    var y: Float32
    var z: Float32
    var yaw_rad: Float32
    var size_x: Float32        # Length / width (meters)
    var size_y: Float32        # Height / thickness (meters)
    var size_z: Float32        # Thickness / depth (meters)

    # Honest provenance & audit metadata
    var provenance: Int
    var confidence: Float32    # [0, 1]
    var author: String         # "human", "agent:<name>", "map_anything"
    var scan_ref_id: Int       # Source NODE_SCAN id if inferred/measured from scan, else -1
    var scan_rmse_m: Float32   # Fit residual vs measured scan point cloud (meters)
    var material: String
    var fire_rating: String
    var tags: String           # Comma-separated domain tags
    var alive: Bool

    def __init__(
        out self,
        id: Int,
        kind: Int,
        name: String,
        parent_id: Int = -1,
        host_id: Int = -1,
        level_id: Int = -1,
        x: Float32 = 0.0,
        y: Float32 = 0.0,
        z: Float32 = 0.0,
        yaw_rad: Float32 = 0.0,
        size_x: Float32 = 1.0,
        size_y: Float32 = 1.0,
        size_z: Float32 = 1.0,
        provenance: Int = PROVENANCE_PROPOSED,
        confidence: Float32 = 1.0,
        author: String = "human",
        scan_ref_id: Int = -1,
        scan_rmse_m: Float32 = 0.0,
        material: String = "concrete",
        fire_rating: String = "",
        tags: String = "",
        alive: Bool = True,
    ):
        self.id = id
        self.kind = kind
        self.name = name
        self.parent_id = parent_id
        self.host_id = host_id
        self.level_id = level_id
        self.x = x; self.y = y; self.z = z
        self.yaw_rad = yaw_rad
        self.size_x = size_x; self.size_y = size_y; self.size_z = size_z
        self.provenance = provenance
        self.confidence = confidence
        self.author = author
        self.scan_ref_id = scan_ref_id
        self.scan_rmse_m = scan_rmse_m
        self.material = material
        self.fire_rating = fire_rating
        self.tags = tags
        self.alive = alive

    def world_aabb(self) -> BimAabb:
        """World-space axis-aligned bounding box (handles yaw rotation cleanly)."""
        var c = abs(cos(self.yaw_rad))
        var s = abs(sin(self.yaw_rad))
        var hx = Float32(0.5) * (self.size_x * c + self.size_z * s)
        var hz = Float32(0.5) * (self.size_x * s + self.size_z * c)
        return BimAabb(
            self.x - hx,
            self.y,
            self.z - hz,
            self.x + hx,
            self.y + self.size_y,
            self.z + hz,
        )

    def to_json(self) -> String:
        return (
            '{"id":' + String(self.id)
            + ',"kind":"' + node_kind_name(self.kind)
            + '","name":"' + _json_esc(self.name)
            + '","parent_id":' + String(self.parent_id)
            + ',"host_id":' + String(self.host_id)
            + ',"level_id":' + String(self.level_id)
            + ',"pos":[' + String(self.x) + ',' + String(self.y) + ',' + String(self.z) + ']'
            + ',"yaw_rad":' + String(self.yaw_rad)
            + ',"size":[' + String(self.size_x) + ',' + String(self.size_y) + ',' + String(self.size_z) + ']'
            + ',"provenance":"' + provenance_name(self.provenance)
            + '","confidence":' + String(self.confidence)
            + ',"author":"' + _json_esc(self.author)
            + '","scan_ref_id":' + String(self.scan_ref_id)
            + ',"scan_rmse_m":' + String(self.scan_rmse_m)
            + ',"material":"' + _json_esc(self.material)
            + '","tags":"' + _json_esc(self.tags) + '"}'
        )


struct ScanCloudLayer(Copyable, Movable):
    """Measured 3D point cloud backing a `NODE_SCAN` reference layer (never overwritten by semantics)."""

    var scan_node_id: Int
    var source: String              # e.g. "map_anything_max26.8"
    var points_xyz: List[Float32]   # [N * 3] metric Flint Y-up meters
    var colors_rgb: List[UInt8]     # [N * 3] sRGB
    var confidences: List[Float32]  # [N]

    def __init__(
        out self,
        scan_node_id: Int,
        source: String,
        var points_xyz: List[Float32],
        var colors_rgb: List[UInt8],
        var confidences: List[Float32],
    ):
        self.scan_node_id = scan_node_id
        self.source = source
        self.points_xyz = points_xyz^
        self.colors_rgb = colors_rgb^
        self.confidences = confidences^

    def num_points(self) -> Int:
        return len(self.points_xyz) // 3


struct BimTransaction(Copyable, Movable):
    """Attributable, reversible edit record for human & MCP agent edits."""

    var tx_id: Int
    var op: Int
    var node_id: Int
    var author: String
    var reason: String
    var before: BimNode
    var after: BimNode

    def __init__(
        out self,
        tx_id: Int,
        op: Int,
        node_id: Int,
        author: String,
        reason: String,
        var before: BimNode,
        var after: BimNode,
    ):
        self.tx_id = tx_id
        self.op = op
        self.node_id = node_id
        self.author = author
        self.reason = reason
        self.before = before^
        self.after = after^


struct BimSceneAuthority(Movable):
    """Single source of truth for the living building graph shared by UI, CLI, and MCP."""

    var project_name: String
    var nodes: List[BimNode]
    var id_to_idx: Dict[Int, Int]
    var scan_layers: List[ScanCloudLayer]
    var history: List[BimTransaction]
    var history_cursor: Int
    var next_node_id: Int
    var next_tx_id: Int

    def __init__(out self, project_name: String = "Flint Scan-to-BIM Project"):
        self.project_name = project_name
        self.nodes = List[BimNode]()
        self.id_to_idx = Dict[Int, Int]()
        self.scan_layers = List[ScanCloudLayer]()
        self.history = List[BimTransaction]()
        self.history_cursor = 0
        self.next_node_id = 1
        self.next_tx_id = 1

    def _push_tx(mut self, var tx: BimTransaction):
        # Truncate redo tail when committing a new edit after undo
        while len(self.history) > self.history_cursor:
            _ = self.history.pop()
        self.history.append(tx^)
        self.history_cursor = len(self.history)

    def create_node(
        mut self,
        kind: Int,
        name: String,
        parent_id: Int = -1,
        host_id: Int = -1,
        level_id: Int = -1,
        x: Float32 = 0.0,
        y: Float32 = 0.0,
        z: Float32 = 0.0,
        yaw_rad: Float32 = 0.0,
        size_x: Float32 = 1.0,
        size_y: Float32 = 1.0,
        size_z: Float32 = 1.0,
        provenance: Int = PROVENANCE_PROPOSED,
        confidence: Float32 = 1.0,
        author: String = "human",
        scan_ref_id: Int = -1,
        scan_rmse_m: Float32 = 0.0,
        material: String = "concrete",
        tags: String = "",
        reason: String = "create",
    ) -> Int:
        var nid = self.next_node_id
        self.next_node_id += 1
        var node = BimNode(
            id=nid,
            kind=kind,
            name=name,
            parent_id=parent_id,
            host_id=host_id,
            level_id=level_id,
            x=x, y=y, z=z,
            yaw_rad=yaw_rad,
            size_x=size_x, size_y=size_y, size_z=size_z,
            provenance=provenance,
            confidence=confidence,
            author=author,
            scan_ref_id=scan_ref_id,
            scan_rmse_m=scan_rmse_m,
            material=material,
            tags=tags,
            alive=True,
        )
        var before = node.copy()
        before.alive = False
        var idx = len(self.nodes)
        self.nodes.append(node.copy())
        self.id_to_idx[nid] = idx
        var tx_id = self.next_tx_id
        self.next_tx_id += 1
        self._push_tx(BimTransaction(tx_id, TX_CREATE, nid, author, reason, before^, node^))
        return nid

    def find_idx(self, node_id: Int) -> Int:
        var opt = self.id_to_idx.get(node_id)
        if not opt:
            return -1
        return opt.value()

    def get_node(self, node_id: Int) -> Optional[BimNode]:
        var idx = self.find_idx(node_id)
        if idx < 0 or not self.nodes[idx].alive:
            return None
        return self.nodes[idx].copy()

    def update_node(
        mut self,
        node_id: Int,
        var updated: BimNode,
        author: String = "human",
        reason: String = "update",
    ) -> Bool:
        var idx = self.find_idx(node_id)
        if idx < 0 or not self.nodes[idx].alive:
            return False
        var before = self.nodes[idx].copy()
        updated.id = node_id
        updated.alive = True
        updated.author = author
        self.nodes[idx] = updated.copy()
        var tx_id = self.next_tx_id
        self.next_tx_id += 1
        self._push_tx(BimTransaction(tx_id, TX_UPDATE, node_id, author, reason, before^, updated^))
        return True

    def delete_node(
        mut self, node_id: Int, author: String = "human", reason: String = "delete"
    ) -> Bool:
        var idx = self.find_idx(node_id)
        if idx < 0 or not self.nodes[idx].alive:
            return False
        var before = self.nodes[idx].copy()
        var after = before.copy()
        after.alive = False
        self.nodes[idx].alive = False
        var tx_id = self.next_tx_id
        self.next_tx_id += 1
        self._push_tx(BimTransaction(tx_id, TX_DELETE, node_id, author, reason, before^, after^))
        return True

    def undo(mut self) -> Bool:
        if self.history_cursor <= 0:
            return False
        self.history_cursor -= 1
        var tx = self.history[self.history_cursor].copy()
        var idx = self.find_idx(tx.node_id)
        if idx >= 0:
            self.nodes[idx] = tx.before.copy()
        return True

    def redo(mut self) -> Bool:
        if self.history_cursor >= len(self.history):
            return False
        var tx = self.history[self.history_cursor].copy()
        self.history_cursor += 1
        var idx = self.find_idx(tx.node_id)
        if idx >= 0:
            self.nodes[idx] = tx.after.copy()
        return True

    def attach_scan_cloud(mut self, var layer: ScanCloudLayer):
        self.scan_layers.append(layer^)

    def find_scan_layer_idx(self, scan_node_id: Int) -> Int:
        for i in range(len(self.scan_layers)):
            if self.scan_layers[i].scan_node_id == scan_node_id:
                return i
        return -1

    def active_node_count(self) -> Int:
        var c = 0
        for i in range(len(self.nodes)):
            if self.nodes[i].alive:
                c += 1
        return c

    def count_by_provenance(self, prov: Int) -> Int:
        var c = 0
        for i in range(len(self.nodes)):
            if self.nodes[i].alive and self.nodes[i].provenance == prov:
                c += 1
        return c

    def count_by_kind(self, kind: Int) -> Int:
        var c = 0
        for i in range(len(self.nodes)):
            if self.nodes[i].alive and self.nodes[i].kind == kind:
                c += 1
        return c

    def scene_bounds(self) -> BimAabb:
        var first = True
        var b = BimAabb()
        for i in range(len(self.nodes)):
            if not self.nodes[i].alive:
                continue
            var a = self.nodes[i].world_aabb()
            if first:
                b = a^
                first = False
            else:
                b.min_x = min(b.min_x, a.min_x)
                b.min_y = min(b.min_y, a.min_y)
                b.min_z = min(b.min_z, a.min_z)
                b.max_x = max(b.max_x, a.max_x)
                b.max_y = max(b.max_y, a.max_y)
                b.max_z = max(b.max_z, a.max_z)
        return b^

    def export_graph_json(self) -> String:
        """Serialize the complete live building graph + provenance counts + history cursor."""
        var out = String(
            '{"project":"' + _json_esc(self.project_name)
            + '","schema":"flint-bim-graph/1.0"'
            + ',"active_nodes":' + String(self.active_node_count())
            + ',"history_cursor":' + String(self.history_cursor)
            + ',"history_len":' + String(len(self.history))
            + ',"provenance":{"measured":' + String(self.count_by_provenance(PROVENANCE_MEASURED))
            + ',"inferred":' + String(self.count_by_provenance(PROVENANCE_INFERRED))
            + ',"unknown":' + String(self.count_by_provenance(PROVENANCE_UNKNOWN))
            + ',"proposed":' + String(self.count_by_provenance(PROVENANCE_PROPOSED))
            + '},"scan_layers":' + String(len(self.scan_layers))
            + ',"nodes":['
        )
        var first = True
        for i in range(len(self.nodes)):
            if not self.nodes[i].alive:
                continue
            if not first:
                out += ","
            out += self.nodes[i].to_json()
            first = False
        out += "]}"
        return out

    @staticmethod
    def import_graph_json(text: String) -> BimSceneAuthority:
        """Reload a durable local-first `BimSceneAuthority` from JSON written by `export_graph_json`."""
        var sb = text.as_bytes()
        var raw = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            raw.append(sb[i])
        var doc = parse_json(raw)
        var root = doc.root
        var proj = doc.text(doc.object_get(root, "project"), "Flint Scan-to-BIM Project") if root >= 0 else String("Flint Scan-to-BIM Project")
        var auth = BimSceneAuthority(proj)
        if root < 0:
            return auth^
        var nodes_n = doc.object_get(root, "nodes")
        if nodes_n < 0:
            return auth^
        var cnt = doc.array_size(nodes_n)
        for i in range(cnt):
            var item = doc.at(nodes_n, i)
            var nid = doc.integer(doc.object_get(item, "id"), i + 1)
            var kind = node_kind_from_name(doc.text(doc.object_get(item, "kind"), "wall"))
            if kind < 0:
                kind = NODE_WALL
            var name = doc.text(doc.object_get(item, "name"), "node")
            var parent_id = doc.integer(doc.object_get(item, "parent_id"), -1)
            var host_id = doc.integer(doc.object_get(item, "host_id"), -1)
            var level_id = doc.integer(doc.object_get(item, "level_id"), -1)
            var pos_n = doc.object_get(item, "pos")
            var x = Float32(doc.number(doc.at(pos_n, 0), 0.0)) if pos_n >= 0 else Float32(0.0)
            var y = Float32(doc.number(doc.at(pos_n, 1), 0.0)) if pos_n >= 0 else Float32(0.0)
            var z = Float32(doc.number(doc.at(pos_n, 2), 0.0)) if pos_n >= 0 else Float32(0.0)
            var yaw = Float32(doc.number(doc.object_get(item, "yaw_rad"), 0.0))
            var sz_n = doc.object_get(item, "size")
            var sx = Float32(doc.number(doc.at(sz_n, 0), 1.0)) if sz_n >= 0 else Float32(1.0)
            var sy = Float32(doc.number(doc.at(sz_n, 1), 1.0)) if sz_n >= 0 else Float32(1.0)
            var sz = Float32(doc.number(doc.at(sz_n, 2), 1.0)) if sz_n >= 0 else Float32(1.0)
            var prov = provenance_from_name(doc.text(doc.object_get(item, "provenance"), "proposed"))
            var conf = Float32(doc.number(doc.object_get(item, "confidence"), 1.0))
            var author = doc.text(doc.object_get(item, "author"), "disk")
            var scan_ref = doc.integer(doc.object_get(item, "scan_ref_id"), -1)
            var rmse = Float32(doc.number(doc.object_get(item, "scan_rmse_m"), 0.0))
            var mat = doc.text(doc.object_get(item, "material"), "concrete")
            var tags = doc.text(doc.object_get(item, "tags"), "")
            var nd = BimNode(
                id=nid, kind=kind, name=name, parent_id=parent_id, host_id=host_id, level_id=level_id,
                x=x, y=y, z=z, yaw_rad=yaw, size_x=sx, size_y=sy, size_z=sz,
                provenance=prov, confidence=conf, author=author, scan_ref_id=scan_ref,
                scan_rmse_m=rmse, material=mat, tags=tags, alive=True,
            )
            var idx = len(auth.nodes)
            auth.nodes.append(nd^)
            auth.id_to_idx[nid] = idx
            if nid >= auth.next_node_id:
                auth.next_node_id = nid + 1
        return auth^


def _json_esc(s: String) -> String:
    var out = String()
    for i in range(s.byte_length()):
        var ch = s[byte=i]
        if ch == '"':
            out += '\\"'
        elif ch == "\\":
            out += "\\\\"
        elif ch == "\n":
            out += "\\n"
        else:
            out += ch
    return out
