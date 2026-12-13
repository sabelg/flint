"""Clean-Room Parametric 2D Floorplan, Area-Balance, 3-Tier CAD Validator & 3D Greybox Engine (`flint.procedural.floorplan`).

100% Pure Mojo 1.2 (commercial-safe architectural CAD & 3D level-greyboxing pipeline):
  - Declarative `FloorplanSpec` (footprint, zones, rooms with target areas, corridors, doors).
  - Deterministic area-balance accounting (gross/net/circulation ratios, target vs. actual deltas).
  - 3-tier spatial audit (`validate_floorplan`):
      * Tier 1 (`AUDIT_TIER_AUTO_FIX`): room overlaps, footprint bounds, corridor/door clearance.
      * Tier 2 (`AUDIT_TIER_DESIGN_REV`): BFS room-connectivity check & target-area mismatches.
      * Tier 3 (`AUDIT_TIER_ADVISORY`): aspect-ratio & exterior daylight-perimeter advisories.
  - Layered ASCII `.dxf` compilation (`A-WALL`, `A-DOOR`, `A-ZONE`, `A-DIM`, `A-ANNO`) with
    automated DXF readback verification (`verify_floorplan_dxf_readback`).
  - Walkable 3D greybox mesh extrusion (`floorplan_to_3d_mesh`) + vector `.svg` & offline HTML report.
"""
from std.collections import List
from std.math import abs, max, min

from flint.assets.model import NativeMesh
from flint.procedural.dxf import DxfDocument, export_dxf, parse_dxf
from flint.procedural.shapes import box, merge


comptime AUDIT_TIER_AUTO_FIX: Int = 1
comptime AUDIT_TIER_DESIGN_REV: Int = 2
comptime AUDIT_TIER_ADVISORY: Int = 3


struct FloorplanRoom(Copyable, Movable):
    var id: String
    var name: String
    var zone: String
    var x: Float32
    var y: Float32
    var w: Float32
    var h: Float32
    var target_area_m2: Float32
    var is_circulation: Bool
    var is_entry: Bool

    def __init__(
        out self,
        id: String,
        name: String,
        zone: String,
        x: Float32,
        y: Float32,
        w: Float32,
        h: Float32,
        target_area_m2: Float32,
        is_circulation: Bool = False,
        is_entry: Bool = False,
    ):
        self.id = id
        self.name = name
        self.zone = zone
        self.x = x
        self.y = y
        self.w = max(Float32(0.1), w)
        self.h = max(Float32(0.1), h)
        self.target_area_m2 = max(Float32(0.0), target_area_m2)
        self.is_circulation = is_circulation
        self.is_entry = is_entry

    def area_m2(self) -> Float32:
        return self.w * self.h


@fieldwise_init
struct FloorplanDoor(Copyable, ImplicitlyCopyable, Movable):
    var room_a_idx: Int
    var room_b_idx: Int  # -1 = exterior entrance door
    var x: Float32
    var y: Float32
    var width_m: Float32
    var horizontal: Bool


@fieldwise_init
struct PortalSpec(Copyable, ImplicitlyCopyable, Movable):
    """Exterior facade opening specification (`face`: 0=+Z, 1=+X, 2=-Z, 3=-X) for portal-carved CGA shells."""
    var face: Int
    var center_u: Float32
    var y_bottom: Float32
    var width_m: Float32
    var height_m: Float32
    var story: Int
    var is_door: Bool


struct FloorplanSpec(Copyable, Movable):
    var name: String
    var footprint_w_m: Float32
    var footprint_h_m: Float32
    var wall_height_m: Float32
    var wall_thickness_m: Float32
    var min_corridor_width_m: Float32
    var area_tol_pct: Float32
    var rooms: List[FloorplanRoom]
    var doors: List[FloorplanDoor]

    def __init__(
        out self,
        name: String = "floorplan",
        footprint_w_m: Float32 = Float32(20.0),
        footprint_h_m: Float32 = Float32(12.0),
        wall_height_m: Float32 = Float32(3.2),
        wall_thickness_m: Float32 = Float32(0.20),
        min_corridor_width_m: Float32 = Float32(1.8),
        area_tol_pct: Float32 = Float32(12.0),
    ):
        self.name = name
        self.footprint_w_m = max(Float32(1.0), footprint_w_m)
        self.footprint_h_m = max(Float32(1.0), footprint_h_m)
        self.wall_height_m = max(Float32(2.0), wall_height_m)
        self.wall_thickness_m = max(Float32(0.05), wall_thickness_m)
        self.min_corridor_width_m = max(Float32(0.9), min_corridor_width_m)
        self.area_tol_pct = max(Float32(1.0), area_tol_pct)
        self.rooms = List[FloorplanRoom]()
        self.doors = List[FloorplanDoor]()


struct AuditFinding(Copyable, Movable):
    var tier: Int
    var code: String
    var message: String
    var room_id: String

    def __init__(out self, tier: Int, code: String, message: String, room_id: String = ""):
        self.tier = tier
        self.code = code
        self.message = message
        self.room_id = room_id


struct FloorplanValidationReport(Copyable, Movable):
    var ok: Bool
    var tier1_errors: Int
    var tier2_revisions: Int
    var tier3_advisories: Int
    var gross_area_m2: Float32
    var net_programmed_area_m2: Float32
    var circulation_area_m2: Float32
    var target_area_total_m2: Float32
    var circulation_ratio: Float32
    var reachable_rooms: Int
    var total_rooms: Int
    var findings: List[AuditFinding]

    def __init__(out self):
        self.ok = False
        self.tier1_errors = 0
        self.tier2_revisions = 0
        self.tier3_advisories = 0
        self.gross_area_m2 = Float32(0.0)
        self.net_programmed_area_m2 = Float32(0.0)
        self.circulation_area_m2 = Float32(0.0)
        self.target_area_total_m2 = Float32(0.0)
        self.circulation_ratio = Float32(0.0)
        self.reachable_rooms = 0
        self.total_rooms = 0
        self.findings = List[AuditFinding]()

    def add_finding(mut self, tier: Int, code: String, msg: String, room_id: String = ""):
        if tier == AUDIT_TIER_AUTO_FIX:
            self.tier1_errors += 1
        elif tier == AUDIT_TIER_DESIGN_REV:
            self.tier2_revisions += 1
        else:
            self.tier3_advisories += 1
        self.findings.append(AuditFinding(tier, code, msg, room_id))


@fieldwise_init
struct DxfReadbackReport(Copyable, ImplicitlyCopyable, Movable):
    var ok: Bool
    var emitted_entities: Int
    var readback_entities: Int
    var wall_count: Int
    var door_count: Int
    var text_count: Int
    var bounds_error_m: Float32


# ---------------------------------------------------------------------------
# 1. Built-In Architectural & Game-Level Greybox Presets
# ---------------------------------------------------------------------------


def floorplan_preset_names() -> List[String]:
    var out = List[String]()
    out.append("workshop_floor")
    out.append("research_lab")
    out.append("level_hub")
    return out^


def floorplan_preset_workshop() -> FloorplanSpec:
    """20m x 12m industrial workshop floor with central spine corridor (6 rooms, 6 doors)."""
    var fp = FloorplanSpec("workshop_floor", Float32(20.0), Float32(12.0), Float32(3.6), Float32(0.20), Float32(1.8), Float32(12.0))
    # South row (y: 0..5)
    fp.rooms.append(FloorplanRoom("R01", "Entry Lobby", "public", 0.0, 0.0, 6.0, 5.0, 30.0, False, True))
    fp.rooms.append(FloorplanRoom("R02", "Fabrication Bay", "production", 6.0, 0.0, 8.0, 5.0, 40.0, False, False))
    fp.rooms.append(FloorplanRoom("R03", "Material Store", "logistics", 14.0, 0.0, 6.0, 5.0, 30.0, False, False))
    # Central corridor (y: 5..7)
    fp.rooms.append(FloorplanRoom("C01", "Main Spine Corridor", "circulation", 0.0, 5.0, 20.0, 2.0, 40.0, True, False))
    # North row (y: 7..12)
    fp.rooms.append(FloorplanRoom("R04", "CNC Machining", "production", 0.0, 7.0, 11.0, 5.0, 55.0, False, False))
    fp.rooms.append(FloorplanRoom("R05", "QA Metrology Lab", "quality", 11.0, 7.0, 9.0, 5.0, 45.0, False, False))

    fp.doors.append(FloorplanDoor(0, -1, 2.5, 0.0, 1.4, True))
    fp.doors.append(FloorplanDoor(0, 3, 3.0, 5.0, 1.4, True))
    fp.doors.append(FloorplanDoor(1, 3, 10.0, 5.0, 1.6, True))
    fp.doors.append(FloorplanDoor(2, 3, 17.0, 5.0, 1.4, True))
    fp.doors.append(FloorplanDoor(4, 3, 5.5, 7.0, 1.6, True))
    fp.doors.append(FloorplanDoor(5, 3, 15.5, 7.0, 1.2, True))
    return fp^


def floorplan_preset_research_lab() -> FloorplanSpec:
    """18m x 12m research laboratory with airlock entry & zoned wet/analytical suites."""
    var fp = FloorplanSpec("research_lab", Float32(18.0), Float32(12.0), Float32(3.2), Float32(0.18), Float32(1.8), Float32(12.0))
    fp.rooms.append(FloorplanRoom("L01", "Airlock Vestibule", "buffer", 0.0, 0.0, 5.0, 5.0, 25.0, False, True))
    fp.rooms.append(FloorplanRoom("L02", "Wet Lab Suite", "clean_core", 5.0, 0.0, 8.0, 5.0, 40.0, False, False))
    fp.rooms.append(FloorplanRoom("L03", "Cold Storage", "support", 13.0, 0.0, 5.0, 5.0, 25.0, False, False))
    fp.rooms.append(FloorplanRoom("C01", "Clean Corridor", "circulation", 0.0, 5.0, 18.0, 2.0, 36.0, True, False))
    fp.rooms.append(FloorplanRoom("L04", "Analytical Bench", "clean_core", 0.0, 7.0, 10.0, 5.0, 50.0, False, False))
    fp.rooms.append(FloorplanRoom("L05", "Gowning & Utility", "support", 10.0, 7.0, 8.0, 5.0, 40.0, False, False))

    fp.doors.append(FloorplanDoor(0, -1, 2.0, 0.0, 1.2, True))
    fp.doors.append(FloorplanDoor(0, 3, 2.5, 5.0, 1.2, True))
    fp.doors.append(FloorplanDoor(1, 3, 9.0, 5.0, 1.2, True))
    fp.doors.append(FloorplanDoor(2, 3, 15.5, 5.0, 1.1, True))
    fp.doors.append(FloorplanDoor(4, 3, 5.0, 7.0, 1.2, True))
    fp.doors.append(FloorplanDoor(5, 3, 14.0, 7.0, 1.2, True))
    return fp^


def floorplan_preset_level_hub() -> FloorplanSpec:
    """24m x 16m 3D game-level greybox dungeon/sanctuary hub."""
    var fp = FloorplanSpec("level_hub", Float32(24.0), Float32(16.0), Float32(4.2), Float32(0.30), Float32(2.4), Float32(15.0))
    fp.rooms.append(FloorplanRoom("G01", "Courtyard Entry", "spawn", 0.0, 0.0, 10.0, 6.0, 60.0, False, True))
    fp.rooms.append(FloorplanRoom("G02", "Armory Wing", "loot", 10.0, 0.0, 7.0, 6.0, 42.0, False, False))
    fp.rooms.append(FloorplanRoom("G03", "Secret Vault", "secret", 17.0, 0.0, 7.0, 6.0, 42.0, False, False))
    fp.rooms.append(FloorplanRoom("C01", "Central Nave", "circulation", 0.0, 6.0, 24.0, 3.0, 72.0, True, False))
    fp.rooms.append(FloorplanRoom("G04", "North Gallery", "combat", 0.0, 9.0, 12.0, 7.0, 84.0, False, False))
    fp.rooms.append(FloorplanRoom("G05", "Boss Antechamber", "boss", 12.0, 9.0, 12.0, 7.0, 84.0, False, False))

    fp.doors.append(FloorplanDoor(0, -1, 4.5, 0.0, 2.0, True))
    fp.doors.append(FloorplanDoor(0, 3, 5.0, 6.0, 2.2, True))
    fp.doors.append(FloorplanDoor(1, 3, 13.5, 6.0, 1.8, True))
    fp.doors.append(FloorplanDoor(1, 2, 17.0, 3.0, 1.4, False))
    fp.doors.append(FloorplanDoor(4, 3, 6.0, 9.0, 2.2, True))
    fp.doors.append(FloorplanDoor(5, 3, 18.0, 9.0, 2.4, True))
    return fp^


def floorplan_preset_by_name(name: String) -> FloorplanSpec:
    if name == "research_lab":
        return floorplan_preset_research_lab()
    if name == "level_hub":
        return floorplan_preset_level_hub()
    return floorplan_preset_workshop()


# ---------------------------------------------------------------------------
# 2. Deterministic Area-Balance & 3-Tier Spatial Validator
# ---------------------------------------------------------------------------


def validate_floorplan(spec: FloorplanSpec) -> FloorplanValidationReport:
    """Runs deterministic area-balance, geometry clearance, BFS connectivity & advisory checks."""
    var rep = FloorplanValidationReport()
    var nr = len(spec.rooms)
    rep.total_rooms = nr
    rep.gross_area_m2 = spec.footprint_w_m * spec.footprint_h_m
    if nr == 0:
        rep.add_finding(AUDIT_TIER_DESIGN_REV, "EMPTY_PLAN", "Floorplan has zero rooms")
        return rep^

    comptime EPS: Float32 = 1e-3

    # 1. Per-room bounds, clearance, area targets, and advisories
    for i in range(nr):
        ref r = spec.rooms[i]
        var a = r.area_m2()
        rep.net_programmed_area_m2 += a
        if r.is_circulation:
            rep.circulation_area_m2 += a
        rep.target_area_total_m2 += r.target_area_m2

        if r.x < -EPS or r.y < -EPS or r.x + r.w > spec.footprint_w_m + EPS or r.y + r.h > spec.footprint_h_m + EPS:
            rep.add_finding(AUDIT_TIER_AUTO_FIX, "OUT_OF_FOOTPRINT", "Room exceeds building footprint", r.id)

        if r.is_circulation and min(r.w, r.h) + EPS < spec.min_corridor_width_m:
            rep.add_finding(
                AUDIT_TIER_AUTO_FIX,
                "CORRIDOR_TOO_NARROW",
                "Corridor clear width below minimum " + String(Float64(spec.min_corridor_width_m)) + "m",
                r.id,
            )

        if r.target_area_m2 > Float32(0.0):
            var pct_diff = abs(a - r.target_area_m2) / r.target_area_m2 * Float32(100.0)
            if pct_diff > spec.area_tol_pct:
                rep.add_finding(
                    AUDIT_TIER_DESIGN_REV,
                    "AREA_TARGET_MISMATCH",
                    "Actual area " + String(Float64(a)) + "m2 deviates from target " + String(Float64(r.target_area_m2)) + "m2",
                    r.id,
                )

        if not r.is_circulation:
            var aspect = max(r.w, r.h) / max(Float32(0.1), min(r.w, r.h))
            if aspect > Float32(4.0):
                rep.add_finding(AUDIT_TIER_ADVISORY, "EXTREME_ASPECT_RATIO", "Non-corridor room aspect ratio > 4:1", r.id)
            var touches_ext = (
                r.x <= EPS
                or r.y <= EPS
                or r.x + r.w >= spec.footprint_w_m - EPS
                or r.y + r.h >= spec.footprint_h_m - EPS
            )
            if not touches_ext:
                rep.add_finding(AUDIT_TIER_ADVISORY, "NO_EXTERIOR_WALL", "Room has no exterior perimeter for daylight/venting", r.id)

    if rep.net_programmed_area_m2 > Float32(0.0):
        rep.circulation_ratio = rep.circulation_area_m2 / rep.net_programmed_area_m2

    # 2. Pairwise room overlap check (Tier 1)
    for i in range(nr):
        ref a = spec.rooms[i]
        for j in range(i + 1, nr):
            ref b = spec.rooms[j]
            var ox = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
            var oy = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
            if ox > Float32(0.02) and oy > Float32(0.02):
                rep.add_finding(
                    AUDIT_TIER_AUTO_FIX,
                    "ROOM_OVERLAP",
                    "Rooms " + a.id + " and " + b.id + " overlap by " + String(Float64(ox * oy)) + "m2",
                    a.id,
                )

    # 3. Door clearance & BFS room-connectivity check (Tier 1 + Tier 2)
    var adj = List[List[Int]](capacity=nr)
    for _ in range(nr):
        adj.append(List[Int]())
    for di in range(len(spec.doors)):
        var d = spec.doors[di]
        if d.width_m < Float32(0.85):
            rep.add_finding(AUDIT_TIER_AUTO_FIX, "DOOR_TOO_NARROW", "Door width below 0.85m minimum clearance")
        if d.room_a_idx >= 0 and d.room_a_idx < nr and d.room_b_idx >= 0 and d.room_b_idx < nr:
            adj[d.room_a_idx].append(d.room_b_idx)
            adj[d.room_b_idx].append(d.room_a_idx)

    var entry_idx = 0
    for i in range(nr):
        if spec.rooms[i].is_entry:
            entry_idx = i
            break
    var visited = List[Bool](length=nr, fill=False)
    var queue = List[Int]()
    visited[entry_idx] = True
    queue.append(entry_idx)
    var qh = 0
    while qh < len(queue):
        var cur = queue[qh]
        qh += 1
        ref nbrs = adj[cur]
        for ni in range(len(nbrs)):
            var nb = nbrs[ni]
            if not visited[nb]:
                visited[nb] = True
                queue.append(nb)

    var reach = 0
    for i in range(nr):
        if visited[i]:
            reach += 1
        else:
            rep.add_finding(AUDIT_TIER_DESIGN_REV, "UNREACHABLE_ROOM", "Room is disconnected from entry via door graph", spec.rooms[i].id)
    rep.reachable_rooms = reach
    rep.ok = (rep.tier1_errors == 0) and (rep.tier2_revisions == 0)
    return rep^


# ---------------------------------------------------------------------------
# 3. Layered ASCII DXF Compilation & Readback Coverage Verifier
# ---------------------------------------------------------------------------


def floorplan_to_dxf(spec: FloorplanSpec) -> DxfDocument:
    """Compiles a `FloorplanSpec` into a multi-layer R2000 ASCII DXF document."""
    var doc = DxfDocument(spec.name, "m")
    doc.ensure_layer("A-WALL", 7)
    doc.ensure_layer("A-DOOR", 3)
    doc.ensure_layer("A-ZONE", 5)
    doc.ensure_layer("A-DIM", 2)
    doc.ensure_layer("A-ANNO", 4)

    # Outer building footprint envelope
    doc.add_rect(Float32(0.0), Float32(0.0), spec.footprint_w_m, spec.footprint_h_m, "A-WALL", 7)

    # Room boundaries + zone annotations
    for i in range(len(spec.rooms)):
        ref r = spec.rooms[i]
        doc.add_rect(r.x, r.y, r.w, r.h, "A-WALL", 7)
        var label = r.id + " " + r.name + " (" + String(Int(r.area_m2() + Float32(0.5))) + "m2)"
        doc.add_text(r.x + r.w * Float32(0.12), r.y + r.h * Float32(0.52), label, Float32(0.32), "A-ANNO", 4)

    # Doors: leaf line + 90-deg swing arc
    for di in range(len(spec.doors)):
        var d = spec.doors[di]
        var hw = d.width_m * Float32(0.5)
        if d.horizontal:
            doc.add_line(d.x - hw, d.y, d.x - hw, d.y + d.width_m, "A-DOOR", 3)
            doc.add_arc(d.x - hw, d.y, d.width_m, Float32(0.0), Float32(90.0), "A-DOOR", 3)
        else:
            doc.add_line(d.x, d.y - hw, d.x + d.width_m, d.y - hw, "A-DOOR", 3)
            doc.add_arc(d.x, d.y - hw, d.width_m, Float32(0.0), Float32(90.0), "A-DOOR", 3)

    # Exterior overall dimension lines (bottom + left)
    doc.add_line(Float32(0.0), Float32(-1.0), spec.footprint_w_m, Float32(-1.0), "A-DIM", 2)
    doc.add_text(spec.footprint_w_m * Float32(0.45), Float32(-1.55), String(Float64(spec.footprint_w_m)) + " m", Float32(0.38), "A-DIM", 2)
    doc.add_line(Float32(-1.0), Float32(0.0), Float32(-1.0), spec.footprint_h_m, "A-DIM", 2)
    doc.add_text(Float32(-2.6), spec.footprint_h_m * Float32(0.5), String(Float64(spec.footprint_h_m)) + " m", Float32(0.38), "A-DIM", 2)
    return doc^


def verify_floorplan_dxf_readback(spec: FloorplanSpec) -> Tuple[String, DxfReadbackReport]:
    """Exports DXF text, re-parses via `parse_dxf`, and verifies zero dropped entities & bounds parity."""
    var doc = floorplan_to_dxf(spec)
    var b_emit = doc.compute_bounds()
    var dxf_txt = export_dxf(doc)
    var parsed = parse_dxf(dxf_txt, spec.name)
    var b_read = parsed.compute_bounds()

    var walls = 0
    var doors = 0
    var texts = 0
    for i in range(len(parsed.entities)):
        ref e = parsed.entities[i]
        if e.layer == "A-WALL":
            walls += 1
        elif e.layer == "A-DOOR":
            doors += 1
        elif e.layer == "A-ANNO":
            texts += 1

    var b_err = max(
        max(abs(b_emit[0].x - b_read[0].x), abs(b_emit[0].y - b_read[0].y)),
        max(abs(b_emit[1].x - b_read[1].x), abs(b_emit[1].y - b_read[1].y)),
    )
    var ok = (
        len(parsed.entities) == len(doc.entities)
        and walls >= len(spec.rooms) + 1
        and doors >= len(spec.doors) * 2
        and texts >= len(spec.rooms)
        and b_err < Float32(0.05)
    )
    return (
        dxf_txt^,
        DxfReadbackReport(ok, len(doc.entities), len(parsed.entities), walls, doors, texts, b_err),
    )


# ---------------------------------------------------------------------------
# 4. Walkable 3D Greybox Mesh Extrusion & Vector SVG / HTML Report
# ---------------------------------------------------------------------------


def _translated_box(cx: Float32, cy: Float32, cz: Float32, sx: Float32, sy: Float32, sz: Float32) -> NativeMesh:
    var m = box(max(Float32(0.02), sx), max(Float32(0.02), sy), max(Float32(0.02), sz))
    var nv = len(m.positions) // 3
    for i in range(nv):
        m.positions[i * 3] += cx
        m.positions[i * 3 + 1] += cy
        m.positions[i * 3 + 2] += cz
    return m^


@fieldwise_init
struct _WallSpan(Copyable, ImplicitlyCopyable, Movable):
    var coord: Float32
    var t0: Float32
    var t1: Float32


def _add_merged_wall_span(mut spans: List[_WallSpan], coord: Float32, raw_t0: Float32, raw_t1: Float32):
    var t0 = min(raw_t0, raw_t1)
    var t1 = max(raw_t0, raw_t1)
    if t1 - t0 <= Float32(0.01):
        return
    # Merge with any existing overlapping/touching collinear span on the same line
    var i = 0
    while i < len(spans):
        if abs(spans[i].coord - coord) <= Float32(1e-3):
            if spans[i].t0 <= t1 + Float32(1e-3) and spans[i].t1 >= t0 - Float32(1e-3):
                t0 = min(t0, spans[i].t0)
                t1 = max(t1, spans[i].t1)
                _ = spans.pop(i)
                continue
        i += 1
    spans.append(_WallSpan(coord, t0, t1))


def _emit_carved_wall_spans(
    mut parts: List[NativeMesh],
    spans: List[_WallSpan],
    doors: List[FloorplanDoor],
    horizontal: Bool,
    wh: Float32,
    wt: Float32,
    door_h: Float32,
):
    var mid_y = wh * Float32(0.5)
    var lintel_h = max(Float32(0.0), wh - door_h)
    var lintel_cy = door_h + lintel_h * Float32(0.5)
    var coord_tol = max(wt * Float32(0.75), Float32(0.05))

    for si in range(len(spans)):
        var sp = spans[si]
        # Gather doorway openings along this wall line
        var open_lo = List[Float32]()
        var open_hi = List[Float32]()
        for di in range(len(doors)):
            var d = doors[di]
            if d.horizontal != horizontal:
                continue
            var d_coord = d.y if horizontal else d.x
            if abs(d_coord - sp.coord) > coord_tol:
                continue
            var d_center = d.x if horizontal else d.y
            var half_w = max(Float32(0.2), d.width_m * Float32(0.5))
            var o0 = max(sp.t0, d_center - half_w)
            var o1 = min(sp.t1, d_center + half_w)
            if o1 - o0 > Float32(0.02):
                open_lo.append(o0)
                open_hi.append(o1)

        # Insertion-sort openings by start coordinate
        for a in range(1, len(open_lo)):
            var k_lo = open_lo[a]
            var k_hi = open_hi[a]
            var b = a - 1
            while b >= 0 and open_lo[b] > k_lo:
                open_lo[b + 1] = open_lo[b]
                open_hi[b + 1] = open_hi[b]
                b -= 1
            open_lo[b + 1] = k_lo
            open_hi[b + 1] = k_hi

        # Emit solid wall piers around carved doorways + lintels above doorways
        var cur = sp.t0
        for oi in range(len(open_lo)):
            var o0 = max(cur, open_lo[oi])
            var o1 = max(o0, open_hi[oi])
            if o0 - cur > Float32(0.02):
                var seg_len = o0 - cur
                var seg_c = (cur + o0) * Float32(0.5)
                if horizontal:
                    parts.append(_translated_box(seg_c, mid_y, sp.coord, seg_len, wh, wt))
                else:
                    parts.append(_translated_box(sp.coord, mid_y, seg_c, wt, wh, seg_len))
            if o1 - o0 > Float32(0.02) and lintel_h > Float32(0.02):
                var d_len = o1 - o0
                var d_c = (o0 + o1) * Float32(0.5)
                if horizontal:
                    parts.append(_translated_box(d_c, lintel_cy, sp.coord, d_len, lintel_h, wt))
                else:
                    parts.append(_translated_box(sp.coord, lintel_cy, d_c, wt, lintel_h, d_len))
            # Architectural doorway jamb frames flush against the left/right piers (clear passage preserved)
            if o1 - o0 > Float32(0.40):
                var jamb_t = Float32(0.04)
                var jamb_depth = wt + Float32(0.04)
                var jamb_cy = door_h * Float32(0.5)
                if horizontal:
                    parts.append(_translated_box(o0 + jamb_t * Float32(0.5), jamb_cy, sp.coord, jamb_t, door_h, jamb_depth))
                    parts.append(_translated_box(o1 - jamb_t * Float32(0.5), jamb_cy, sp.coord, jamb_t, door_h, jamb_depth))
                else:
                    parts.append(_translated_box(sp.coord, jamb_cy, o0 + jamb_t * Float32(0.5), jamb_depth, door_h, jamb_t))
                    parts.append(_translated_box(sp.coord, jamb_cy, o1 - jamb_t * Float32(0.5), jamb_depth, door_h, jamb_t))
            if o1 > cur:
                cur = o1

        if sp.t1 - cur > Float32(0.02):
            var tail_len = sp.t1 - cur
            var tail_c = (cur + sp.t1) * Float32(0.5)
            if horizontal:
                parts.append(_translated_box(tail_c, mid_y, sp.coord, tail_len, wh, wt))
            else:
                parts.append(_translated_box(sp.coord, mid_y, tail_c, wt, wh, tail_len))


def _emit_floor_slab_with_cutout(
    mut parts: List[NativeMesh],
    fw: Float32,
    fh: Float32,
    wt: Float32,
    has_cutout: Bool,
    cut_x0: Float32,
    cut_x1: Float32,
    cut_z0: Float32,
    cut_z1: Float32,
):
    """Emits the floor slab (top at Y = 0, thickness 0.30m), optionally carving a stairwell shaft cutout."""
    var x_min = -wt
    var x_max = fw + wt
    var z_min = -wt
    var z_max = fh + wt
    var slab_cy = Float32(-0.15)
    var slab_h = Float32(0.30)

    if not has_cutout:
        parts.append(
            _translated_box(
                (x_min + x_max) * Float32(0.5),
                slab_cy,
                (z_min + z_max) * Float32(0.5),
                x_max - x_min,
                slab_h,
                z_max - z_min,
            )
        )
        return

    var cx0 = max(x_min + Float32(0.05), min(x_max - Float32(0.05), cut_x0))
    var cx1 = max(cx0, min(x_max - Float32(0.05), cut_x1))
    var cz0 = max(z_min + Float32(0.05), min(z_max - Float32(0.05), cut_z0))
    var cz1 = max(cz0, min(z_max - Float32(0.05), cut_z1))

    if cx1 - cx0 <= Float32(0.1) or cz1 - cz0 <= Float32(0.1):
        parts.append(
            _translated_box(
                (x_min + x_max) * Float32(0.5),
                slab_cy,
                (z_min + z_max) * Float32(0.5),
                x_max - x_min,
                slab_h,
                z_max - z_min,
            )
        )
        return

    # 1. West strip [x_min .. cx0] x [z_min .. z_max]
    if cx0 - x_min > Float32(0.04):
        parts.append(
            _translated_box(
                (x_min + cx0) * Float32(0.5),
                slab_cy,
                (z_min + z_max) * Float32(0.5),
                cx0 - x_min,
                slab_h,
                z_max - z_min,
            )
        )
    # 2. East strip [cx1 .. x_max] x [z_min .. z_max]
    if x_max - cx1 > Float32(0.04):
        parts.append(
            _translated_box(
                (cx1 + x_max) * Float32(0.5),
                slab_cy,
                (z_min + z_max) * Float32(0.5),
                x_max - cx1,
                slab_h,
                z_max - z_min,
            )
        )
    # 3. South strip [cx0 .. cx1] x [z_min .. cz0]
    if cz0 - z_min > Float32(0.04):
        parts.append(
            _translated_box(
                (cx0 + cx1) * Float32(0.5),
                slab_cy,
                (z_min + cz0) * Float32(0.5),
                cx1 - cx0,
                slab_h,
                cz0 - z_min,
            )
        )
    # 4. North strip [cx0 .. cx1] x [cz1 .. z_max]
    if z_max - cz1 > Float32(0.04):
        parts.append(
            _translated_box(
                (cx0 + cx1) * Float32(0.5),
                slab_cy,
                (cz1 + z_max) * Float32(0.5),
                cx1 - cx0,
                slab_h,
                z_max - cz1,
            )
        )


def _floorplan_to_3d_mesh_impl(
    spec: FloorplanSpec,
    door_height_m: Float32,
    has_slab_cutout: Bool,
    cut_x0: Float32,
    cut_x1: Float32,
    cut_z0: Float32,
    cut_z1: Float32,
) -> NativeMesh:
    var parts = List[NativeMesh]()
    var fw = spec.footprint_w_m
    var fh = spec.footprint_h_m
    var wh = spec.wall_height_m
    var wt = spec.wall_thickness_m
    var door_h = min(max(Float32(1.5), door_height_m), max(Float32(0.5), wh - Float32(0.25)))

    # Floor slab centered in X/Z, top at Y = 0 (with optional stairwell shaft opening carved out)
    _emit_floor_slab_with_cutout(parts, fw, fh, wt, has_slab_cutout, cut_x0, cut_x1, cut_z0, cut_z1)

    # Deduplicate shared room walls into horizontal (const Z) and vertical (const X) spans
    var h_spans = List[_WallSpan]()
    var v_spans = List[_WallSpan]()
    for i in range(len(spec.rooms)):
        ref r = spec.rooms[i]
        _add_merged_wall_span(h_spans, r.y, r.x, r.x + r.w)
        _add_merged_wall_span(h_spans, r.y + r.h, r.x, r.x + r.w)
        _add_merged_wall_span(v_spans, r.x, r.y, r.y + r.h)
        _add_merged_wall_span(v_spans, r.x + r.w, r.y, r.y + r.h)

    _emit_carved_wall_spans(parts, h_spans, spec.doors, True, wh, wt, door_h)
    _emit_carved_wall_spans(parts, v_spans, spec.doors, False, wh, wt, door_h)

    return merge(parts)


def floorplan_to_3d_mesh(spec: FloorplanSpec, door_height_m: Float32 = Float32(2.2)) -> NativeMesh:
    """Extrudes a walkable 3D greybox mesh (floor slab + deduplicated walls with carved doorways & lintels) in Flint Y-up meters."""
    return _floorplan_to_3d_mesh_impl(
        spec, door_height_m, False, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    )


def _zone_fill(zone: String) -> String:
    if zone == "circulation":
        return "#eef2f7"
    if zone == "production" or zone == "clean_core" or zone == "combat":
        return "#dceeff"
    if zone == "public" or zone == "buffer" or zone == "spawn":
        return "#e5f6e8"
    if zone == "quality" or zone == "boss":
        return "#fde8df"
    return "#f5efe0"


def export_floorplan_svg(spec: FloorplanSpec, report: FloorplanValidationReport) -> String:
    var scale = Float32(28.0)
    var pad = Float32(48.0)
    var sw = Int(spec.footprint_w_m * scale + pad * Float32(2.0))
    var sh = Int(spec.footprint_h_m * scale + pad * Float32(2.0))
    var svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="' + String(sw) + '" height="' + String(sh)
        + '" viewBox="0 0 ' + String(sw) + " " + String(sh) + '">'
        + '<rect width="100%" height="100%" fill="#faf9f6"/>'
    )
    for i in range(len(spec.rooms)):
        ref r = spec.rooms[i]
        var rx = pad + r.x * scale
        var ry = pad + (spec.footprint_h_m - r.y - r.h) * scale
        var rw = r.w * scale
        var rh = r.h * scale
        svg += (
            '<rect x="' + String(Float64(rx)) + '" y="' + String(Float64(ry))
            + '" width="' + String(Float64(rw)) + '" height="' + String(Float64(rh))
            + '" fill="' + _zone_fill(r.zone) + '" stroke="#222733" stroke-width="2"/>'
            + '<text x="' + String(Float64(rx + rw * Float32(0.5))) + '" y="' + String(Float64(ry + rh * Float32(0.48)))
            + '" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#1b1f29">'
            + r.id + " " + r.name + "</text>"
            + '<text x="' + String(Float64(rx + rw * Float32(0.5))) + '" y="' + String(Float64(ry + rh * Float32(0.66)))
            + '" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#525b6e">'
            + String(Int(r.area_m2() + Float32(0.5))) + " m2</text>"
        )
    for di in range(len(spec.doors)):
        var d = spec.doors[di]
        var dx = pad + d.x * scale
        var dy = pad + (spec.footprint_h_m - d.y) * scale
        svg += '<circle cx="' + String(Float64(dx)) + '" cy="' + String(Float64(dy)) + '" r="5" fill="#2d9d5c"/>'
    svg += (
        '<text x="' + String(Float64(pad)) + '" y="24" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#1b1f29">'
        + spec.name + " (" + String(Float64(report.gross_area_m2)) + " m2 · "
        + ("PASS" if report.ok else "REVISION REQUIRED") + ")</text></svg>"
    )
    return svg^


def export_floorplan_report_html(
    spec: FloorplanSpec,
    report: FloorplanValidationReport,
    readback: DxfReadbackReport,
) -> String:
    var svg = export_floorplan_svg(spec, report)
    var rows = String("")
    for i in range(len(spec.rooms)):
        ref r = spec.rooms[i]
        var a = r.area_m2()
        var delta = a - r.target_area_m2
        rows += (
            "<tr><td>" + r.id + "</td><td>" + r.name + "</td><td>" + r.zone
            + "</td><td>" + String(Float64(r.target_area_m2))
            + "</td><td>" + String(Float64(a))
            + "</td><td>" + String(Float64(delta)) + "</td></tr>"
        )
    var f_rows = String("")
    for i in range(len(report.findings)):
        ref f = report.findings[i]
        f_rows += "<li><b>Tier " + String(f.tier) + " [" + f.code + "]</b> " + f.message + "</li>"
    if len(report.findings) == 0:
        f_rows = "<li>All 3-tier spatial, connectivity, and area-balance checks passed cleanly.</li>"
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        + "<title>Flint Floorplan Report — " + spec.name + "</title>"
        + "<style>body{margin:0;padding:24px;background:#f7f6f2;color:#1d222c;font-family:system-ui,sans-serif}"
        + "table{border-collapse:collapse;width:100%;max-width:760px;background:#fff;margin:16px 0}"
        + "th,td{border:1px solid #d9d6ce;padding:6px 10px;text-align:left;font-size:13px}th{background:#efede7}</style></head><body>"
        + "<h2>Flint Spatial Floorplan &amp; CAD Audit: " + spec.name + "</h2>"
        + "<p>Gross: " + String(Float64(report.gross_area_m2)) + " m&sup2; | Net: "
        + String(Float64(report.net_programmed_area_m2)) + " m&sup2; | Circulation: "
        + String(Int(report.circulation_ratio * Float32(100.0) + Float32(0.5))) + "% | Reachable: "
        + String(report.reachable_rooms) + "/" + String(report.total_rooms)
        + " | DXF Readback: " + ("PASS (" + String(readback.readback_entities) + " entities)" if readback.ok else "FAIL") + "</p>"
        + svg
        + "<h3>Area Balance Table</h3><table><tr><th>ID</th><th>Room</th><th>Zone</th><th>Target m&sup2;</th><th>Actual m&sup2;</th><th>Delta m&sup2;</th></tr>"
        + rows + "</table><h3>3-Tier Audit Findings</h3><ul>" + f_rows + "</ul></body></html>"
    )


# ---------------------------------------------------------------------------
# 5. Generative BSP + Spine-Corridor Floorplan Solver (`generate_floorplan`)
# ---------------------------------------------------------------------------


struct RoomProgramEntry(Copyable, Movable):
    """Single room requirement for generative floorplan synthesis."""

    var name: String
    var zone: String
    var target_area_m2: Float32

    def __init__(out self, name: String, zone: String = "office", target_area_m2: Float32 = Float32(18.0)):
        self.name = name
        self.zone = zone
        self.target_area_m2 = max(Float32(4.0), target_area_m2)


struct FloorplanProgram(Copyable, Movable):
    """Architectural program driving deterministic BSP + corridor floorplan generation."""

    var name: String
    var footprint_w_m: Float32
    var footprint_h_m: Float32
    var wall_height_m: Float32
    var wall_thickness_m: Float32
    var corridor_width_m: Float32
    var rooms: List[RoomProgramEntry]

    def __init__(
        out self,
        name: String = "generated_floorplan",
        footprint_w_m: Float32 = Float32(16.0),
        footprint_h_m: Float32 = Float32(12.0),
        wall_height_m: Float32 = Float32(3.2),
        wall_thickness_m: Float32 = Float32(0.20),
        corridor_width_m: Float32 = Float32(2.2),
    ):
        self.name = name
        self.footprint_w_m = max(Float32(6.0), footprint_w_m)
        self.footprint_h_m = max(Float32(6.0), footprint_h_m)
        self.wall_height_m = max(Float32(2.4), wall_height_m)
        self.wall_thickness_m = max(Float32(0.08), wall_thickness_m)
        self.corridor_width_m = max(Float32(1.4), corridor_width_m)
        self.rooms = List[RoomProgramEntry]()


def _gen_hash01(seed: Int, idx: Int) -> Float32:
    var h = UInt32(((seed * 1664525) ^ (idx * 2246822519) ^ 0x9E3779B9) & 0x7FFFFFFF)
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777215.0)


def _subdivide_wing_bsp(
    mut spec: FloorplanSpec,
    entries: List[RoomProgramEntry],
    indices: List[Int],
    rx: Float32,
    ry: Float32,
    rw: Float32,
    rh: Float32,
    corridor_y: Float32,
    corridor_idx: Int,
    on_south_wing: Bool,
    seed: Int,
):
    """Recursively partitions a building wing proportionally along X (keeping every room touching the corridor)."""
    var n = len(indices)
    if n == 0 or rw <= Float32(0.5) or rh <= Float32(0.5):
        return
    if n == 1:
        var ei = indices[0]
        ref e = entries[ei]
        var r_idx = len(spec.rooms)
        var rid = "R" + String(r_idx + 1)
        spec.rooms.append(
            FloorplanRoom(rid, e.name, e.zone, rx, ry, rw, rh, rw * rh, False, False)
        )
        # Connect room cleanly to the central corridor with a walkable doorway
        var door_w = min(Float32(1.1), max(Float32(0.9), rw * Float32(0.35)))
        var door_x = rx + rw * Float32(0.5)
        var door_y = (ry + rh) if on_south_wing else ry
        _ = corridor_y
        spec.doors.append(FloorplanDoor(corridor_idx, r_idx, door_x, door_y, door_w, True))
        return

    var total_a = Float32(0.0)
    for k in range(n):
        total_a += entries[indices[k]].target_area_m2
    var half_target = total_a * (Float32(0.45) + _gen_hash01(seed, indices[0] * 13 + n) * Float32(0.10))
    var acc = Float32(0.0)
    var split_k = 1
    for k in range(n - 1):
        acc += entries[indices[k]].target_area_m2
        split_k = k + 1
        if acc >= half_target:
            break

    var left_a = Float32(0.0)
    var left_ids = List[Int]()
    var right_ids = List[Int]()
    for k in range(n):
        if k < split_k:
            left_ids.append(indices[k])
            left_a += entries[indices[k]].target_area_m2
        else:
            right_ids.append(indices[k])

    var frac = max(Float32(0.22), min(Float32(0.78), left_a / max(Float32(1.0), total_a)))
    var lw = rw * frac
    _subdivide_wing_bsp(spec, entries, left_ids, rx, ry, lw, rh, corridor_y, corridor_idx, on_south_wing, seed + 17)
    _subdivide_wing_bsp(spec, entries, right_ids, rx + lw, ry, rw - lw, rh, corridor_y, corridor_idx, on_south_wing, seed + 31)


def generate_floorplan(
    program: FloorplanProgram,
    seed: Int = 42,
    front_entry_pos_z: Bool = True,
    reserve_stairwell: Bool = True,
) -> FloorplanSpec:
    """Generates a validated, 100%-reachable, door-carved `FloorplanSpec` from an architectural program.
    Reserves a dedicated `ST1` stairwell core room connected to the main corridor when footprint allows
    so multi-story flights never collide with interior partitions.
    When `front_entry_pos_z=True` (default), places the primary street exterior entrance centered on
    `y = fh` (`+Z` after footprint centering) so it aligns with `eval_cga_building_facades` canopies."""
    var fw = max(Float32(6.0), program.footprint_w_m)
    var fh = max(Float32(6.0), program.footprint_h_m)
    var cw = min(fh * Float32(0.32), max(Float32(1.8), program.corridor_width_m))
    var spec = FloorplanSpec(
        name=program.name,
        footprint_w_m=fw,
        footprint_h_m=fh,
        wall_height_m=program.wall_height_m,
        wall_thickness_m=program.wall_thickness_m,
        min_corridor_width_m=min(Float32(1.8), cw),
        area_tol_pct=Float32(25.0),
    )

    var entries = program.rooms.copy()
    if len(entries) == 0:
        entries.append(RoomProgramEntry("Lobby", "public", fw * fh * Float32(0.20)))
        entries.append(RoomProgramEntry("Main Hall", "production", fw * fh * Float32(0.30)))
        entries.append(RoomProgramEntry("Studio", "office", fw * fh * Float32(0.20)))
        entries.append(RoomProgramEntry("Storage", "service", fw * fh * Float32(0.15)))

    # Partition rooms into south wing and north wing balanced by target area
    var south_ids = List[Int]()
    var north_ids = List[Int]()
    var south_a = Float32(0.0)
    var north_a = Float32(0.0)
    for i in range(len(entries)):
        if south_a <= north_a:
            south_ids.append(i)
            south_a += entries[i].target_area_m2
        else:
            north_ids.append(i)
            north_a += entries[i].target_area_m2

    var want_stair = reserve_stairwell and fw >= Float32(7.0) and fh >= Float32(6.0)
    var stair_w = max(spec.min_corridor_width_m, min(Float32(2.6), fw * Float32(0.22))) if want_stair else Float32(0.0)

    if len(north_ids) == 0:
        var corr_idx = 0
        var wing_w = (fw - stair_w) if want_stair else fw
        var wing_h = fh - cw
        if front_entry_pos_z:
            # Single-loaded corridor on the +Z front edge (y = fh - cw) with centered +Z exterior door
            spec.rooms.append(
                FloorplanRoom("C1", "Entry Corridor", "circulation", Float32(0.0), fh - cw, fw, cw, fw * cw, True, True)
            )
            spec.doors.append(FloorplanDoor(corr_idx, -1, fw * Float32(0.5), fh, Float32(1.4), True))
            if want_stair and wing_h >= spec.min_corridor_width_m:
                var st_idx = len(spec.rooms)
                spec.rooms.append(
                    FloorplanRoom(
                        "ST1",
                        "Stairwell Core",
                        "stairwell",
                        wing_w,
                        Float32(0.0),
                        stair_w,
                        wing_h,
                        stair_w * wing_h,
                        True,
                        False,
                    )
                )
                spec.doors.append(
                    FloorplanDoor(corr_idx, st_idx, wing_w + stair_w * Float32(0.5), wing_h, min(Float32(1.2), stair_w * Float32(0.6)), True)
                )
            else:
                wing_w = fw
            _subdivide_wing_bsp(spec, entries, south_ids, Float32(0.0), Float32(0.0), wing_w, wing_h, wing_h, corr_idx, True, seed)
        else:
            # Single-loaded corridor on the south edge (y = 0)
            spec.rooms.append(
                FloorplanRoom("C1", "Entry Corridor", "circulation", Float32(0.0), Float32(0.0), fw, cw, fw * cw, True, True)
            )
            spec.doors.append(FloorplanDoor(corr_idx, -1, fw * Float32(0.5), Float32(0.0), Float32(1.4), True))
            if want_stair and wing_h >= spec.min_corridor_width_m:
                var st_idx = len(spec.rooms)
                spec.rooms.append(
                    FloorplanRoom(
                        "ST1",
                        "Stairwell Core",
                        "stairwell",
                        wing_w,
                        cw,
                        stair_w,
                        wing_h,
                        stair_w * wing_h,
                        True,
                        False,
                    )
                )
                spec.doors.append(
                    FloorplanDoor(corr_idx, st_idx, wing_w + stair_w * Float32(0.5), cw, min(Float32(1.2), stair_w * Float32(0.6)), True)
                )
            else:
                wing_w = fw
            _subdivide_wing_bsp(spec, entries, south_ids, Float32(0.0), cw, wing_w, wing_h, cw, corr_idx, False, seed)
        return spec^

    # Double-loaded central spine corridor
    var wing_h_avail = max(Float32(2.0), fh - cw)
    var s_frac = max(Float32(0.32), min(Float32(0.68), south_a / max(Float32(1.0), south_a + north_a)))
    var south_h = wing_h_avail * s_frac
    var north_h = wing_h_avail - south_h
    var corr_y = south_h

    var corr_idx = 0
    spec.rooms.append(
        FloorplanRoom("C1", "Main Corridor", "circulation", Float32(0.0), corr_y, fw, cw, fw * cw, True, True)
    )

    # Reserve dedicated stairwell core room `ST1` at east end of south wing (leaving north wing centered for +Z entry)
    var south_wing_w = fw
    if want_stair and south_h >= spec.min_corridor_width_m and (fw - stair_w) >= Float32(3.0):
        south_wing_w = fw - stair_w
        var st_idx = len(spec.rooms)
        spec.rooms.append(
            FloorplanRoom(
                "ST1",
                "Stairwell Core",
                "stairwell",
                south_wing_w,
                Float32(0.0),
                stair_w,
                south_h,
                stair_w * south_h,
                True,
                False,
            )
        )
        var st_door_w = min(Float32(1.2), max(Float32(0.95), stair_w * Float32(0.55)))
        spec.doors.append(
            FloorplanDoor(corr_idx, st_idx, south_wing_w + stair_w * Float32(0.5), south_h, st_door_w, True)
        )

    _subdivide_wing_bsp(spec, entries, south_ids, Float32(0.0), Float32(0.0), south_wing_w, south_h, corr_y, corr_idx, True, seed + 5)
    _subdivide_wing_bsp(spec, entries, north_ids, Float32(0.0), corr_y + cw, fw, north_h, corr_y + cw, corr_idx, False, seed + 19)

    if front_entry_pos_z:
        # Place primary street exterior entrance centered on y = fh (+Z) aligned with CGA facade entry canopy
        var front_x = fw * Float32(0.5)
        var front_room = -1
        for ri in range(len(spec.rooms)):
            ref rm = spec.rooms[ri]
            if abs((rm.y + rm.h) - fh) < Float32(0.05) and front_x >= rm.x - Float32(0.05) and front_x <= rm.x + rm.w + Float32(0.05):
                front_room = ri
                break
        if front_room >= 0:
            var rm_w = spec.rooms[front_room].w
            var door_w = min(Float32(1.4), max(Float32(0.9), rm_w * Float32(0.45)))
            var door_x = max(
                spec.rooms[front_room].x + door_w * Float32(0.5) + Float32(0.15),
                min(spec.rooms[front_room].x + rm_w - door_w * Float32(0.5) - Float32(0.15), front_x),
            )
            spec.doors.append(FloorplanDoor(front_room, -1, door_x, fh, door_w, True))
        else:
            spec.doors.append(FloorplanDoor(corr_idx, -1, Float32(0.0), corr_y + cw * Float32(0.5), min(Float32(1.4), cw * Float32(0.7)), False))
    else:
        spec.doors.append(FloorplanDoor(corr_idx, -1, Float32(0.0), corr_y + cw * Float32(0.5), min(Float32(1.4), cw * Float32(0.7)), False))
    return spec^


def generate_floorplan_for_footprint(
    name: String,
    width_m: Float32,
    depth_m: Float32,
    wall_height_m: Float32 = Float32(3.2),
    room_count: Int = 5,
    seed: Int = 42,
    front_entry_pos_z: Bool = True,
) -> FloorplanSpec:
    """Convenience generator creating a balanced multi-room `FloorplanSpec` fitting `(width_m x depth_m)`."""
    var prog = FloorplanProgram(name, width_m, depth_m, wall_height_m, Float32(0.20), min(Float32(2.2), depth_m * Float32(0.24)))
    var n_rooms = max(2, min(12, room_count))
    var avail_a = max(Float32(12.0), width_m * depth_m * Float32(0.75))
    var base_a = avail_a / Float32(n_rooms)
    for i in range(n_rooms):
        var jitter = Float32(0.75) + _gen_hash01(seed, i * 29 + 3) * Float32(0.55)
        var zone = "public" if i == 0 else ("production" if (i % 3 == 1) else ("office" if (i % 3 == 2) else "service"))
        prog.rooms.append(RoomProgramEntry("Room " + String(i + 1), zone, base_a * jitter))
    return generate_floorplan(prog, seed, front_entry_pos_z)


def extract_floorplan_exterior_portals(
    spec: FloorplanSpec,
    story: Int = 0,
    story_y0: Float32 = Float32(0.0),
    door_height_m: Float32 = Float32(2.2),
) -> List[PortalSpec]:
    """Extracts centered facade `PortalSpec` openings (`face`: 0=+Z, 1=+X, 2=-Z, 3=-X) from exterior doors."""
    var portals = List[PortalSpec]()
    var hw = spec.footprint_w_m * Float32(0.5)
    var hh = spec.footprint_h_m * Float32(0.5)
    var eps = Float32(0.15)
    var dh = min(door_height_m, max(Float32(1.8), spec.wall_height_m - Float32(0.3)))
    for di in range(len(spec.doors)):
        var d = spec.doors[di]
        if d.room_b_idx >= 0:
            continue
        if abs(d.y - spec.footprint_h_m) <= eps:
            portals.append(PortalSpec(0, d.x - hw, story_y0, d.width_m, dh, story, True))
        elif abs(d.y) <= eps:
            portals.append(PortalSpec(2, hw - d.x, story_y0, d.width_m, dh, story, True))
        elif abs(d.x - spec.footprint_w_m) <= eps:
            portals.append(PortalSpec(1, hh - d.y, story_y0, d.width_m, dh, story, True))
        elif abs(d.x) <= eps:
            portals.append(PortalSpec(3, d.y - hh, story_y0, d.width_m, dh, story, True))
    return portals^


def build_multistory_floorplan_mesh(
    spec: FloorplanSpec,
    stories: Int = 1,
    door_height_m: Float32 = Float32(2.2),
    include_stairwell: Bool = True,
) -> Tuple[NativeMesh, List[PortalSpec]]:
    """Builds multi-story floorplates with carved stairwell slab openings, door-carved room partitions,
    stairwell core flights, and returns `(combined_interior_mesh, exterior_portals)` ready for
    portal-carved CGA facade shells."""
    var n_st = max(1, min(12, stories))
    var sh = max(Float32(2.4), spec.wall_height_m)
    var parts = List[NativeMesh]()
    var all_portals = List[PortalSpec]()

    # Locate dedicated stairwell core room (`zone == "stairwell"` or `id == "ST1"`) when present
    var stair_x0 = spec.footprint_w_m - min(Float32(2.4), spec.footprint_w_m * Float32(0.24)) - Float32(0.35)
    var stair_x1 = spec.footprint_w_m - Float32(0.35)
    var default_sd = min(Float32(3.6), spec.footprint_h_m * Float32(0.32))
    var stair_z0 = spec.footprint_h_m * Float32(0.5) - default_sd * Float32(0.5)
    var stair_z1 = spec.footprint_h_m * Float32(0.5) + default_sd * Float32(0.5)
    var found_stair_room = False
    for ri in range(len(spec.rooms)):
        ref rm = spec.rooms[ri]
        if rm.zone == "stairwell" or rm.id == "ST1":
            var pad = max(spec.wall_thickness_m * Float32(0.5), Float32(0.10))
            stair_x0 = rm.x + pad
            stair_x1 = rm.x + rm.w - pad
            stair_z0 = rm.y + pad
            stair_z1 = rm.y + rm.h - pad
            found_stair_room = True
            break

    var stair_w = max(Float32(0.8), stair_x1 - stair_x0)
    var stair_d = max(Float32(1.2), stair_z1 - stair_z0)
    var stair_cx = (stair_x0 + stair_x1) * Float32(0.5)
    var stair_cz = (stair_z0 + stair_z1) * Float32(0.5)
    var need_cutout = include_stairwell and n_st > 1

    for s in range(n_st):
        var y0 = Float32(s) * sh
        # Carve upper-floor slabs (s > 0) cleanly around the stairwell shaft so flights are NEVER blocked!
        var carve_slab = need_cutout and s > 0
        var floor_m = _floorplan_to_3d_mesh_impl(
            spec,
            door_height_m,
            carve_slab,
            stair_x0,
            stair_x1,
            stair_z0,
            stair_z1,
        )
        var nv = floor_m.vertex_count()
        for vi in range(nv):
            floor_m.positions[vi * 3 + 1] += y0
        parts.append(floor_m^)

        if s == 0:
            var ps = extract_floorplan_exterior_portals(spec, s, y0, door_height_m)
            for pi in range(len(ps)):
                all_portals.append(ps[pi])
        else:
            # Upper-story exterior balcony/window portals aligned above ground entry
            var hw = spec.footprint_w_m * Float32(0.5)
            all_portals.append(PortalSpec(0, Float32(0.0), y0 + Float32(0.9), min(Float32(2.0), hw * Float32(0.5)), sh * Float32(0.5), s, False))

        # Vertical stairwell core enclosure & stepped flight connecting story `s` -> `s + 1`
        if need_cutout and s < n_st - 1:
            var n_steps = 10
            var step_h = sh / Float32(n_steps)
            var flight_d = stair_d * Float32(0.86)
            var step_d = flight_d / Float32(n_steps)
            var z_start = stair_cz - flight_d * Float32(0.5)
            for k in range(n_steps):
                var sy = y0 + (Float32(k) + Float32(0.5)) * step_h
                var sz = z_start + (Float32(k) + Float32(0.5)) * step_d
                parts.append(_translated_box(stair_cx, sy, sz, stair_w * Float32(0.82), step_h, step_d))
            # Core stringer side walls (only add external shaft enclosures when no dedicated room walls exist)
            var wall_t = Float32(0.10)
            if not found_stair_room:
                parts.append(_translated_box(stair_cx - stair_w * Float32(0.5), y0 + sh * Float32(0.5), stair_cz, wall_t, sh, stair_d))
                parts.append(_translated_box(stair_cx + stair_w * Float32(0.5), y0 + sh * Float32(0.5), stair_cz, wall_t, sh, stair_d))
            else:
                # Slim interior handrail stringers along the flight
                parts.append(_translated_box(stair_cx - stair_w * Float32(0.43), y0 + sh * Float32(0.5), stair_cz, Float32(0.06), sh, flight_d))
                parts.append(_translated_box(stair_cx + stair_w * Float32(0.43), y0 + sh * Float32(0.5), stair_cz, Float32(0.06), sh, flight_d))

    var combined = merge(parts) if len(parts) > 0 else NativeMesh()
    return (combined^, all_portals^)

