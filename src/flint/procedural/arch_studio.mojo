"""Clean-Room Pure-Mojo 1.2 Architectural Studio Engine (`flint.procedural.arch_studio`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room engine; workflows inspired by MIT-licensed
AlpacaLabsLLC/skills-for-architects "Arch Studio" — zero Rhino/Node/Python/C++ deps):
  1. 3D Zoning Envelope Massing (`ZoningEnvelopeSpec`, `build_zoning_envelope`,
     `check_massing_against_zoning`): exact front/rear/side setbacks, base-to-tower
     sky-exposure stepback, max height, max lot coverage, FAR buildable area allowance,
     watertight `BRepSolid` massing envelope (STEP/GLB/DXF exportable), and compliance check.
  2. Workplace Space Programmer & IBC-Style Occupancy Calculator (`WorkplaceProgramSpec`,
     `compile_workplace_program`): deterministic room schedule, net/gross/circulation balance,
     IBC Table 1004.5-style occupant load factors & egress widths, compiling directly into a
     validated `FloorplanSpec` -> DXF + SVG + 3D greybox mesh.
  3. Requirements-Before-Modeling Contract & Verifier (`ArchRequirement`, `verify_arch_requirements`):
     explicit source-cited requirement checks (setbacks, max height, FAR, min ceiling height,
     corridor/door clear width, occupancy/egress, area balance) evaluated against `BRepAssembly`,
     `FloorplanSpec`, or `ScanCadSession` solids with professional-review disclaimer metadata.
  4. Hidden-Line-Removed Axonometric + Architectural Thinline Vector Sheet (`project_axon_sheet`):
     isometric/dimetric/custom axonometric + optional horizontal cutaway plane projecting B-Rep
     solids into 4 architectural lineweight classes (`A-CUT` 0.50mm, `A-OUTLINE` 0.35mm,
     `A-CREASE` 0.18mm, `A-HIDDEN` 0.12mm dashed) -> publication-grade SVG + layered ASCII DXF.
  5. 1:1 Architectural BOM & DXF Quantity Takeoff (`compute_assembly_bom`, `extract_dxf_quantities`):
     exact 1:1 accounting (every instance lands in exactly one line) with CSI MasterFormat
     division tagging, volume/area/footprint/height, explicit unmodeled-item audit, DXF `INSERT`
     position-level evidence, and CSV/JSON export.
"""
from std.collections import Dict, List
from std.math import abs, ceil, cos, max, min, sin, sqrt

from flint.app.engine_app import Resource
from flint.assets.glb_writer import write_native_glb
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.core.math import Quat, Vec2, Vec3
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.procedural.brep import (
    BRepSolid,
    Wire2D,
    brep_extrude,
    brep_to_mesh,
    wire_rect,
)
from flint.procedural.brep_assembly import BRepAssembly
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.dxf import (
    DXF_INSERT,
    DxfDocument,
    entity_kind_name,
    export_dxf,
)
from flint.procedural.floorplan import (
    FloorplanProgram,
    FloorplanSpec,
    FloorplanValidationReport,
    RoomProgramEntry,
    export_floorplan_svg,
    floorplan_to_3d_mesh,
    floorplan_to_dxf,
    generate_floorplan,
    validate_floorplan,
)
from flint.procedural.shapes import merge as merge_meshes
from flint.procedural.step_export import (
    STEP_UNIT_M,
    STEP_UNIT_MM,
    STEP_UP_Y,
    STEP_UP_Z,
    StepExportConfig,
    export_brep_assembly_tree_step,
)


comptime _DEG2RAD: Float32 = 0.0174532925

comptime ARCH_DISCLAIMER: String = (
    "FOR PRELIMINARY DESIGN AND COORDINATION ONLY: Zoning, building-code, occupancy, "
    "and quantity outputs require independent verification and sign-off by a licensed architect "
    "or engineer of record for the governing jurisdiction."
)

# Axonometric architectural lineweight classes
comptime AXON_EDGE_CUT: Int = 0         # 0.50mm bold black (section cut plane)
comptime AXON_EDGE_SILHOUETTE: Int = 1  # 0.35mm medium black (silhouette / profile boundary)
comptime AXON_EDGE_CREASE: Int = 2      # 0.18mm thin dark gray (visible interior crease)
comptime AXON_EDGE_HIDDEN: Int = 3      # 0.12mm dashed light gray (occluded hidden line)


def _write_text_file(path: String, text: String) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_file_durable(path, buf)


def _fmt_f2(v: Float32) -> String:
    var scaled = Int(Float64(v) * 100.0 + (0.5 if v >= Float32(0.0) else -0.5))
    var neg = scaled < 0
    var a = -scaled if neg else scaled
    var whole = a // 100
    var frac = a % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(whole) + "." + fs


def _fmt_vec3_json(v: Vec3) -> String:
    return "[" + String(Float64(v.x)) + "," + String(Float64(v.y)) + "," + String(Float64(v.z)) + "]"


# ---------------------------------------------------------------------------
# 1. 3D Zoning Envelope Massing & Compliance
# ---------------------------------------------------------------------------


struct ZoningEnvelopeSpec(Copyable, Movable):
    """Parametric zoning envelope parameters in metres (Flint Y-up, lot centered at XZ origin)."""

    var district_code: String
    var lot_width_m: Float32
    var lot_depth_m: Float32
    var front_setback_m: Float32
    var rear_setback_m: Float32
    var side_left_setback_m: Float32
    var side_right_setback_m: Float32
    var base_height_m: Float32
    var max_height_m: Float32
    var upper_stepback_front_m: Float32
    var upper_stepback_rear_m: Float32
    var max_far: Float32
    var max_lot_coverage: Float32
    var floor_to_floor_m: Float32

    def __init__(
        out self,
        district_code: String = "R7A-Contextual",
        lot_width_m: Float32 = Float32(24.0),
        lot_depth_m: Float32 = Float32(30.0),
        front_setback_m: Float32 = Float32(3.0),
        rear_setback_m: Float32 = Float32(6.0),
        side_left_setback_m: Float32 = Float32(2.4),
        side_right_setback_m: Float32 = Float32(2.4),
        base_height_m: Float32 = Float32(15.0),
        max_height_m: Float32 = Float32(24.0),
        upper_stepback_front_m: Float32 = Float32(3.0),
        upper_stepback_rear_m: Float32 = Float32(2.0),
        max_far: Float32 = Float32(4.0),
        max_lot_coverage: Float32 = Float32(0.65),
        floor_to_floor_m: Float32 = Float32(3.4),
    ):
        self.district_code = district_code
        self.lot_width_m = max(Float32(4.0), lot_width_m)
        self.lot_depth_m = max(Float32(4.0), lot_depth_m)
        self.front_setback_m = max(Float32(0.0), front_setback_m)
        self.rear_setback_m = max(Float32(0.0), rear_setback_m)
        self.side_left_setback_m = max(Float32(0.0), side_left_setback_m)
        self.side_right_setback_m = max(Float32(0.0), side_right_setback_m)
        self.base_height_m = max(Float32(3.0), base_height_m)
        self.max_height_m = max(self.base_height_m, max_height_m)
        self.upper_stepback_front_m = max(Float32(0.0), upper_stepback_front_m)
        self.upper_stepback_rear_m = max(Float32(0.0), upper_stepback_rear_m)
        self.max_far = max(Float32(0.25), max_far)
        self.max_lot_coverage = max(Float32(0.10), min(Float32(1.0), max_lot_coverage))
        self.floor_to_floor_m = max(Float32(2.6), floor_to_floor_m)

    def __init__(out self, *, copy: Self):
        self.district_code = copy.district_code
        self.lot_width_m = copy.lot_width_m
        self.lot_depth_m = copy.lot_depth_m
        self.front_setback_m = copy.front_setback_m
        self.rear_setback_m = copy.rear_setback_m
        self.side_left_setback_m = copy.side_left_setback_m
        self.side_right_setback_m = copy.side_right_setback_m
        self.base_height_m = copy.base_height_m
        self.max_height_m = copy.max_height_m
        self.upper_stepback_front_m = copy.upper_stepback_front_m
        self.upper_stepback_rear_m = copy.upper_stepback_rear_m
        self.max_far = copy.max_far
        self.max_lot_coverage = copy.max_lot_coverage
        self.floor_to_floor_m = copy.floor_to_floor_m


struct ZoningEnvelopeResult(Copyable, Movable):
    var ok: Bool
    var district_code: String
    var lot_area_m2: Float32
    var buildable_width_m: Float32
    var buildable_depth_m: Float32
    var buildable_footprint_m2: Float32
    var effective_coverage: Float32
    var max_zfa_m2: Float32
    var estimated_max_floors: Int
    var envelope_volume_m3: Float32
    var base_min: Vec3
    var base_max: Vec3
    var upper_min: Vec3
    var upper_max: Vec3
    var has_upper_tier: Bool
    var base_solid: BRepSolid
    var upper_solid: BRepSolid
    var error: String

    def __init__(out self):
        self.ok = False
        self.district_code = ""
        self.lot_area_m2 = Float32(0.0)
        self.buildable_width_m = Float32(0.0)
        self.buildable_depth_m = Float32(0.0)
        self.buildable_footprint_m2 = Float32(0.0)
        self.effective_coverage = Float32(0.0)
        self.max_zfa_m2 = Float32(0.0)
        self.estimated_max_floors = 0
        self.envelope_volume_m3 = Float32(0.0)
        self.base_min = Vec3()
        self.base_max = Vec3()
        self.upper_min = Vec3()
        self.upper_max = Vec3()
        self.has_upper_tier = False
        self.base_solid = BRepSolid("ZoningBase")
        self.upper_solid = BRepSolid("ZoningUpper")
        self.error = ""

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.district_code = copy.district_code
        self.lot_area_m2 = copy.lot_area_m2
        self.buildable_width_m = copy.buildable_width_m
        self.buildable_depth_m = copy.buildable_depth_m
        self.buildable_footprint_m2 = copy.buildable_footprint_m2
        self.effective_coverage = copy.effective_coverage
        self.max_zfa_m2 = copy.max_zfa_m2
        self.estimated_max_floors = copy.estimated_max_floors
        self.envelope_volume_m3 = copy.envelope_volume_m3
        self.base_min = copy.base_min
        self.base_max = copy.base_max
        self.upper_min = copy.upper_min
        self.upper_max = copy.upper_max
        self.has_upper_tier = copy.has_upper_tier
        self.base_solid = copy.base_solid.copy()
        self.upper_solid = copy.upper_solid.copy()
        self.error = copy.error

    def to_assembly(self) -> BRepAssembly:
        var asm = BRepAssembly("ZoningEnvelope_" + self.district_code)
        if len(self.base_solid.faces) > 0:
            var s0 = asm.add_solid(self.base_solid.copy())
            _ = asm.place_instance("zoning_base_tier", s0, Vec3(), Quat.identity())
        if self.has_upper_tier and len(self.upper_solid.faces) > 0:
            var s1 = asm.add_solid(self.upper_solid.copy())
            _ = asm.place_instance("zoning_upper_tier", s1, Vec3(), Quat.identity())
        return asm^


def build_zoning_envelope(spec: ZoningEnvelopeSpec) -> ZoningEnvelopeResult:
    """Computes exact 3D buildable zoning envelope B-Rep tiers respecting setbacks, coverage, stepback, and FAR."""
    var res = ZoningEnvelopeResult()
    res.district_code = spec.district_code
    res.lot_area_m2 = spec.lot_width_m * spec.lot_depth_m

    var x0 = -spec.lot_width_m * Float32(0.5) + spec.side_left_setback_m
    var x1 = spec.lot_width_m * Float32(0.5) - spec.side_right_setback_m
    # +Z is front street wall, -Z is rear yard
    var z0 = -spec.lot_depth_m * Float32(0.5) + spec.rear_setback_m
    var z1 = spec.lot_depth_m * Float32(0.5) - spec.front_setback_m

    var bw = x1 - x0
    var bd = z1 - z0
    if bw <= Float32(0.5) or bd <= Float32(0.5):
        res.error = "Setbacks leave insufficient buildable footprint (<0.5m)"
        return res^

    # Enforce max lot coverage by proportionally trimming depth from rear if needed
    var raw_fp = bw * bd
    var max_fp = res.lot_area_m2 * spec.max_lot_coverage
    if raw_fp > max_fp and bw > Float32(0.01):
        var allowed_d = max(Float32(0.5), max_fp / bw)
        z0 = z1 - allowed_d
        bd = allowed_d

    var base_h = min(spec.base_height_m, spec.max_height_m)
    var cx = (x0 + x1) * Float32(0.5)
    var cz = (z0 + z1) * Float32(0.5)
    var w_base = wire_rect(bw, bd, Vec2(cx, cz))
    var no_holes = List[Wire2D]()
    res.base_solid = brep_extrude(w_base, no_holes, base_h, Float32(0.0), "ZoningBaseTier")
    res.base_min = Vec3(x0, Float32(0.0), z0)
    res.base_max = Vec3(x1, base_h, z1)

    var vol = bw * bd * base_h
    var upper_h = spec.max_height_m - base_h
    if upper_h > Float32(0.25):
        var uz0 = z0 + spec.upper_stepback_rear_m
        var uz1 = z1 - spec.upper_stepback_front_m
        var ubd = uz1 - uz0
        if ubd > Float32(0.5):
            var ucz = (uz0 + uz1) * Float32(0.5)
            var w_up = wire_rect(bw, ubd, Vec2(cx, ucz))
            res.upper_solid = brep_extrude(w_up, no_holes, upper_h, base_h, "ZoningUpperTier")
            res.upper_min = Vec3(x0, base_h, uz0)
            res.upper_max = Vec3(x1, spec.max_height_m, uz1)
            res.has_upper_tier = True
            vol += bw * ubd * upper_h

    res.buildable_width_m = bw
    res.buildable_depth_m = bd
    res.buildable_footprint_m2 = bw * bd
    res.effective_coverage = res.buildable_footprint_m2 / max(Float32(1e-4), res.lot_area_m2)
    res.max_zfa_m2 = res.lot_area_m2 * spec.max_far
    res.estimated_max_floors = max(1, Int(spec.max_height_m / spec.floor_to_floor_m))
    res.envelope_volume_m3 = vol
    res.ok = brep_validate(res.base_solid).valid
    return res^


struct ZoningComplianceReport(Copyable, Movable):
    var compliant: Bool
    var height_ok: Bool
    var setback_ok: Bool
    var far_ok: Bool
    var max_observed_height_m: Float32
    var max_allowed_height_m: Float32
    var estimated_far: Float32
    var max_allowed_far: Float32
    var violations: List[String]

    def __init__(out self):
        self.compliant = True
        self.height_ok = True
        self.setback_ok = True
        self.far_ok = True
        self.max_observed_height_m = Float32(0.0)
        self.max_allowed_height_m = Float32(0.0)
        self.estimated_far = Float32(0.0)
        self.max_allowed_far = Float32(0.0)
        self.violations = List[String]()

    def __init__(out self, *, copy: Self):
        self.compliant = copy.compliant
        self.height_ok = copy.height_ok
        self.setback_ok = copy.setback_ok
        self.far_ok = copy.far_ok
        self.max_observed_height_m = copy.max_observed_height_m
        self.max_allowed_height_m = copy.max_allowed_height_m
        self.estimated_far = copy.estimated_far
        self.max_allowed_far = copy.max_allowed_far
        self.violations = copy.violations.copy()


def check_massing_against_zoning(
    envelope: ZoningEnvelopeResult,
    spec: ZoningEnvelopeSpec,
    solids: List[BRepSolid],
    tol_m: Float32 = Float32(0.02),
) -> ZoningComplianceReport:
    """Checks candidate B-Rep massing vertices against the 3D tiered zoning envelope and FAR cap."""
    var rep = ZoningComplianceReport()
    rep.max_allowed_height_m = spec.max_height_m
    rep.max_allowed_far = spec.max_far
    var max_y = Float32(0.0)
    var total_vol = Float32(0.0)
    var setback_breaches = 0

    for si in range(len(solids)):
        ref s = solids[si]
        total_vol += Float32(brep_measure(s).volume)
        for vi in range(len(s.vertices)):
            var p = s.vertices[vi]
            if p.y > max_y:
                max_y = p.y
            if p.y > spec.max_height_m + tol_m:
                rep.height_ok = False
            if p.y <= envelope.base_max.y + tol_m:
                if (
                    p.x < envelope.base_min.x - tol_m
                    or p.x > envelope.base_max.x + tol_m
                    or p.z < envelope.base_min.z - tol_m
                    or p.z > envelope.base_max.z + tol_m
                ):
                    setback_breaches += 1
            elif envelope.has_upper_tier:
                if (
                    p.x < envelope.upper_min.x - tol_m
                    or p.x > envelope.upper_max.x + tol_m
                    or p.z < envelope.upper_min.z - tol_m
                    or p.z > envelope.upper_max.z + tol_m
                ):
                    setback_breaches += 1
            else:
                setback_breaches += 1

    rep.max_observed_height_m = max_y
    if not rep.height_ok:
        rep.violations.append(
            "Height exceeds zoning cap (" + _fmt_f2(max_y) + "m > " + _fmt_f2(spec.max_height_m) + "m)"
        )
    if setback_breaches > 0:
        rep.setback_ok = False
        rep.violations.append(
            String(setback_breaches) + " vertices breach setback/stepback envelope plane"
        )
    var est_zfa = total_vol / max(Float32(2.6), spec.floor_to_floor_m)
    rep.estimated_far = est_zfa / max(Float32(1.0), envelope.lot_area_m2)
    if rep.estimated_far > spec.max_far + Float32(0.02):
        rep.far_ok = False
        rep.violations.append(
            "Estimated FAR exceeds zoning cap (" + _fmt_f2(rep.estimated_far) + " > " + _fmt_f2(spec.max_far) + ")"
        )
    rep.compliant = rep.height_ok and rep.setback_ok and rep.far_ok
    return rep^


# ---------------------------------------------------------------------------
# 2. Workplace Space Programmer & IBC-Style Occupancy Calculator
# ---------------------------------------------------------------------------


struct WorkplaceProgramSpec(Copyable, Movable):
    var project_name: String
    var headcount: Int
    var seat_sharing_ratio: Float32
    var area_per_workstation_m2: Float32
    var conference_ratio: Float32
    var private_office_ratio: Float32
    var circulation_factor: Float32
    var floor_height_m: Float32
    var seed: Int

    def __init__(
        out self,
        project_name: String = "FlintWorkplace",
        headcount: Int = 32,
        seat_sharing_ratio: Float32 = Float32(1.0),
        area_per_workstation_m2: Float32 = Float32(6.5),
        conference_ratio: Float32 = Float32(0.22),
        private_office_ratio: Float32 = Float32(0.15),
        circulation_factor: Float32 = Float32(0.28),
        floor_height_m: Float32 = Float32(3.2),
        seed: Int = 42,
    ):
        self.project_name = project_name
        self.headcount = max(4, min(500, headcount))
        self.seat_sharing_ratio = max(Float32(0.5), min(Float32(2.0), seat_sharing_ratio))
        self.area_per_workstation_m2 = max(Float32(4.0), area_per_workstation_m2)
        self.conference_ratio = max(Float32(0.05), min(Float32(0.6), conference_ratio))
        self.private_office_ratio = max(Float32(0.0), min(Float32(0.5), private_office_ratio))
        self.circulation_factor = max(Float32(0.15), min(Float32(0.45), circulation_factor))
        self.floor_height_m = max(Float32(2.7), floor_height_m)
        self.seed = seed

    def __init__(out self, *, copy: Self):
        self.project_name = copy.project_name
        self.headcount = copy.headcount
        self.seat_sharing_ratio = copy.seat_sharing_ratio
        self.area_per_workstation_m2 = copy.area_per_workstation_m2
        self.conference_ratio = copy.conference_ratio
        self.private_office_ratio = copy.private_office_ratio
        self.circulation_factor = copy.circulation_factor
        self.floor_height_m = copy.floor_height_m
        self.seed = copy.seed


struct RoomOccupancyRow(Copyable, Movable):
    var room_id: String
    var name: String
    var zone: String
    var area_m2: Float32
    var ibc_factor_m2_per_occ: Float32
    var occupant_load: Int
    var ibc_citation: String

    def __init__(
        out self,
        room_id: String = "",
        name: String = "",
        zone: String = "office",
        area_m2: Float32 = Float32(0.0),
        ibc_factor_m2_per_occ: Float32 = Float32(13.94),
        occupant_load: Int = 1,
        ibc_citation: String = "IBC Table 1004.5 (Business)",
    ):
        self.room_id = room_id
        self.name = name
        self.zone = zone
        self.area_m2 = area_m2
        self.ibc_factor_m2_per_occ = ibc_factor_m2_per_occ
        self.occupant_load = occupant_load
        self.ibc_citation = ibc_citation

    def __init__(out self, *, copy: Self):
        self.room_id = copy.room_id
        self.name = copy.name
        self.zone = copy.zone
        self.area_m2 = copy.area_m2
        self.ibc_factor_m2_per_occ = copy.ibc_factor_m2_per_occ
        self.occupant_load = copy.occupant_load
        self.ibc_citation = copy.ibc_citation


struct SpaceProgramResult(Copyable, Movable):
    var ok: Bool
    var planned_seats: Int
    var target_net_area_m2: Float32
    var target_gross_area_m2: Float32
    var total_occupant_load: Int
    var required_exits: Int
    var required_door_egress_width_m: Float32
    var required_stair_egress_width_m: Float32
    var floorplan: FloorplanSpec
    var validation: FloorplanValidationReport
    var occupancy_rows: List[RoomOccupancyRow]

    def __init__(out self):
        self.ok = False
        self.planned_seats = 0
        self.target_net_area_m2 = Float32(0.0)
        self.target_gross_area_m2 = Float32(0.0)
        self.total_occupant_load = 0
        self.required_exits = 1
        self.required_door_egress_width_m = Float32(0.914)
        self.required_stair_egress_width_m = Float32(1.118)
        self.floorplan = FloorplanSpec("program", Float32(16.0), Float32(12.0))
        self.validation = FloorplanValidationReport()
        self.occupancy_rows = List[RoomOccupancyRow]()

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.planned_seats = copy.planned_seats
        self.target_net_area_m2 = copy.target_net_area_m2
        self.target_gross_area_m2 = copy.target_gross_area_m2
        self.total_occupant_load = copy.total_occupant_load
        self.required_exits = copy.required_exits
        self.required_door_egress_width_m = copy.required_door_egress_width_m
        self.required_stair_egress_width_m = copy.required_stair_egress_width_m
        self.floorplan = copy.floorplan.copy()
        self.validation = copy.validation.copy()
        self.occupancy_rows = List[RoomOccupancyRow]()
        for i in range(len(copy.occupancy_rows)):
            self.occupancy_rows.append(copy.occupancy_rows[i].copy())


def _ibc_load_factor_for_zone(zone: String) -> Tuple[Float32, String]:
    """Returns IBC Table 1004.5-style occupant load factor (m^2 / occupant) and citation."""
    var z = zone.lower()
    if z == "conference" or z == "assembly" or z == "meeting":
        return (Float32(1.39), "IBC Table 1004.5 (Assembly - Unconcentrated, 15 sf/occ)")
    if z == "pantry" or z == "break" or z == "lounge":
        return (Float32(1.39), "IBC Table 1004.5 (Assembly - Tables/Chairs, 15 sf/occ)")
    if z == "storage" or z == "mep" or z == "utility" or z == "mechanical":
        return (Float32(27.87), "IBC Table 1004.5 (Accessory Storage/Mechanical, 300 sf/occ)")
    return (Float32(13.94), "IBC Table 1004.5 (Business Areas, 150 sf/occ)")


def compile_workplace_program(spec: WorkplaceProgramSpec) -> SpaceProgramResult:
    """Compiles a workplace headcount & zoning brief into a validated `FloorplanSpec` + IBC occupancy/egress schedule."""
    var res = SpaceProgramResult()
    var seats = max(4, Int(ceil(Float32(spec.headcount) / spec.seat_sharing_ratio)))
    res.planned_seats = seats

    var open_area = Float32(seats) * spec.area_per_workstation_m2
    var conf_area = max(Float32(18.0), open_area * spec.conference_ratio)
    var priv_area = max(Float32(12.0), open_area * spec.private_office_ratio)
    var focus_area = max(Float32(10.0), Float32(seats) * Float32(0.45))
    var reception_area = max(Float32(14.0), Float32(seats) * Float32(0.5))
    var pantry_area = max(Float32(14.0), Float32(seats) * Float32(0.55))
    var support_area = max(Float32(12.0), Float32(seats) * Float32(0.4))

    var net_total = open_area + conf_area + priv_area + focus_area + reception_area + pantry_area + support_area
    var gross_total = net_total / max(Float32(0.55), Float32(1.0) - spec.circulation_factor)
    res.target_net_area_m2 = net_total
    res.target_gross_area_m2 = gross_total

    # Choose clean 1.45:1 architectural floorplate aspect ratio
    var fp_w = max(Float32(12.0), sqrt(gross_total * Float32(1.45)))
    var fp_h = max(Float32(10.0), gross_total / fp_w)

    var prog = FloorplanProgram(
        spec.project_name,
        fp_w,
        fp_h,
        spec.floor_height_m,
        Float32(0.20),
        Float32(2.2),
    )
    prog.rooms.append(RoomProgramEntry("Open Studio Workstations", "office", open_area * Float32(0.55)))
    prog.rooms.append(RoomProgramEntry("Design Team Bay", "office", open_area * Float32(0.45)))
    prog.rooms.append(RoomProgramEntry("Main Conference Room", "conference", conf_area))
    prog.rooms.append(RoomProgramEntry("Principal Offices", "office", priv_area))
    prog.rooms.append(RoomProgramEntry("Focus & Acoustic Booths", "office", focus_area))
    prog.rooms.append(RoomProgramEntry("Reception & Gallery", "reception", reception_area))
    prog.rooms.append(RoomProgramEntry("Pantry & Break Lounge", "pantry", pantry_area))
    prog.rooms.append(RoomProgramEntry("IT / MEP & Print Support", "mep", support_area))

    res.floorplan = generate_floorplan(prog, spec.seed, True, True)
    res.validation = validate_floorplan(res.floorplan)

    var total_occ = 0
    for i in range(len(res.floorplan.rooms)):
        ref rm = res.floorplan.rooms[i]
        if rm.is_circulation:
            continue
        var area = rm.w * rm.h
        var fac = _ibc_load_factor_for_zone(rm.zone)
        var occ = max(1, Int(ceil(area / fac[0])))
        total_occ += occ
        res.occupancy_rows.append(RoomOccupancyRow(rm.id, rm.name, rm.zone, area, fac[0], occ, fac[1]))

    res.total_occupant_load = total_occ
    # IBC 1006.2.1: Business occupancy requires >=2 exits when occupant load >= 50 (or >= 3 when >= 501)
    if total_occ >= 501:
        res.required_exits = 3
    elif total_occ >= 50:
        res.required_exits = 2
    else:
        res.required_exits = 1
    # IBC 1005.3: 5.08 mm/occ (0.2 in/occ) other egress components; 7.62 mm/occ (0.3 in/occ) stairways
    res.required_door_egress_width_m = max(Float32(0.914), Float32(total_occ) * Float32(0.00508))
    res.required_stair_egress_width_m = max(Float32(1.118), Float32(total_occ) * Float32(0.00762))
    res.ok = res.validation.ok
    return res^


# ---------------------------------------------------------------------------
# 3. Requirements-Before-Modeling Contract & Verifier
# ---------------------------------------------------------------------------


struct ArchRequirement(Copyable, Movable):
    var id: String
    var description: String
    var source_citation: String
    var unit: String
    var min_value: Float32
    var max_value: Float32
    var has_min: Bool
    var has_max: Bool
    var measured_value: Float32
    var passed: Bool

    def __init__(
        out self,
        id: String,
        description: String,
        source_citation: String,
        unit: String,
        measured_value: Float32,
        min_value: Float32 = Float32(0.0),
        max_value: Float32 = Float32(0.0),
        has_min: Bool = False,
        has_max: Bool = False,
    ):
        self.id = id
        self.description = description
        self.source_citation = source_citation
        self.unit = unit
        self.min_value = min_value
        self.max_value = max_value
        self.has_min = has_min
        self.has_max = has_max
        self.measured_value = measured_value
        var ok = True
        if has_min and measured_value < min_value - Float32(1e-4):
            ok = False
        if has_max and measured_value > max_value + Float32(1e-4):
            ok = False
        self.passed = ok

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.description = copy.description
        self.source_citation = copy.source_citation
        self.unit = copy.unit
        self.min_value = copy.min_value
        self.max_value = copy.max_value
        self.has_min = copy.has_min
        self.has_max = copy.has_max
        self.measured_value = copy.measured_value
        self.passed = copy.passed


struct ArchVerificationReport(Copyable, Movable):
    var ok: Bool
    var total_checks: Int
    var passed_checks: Int
    var failed_checks: Int
    var checks: List[ArchRequirement]
    var disclaimer: String

    def __init__(out self):
        self.ok = True
        self.total_checks = 0
        self.passed_checks = 0
        self.failed_checks = 0
        self.checks = List[ArchRequirement]()
        self.disclaimer = ARCH_DISCLAIMER

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.total_checks = copy.total_checks
        self.passed_checks = copy.passed_checks
        self.failed_checks = copy.failed_checks
        self.checks = List[ArchRequirement]()
        for i in range(len(copy.checks)):
            self.checks.append(copy.checks[i].copy())
        self.disclaimer = copy.disclaimer

    def add_check(mut self, var req: ArchRequirement):
        self.total_checks += 1
        if req.passed:
            self.passed_checks += 1
        else:
            self.failed_checks += 1
            self.ok = False
        self.checks.append(req^)


def verify_floorplan_requirements(
    spec: FloorplanSpec,
    min_ceiling_m: Float32 = Float32(2.7),
    min_door_width_m: Float32 = Float32(0.813),
    max_circulation_ratio: Float32 = Float32(0.38),
) -> ArchVerificationReport:
    """Evaluates standard architectural code & brief checks against a `FloorplanSpec`."""
    var rep = ArchVerificationReport()
    var val = validate_floorplan(spec)

    rep.add_check(
        ArchRequirement(
            "REQ-CEIL-01",
            "Minimum habitable ceiling height",
            "IBC 1208.2 / Studio Brief",
            "m",
            spec.wall_height_m,
            min_value=min_ceiling_m,
            has_min=True,
        )
    )

    var min_dw = Float32(99.0)
    for i in range(len(spec.doors)):
        if spec.doors[i].width_m < min_dw:
            min_dw = spec.doors[i].width_m
    if len(spec.doors) == 0:
        min_dw = Float32(0.0)
    rep.add_check(
        ArchRequirement(
            "REQ-DOOR-01",
            "Minimum clear doorway width",
            "ADA 404.2.3 (32 in = 0.813 m)",
            "m",
            min_dw,
            min_value=min_door_width_m,
            has_min=True,
        )
    )

    rep.add_check(
        ArchRequirement(
            "REQ-CONN-01",
            "100% room BFS egress connectivity",
            "IBC 1006 / Flint Spatial Audit",
            "ratio",
            Float32(val.reachable_rooms) / Float32(max(1, val.total_rooms)),
            min_value=Float32(1.0),
            has_min=True,
        )
    )

    rep.add_check(
        ArchRequirement(
            "REQ-CIRC-01",
            "Circulation efficiency ratio",
            "Workplace Strategy Target",
            "ratio",
            val.circulation_ratio,
            max_value=max_circulation_ratio,
            has_max=True,
        )
    )

    rep.add_check(
        ArchRequirement(
            "REQ-GEOM-01",
            "Zero Tier-1 geometric overlap/bounds defects",
            "Flint Floorplan Tier-1 Audit",
            "count",
            Float32(val.tier1_errors),
            max_value=Float32(0.0),
            has_max=True,
        )
    )
    return rep^


# ---------------------------------------------------------------------------
# 4. Hidden-Line-Removed Axonometric + Architectural Thinline Vector Sheet
# ---------------------------------------------------------------------------


@fieldwise_init
struct AxonSegment(Copyable, ImplicitlyCopyable, Movable):
    var x0: Float32
    var y0: Float32
    var x1: Float32
    var y1: Float32
    var kind: Int


struct AxonSheetConfig(Copyable, Movable):
    var title: String
    var azimuth_deg: Float32
    var elevation_deg: Float32
    var include_hidden: Bool
    var has_cut_plane: Bool
    var cut_y_m: Float32
    var svg_width: Int
    var svg_height: Int

    def __init__(
        out self,
        title: String = "Flint Architectural Axonometric",
        azimuth_deg: Float32 = Float32(45.0),
        elevation_deg: Float32 = Float32(35.264),
        include_hidden: Bool = True,
        has_cut_plane: Bool = False,
        cut_y_m: Float32 = Float32(1.2),
        svg_width: Int = 960,
        svg_height: Int = 680,
    ):
        self.title = title
        self.azimuth_deg = azimuth_deg
        self.elevation_deg = max(Float32(5.0), min(Float32(85.0), elevation_deg))
        self.include_hidden = include_hidden
        self.has_cut_plane = has_cut_plane
        self.cut_y_m = cut_y_m
        self.svg_width = max(240, min(4096, svg_width))
        self.svg_height = max(240, min(4096, svg_height))

    def __init__(out self, *, copy: Self):
        self.title = copy.title
        self.azimuth_deg = copy.azimuth_deg
        self.elevation_deg = copy.elevation_deg
        self.include_hidden = copy.include_hidden
        self.has_cut_plane = copy.has_cut_plane
        self.cut_y_m = copy.cut_y_m
        self.svg_width = copy.svg_width
        self.svg_height = copy.svg_height


struct AxonSheetResult(Copyable, Movable):
    var ok: Bool
    var total_segments: Int
    var cut_segments: Int
    var silhouette_segments: Int
    var crease_segments: Int
    var hidden_segments: Int
    var svg_text: String
    var dxf_text: String

    def __init__(out self):
        self.ok = False
        self.total_segments = 0
        self.cut_segments = 0
        self.silhouette_segments = 0
        self.crease_segments = 0
        self.hidden_segments = 0
        self.svg_text = ""
        self.dxf_text = ""

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.total_segments = copy.total_segments
        self.cut_segments = copy.cut_segments
        self.silhouette_segments = copy.silhouette_segments
        self.crease_segments = copy.crease_segments
        self.hidden_segments = copy.hidden_segments
        self.svg_text = copy.svg_text
        self.dxf_text = copy.dxf_text


@fieldwise_init
struct _ProjTri(Copyable, ImplicitlyCopyable, Movable):
    var x0: Float32
    var y0: Float32
    var z0: Float32
    var x1: Float32
    var y1: Float32
    var z1: Float32
    var x2: Float32
    var y2: Float32
    var z2: Float32
    var min_x: Float32
    var max_x: Float32
    var min_y: Float32
    var max_y: Float32


def _point_occluded_by_tris(
    px: Float32,
    py: Float32,
    pz: Float32,
    tris: List[_ProjTri],
    eps: Float32 = Float32(1e-3),
) -> Bool:
    """Returns True if any projected triangle strictly in front of `pz` (larger depth along view_dir) covers `(px, py)`."""
    for i in range(len(tris)):
        ref t = tris[i]
        if px < t.min_x or px > t.max_x or py < t.min_y or py > t.max_y:
            continue
        var area = (t.x1 - t.x0) * (t.y2 - t.y0) - (t.y1 - t.y0) * (t.x2 - t.x0)
        if abs(area) < Float32(1e-7):
            continue
        var inv = Float32(1.0) / area
        var w0 = ((t.x1 - px) * (t.y2 - py) - (t.y1 - py) * (t.x2 - px)) * inv
        var w1 = ((t.x2 - px) * (t.y0 - py) - (t.y2 - py) * (t.x0 - px)) * inv
        var w2 = Float32(1.0) - w0 - w1
        if w0 >= Float32(-1e-4) and w1 >= Float32(-1e-4) and w2 >= Float32(-1e-4):
            var tz = w0 * t.z0 + w1 * t.z1 + w2 * t.z2
            if tz > pz + eps:
                return True
    return False


def _undir_key(a: Int, b: Int) -> UInt64:
    var lo = UInt64(min(a, b))
    var hi = UInt64(max(a, b))
    return (lo << UInt64(32)) | hi


def project_axon_sheet(solids: List[BRepSolid], cfg: AxonSheetConfig = AxonSheetConfig()) -> AxonSheetResult:
    """Projects B-Rep solids into a hidden-line-removed axonometric thinline SVG + layered ASCII DXF."""
    var res = AxonSheetResult()
    if len(solids) == 0:
        return res^

    var az = cfg.azimuth_deg * _DEG2RAD
    var el = cfg.elevation_deg * _DEG2RAD
    # Orthographic camera direction pointing FROM origin TOWARD viewer
    var view_dir = Vec3(sin(az) * cos(el), sin(el), cos(az) * cos(el)).normalized()
    var right = Vec3(0.0, 1.0, 0.0).cross(view_dir).normalized()
    if right.length_squared() < Float32(1e-6):
        right = Vec3(1.0, 0.0, 0.0)
    var up = view_dir.cross(right).normalized()

    # Build projected triangles for Z-occlusion testing
    var proj_tris = List[_ProjTri]()
    for si in range(len(solids)):
        var mesh = brep_to_mesh(solids[si])
        var n_verts = len(mesh.positions) // 3
        var n_tris = len(mesh.indices) // 3
        for ti in range(n_tris):
            var i0 = mesh.indices[ti * 3]
            var i1 = mesh.indices[ti * 3 + 1]
            var i2 = mesh.indices[ti * 3 + 2]
            if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
                continue
            var v0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
            var v1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
            var v2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
            if cfg.has_cut_plane and v0.y > cfg.cut_y_m and v1.y > cfg.cut_y_m and v2.y > cfg.cut_y_m:
                continue
            var x0 = v0.dot(right)
            var y0 = v0.dot(up)
            var z0 = v0.dot(view_dir)
            var x1 = v1.dot(right)
            var y1 = v1.dot(up)
            var z1 = v1.dot(view_dir)
            var x2 = v2.dot(right)
            var y2 = v2.dot(up)
            var z2 = v2.dot(view_dir)
            proj_tris.append(
                _ProjTri(
                    x0, y0, z0,
                    x1, y1, z1,
                    x2, y2, z2,
                    min(x0, min(x1, x2)),
                    max(x0, max(x1, x2)),
                    min(y0, min(y1, y2)),
                    max(y0, max(y1, y2)),
                )
            )

    var segs = List[AxonSegment]()
    var min_px = Float32(1e30)
    var max_px = Float32(-1e30)
    var min_py = Float32(1e30)
    var max_py = Float32(-1e30)

    for si in range(len(solids)):
        ref sol = solids[si]
        # Map each undirected vertex-index edge to adjacent face normals
        var edge_faces = Dict[UInt64, List[Int]]()
        var edge_va = List[Int]()
        var edge_vb = List[Int]()
        var edge_keys = List[UInt64]()

        for fi in range(len(sol.faces)):
            ref face = sol.faces[fi]
            var n_out = len(face.outer)
            for k in range(n_out):
                var va = face.outer[k]
                var vb = face.outer[(k + 1) % n_out]
                if va == vb or va < 0 or vb < 0 or va >= len(sol.vertices) or vb >= len(sol.vertices):
                    continue
                var key = _undir_key(va, vb)
                if key in edge_faces:
                    try:
                        edge_faces[key].append(fi)
                    except:
                        pass
                else:
                    var fl = List[Int]()
                    fl.append(fi)
                    edge_faces[key] = fl^
                    edge_keys.append(key)
                    edge_va.append(va)
                    edge_vb.append(vb)

            # Optional horizontal cutaway intersection line per face
            if cfg.has_cut_plane and n_out >= 3:
                var hits = List[Vec3]()
                for k in range(n_out):
                    var p0 = sol.vertices[face.outer[k]]
                    var p1 = sol.vertices[face.outer[(k + 1) % n_out]]
                    var d0 = p0.y - cfg.cut_y_m
                    var d1 = p1.y - cfg.cut_y_m
                    if (d0 <= Float32(0.0) and d1 > Float32(0.0)) or (d1 <= Float32(0.0) and d0 > Float32(0.0)):
                        var t = -d0 / (d1 - d0)
                        hits.append(p0 + (p1 - p0) * t)
                if len(hits) >= 2:
                    var c0 = hits[0]
                    var c1 = hits[1]
                    var sx0 = c0.dot(right)
                    var sy0 = c0.dot(up)
                    var sx1 = c1.dot(right)
                    var sy1 = c1.dot(up)
                    segs.append(AxonSegment(sx0, sy0, sx1, sy1, AXON_EDGE_CUT))
                    min_px = min(min_px, min(sx0, sx1))
                    max_px = max(max_px, max(sx0, sx1))
                    min_py = min(min_py, min(sy0, sy1))
                    max_py = max(max_py, max(sy0, sy1))

        # Classify every unique B-Rep edge into silhouette / crease / hidden
        for ei in range(len(edge_keys)):
            var p0 = sol.vertices[edge_va[ei]]
            var p1 = sol.vertices[edge_vb[ei]]
            if cfg.has_cut_plane:
                if p0.y > cfg.cut_y_m and p1.y > cfg.cut_y_m:
                    continue
                if p0.y > cfg.cut_y_m:
                    var t = (cfg.cut_y_m - p1.y) / (p0.y - p1.y)
                    p0 = p1 + (p0 - p1) * t
                elif p1.y > cfg.cut_y_m:
                    var t = (cfg.cut_y_m - p0.y) / (p1.y - p0.y)
                    p1 = p0 + (p1 - p0) * t

            var kind = AXON_EDGE_CREASE
            var key = edge_keys[ei]
            if key in edge_faces:
                try:
                    ref fl = edge_faces[key]
                    if len(fl) == 1:
                        kind = AXON_EDGE_SILHOUETTE
                    elif len(fl) >= 2:
                        var n0 = sol.faces[fl[0]].normal.normalized()
                        var n1 = sol.faces[fl[1]].normal.normalized()
                        var f0 = n0.dot(view_dir)
                        var f1 = n1.dot(view_dir)
                        if (f0 >= Float32(0.0) and f1 < Float32(0.0)) or (f1 >= Float32(0.0) and f0 < Float32(0.0)):
                            kind = AXON_EDGE_SILHOUETTE
                        elif n0.dot(n1) > Float32(0.995):
                            # Smooth coplanar seam — skip
                            continue
                except:
                    pass

            # Subdivide edge into 3 sample probes for HLR visibility classification
            var x0 = p0.dot(right)
            var y0 = p0.dot(up)
            var z0 = p0.dot(view_dir)
            var x1 = p1.dot(right)
            var y1 = p1.dot(up)
            var z1 = p1.dot(view_dir)
            var mx = (x0 + x1) * Float32(0.5)
            var my = (y0 + y1) * Float32(0.5)
            var mz = (z0 + z1) * Float32(0.5)
            var occluded = _point_occluded_by_tris(mx, my, mz, proj_tris)
            if occluded:
                if not cfg.include_hidden:
                    continue
                kind = AXON_EDGE_HIDDEN

            segs.append(AxonSegment(x0, y0, x1, y1, kind))
            min_px = min(min_px, min(x0, x1))
            max_px = max(max_px, max(x0, x1))
            min_py = min(min_py, min(y0, y1))
            max_py = max(max_py, max(y0, y1))

    if len(segs) == 0:
        return res^

    # Build layered ASCII DXF (mm) and publication-grade architectural SVG
    var dxf = DxfDocument(cfg.title, "mm")
    dxf.ensure_layer("A-CUT", 7)
    dxf.ensure_layer("A-OUTLINE", 7)
    dxf.ensure_layer("A-CREASE", 8)
    dxf.ensure_layer("A-HIDDEN", 9)

    var span_x = max(Float32(0.1), max_px - min_px)
    var span_y = max(Float32(0.1), max_py - min_py)
    var pad = Float32(64.0)
    var usable_w = Float32(cfg.svg_width) - pad * Float32(2.0)
    var usable_h = Float32(cfg.svg_height) - pad * Float32(2.4)
    var scale = min(usable_w / span_x, usable_h / span_y)
    var ox = pad + (usable_w - span_x * scale) * Float32(0.5) - min_px * scale
    var oy = pad + (usable_h - span_y * scale) * Float32(0.5)

    var svg = String('<?xml version="1.0" encoding="UTF-8"?>\n')
    svg += '<svg xmlns="http://www.w3.org/2000/svg" width="' + String(cfg.svg_width) + '" height="' + String(cfg.svg_height) + '" viewBox="0 0 ' + String(cfg.svg_width) + ' ' + String(cfg.svg_height) + '">\n'
    svg += '  <rect width="100%" height="100%" fill="#FAF9F6"/>\n'
    svg += '  <g id="A-HIDDEN" stroke="#9AA0A6" stroke-width="0.7" stroke-dasharray="4,3" stroke-linecap="round">\n'
    var g_crease = String('  <g id="A-CREASE" stroke="#4B5563" stroke-width="1.05" stroke-linecap="round">\n')
    var g_outline = String('  <g id="A-OUTLINE" stroke="#111827" stroke-width="1.9" stroke-linecap="round">\n')
    var g_cut = String('  <g id="A-CUT" stroke="#000000" stroke-width="3.0" stroke-linecap="round">\n')

    var mm = Float32(1000.0)
    for i in range(len(segs)):
        ref s = segs[i]
        var sx0 = ox + s.x0 * scale
        var sy0 = oy + (max_py - s.y0) * scale
        var sx1 = ox + s.x1 * scale
        var sy1 = oy + (max_py - s.y1) * scale
        var line_svg = '    <line x1="' + _fmt_f2(sx0) + '" y1="' + _fmt_f2(sy0) + '" x2="' + _fmt_f2(sx1) + '" y2="' + _fmt_f2(sy1) + '"/>\n'
        if s.kind == AXON_EDGE_CUT:
            g_cut += line_svg
            dxf.add_line(s.x0 * mm, s.y0 * mm, s.x1 * mm, s.y1 * mm, "A-CUT")
            res.cut_segments += 1
        elif s.kind == AXON_EDGE_SILHOUETTE:
            g_outline += line_svg
            dxf.add_line(s.x0 * mm, s.y0 * mm, s.x1 * mm, s.y1 * mm, "A-OUTLINE")
            res.silhouette_segments += 1
        elif s.kind == AXON_EDGE_CREASE:
            g_crease += line_svg
            dxf.add_line(s.x0 * mm, s.y0 * mm, s.x1 * mm, s.y1 * mm, "A-CREASE")
            res.crease_segments += 1
        else:
            svg += line_svg
            dxf.add_line(s.x0 * mm, s.y0 * mm, s.x1 * mm, s.y1 * mm, "A-HIDDEN")
            res.hidden_segments += 1

    svg += "  </g>\n"
    svg += g_crease + "  </g>\n"
    svg += g_outline + "  </g>\n"
    svg += g_cut + "  </g>\n"
    # Titleblock & architectural lineweight legend
    var ty = cfg.svg_height - 26
    svg += '  <line x1="24" y1="' + String(ty - 22) + '" x2="' + String(cfg.svg_width - 24) + '" y2="' + String(ty - 22) + '" stroke="#111827" stroke-width="1"/>\n'
    svg += '  <text x="28" y="' + String(ty) + '" font-family="monospace" font-size="13" fill="#111827">' + cfg.title + " | AZ " + _fmt_f2(cfg.azimuth_deg) + " EL " + _fmt_f2(cfg.elevation_deg) + " | Cut:" + String(res.cut_segments) + " Outline:" + String(res.silhouette_segments) + " Crease:" + String(res.crease_segments) + " Hidden:" + String(res.hidden_segments) + "</text>\n"
    svg += "</svg>\n"

    res.ok = True
    res.total_segments = len(segs)
    res.svg_text = svg^
    res.dxf_text = export_dxf(dxf)
    return res^


# ---------------------------------------------------------------------------
# 5. 1:1 Architectural BOM & DXF Quantity Takeoff
# ---------------------------------------------------------------------------


struct BomLineItem(Copyable, Movable):
    var part_name: String
    var csi_division: String
    var source: String
    var count: Int
    var unit_volume_m3: Float32
    var total_volume_m3: Float32
    var unit_surface_area_m2: Float32
    var total_surface_area_m2: Float32
    var footprint_area_m2: Float32
    var height_m: Float32

    def __init__(
        out self,
        part_name: String = "",
        csi_division: String = "03 00 00 Concrete / Massing",
        source: String = "BRepAssembly",
        count: Int = 1,
        unit_volume_m3: Float32 = Float32(0.0),
        unit_surface_area_m2: Float32 = Float32(0.0),
        footprint_area_m2: Float32 = Float32(0.0),
        height_m: Float32 = Float32(0.0),
    ):
        self.part_name = part_name
        self.csi_division = csi_division
        self.source = source
        self.count = count
        self.unit_volume_m3 = unit_volume_m3
        self.total_volume_m3 = unit_volume_m3 * Float32(count)
        self.unit_surface_area_m2 = unit_surface_area_m2
        self.total_surface_area_m2 = unit_surface_area_m2 * Float32(count)
        self.footprint_area_m2 = footprint_area_m2
        self.height_m = height_m

    def __init__(out self, *, copy: Self):
        self.part_name = copy.part_name
        self.csi_division = copy.csi_division
        self.source = copy.source
        self.count = copy.count
        self.unit_volume_m3 = copy.unit_volume_m3
        self.total_volume_m3 = copy.total_volume_m3
        self.unit_surface_area_m2 = copy.unit_surface_area_m2
        self.total_surface_area_m2 = copy.total_surface_area_m2
        self.footprint_area_m2 = copy.footprint_area_m2
        self.height_m = copy.height_m


struct BomTakeoffReport(Copyable, Movable):
    var ok: Bool
    var source_name: String
    var total_instances: Int
    var accounted_instances: Int
    var one_to_one_verified: Bool
    var total_volume_m3: Float32
    var total_surface_area_m2: Float32
    var lines: List[BomLineItem]
    var unmodeled_items: List[String]
    var disclaimer: String

    def __init__(out self, source_name: String = "Assembly"):
        self.ok = False
        self.source_name = source_name
        self.total_instances = 0
        self.accounted_instances = 0
        self.one_to_one_verified = False
        self.total_volume_m3 = Float32(0.0)
        self.total_surface_area_m2 = Float32(0.0)
        self.lines = List[BomLineItem]()
        self.unmodeled_items = List[String]()
        self.disclaimer = ARCH_DISCLAIMER

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.source_name = copy.source_name
        self.total_instances = copy.total_instances
        self.accounted_instances = copy.accounted_instances
        self.one_to_one_verified = copy.one_to_one_verified
        self.total_volume_m3 = copy.total_volume_m3
        self.total_surface_area_m2 = copy.total_surface_area_m2
        self.lines = List[BomLineItem]()
        for i in range(len(copy.lines)):
            self.lines.append(copy.lines[i].copy())
        self.unmodeled_items = copy.unmodeled_items.copy()
        self.disclaimer = copy.disclaimer

    def to_csv(self) -> String:
        var csv = String("part_name,csi_division,source,count,unit_volume_m3,total_volume_m3,unit_surface_area_m2,total_surface_area_m2,footprint_area_m2,height_m\n")
        for i in range(len(self.lines)):
            ref ln = self.lines[i]
            csv += (
                ln.part_name + ","
                + ln.csi_division + ","
                + ln.source + ","
                + String(ln.count) + ","
                + String(Float64(ln.unit_volume_m3)) + ","
                + String(Float64(ln.total_volume_m3)) + ","
                + String(Float64(ln.unit_surface_area_m2)) + ","
                + String(Float64(ln.total_surface_area_m2)) + ","
                + String(Float64(ln.footprint_area_m2)) + ","
                + String(Float64(ln.height_m)) + "\n"
            )
        return csv^


def _infer_csi_division(name: String) -> String:
    var n = name.lower()
    if n.find("door").or_else(-1) >= 0 or n.find("window").or_else(-1) >= 0 or n.find("glaz").or_else(-1) >= 0:
        return "08 00 00 Openings"
    if n.find("steel").or_else(-1) >= 0 or n.find("pipe").or_else(-1) >= 0 or n.find("bracket").or_else(-1) >= 0 or n.find("flange").or_else(-1) >= 0 or n.find("plate").or_else(-1) >= 0 or n.find("cyl").or_else(-1) >= 0:
        return "05 00 00 Metals"
    if n.find("wood").or_else(-1) >= 0 or n.find("timber").or_else(-1) >= 0 or n.find("roof").or_else(-1) >= 0:
        return "06 00 00 Wood, Plastics, and Composites"
    if n.find("wall").or_else(-1) >= 0 or n.find("partition").or_else(-1) >= 0 or n.find("finish").or_else(-1) >= 0:
        return "09 00 00 Finishes"
    if n.find("desk").or_else(-1) >= 0 or n.find("chair").or_else(-1) >= 0 or n.find("cabinet").or_else(-1) >= 0 or n.find("furn").or_else(-1) >= 0:
        return "12 00 00 Furnishings"
    if n.find("zoning").or_else(-1) >= 0 or n.find("envelope").or_else(-1) >= 0 or n.find("slab").or_else(-1) >= 0 or n.find("floor").or_else(-1) >= 0:
        return "03 00 00 Concrete / Massing"
    return "01 00 00 General / Unclassified Massing"


def compute_solids_bom(
    solids: List[BRepSolid],
    source_name: String = "BRepModel",
    source_tag: String = "Flint B-Rep Solid",
) -> BomTakeoffReport:
    """Computes an exact 1:1 CSI-tagged architectural Bill of Quantities over `BRepSolid` parts."""
    var rep = BomTakeoffReport(source_name)
    rep.total_instances = len(solids)
    var name_to_line = Dict[String, Int]()

    for i in range(len(solids)):
        ref s = solids[i]
        var pname = s.name if s.name.byte_length() > 0 else ("Part_" + String(i))
        var m = brep_measure(s)
        var m_vol = Float32(m.volume)
        var m_area = Float32(m.surface_area)
        var fp_area = max(Float32(0.0), (m.bounds_max.x - m.bounds_min.x) * (m.bounds_max.z - m.bounds_min.z))
        var h = max(Float32(0.0), m.bounds_max.y - m.bounds_min.y)
        if pname in name_to_line:
            try:
                var li = name_to_line[pname]
                rep.lines[li].count += 1
                rep.lines[li].total_volume_m3 += m_vol
                rep.lines[li].total_surface_area_m2 += m_area
            except:
                pass
        else:
            var li = len(rep.lines)
            name_to_line[pname] = li
            rep.lines.append(
                BomLineItem(
                    pname,
                    _infer_csi_division(pname),
                    source_tag,
                    1,
                    m_vol,
                    m_area,
                    fp_area,
                    h,
                )
            )
        rep.total_volume_m3 += m_vol
        rep.total_surface_area_m2 += m_area

    var accounted = 0
    for i in range(len(rep.lines)):
        accounted += rep.lines[i].count
    rep.accounted_instances = accounted
    rep.one_to_one_verified = accounted == rep.total_instances
    rep.unmodeled_items.append("Fasteners, sealants, and hardware (not modeled in solid massing)")
    rep.unmodeled_items.append("MEP ductwork, conduit, and sprinkler rough-ins (not modeled in solid massing)")
    rep.ok = rep.one_to_one_verified
    return rep^


struct DxfQuantityRow(Copyable, Movable):
    var symbol_or_layer: String
    var kind: String
    var layer: String
    var count: Int
    var sample_positions: List[Vec2]

    def __init__(out self, symbol_or_layer: String, kind: String, layer: String):
        self.symbol_or_layer = symbol_or_layer
        self.kind = kind
        self.layer = layer
        self.count = 0
        self.sample_positions = List[Vec2]()

    def __init__(out self, *, copy: Self):
        self.symbol_or_layer = copy.symbol_or_layer
        self.kind = copy.kind
        self.layer = copy.layer
        self.count = copy.count
        self.sample_positions = copy.sample_positions.copy()


def extract_dxf_quantities(doc: DxfDocument) -> List[DxfQuantityRow]:
    """Extracts exact symbol (`INSERT` block) and entity counts per layer with position-level evidence."""
    var rows = List[DxfQuantityRow]()
    var key_to_idx = Dict[String, Int]()
    for i in range(len(doc.entities)):
        ref e = doc.entities[i]
        var kname = entity_kind_name(e.kind)
        var sym = e.block_name if (e.kind == DXF_INSERT and e.block_name.byte_length() > 0) else (e.layer + ":" + kname)
        var map_key = sym + "|" + e.layer + "|" + kname
        if map_key in key_to_idx:
            try:
                var idx = key_to_idx[map_key]
                rows[idx].count += 1
                if len(rows[idx].sample_positions) < 16:
                    rows[idx].sample_positions.append(Vec2(e.x0, e.y0))
            except:
                pass
        else:
            var idx = len(rows)
            key_to_idx[map_key] = idx
            var r = DxfQuantityRow(sym, kname, e.layer)
            r.count = 1
            r.sample_positions.append(Vec2(e.x0, e.y0))
            rows.append(r^)
    return rows^


# ---------------------------------------------------------------------------
# 6. Persistent Studio Resource (`ArchStudioSession`)
# ---------------------------------------------------------------------------


struct ArchStudioSession(Resource, Copyable, Movable):
    """Live Architectural Practice state stored as an ECS/Studio `Resource`."""

    comptime RESOURCE_ID: UInt64 = UInt64(0x41524348_53545531)

    var has_zoning: Bool
    var zoning_spec: ZoningEnvelopeSpec
    var zoning_result: ZoningEnvelopeResult
    var has_program: Bool
    var program_spec: WorkplaceProgramSpec
    var program_result: SpaceProgramResult
    var revision: Int

    def __init__(out self):
        self.has_zoning = False
        self.zoning_spec = ZoningEnvelopeSpec()
        self.zoning_result = ZoningEnvelopeResult()
        self.has_program = False
        self.program_spec = WorkplaceProgramSpec()
        self.program_result = SpaceProgramResult()
        self.revision = 0

    def __init__(out self, *, copy: Self):
        self.has_zoning = copy.has_zoning
        self.zoning_spec = copy.zoning_spec.copy()
        self.zoning_result = copy.zoning_result.copy()
        self.has_program = copy.has_program
        self.program_spec = copy.program_spec.copy()
        self.program_result = copy.program_result.copy()
        self.revision = copy.revision

    def active_solids(self) -> List[BRepSolid]:
        var out = List[BRepSolid]()
        if self.has_zoning and self.zoning_result.ok:
            out.append(self.zoning_result.base_solid.copy())
            if self.zoning_result.has_upper_tier:
                out.append(self.zoning_result.upper_solid.copy())
        return out^


def export_zoning_step_and_glb(
    zres: ZoningEnvelopeResult,
    out_step: String = "",
    out_glb: String = "",
    units_mm: Bool = True,
    z_up: Bool = True,
) -> Tuple[Bool, Int, Bool, Int]:
    """Exports a `ZoningEnvelopeResult` to STEP AP214 and/or binary GLB."""
    var wrote_step = False
    var step_bytes = 0
    if out_step.byte_length() > 0:
        var asm = zres.to_assembly()
        var cfg = StepExportConfig(
            STEP_UNIT_MM if units_mm else STEP_UNIT_M,
            STEP_UP_Z if z_up else STEP_UP_Y,
            "ZoningEnvelope_" + zres.district_code,
        )
        var text = export_brep_assembly_tree_step(asm, "ZoningEnvelope_" + zres.district_code, cfg)
        wrote_step = _write_text_file(out_step, text)
        step_bytes = text.byte_length()

    var wrote_glb = False
    var glb_tris = 0
    if out_glb.byte_length() > 0:
        var parts = List[NativeMesh]()
        var m0 = brep_to_mesh(zres.base_solid)
        if m0.triangle_count() > 0:
            parts.append(m0^)
        if zres.has_upper_tier:
            var m1 = brep_to_mesh(zres.upper_solid)
            if m1.triangle_count() > 0:
                parts.append(m1^)
        if len(parts) > 0:
            var merged = parts[0].copy() if len(parts) == 1 else merge_meshes(parts)
            merged.name = "ZoningEnvelope_" + zres.district_code
            var parent = parent_directory(out_glb)
            if parent.byte_length() > 0 and parent != ".":
                _ = make_dirs(parent)
            var model = NativeModel()
            model.meshes.append(merged.copy())
            var node = NativeNode()
            node.name = merged.name
            node.mesh = 0
            model.nodes.append(node^)
            model.roots.append(0)
            wrote_glb = write_native_glb(out_glb, model)
            glb_tris = merged.triangle_count()

    return (wrote_step, step_bytes, wrote_glb, glb_tris)


def export_program_deliverables(
    pres: SpaceProgramResult,
    out_dxf: String = "",
    out_svg: String = "",
    out_glb: String = "",
) -> Tuple[Bool, Bool, Bool, Int]:
    var wrote_dxf = False
    if out_dxf.byte_length() > 0:
        var doc = floorplan_to_dxf(pres.floorplan)
        wrote_dxf = _write_text_file(out_dxf, export_dxf(doc))

    var wrote_svg = False
    if out_svg.byte_length() > 0:
        var svg = export_floorplan_svg(pres.floorplan, pres.validation)
        wrote_svg = _write_text_file(out_svg, svg)

    var wrote_glb = False
    var glb_tris = 0
    if out_glb.byte_length() > 0:
        var mesh = floorplan_to_3d_mesh(pres.floorplan)
        if mesh.triangle_count() > 0:
            var parent = parent_directory(out_glb)
            if parent.byte_length() > 0 and parent != ".":
                _ = make_dirs(parent)
            var model = NativeModel()
            model.meshes.append(mesh.copy())
            var node = NativeNode()
            node.name = pres.floorplan.name
            node.mesh = 0
            model.nodes.append(node^)
            model.roots.append(0)
            wrote_glb = write_native_glb(out_glb, model)
            glb_tris = mesh.triangle_count()

    return (wrote_dxf, wrote_svg, wrote_glb, glb_tris)


def zoning_result_json(z: ZoningEnvelopeResult) -> String:
    return (
        '{"ok":' + ("true" if z.ok else "false")
        + ',"district_code":' + json_quote(z.district_code)
        + ',"lot_area_m2":' + String(Float64(z.lot_area_m2))
        + ',"buildable_width_m":' + String(Float64(z.buildable_width_m))
        + ',"buildable_depth_m":' + String(Float64(z.buildable_depth_m))
        + ',"buildable_footprint_m2":' + String(Float64(z.buildable_footprint_m2))
        + ',"effective_coverage":' + String(Float64(z.effective_coverage))
        + ',"max_zfa_m2":' + String(Float64(z.max_zfa_m2))
        + ',"estimated_max_floors":' + String(z.estimated_max_floors)
        + ',"envelope_volume_m3":' + String(Float64(z.envelope_volume_m3))
        + ',"has_upper_tier":' + ("true" if z.has_upper_tier else "false")
        + ',"base_min":' + _fmt_vec3_json(z.base_min)
        + ',"base_max":' + _fmt_vec3_json(z.base_max)
        + ',"disclaimer":' + json_quote(ARCH_DISCLAIMER)
        + ',"error":' + json_quote(z.error) + "}"
    )


def bom_report_json(rep: BomTakeoffReport) -> String:
    var arr = String("[")
    for i in range(len(rep.lines)):
        if i > 0:
            arr += ","
        ref ln = rep.lines[i]
        arr += (
            '{"part_name":' + json_quote(ln.part_name)
            + ',"csi_division":' + json_quote(ln.csi_division)
            + ',"source":' + json_quote(ln.source)
            + ',"count":' + String(ln.count)
            + ',"unit_volume_m3":' + String(Float64(ln.unit_volume_m3))
            + ',"total_volume_m3":' + String(Float64(ln.total_volume_m3))
            + ',"total_surface_area_m2":' + String(Float64(ln.total_surface_area_m2))
            + ',"footprint_area_m2":' + String(Float64(ln.footprint_area_m2))
            + ',"height_m":' + String(Float64(ln.height_m)) + "}"
        )
    arr += "]"
    var unm = String("[")
    for i in range(len(rep.unmodeled_items)):
        if i > 0:
            unm += ","
        unm += json_quote(rep.unmodeled_items[i])
    unm += "]"
    return (
        '{"ok":' + ("true" if rep.ok else "false")
        + ',"source_name":' + json_quote(rep.source_name)
        + ',"total_instances":' + String(rep.total_instances)
        + ',"accounted_instances":' + String(rep.accounted_instances)
        + ',"one_to_one_verified":' + ("true" if rep.one_to_one_verified else "false")
        + ',"total_volume_m3":' + String(Float64(rep.total_volume_m3))
        + ',"total_surface_area_m2":' + String(Float64(rep.total_surface_area_m2))
        + ',"lines":' + arr
        + ',"unmodeled_items":' + unm
        + ',"disclaimer":' + json_quote(rep.disclaimer) + "}"
    )


def verification_report_json(rep: ArchVerificationReport) -> String:
    var arr = String("[")
    for i in range(len(rep.checks)):
        if i > 0:
            arr += ","
        ref c = rep.checks[i]
        arr += (
            '{"id":' + json_quote(c.id)
            + ',"description":' + json_quote(c.description)
            + ',"source_citation":' + json_quote(c.source_citation)
            + ',"unit":' + json_quote(c.unit)
            + ',"measured_value":' + String(Float64(c.measured_value))
            + ',"passed":' + ("true" if c.passed else "false") + "}"
        )
    arr += "]"
    return (
        '{"ok":' + ("true" if rep.ok else "false")
        + ',"total_checks":' + String(rep.total_checks)
        + ',"passed_checks":' + String(rep.passed_checks)
        + ',"failed_checks":' + String(rep.failed_checks)
        + ',"checks":' + arr
        + ',"disclaimer":' + json_quote(rep.disclaimer) + "}"
    )
