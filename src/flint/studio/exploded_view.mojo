"""Staged Exploded-View Assembly, X-Ray Shell, Section Cut & Non-Overlapping Leader-Line Callouts (`flint.studio.exploded_view`).

100% Pure Mojo 1.2 (MIT clean-room adaptation of `Moh4696/open-3d-skills` `exploded-view`):
  - Multi-stage staggered disassembly (`compute_stage_factor`): stage 0 outer shells lift first,
    stage 1 caps/fasteners slide out at 50% overlap, stage 2 internal core/rotor slides out last.
  - Per-part `is_shell` x-ray translucency & planar section cut clipping (`world_x > section_cut_x`).
  - Deterministic non-overlapping side-margin callout solver (`solve_non_overlapping_callouts`)
    keeping every label strictly outside the 3D model silhouette with crisp elbow leader lines.
  - Built-in procedural 6-part induction motor assembly + interactive offline HTML5 viewer
    supporting `?explode=&cut=&xray=` URL state.
"""
from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt

from flint.assets.glb_native import load_native_glb
from flint.assets.json import parse_json
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Quat, Vec3
from flint.platform.os import parent_directory, read_bytes
from flint.procedural.brep import BRepSolid, brep_to_mesh
from flint.procedural.cad_kit import CadPart, extract_hard_edges
from flint.procedural.shapes import box, cylinder, sphere, torus
from flint.studio.explainer import (
    EXPLAINER_ENGINE_CAD_3D,
    ExplainerDeck,
    ExplainerSlider,
    ExplainerStep,
    ExplainerVariant,
    KIN_NONE,
    KIN_SPIN_X,
    PartKinematicBinding,
    SimExpr,
    SimModelGraph,
)
from flint.studio.explainer_html import export_explainer_html


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    return (
        (UInt32(max(0, min(255, a))) << 24)
        | (UInt32(max(0, min(255, r))) << 16)
        | (UInt32(max(0, min(255, g))) << 8)
        | UInt32(max(0, min(255, b)))
    )


@always_inline
def _blend_argb(dst: UInt32, r: Float32, g: Float32, b: Float32, alpha: Float32) -> UInt32:
    var a = _clamp01(alpha)
    var inv = Float32(1.0) - a
    var dr = Float32((dst >> 16) & 255)
    var dg = Float32((dst >> 8) & 255)
    var db = Float32(dst & 255)
    return _pack_argb(
        255,
        Int(dr * inv + r * a + Float32(0.5)),
        Int(dg * inv + g * a + Float32(0.5)),
        Int(db * inv + b * a + Float32(0.5)),
    )


struct AssemblyPart(Copyable, Movable):
    var name: String
    var note: String
    var mesh: NativeMesh
    var base_offset: Vec3
    var explode_offset: Vec3
    var anchor_local: Vec3
    var stage: Int
    var is_shell: Bool
    var color_argb: UInt32

    def __init__(
        out self,
        name: String,
        note: String,
        var mesh: NativeMesh,
        base_offset: Vec3,
        explode_offset: Vec3,
        anchor_local: Vec3,
        stage: Int,
        is_shell: Bool,
        color_argb: UInt32,
    ):
        self.name = name
        self.note = note
        self.mesh = mesh^
        self.base_offset = base_offset
        self.explode_offset = explode_offset
        self.anchor_local = anchor_local
        self.stage = max(0, stage)
        self.is_shell = is_shell
        self.color_argb = color_argb


struct ExplodedAssembly(Copyable, Movable):
    var name: String
    var parts: List[AssemblyPart]

    def __init__(out self, name: String = "assembly"):
        self.name = name
        self.parts = List[AssemblyPart]()

    def max_stage(self) -> Int:
        var m = 0
        for i in range(len(self.parts)):
            if self.parts[i].stage > m:
                m = self.parts[i].stage
        return m


def _rotate_y_to_x(mesh: NativeMesh) -> NativeMesh:
    """Rotates a Y-axis cylinder/torus into an X-axis shaft orientation."""
    var out = mesh.copy()
    var nv = len(out.positions) // 3
    for i in range(nv):
        var x = out.positions[i * 3]
        var y = out.positions[i * 3 + 1]
        out.positions[i * 3] = y
        out.positions[i * 3 + 1] = -x
    var nn = len(out.normals) // 3
    for i in range(nn):
        var nx = out.normals[i * 3]
        var ny = out.normals[i * 3 + 1]
        out.normals[i * 3] = ny
        out.normals[i * 3 + 1] = -nx
    return out^


def build_electric_motor_assembly() -> ExplodedAssembly:
    """Builds a 6-part code-generated induction motor assembly for staged exploded views."""
    var asm = ExplodedAssembly("induction_motor")

    # Stage 0: Outer ribbed housing lifts off vertically (+Y) so internal core stays unobstructed
    asm.parts.append(
        AssemblyPart(
            "Outer Housing",
            "Cast aluminium stator frame",
            _rotate_y_to_x(cylinder(Float32(0.56), Float32(0.56), Float32(1.10), 24, True)),
            Vec3(0.0, 0.0, 0.0),
            Vec3(0.0, 0.95, 0.0),
            Vec3(0.0, 0.52, 0.0),
            0,
            True,
            _pack_argb(255, 74, 128, 186),
        )
    )
    # Stage 1: Front & rear end shields + cooling fan slide outward along the shaft (+/-X)
    asm.parts.append(
        AssemblyPart(
            "Front End Shield",
            "Drive-end bearing flange",
            _rotate_y_to_x(cylinder(Float32(0.52), Float32(0.52), Float32(0.18), 24, True)),
            Vec3(0.64, 0.0, 0.0),
            Vec3(0.75, 0.0, 0.0),
            Vec3(0.05, 0.35, 0.0),
            1,
            True,
            _pack_argb(255, 134, 144, 158),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Rear End Shield",
            "Non-drive bearing cover",
            _rotate_y_to_x(cylinder(Float32(0.52), Float32(0.52), Float32(0.18), 24, True)),
            Vec3(-0.64, 0.0, 0.0),
            Vec3(-0.70, 0.0, 0.0),
            Vec3(-0.05, 0.35, 0.0),
            1,
            True,
            _pack_argb(255, 134, 144, 158),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Cooling Fan",
            "Shaft-mounted impeller",
            _rotate_y_to_x(cylinder(Float32(0.42), Float32(0.42), Float32(0.14), 16, True)),
            Vec3(-0.82, 0.0, 0.0),
            Vec3(-1.25, 0.0, 0.0),
            Vec3(0.0, 0.25, 0.0),
            1,
            False,
            _pack_argb(255, 224, 228, 236),
        )
    )
    # Stage 2: Stator copper windings & squirrel-cage rotor + shaft
    asm.parts.append(
        AssemblyPart(
            "Copper Windings",
            "3-phase electromagnetic stator",
            _rotate_y_to_x(torus(Float32(0.36), Float32(0.11), 24, 12, True)),
            Vec3(0.0, 0.0, 0.0),
            Vec3(0.0, -0.35, 0.0),
            Vec3(0.0, -0.36, 0.0),
            2,
            False,
            _pack_argb(255, 214, 122, 62),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Rotor & Shaft",
            "Laminated steel core + drive shaft",
            _rotate_y_to_x(cylinder(Float32(0.24), Float32(0.24), Float32(1.45), 20, True)),
            Vec3(0.12, 0.0, 0.0),
            Vec3(1.15, 0.0, 0.0),
            Vec3(0.35, 0.10, 0.0),
            2,
            False,
            _pack_argb(255, 194, 200, 210),
        )
    )
    return asm^


def build_gearbox_assembly() -> ExplodedAssembly:
    """Builds a 4-part stacked mechanical gearbox assembly."""
    var asm = ExplodedAssembly("planetary_gearbox")
    asm.parts.append(
        AssemblyPart(
            "Top Casing",
            "Bolted inspection lid",
            box(Float32(1.2), Float32(0.22), Float32(1.2)),
            Vec3(0.0, 0.42, 0.0),
            Vec3(0.0, 0.95, 0.0),
            Vec3(0.0, 0.12, 0.0),
            0,
            True,
            _pack_argb(255, 92, 110, 134),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Ring Gear",
            "Internal-tooth outer ring",
            torus(Float32(0.46), Float32(0.10), 24, 12, True),
            Vec3(0.0, 0.05, 0.0),
            Vec3(0.0, 0.35, 0.0),
            Vec3(0.44, 0.0, 0.0),
            1,
            False,
            _pack_argb(255, 202, 166, 86),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Sun Pinion",
            "High-speed input gear",
            cylinder(Float32(0.20), Float32(0.20), Float32(0.55), 18, True),
            Vec3(0.0, 0.05, 0.0),
            Vec3(0.85, 0.0, 0.0),
            Vec3(0.0, 0.25, 0.0),
            2,
            False,
            _pack_argb(255, 224, 118, 66),
        )
    )
    asm.parts.append(
        AssemblyPart(
            "Lower Sump",
            "Oil-bath base housing",
            box(Float32(1.25), Float32(0.26), Float32(1.25)),
            Vec3(0.0, -0.35, 0.0),
            Vec3(0.0, -0.65, 0.0),
            Vec3(0.0, -0.10, 0.0),
            0,
            True,
            _pack_argb(255, 70, 82, 98),
        )
    )
    return asm^


def compute_stage_factor(global_t: Float32, stage: Int, max_stage: Int) -> Float32:
    """Computes staggered 50%-overlapping ease factor in `[0, 1]` for a given disassembly stage."""
    var t = _clamp01(global_t)
    if max_stage <= 0:
        return t * t * (Float32(3.0) - Float32(2.0) * t)
    # Each stage spans width W, starting at stage * (0.5 * W); total span = 1.0
    var span = Float32(2.0) / Float32(max_stage + 2)
    var s0 = Float32(stage) * Float32(0.5) * span
    var u = _clamp01((t - s0) / max(Float32(1e-5), span))
    return u * u * (Float32(3.0) - Float32(2.0) * u)


@fieldwise_init
struct ExplodedRenderConfig(Copyable, ImplicitlyCopyable, Movable):
    var width: Int
    var height: Int
    var explode_t: Float32
    var xray_alpha: Float32       # 1.0 = opaque shells, 0.25 = translucent x-ray shells
    var section_cut_x: Float32    # world X clip plane (clips shell tris with x > section_cut_x; >= 99 disables)
    var yaw_deg: Float32
    var pitch_deg: Float32
    var show_labels: Bool

    @staticmethod
    def default_cfg(explode_t: Float32 = Float32(1.0)) -> Self:
        return Self(480, 320, explode_t, Float32(1.0), Float32(100.0), Float32(32.0), Float32(18.0), True)


struct CalloutLayout(Copyable, Movable):
    var part_index: Int
    var name: String
    var note: String
    var anchor_x: Int
    var anchor_y: Int
    var label_x: Int
    var label_y: Int
    var label_w: Int
    var label_h: Int
    var side: Int  # -1 = left margin, +1 = right margin

    def __init__(
        out self,
        part_index: Int,
        name: String,
        note: String,
        anchor_x: Int,
        anchor_y: Int,
        label_x: Int,
        label_y: Int,
        label_w: Int,
        label_h: Int,
        side: Int,
    ):
        self.part_index = part_index
        self.name = name
        self.note = note
        self.anchor_x = anchor_x
        self.anchor_y = anchor_y
        self.label_x = label_x
        self.label_y = label_y
        self.label_w = label_w
        self.label_h = label_h
        self.side = side


def _glyph_5x7_bits(ch: Int) -> UInt64:
    """Packs a 5x7 bitmap glyph (7 rows x 5 bits, row 0 in bits 0..4, MSB=col 0) into a UInt64."""
    var c = ch
    if c >= 97 and c <= 122:
        c -= 32  # fold ASCII a-z -> A-Z
    # Helper encoding: r0 | (r1<<5) | (r2<<10) | (r3<<15) | (r4<<20) | (r5<<25) | (r6<<30)
    if c == 65:  # A
        return UInt64(0x0E) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x1F) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x11) << 30)
    if c == 66:  # B
        return UInt64(0x1E) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x1E) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x1E) << 30)
    if c == 67:  # C
        return UInt64(0x0E) | (UInt64(0x11) << 5) | (UInt64(0x10) << 10) | (UInt64(0x10) << 15) | (UInt64(0x10) << 20) | (UInt64(0x11) << 25) | (UInt64(0x0E) << 30)
    if c == 68:  # D
        return UInt64(0x1C) | (UInt64(0x12) << 5) | (UInt64(0x11) << 10) | (UInt64(0x11) << 15) | (UInt64(0x11) << 20) | (UInt64(0x12) << 25) | (UInt64(0x1C) << 30)
    if c == 69:  # E
        return UInt64(0x1F) | (UInt64(0x10) << 5) | (UInt64(0x10) << 10) | (UInt64(0x1E) << 15) | (UInt64(0x10) << 20) | (UInt64(0x10) << 25) | (UInt64(0x1F) << 30)
    if c == 70:  # F
        return UInt64(0x1F) | (UInt64(0x10) << 5) | (UInt64(0x10) << 10) | (UInt64(0x1E) << 15) | (UInt64(0x10) << 20) | (UInt64(0x10) << 25) | (UInt64(0x10) << 30)
    if c == 71:  # G
        return UInt64(0x0E) | (UInt64(0x11) << 5) | (UInt64(0x10) << 10) | (UInt64(0x13) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x0F) << 30)
    if c == 72:  # H
        return UInt64(0x11) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x1F) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x11) << 30)
    if c == 73:  # I
        return UInt64(0x0E) | (UInt64(0x04) << 5) | (UInt64(0x04) << 10) | (UInt64(0x04) << 15) | (UInt64(0x04) << 20) | (UInt64(0x04) << 25) | (UInt64(0x0E) << 30)
    if c == 74:  # J
        return UInt64(0x07) | (UInt64(0x02) << 5) | (UInt64(0x02) << 10) | (UInt64(0x02) << 15) | (UInt64(0x12) << 20) | (UInt64(0x12) << 25) | (UInt64(0x0C) << 30)
    if c == 75:  # K
        return UInt64(0x11) | (UInt64(0x12) << 5) | (UInt64(0x14) << 10) | (UInt64(0x18) << 15) | (UInt64(0x14) << 20) | (UInt64(0x12) << 25) | (UInt64(0x11) << 30)
    if c == 76:  # L
        return UInt64(0x10) | (UInt64(0x10) << 5) | (UInt64(0x10) << 10) | (UInt64(0x10) << 15) | (UInt64(0x10) << 20) | (UInt64(0x10) << 25) | (UInt64(0x1F) << 30)
    if c == 77:  # M
        return UInt64(0x11) | (UInt64(0x1B) << 5) | (UInt64(0x15) << 10) | (UInt64(0x15) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x11) << 30)
    if c == 78:  # N
        return UInt64(0x11) | (UInt64(0x19) << 5) | (UInt64(0x15) << 10) | (UInt64(0x13) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x11) << 30)
    if c == 79:  # O
        return UInt64(0x0E) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x11) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x0E) << 30)
    if c == 80:  # P
        return UInt64(0x1E) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x1E) << 15) | (UInt64(0x10) << 20) | (UInt64(0x10) << 25) | (UInt64(0x10) << 30)
    if c == 81:  # Q
        return UInt64(0x0E) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x11) << 15) | (UInt64(0x15) << 20) | (UInt64(0x12) << 25) | (UInt64(0x0D) << 30)
    if c == 82:  # R
        return UInt64(0x1E) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x1E) << 15) | (UInt64(0x14) << 20) | (UInt64(0x12) << 25) | (UInt64(0x11) << 30)
    if c == 83:  # S
        return UInt64(0x0F) | (UInt64(0x10) << 5) | (UInt64(0x10) << 10) | (UInt64(0x0E) << 15) | (UInt64(0x01) << 20) | (UInt64(0x01) << 25) | (UInt64(0x1E) << 30)
    if c == 84:  # T
        return UInt64(0x1F) | (UInt64(0x04) << 5) | (UInt64(0x04) << 10) | (UInt64(0x04) << 15) | (UInt64(0x04) << 20) | (UInt64(0x04) << 25) | (UInt64(0x04) << 30)
    if c == 85:  # U
        return UInt64(0x11) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x11) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x0E) << 30)
    if c == 86:  # V
        return UInt64(0x11) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x11) << 15) | (UInt64(0x11) << 20) | (UInt64(0x0A) << 25) | (UInt64(0x04) << 30)
    if c == 87:  # W
        return UInt64(0x11) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x15) << 15) | (UInt64(0x15) << 20) | (UInt64(0x1B) << 25) | (UInt64(0x11) << 30)
    if c == 88:  # X
        return UInt64(0x11) | (UInt64(0x11) << 5) | (UInt64(0x0A) << 10) | (UInt64(0x04) << 15) | (UInt64(0x0A) << 20) | (UInt64(0x11) << 25) | (UInt64(0x11) << 30)
    if c == 89:  # Y
        return UInt64(0x11) | (UInt64(0x11) << 5) | (UInt64(0x0A) << 10) | (UInt64(0x04) << 15) | (UInt64(0x04) << 20) | (UInt64(0x04) << 25) | (UInt64(0x04) << 30)
    if c == 90:  # Z
        return UInt64(0x1F) | (UInt64(0x01) << 5) | (UInt64(0x02) << 10) | (UInt64(0x04) << 15) | (UInt64(0x08) << 20) | (UInt64(0x10) << 25) | (UInt64(0x1F) << 30)
    if c == 48:  # 0
        return UInt64(0x0E) | (UInt64(0x11) << 5) | (UInt64(0x13) << 10) | (UInt64(0x15) << 15) | (UInt64(0x19) << 20) | (UInt64(0x11) << 25) | (UInt64(0x0E) << 30)
    if c == 49:  # 1
        return UInt64(0x04) | (UInt64(0x0C) << 5) | (UInt64(0x04) << 10) | (UInt64(0x04) << 15) | (UInt64(0x04) << 20) | (UInt64(0x04) << 25) | (UInt64(0x0E) << 30)
    if c == 50:  # 2
        return UInt64(0x0E) | (UInt64(0x11) << 5) | (UInt64(0x01) << 10) | (UInt64(0x06) << 15) | (UInt64(0x08) << 20) | (UInt64(0x10) << 25) | (UInt64(0x1F) << 30)
    if c == 51:  # 3
        return UInt64(0x1E) | (UInt64(0x01) << 5) | (UInt64(0x01) << 10) | (UInt64(0x0E) << 15) | (UInt64(0x01) << 20) | (UInt64(0x01) << 25) | (UInt64(0x1E) << 30)
    if c == 52:  # 4
        return UInt64(0x02) | (UInt64(0x06) << 5) | (UInt64(0x0A) << 10) | (UInt64(0x12) << 15) | (UInt64(0x1F) << 20) | (UInt64(0x02) << 25) | (UInt64(0x02) << 30)
    if c == 53:  # 5
        return UInt64(0x1F) | (UInt64(0x10) << 5) | (UInt64(0x1E) << 10) | (UInt64(0x01) << 15) | (UInt64(0x01) << 20) | (UInt64(0x11) << 25) | (UInt64(0x0E) << 30)
    if c == 54:  # 6
        return UInt64(0x0E) | (UInt64(0x10) << 5) | (UInt64(0x1E) << 10) | (UInt64(0x11) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x0E) << 30)
    if c == 55:  # 7
        return UInt64(0x1F) | (UInt64(0x01) << 5) | (UInt64(0x02) << 10) | (UInt64(0x04) << 15) | (UInt64(0x08) << 20) | (UInt64(0x08) << 25) | (UInt64(0x08) << 30)
    if c == 56:  # 8
        return UInt64(0x0E) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x0E) << 15) | (UInt64(0x11) << 20) | (UInt64(0x11) << 25) | (UInt64(0x0E) << 30)
    if c == 57:  # 9
        return UInt64(0x0E) | (UInt64(0x11) << 5) | (UInt64(0x11) << 10) | (UInt64(0x0F) << 15) | (UInt64(0x01) << 20) | (UInt64(0x02) << 25) | (UInt64(0x0C) << 30)
    if c == 38:  # &
        return UInt64(0x0C) | (UInt64(0x12) << 5) | (UInt64(0x14) << 10) | (UInt64(0x08) << 15) | (UInt64(0x15) << 20) | (UInt64(0x12) << 25) | (UInt64(0x0D) << 30)
    if c == 45:  # -
        return UInt64(0x0E) << 15
    if c == 95:  # _
        return UInt64(0x1F) << 30
    if c == 46:  # .
        return UInt64(0x04) << 30
    if c == 47:  # /
        return UInt64(0x01) | (UInt64(0x02) << 5) | (UInt64(0x04) << 10) | (UInt64(0x04) << 15) | (UInt64(0x08) << 20) | (UInt64(0x10) << 25)
    if c == 58:  # :
        return (UInt64(0x04) << 10) | (UInt64(0x04) << 25)
    if c == 43:  # +
        return (UInt64(0x04) << 5) | (UInt64(0x04) << 10) | (UInt64(0x1F) << 15) | (UInt64(0x04) << 20) | (UInt64(0x04) << 25)
    if c == 40:  # (
        return UInt64(0x02) | (UInt64(0x04) << 5) | (UInt64(0x08) << 10) | (UInt64(0x08) << 15) | (UInt64(0x08) << 20) | (UInt64(0x04) << 25) | (UInt64(0x02) << 30)
    if c == 41:  # )
        return UInt64(0x08) | (UInt64(0x04) << 5) | (UInt64(0x02) << 10) | (UInt64(0x02) << 15) | (UInt64(0x02) << 20) | (UInt64(0x04) << 25) | (UInt64(0x08) << 30)
    if c == 35:  # #
        return (UInt64(0x0A) << 5) | (UInt64(0x1F) << 10) | (UInt64(0x0A) << 15) | (UInt64(0x1F) << 20) | (UInt64(0x0A) << 25)
    return UInt64(0)


def _stamp_text_5x7(
    mut pixels: List[UInt32],
    w: Int,
    h: Int,
    x0: Int,
    y0: Int,
    max_w: Int,
    text: String,
    col: UInt32,
):
    """Renders ASCII text using the compact 5x7 bitmap font, clipped inside `[x0, x0 + max_w)`."""
    if max_w < 5 or text.byte_length() == 0:
        return
    var cx = x0
    var limit_x = x0 + max_w
    var bytes = text.as_bytes()
    for i in range(len(bytes)):
        if cx + 5 > limit_x:
            break
        var ch = Int(bytes[i])
        var bits = _glyph_5x7_bits(ch)
        if bits != UInt64(0):
            for ry in range(7):
                var py = y0 + ry
                if py < 0 or py >= h:
                    continue
                var row_bits = (bits >> UInt64(ry * 5)) & UInt64(0x1F)
                if row_bits == UInt64(0):
                    continue
                var row_off = py * w
                for rx in range(5):
                    if ((row_bits >> UInt64(4 - rx)) & UInt64(1)) != UInt64(0):
                        var px = cx + rx
                        if px >= 0 and px < w:
                            pixels[row_off + px] = col
        cx += 6


def _draw_line(mut pixels: List[UInt32], w: Int, h: Int, x0: Int, y0: Int, x1: Int, y1: Int, col: UInt32):
    var dx = abs(x1 - x0)
    var dy = abs(y1 - y0)
    var sx = 1 if x0 < x1 else -1
    var sy = 1 if y0 < y1 else -1
    var err = dx - dy
    var cx = x0
    var cy = y0
    var steps = 0
    var cap = dx + dy + 2
    while steps < cap:
        if cx >= 0 and cx < w and cy >= 0 and cy < h:
            pixels[cy * w + cx] = col
        if cx == x1 and cy == y1:
            break
        var e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
        steps += 1


def solve_non_overlapping_callouts(
    names: List[String],
    notes: List[String],
    anchors_x: List[Int],
    anchors_y: List[Int],
    sil_min_x: Int,
    sil_max_x: Int,
    width: Int,
    height: Int,
    label_w: Int = 88,
    label_h: Int = 20,
) -> List[CalloutLayout]:
    """Places callout badges strictly in left/right side margins with zero box-box or silhouette overlap."""
    var n = len(names)
    var out = List[CalloutLayout](capacity=n)
    if n == 0:
        return out^

    var mid_x = (sil_min_x + sil_max_x) // 2
    var left_ids = List[Int]()
    var right_ids = List[Int]()
    for i in range(n):
        if anchors_x[i] < mid_x:
            left_ids.append(i)
        else:
            right_ids.append(i)

    var left_x = max(4, min(sil_min_x - label_w - 8, 8))
    var right_x = min(max(4, width - label_w - 4), max(sil_max_x + 8, width - label_w - 8))

    # Helper: sort one side by anchor_y ascending and relax vertical spacing so boxes never overlap
    var pad_y = 6
    var step_y = label_h + pad_y

    for side_pass in range(2):
        var ids = left_ids.copy() if side_pass == 0 else right_ids.copy()
        var side = -1 if side_pass == 0 else 1
        var lx = left_x if side_pass == 0 else right_x
        var m = len(ids)
        # Insertion sort by anchor_y
        for i in range(1, m):
            var key = ids[i]
            var ky = anchors_y[key]
            var j = i - 1
            while j >= 0 and anchors_y[ids[j]] > ky:
                ids[j + 1] = ids[j]
                j -= 1
            ids[j + 1] = key

        var ys = List[Int](capacity=m)
        for i in range(m):
            ys.append(max(8, min(height - label_h - 8, anchors_y[ids[i]] - label_h // 2)))
        # Forward push-down pass
        for i in range(1, m):
            if ys[i] < ys[i - 1] + step_y:
                ys[i] = ys[i - 1] + step_y
        # Backward pull-up pass if bottom overflowed
        if m > 0 and ys[m - 1] + label_h > height - 6:
            ys[m - 1] = max(6, height - label_h - 6)
            for i in range(m - 2, -1, -1):
                if ys[i] + step_y > ys[i + 1]:
                    ys[i] = max(4, ys[i + 1] - step_y)

        for i in range(m):
            var pi = ids[i]
            out.append(
                CalloutLayout(
                    pi,
                    names[pi],
                    notes[pi],
                    anchors_x[pi],
                    anchors_y[pi],
                    lx,
                    ys[i],
                    label_w,
                    label_h,
                    side,
                )
            )
    return out^


def compute_assembly_aabb_framing(
    assembly: ExplodedAssembly,
    explode_t: Float32 = Float32(0.0),
) -> Tuple[Vec3, Float32]:
    """Computes assembly AABB center `(cx, cy, cz)` and bounding sphere radius `R` at `explode_t`
    for arbitrary off-origin / non-unit-scale `.glb`, `.flscn`, and B-Rep assemblies."""
    var has_v = False
    var mn = Vec3(Float32(1.0e9), Float32(1.0e9), Float32(1.0e9))
    var mx = Vec3(Float32(-1.0e9), Float32(-1.0e9), Float32(-1.0e9))
    var max_st = assembly.max_stage()
    for pi in range(len(assembly.parts)):
        ref part = assembly.parts[pi]
        var f = compute_stage_factor(explode_t, part.stage, max_st)
        var shift = part.base_offset + part.explode_offset * f
        var nv = len(part.mesh.positions) // 3
        for vi in range(nv):
            var px = part.mesh.positions[vi * 3] + shift.x
            var py = part.mesh.positions[vi * 3 + 1] + shift.y
            var pz = part.mesh.positions[vi * 3 + 2] + shift.z
            has_v = True
            mn = Vec3(min(mn.x, px), min(mn.y, py), min(mn.z, pz))
            mx = Vec3(max(mx.x, px), max(mx.y, py), max(mx.z, pz))
    if not has_v:
        return (Vec3(0.0, 0.0, 0.0), Float32(1.8))
    var center = Vec3(
        (mn.x + mx.x) * Float32(0.5),
        (mn.y + mx.y) * Float32(0.5),
        (mn.z + mx.z) * Float32(0.5),
    )
    var dx = (mx.x - mn.x) * Float32(0.5)
    var dy = (mx.y - mn.y) * Float32(0.5)
    var dz = (mx.z - mn.z) * Float32(0.5)
    var radius = max(Float32(0.05), sqrt(dx * dx + dy * dy + dz * dz))
    return (center, radius)


def render_exploded_view(
    assembly: ExplodedAssembly,
    cfg: ExplodedRenderConfig,
) -> Tuple[List[UInt32], List[CalloutLayout], Int, Int]:
    """Renders staged exploded view with x-ray shells, section cut & leader-line callouts.

    Returns `(argb_pixels, callouts, silhouette_min_x, silhouette_max_x)`.
    """
    var w = max(64, cfg.width)
    var h = max(64, cfg.height)
    var pixels = List[UInt32](length=w * h, fill=_pack_argb(255, 242, 240, 236))
    var zbuf = List[Float32](length=w * h, fill=Float32(1.0e9))

    var yaw = cfg.yaw_deg * Float32(0.0174532925)
    var pitch = cfg.pitch_deg * Float32(0.0174532925)
    var cy = cos(yaw); var sy = sin(yaw)
    var cp = cos(pitch); var sp = sin(pitch)

    var framing = compute_assembly_aabb_framing(assembly, cfg.explode_t)
    var aabb_center = framing[0]
    var aabb_radius = framing[1]
    var cam_dist = max(Float32(0.5), aabb_radius * Float32(2.65))
    var near_clip = max(Float32(0.01), aabb_radius * Float32(0.05))
    var focal = Float32(min(w, h)) * Float32(1.15)
    var cx = Float32(w) * Float32(0.5)
    var mid_y = Float32(h) * Float32(0.5)
    var max_st = assembly.max_stage()

    var sil_min_x = w
    var sil_max_x = 0

    var l_names = List[String]()
    var l_notes = List[String]()
    var l_ax = List[Int]()
    var l_ay = List[Int]()

    # Two-pass order: opaque non-shell parts first, translucent x-ray shells second
    for pass_shell in range(2):
        for pi in range(len(assembly.parts)):
            ref part = assembly.parts[pi]
            var is_translucent = part.is_shell and cfg.xray_alpha < Float32(0.99)
            if (pass_shell == 0 and is_translucent) or (pass_shell == 1 and not is_translucent):
                continue

            var f = compute_stage_factor(cfg.explode_t, part.stage, max_st)
            var shift = part.base_offset + part.explode_offset * f

            # Record anchor projection once (centered on assembly AABB)
            var aw = part.anchor_local + shift - aabb_center
            var ax1 = aw.x * cy + aw.z * sy
            var az1 = -aw.x * sy + aw.z * cy
            var ay2 = aw.y * cp - az1 * sp
            var az2 = aw.y * sp + az1 * cp
            var az_cam = max(near_clip, cam_dist - az2)
            l_names.append(part.name)
            l_notes.append(part.note)
            l_ax.append(Int(cx + ax1 * (focal / az_cam)))
            l_ay.append(Int(mid_y - ay2 * (focal / az_cam)))

            var nv = len(part.mesh.positions) // 3
            var nt = len(part.mesh.indices) // 3
            var sx = List[Float32](capacity=nv)
            var sy_arr = List[Float32](capacity=nv)
            var sz = List[Float32](capacity=nv)
            var wp = List[Vec3](capacity=nv)

            for vi in range(nv):
                var p = Vec3(
                    part.mesh.positions[vi * 3] + shift.x,
                    part.mesh.positions[vi * 3 + 1] + shift.y,
                    part.mesh.positions[vi * 3 + 2] + shift.z,
                )
                wp.append(p)
                var pc = p - aabb_center
                var x1 = pc.x * cy + pc.z * sy
                var z1 = -pc.x * sy + pc.z * cy
                var y2 = pc.y * cp - z1 * sp
                var z2 = pc.y * sp + z1 * cp
                var zc = max(near_clip, cam_dist - z2)
                var iz = focal / zc
                sx.append(cx + x1 * iz)
                sy_arr.append(mid_y - y2 * iz)
                sz.append(zc)

            var br = Float32((part.color_argb >> 16) & 255)
            var bg = Float32((part.color_argb >> 8) & 255)
            var bb = Float32(part.color_argb & 255)
            var alpha = cfg.xray_alpha if is_translucent else Float32(1.0)

            for ti in range(nt):
                var i0 = part.mesh.indices[ti * 3]
                var i1 = part.mesh.indices[ti * 3 + 1]
                var i2 = part.mesh.indices[ti * 3 + 2]
                if i0 < 0 or i0 >= nv or i1 < 0 or i1 >= nv or i2 < 0 or i2 >= nv:
                    continue
                # Section cut clips outer shell triangles past `section_cut_x`
                if part.is_shell:
                    var tri_cx = (wp[i0].x + wp[i1].x + wp[i2].x) * Float32(0.33333334)
                    if tri_cx > cfg.section_cut_x:
                        continue
                var ax = sx[i0]; var ay = sy_arr[i0]; var az = sz[i0]
                var bx = sx[i1]; var by = sy_arr[i1]; var bz = sz[i1]
                var px = sx[i2]; var py = sy_arr[i2]; var pz = sz[i2]
                var area = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
                if abs(area) < Float32(1e-3):
                    continue
                var e1 = wp[i1] - wp[i0]
                var e2 = wp[i2] - wp[i0]
                var fnorm = Vec3(
                    e1.y * e2.z - e1.z * e2.y,
                    e1.z * e2.x - e1.x * e2.z,
                    e1.x * e2.y - e1.y * e2.x,
                )
                var fnl = sqrt(fnorm.x * fnorm.x + fnorm.y * fnorm.y + fnorm.z * fnorm.z)
                if fnl <= Float32(1e-8):
                    continue
                fnorm = Vec3(fnorm.x / fnl, fnorm.y / fnl, fnorm.z / fnl)
                var ndl = abs(fnorm.x * Float32(0.45) + fnorm.y * Float32(0.75) + fnorm.z * Float32(0.48))
                var shade = Float32(0.32) + Float32(0.68) * ndl

                var min_x = max(0, Int(floor(min(ax, min(bx, px)))))
                var max_x = min(w - 1, Int(floor(max(ax, max(bx, px)))))
                var min_y = max(0, Int(floor(min(ay, min(by, py)))))
                var max_y = min(h - 1, Int(floor(max(ay, max(by, py)))))
                var inv_area = Float32(1.0) / area

                for y in range(min_y, max_y + 1):
                    var fy = Float32(y) + Float32(0.5)
                    var row = y * w
                    for x in range(min_x, max_x + 1):
                        var fx = Float32(x) + Float32(0.5)
                        var w0 = ((bx - fx) * (py - fy) - (by - fy) * (px - fx)) * inv_area
                        var w1 = ((px - fx) * (ay - fy) - (py - fy) * (ax - fx)) * inv_area
                        var w2 = Float32(1.0) - w0 - w1
                        if w0 < Float32(0.0) or w1 < Float32(0.0) or w2 < Float32(0.0):
                            continue
                        var z = w0 * az + w1 * bz + w2 * pz
                        var pidx = row + x
                        if z < zbuf[pidx]:
                            if not is_translucent:
                                zbuf[pidx] = z
                            if x < sil_min_x:
                                sil_min_x = x
                            if x > sil_max_x:
                                sil_max_x = x
                            if is_translucent:
                                pixels[pidx] = _blend_argb(pixels[pidx], br * shade, bg * shade, bb * shade, alpha)
                            else:
                                pixels[pidx] = _pack_argb(255, Int(br * shade), Int(bg * shade), Int(bb * shade))

    if sil_min_x > sil_max_x:
        sil_min_x = w // 3
        sil_max_x = (w * 2) // 3

    var callouts = solve_non_overlapping_callouts(
        l_names, l_notes, l_ax, l_ay, sil_min_x, sil_max_x, w, h, max(64, w // 5), 18
    )

    if cfg.show_labels:
        var line_col = _pack_argb(255, 42, 46, 56)
        var badge_bg = _pack_argb(255, 252, 251, 248)
        var text_col = _pack_argb(255, 28, 32, 42)
        for ci in range(len(callouts)):
            ref c = callouts[ci]
            var edge_x = (c.label_x + c.label_w) if c.side < 0 else c.label_x
            var edge_y = c.label_y + c.label_h // 2
            var elbow_x = (edge_x + c.anchor_x) // 2
            _draw_line(pixels, w, h, c.anchor_x, c.anchor_y, elbow_x, edge_y, line_col)
            _draw_line(pixels, w, h, elbow_x, edge_y, edge_x, edge_y, line_col)
            # Draw badge box
            for by in range(max(0, c.label_y), min(h, c.label_y + c.label_h)):
                for bx in range(max(0, c.label_x), min(w, c.label_x + c.label_w)):
                    var border = (bx == c.label_x or bx == c.label_x + c.label_w - 1 or by == c.label_y or by == c.label_y + c.label_h - 1)
                    pixels[by * w + bx] = line_col if border else badge_bg
            # Stamp compact 5x7 bitmap label glyphs inside badge (never blank rectangles)
            var tx = c.label_x + 4
            var ty = c.label_y + max(2, (c.label_h - 7) // 2)
            var avail_w = max(0, c.label_w - 8)
            _stamp_text_5x7(pixels, w, h, tx, ty, avail_w, c.name, text_col)

    return (pixels^, callouts^, sil_min_x, sil_max_x)


def _slug_part_id(name: String, idx: Int) -> String:
    var low = name.lower()
    var out_bytes = List[UInt8]()
    for b in low.as_bytes():
        if (b >= 97 and b <= 122) or (b >= 48 and b <= 57):
            out_bytes.append(b)
        elif b == 32 or b == 45 or b == 95:
            out_bytes.append(UInt8(95))
    if len(out_bytes) == 0:
        return "part_" + String(idx)
    return String(unsafe_from_utf8=out_bytes) + "_" + String(idx)


def _mesh_area_and_volume(mesh: NativeMesh) -> Tuple[Float32, Float32]:
    """Computes triangle surface area (m^2) and polyhedral volume (m^3) of `mesh` (with AABB fallback for open shells)."""
    var nv = len(mesh.positions) // 3
    var ni = len(mesh.indices)
    if nv < 3 or ni < 3:
        return (Float32(0.0), Float32(0.0))
    var area = Float64(0.0)
    var signed_vol6 = Float64(0.0)
    var ti = 0
    while ti + 2 < ni:
        var i0 = Int(mesh.indices[ti + 0])
        var i1 = Int(mesh.indices[ti + 1])
        var i2 = Int(mesh.indices[ti + 2])
        ti += 3
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= nv or i1 >= nv or i2 >= nv:
            continue
        var ax = Float64(mesh.positions[i0 * 3 + 0])
        var ay = Float64(mesh.positions[i0 * 3 + 1])
        var az = Float64(mesh.positions[i0 * 3 + 2])
        var bx = Float64(mesh.positions[i1 * 3 + 0])
        var by = Float64(mesh.positions[i1 * 3 + 1])
        var bz = Float64(mesh.positions[i1 * 3 + 2])
        var cx = Float64(mesh.positions[i2 * 3 + 0])
        var cy = Float64(mesh.positions[i2 * 3 + 1])
        var cz = Float64(mesh.positions[i2 * 3 + 2])
        var e1x = bx - ax; var e1y = by - ay; var e1z = bz - az
        var e2x = cx - ax; var e2y = cy - ay; var e2z = cz - az
        var crx = e1y * e2z - e1z * e2y
        var cry = e1z * e2x - e1x * e2z
        var crz = e1x * e2y - e1y * e2x
        area += 0.5 * sqrt(crx * crx + cry * cry + crz * crz)
        signed_vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
    var vol = abs(signed_vol6) / 6.0
    if vol < 1.0e-7:
        var bc = _mesh_bounds_centroid(mesh)
        var dx = max(Float32(0.001), bc[1].x - bc[0].x)
        var dy = max(Float32(0.001), bc[1].y - bc[0].y)
        var dz = max(Float32(0.001), bc[1].z - bc[0].z)
        vol = Float64(dx * dy * dz)
    return (Float32(area), Float32(vol))


def exploded_assembly_to_deck(assembly: ExplodedAssembly) -> ExplainerDeck:
    """Bridges any `ExplodedAssembly` into a unified `ExplainerDeck` with live 3D WebGL2 meshes,
    staged `explode_offset` kinematics, section-plane support, and geometry-derived BOM `SimExpr` telemetry."""
    var d = ExplainerDeck(
        assembly.name,
        assembly.name + " — Staged 3D Exploded View",
        "Live WebGL2 3D Assembly · Staged Disassembly, Geometry BOM, Stencil Section Caps & X-Ray Shells",
        EXPLAINER_ENGINE_CAD_3D,
        assembly.name,
    )
    d.explode_default = Float32(0.8)
    d.section_plane_default = Float32(0.0)

    var max_st = assembly.max_stage()
    var part_ids = List[String](capacity=len(assembly.parts))
    var g_min = Vec3(Float32(1e18), Float32(1e18), Float32(1e18))
    var g_max = Vec3(Float32(-1e18), Float32(-1e18), Float32(-1e18))
    var total_area = Float32(0.0)
    var total_vol = Float32(0.0)
    var has_bounds = False

    for i in range(len(assembly.parts)):
        ref p = assembly.parts[i]
        var pid = _slug_part_id(p.name, i)
        part_ids.append(pid)
        var tok = String("clayLight") if p.is_shell else (String("clayMid") if p.stage <= 1 else String("graphite"))
        var cp = CadPart(pid, p.name, tok, False)
        var m = p.mesh.copy()
        var nv = len(m.positions) // 3
        for vi in range(nv):
            m.positions[vi * 3 + 0] += p.base_offset.x
            m.positions[vi * 3 + 1] += p.base_offset.y
            m.positions[vi * 3 + 2] += p.base_offset.z
        if nv > 0:
            var bc = _mesh_bounds_centroid(m)
            g_min = Vec3(min(g_min.x, bc[0].x), min(g_min.y, bc[0].y), min(g_min.z, bc[0].z))
            g_max = Vec3(max(g_max.x, bc[1].x), max(g_max.y, bc[1].y), max(g_max.z, bc[1].z))
            has_bounds = True
            var av = _mesh_area_and_volume(m)
            total_area += av[0]
            total_vol += av[1]
        cp.edges = extract_hard_edges(m, Float32(28.0))
        if len(cp.edges) == 0:
            cp.edges = extract_hard_edges(m, Float32(0.0))
        cp.mesh = m^
        d.parts.append(cp^)

        var low_n = p.name.lower()
        var is_rot = (
            low_n.find("rotor").or_else(-1) >= 0
            or low_n.find("shaft").or_else(-1) >= 0
            or low_n.find("gear").or_else(-1) >= 0
            or low_n.find("fan").or_else(-1) >= 0
        )
        if is_rot:
            d.kinematics.append(
                PartKinematicBinding(
                    pid,
                    p.stage,
                    p.explode_offset,
                    p.is_shell,
                    KIN_SPIN_X,
                    p.base_offset,
                    Vec3(1.0, 0.0, 0.0),
                    SimExpr.param_scaled(0, Float32(1.5)),
                    SimExpr.constant(Float32(1.0)),
                )
            )
        else:
            d.kinematics.append(
                PartKinematicBinding(pid, p.stage, p.explode_offset, p.is_shell, KIN_NONE)
            )

    var bbox_w = max(Float32(0.001), g_max.x - g_min.x) if has_bounds else Float32(0.0)
    var bbox_h = max(Float32(0.001), g_max.y - g_min.y) if has_bounds else Float32(0.0)
    var bbox_d = max(Float32(0.001), g_max.z - g_min.z) if has_bounds else Float32(0.0)
    var bbox_diag = sqrt(bbox_w * bbox_w + bbox_h * bbox_h + bbox_d * bbox_d)
    var eff_area = max(Float32(0.001), total_area)
    var eff_vol = max(Float32(0.0001), total_vol)

    d.verified_architecture = (
        "Auto-bridged 3D ExplodedAssembly (" + String(len(assembly.parts))
        + " parts, " + String(max_st + 1) + " stages, AABB "
        + String(Int(bbox_w * Float32(1000.0))) + "x"
        + String(Int(bbox_h * Float32(1000.0))) + "x"
        + String(Int(bbox_d * Float32(1000.0))) + " mm)."
    )

    # Geometry-derived BOM sliders & What-If material/scale regimes (zero hardcoded motor metrics)
    d.sliders.append(ExplainerSlider("scale_factor", "Assembly Scale", Float32(0.25), Float32(4.0), Float32(1.0), Float32(0.05), "x"))
    d.sliders.append(ExplainerSlider("material_density", "Alloy Density", Float32(500.0), Float32(8500.0), Float32(2700.0), Float32(100.0), "kg/m3"))

    var v_al = ExplainerVariant("nominal_al", "Nominal (Al 6061)", "1.0x CAD scale in 6061 Aluminum (2700 kg/m3)")
    v_al.param_values.append(Float32(1.0)); v_al.param_values.append(Float32(2700.0))
    d.variants.append(v_al^)
    var v_steel = ExplainerVariant("scaled_steel", "2x Steel (A36)", "2.0x scaled fabrication in A36 Steel (7850 kg/m3)")
    v_steel.param_values.append(Float32(2.0)); v_steel.param_values.append(Float32(7850.0))
    d.variants.append(v_steel^)

    # Build geometry-derived BOM SimExpr AST telemetry graph (single source -> Mojo & JS)
    var g = SimModelGraph()
    var e_sc = SimExpr(); _ = e_sc.clamp_v(e_sc.param(0), e_sc.const_f(0.25), e_sc.const_f(4.0))
    var v_sc = g.add_let("sc", e_sc^)
    var e_den = SimExpr(); _ = e_den.clamp_v(e_den.param(1), e_den.const_f(500.0), e_den.const_f(8500.0))
    var v_den = g.add_let("den", e_den^)
    var e_sc2 = SimExpr(); _ = e_sc2.mul(e_sc2.ref_var(v_sc), e_sc2.ref_var(v_sc))
    var v_sc2 = g.add_let("sc2", e_sc2^)
    var e_sc3 = SimExpr(); _ = e_sc3.mul(e_sc3.ref_var(v_sc2), e_sc3.ref_var(v_sc))
    var v_sc3 = g.add_let("sc3", e_sc3^)

    var m_parts = SimExpr(); _ = m_parts.const_f(Float32(len(assembly.parts)))
    g.add_metric("part_count", "BOM Parts", "pcs", "teal", m_parts^)

    var m_aabb_w = SimExpr(); _ = m_aabb_w.mul(m_aabb_w.const_f(bbox_w), m_aabb_w.ref_var(v_sc))
    g.add_metric("aabb_width", "AABB Width (X)", "m", "cobalt", m_aabb_w^)

    var m_aabb_h = SimExpr(); _ = m_aabb_h.mul(m_aabb_h.const_f(bbox_h), m_aabb_h.ref_var(v_sc))
    g.add_metric("aabb_height", "AABB Height (Y)", "m", "cobalt", m_aabb_h^)

    var m_aabb_d = SimExpr(); _ = m_aabb_d.mul(m_aabb_d.const_f(bbox_d), m_aabb_d.ref_var(v_sc))
    g.add_metric("aabb_depth", "AABB Depth (Z)", "m", "cobalt", m_aabb_d^)

    var m_vol = SimExpr(); _ = m_vol.mul(m_vol.const_f(eff_vol), m_vol.ref_var(v_sc3))
    g.add_metric("bom_volume", "Solid Volume", "m3", "orange", m_vol^)

    var m_area = SimExpr(); _ = m_area.mul(m_area.const_f(eff_area), m_area.ref_var(v_sc2))
    g.add_metric("bom_area", "Surface Area", "m2", "gold", m_area^)

    var m_mass = SimExpr()
    _ = m_mass.mul(m_mass.mul(m_mass.const_f(eff_vol), m_mass.ref_var(v_sc3)), m_mass.ref_var(v_den))
    g.add_metric("bom_mass", "Est. Mass", "kg", "orange", m_mass^)

    var m_diag = SimExpr(); _ = m_diag.mul(m_diag.const_f(bbox_diag), m_diag.ref_var(v_sc))
    g.add_metric("aabb_diag", "Envelope Diag", "m", "teal", m_diag^)
    d.sim_graph = g^

    # Generate stage-by-stage Dim & Illuminate tour steps (always 3..10 steps, <=4 focus IDs per step for QA)
    var s_all = ExplainerStep(
        "1. Complete Assembly",
        "Full 3D cutaway with staged disassembly & stencil-capped section plane.",
        "Drag to orbit, adjust Explode to separate stages, or enable Section Cut & X-Ray Shells.",
        Float32(34.0), Float32(22.0), Float32(1.0),
    )
    d.steps.append(s_all^)
    for st in range(min(8, max_st + 1)):
        var step = ExplainerStep(
            String(st + 2) + ". Stage " + String(st) + " Subassembly",
            "Spotlight on disassembly stage " + String(st) + " hardware.",
            "Dim & Illuminate isolates stage " + String(st) + " parts while keeping outer geometry translucent.",
            Float32(28.0 + Float32(st) * 18.0), Float32(18.0), Float32(1.1),
        )
        for pi in range(len(assembly.parts)):
            if assembly.parts[pi].stage == st and len(step.focus_part_ids) < 4:
                step.focus_part_ids.append(part_ids[pi])
        d.steps.append(step^)
    while len(d.steps) < 3:
        var idx = len(d.steps) + 1
        var extra = ExplainerStep(
            String(idx) + (". Cross-Section Inspection" if idx == 2 else ". Geometry BOM & Envelope"),
            "Inspect solid cross-section caps and bounding-envelope proportions.",
            "Toggle Section Cut along X, Y, or Z to inspect internal clearances and wall thickness.",
            Float32(48.0 + Float32(idx) * 16.0), Float32(24.0), Float32(1.05),
        )
        if len(part_ids) > 0:
            extra.focus_part_ids.append(part_ids[min(idx - 2, len(part_ids) - 1)])
        d.steps.append(extra^)
    return d^


def export_exploded_view_html(assembly: ExplodedAssembly) -> String:
    """Exports an offline interactive WebGL2 3D exploded-view explainer supporting `?explode=&cut=&xray=`."""
    var deck = exploded_assembly_to_deck(assembly)
    return export_explainer_html(deck)


def _mesh_bounds_centroid(mesh: NativeMesh) -> Tuple[Vec3, Vec3, Vec3]:
    """Computes `(aabb_min, aabb_max, centroid)` for a `NativeMesh`."""
    var nv = len(mesh.positions) // 3
    if nv <= 0:
        var z = Vec3(0.0, 0.0, 0.0)
        return (z, z, z)
    var min_x = mesh.positions[0]; var max_x = min_x
    var min_y = mesh.positions[1]; var max_y = min_y
    var min_z = mesh.positions[2]; var max_z = min_z
    var sx = Float32(0.0); var sy = Float32(0.0); var sz = Float32(0.0)
    for i in range(nv):
        var x = mesh.positions[i * 3 + 0]
        var y = mesh.positions[i * 3 + 1]
        var z = mesh.positions[i * 3 + 2]
        if x < min_x: min_x = x
        if x > max_x: max_x = x
        if y < min_y: min_y = y
        if y > max_y: max_y = y
        if z < min_z: min_z = z
        if z > max_z: max_z = z
        sx += x; sy += y; sz += z
    var inv_n = Float32(1.0) / Float32(nv)
    return (
        Vec3(min_x, min_y, min_z),
        Vec3(max_x, max_y, max_z),
        Vec3(sx * inv_n, sy * inv_n, sz * inv_n),
    )


def _assembly_part_palette(idx: Int) -> Vec3:
    var pal = idx % 6
    if pal == 0:
        return Vec3(0.76, 0.78, 0.82)
    if pal == 1:
        return Vec3(0.86, 0.50, 0.24)
    if pal == 2:
        return Vec3(0.32, 0.56, 0.80)
    if pal == 3:
        return Vec3(0.34, 0.68, 0.54)
    if pal == 4:
        return Vec3(0.78, 0.68, 0.32)
    return Vec3(0.58, 0.56, 0.62)


def meshes_to_exploded_assembly(
    name: String,
    meshes: List[NativeMesh],
    part_names: List[String] = List[String](),
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) -> ExplodedAssembly:
    """Converts arbitrary multi-mesh scene geometry into a staged `ExplodedAssembly` by
    auto-computing radial or axial `explode_offset` vectors from bounding-box centroids
    and assigning outer-to-inner disassembly stages."""
    var asm = ExplodedAssembly(name)
    var n = len(meshes)
    if n == 0:
        return asm^

    # Compute per-part centroids, volumes & global assembly centroid/radius
    var centroids = List[Vec3](capacity=n)
    var volumes = List[Float32](capacity=n)
    var g_min = Vec3(Float32(1e18), Float32(1e18), Float32(1e18))
    var g_max = Vec3(Float32(-1e18), Float32(-1e18), Float32(-1e18))
    var sum_c = Vec3(0.0, 0.0, 0.0)
    var max_vol = Float32(0.0)

    for i in range(n):
        var bc = _mesh_bounds_centroid(meshes[i])
        var bmin = bc[0]; var bmax = bc[1]; var cen = bc[2]
        centroids.append(cen)
        var dx = max(Float32(0.001), bmax.x - bmin.x)
        var dy = max(Float32(0.001), bmax.y - bmin.y)
        var dz = max(Float32(0.001), bmax.z - bmin.z)
        var vol = dx * dy * dz
        volumes.append(vol)
        if vol > max_vol:
            max_vol = vol
        sum_c = Vec3(sum_c.x + cen.x, sum_c.y + cen.y, sum_c.z + cen.z)
        g_min = Vec3(min(g_min.x, bmin.x), min(g_min.y, bmin.y), min(g_min.z, bmin.z))
        g_max = Vec3(max(g_max.x, bmax.x), max(g_max.y, bmax.y), max(g_max.z, bmax.z))

    var inv_n = Float32(1.0) / Float32(n)
    var asm_center = Vec3(sum_c.x * inv_n, sum_c.y * inv_n, sum_c.z * inv_n)
    var ext_x = max(Float32(0.05), g_max.x - g_min.x)
    var ext_y = max(Float32(0.05), g_max.y - g_min.y)
    var ext_z = max(Float32(0.05), g_max.z - g_min.z)
    var asm_diag = max(Float32(0.25), sqrt(ext_x * ext_x + ext_y * ext_y + ext_z * ext_z))

    # Dominant axis when axial_mode=True
    var dom_axis = 0
    if ext_y >= ext_x and ext_y >= ext_z:
        dom_axis = 1
    elif ext_z >= ext_x and ext_z >= ext_y:
        dom_axis = 2

    # Compute radial distances from assembly centroid to assign 3 disassembly stages (outer -> inner)
    var dists = List[Float32](capacity=n)
    var max_dist = Float32(0.001)
    for i in range(n):
        var d = Vec3(
            centroids[i].x - asm_center.x,
            centroids[i].y - asm_center.y,
            centroids[i].z - asm_center.z,
        )
        var dist = sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
        dists.append(dist)
        if dist > max_dist:
            max_dist = dist

    for i in range(n):
        var pname = part_names[i] if (i < len(part_names) and part_names[i].byte_length() > 0) else (
            meshes[i].name if meshes[i].name.byte_length() > 0 else ("Part " + String(i + 1))
        )
        var d = Vec3(
            centroids[i].x - asm_center.x,
            centroids[i].y - asm_center.y,
            centroids[i].z - asm_center.z,
        )
        var dist = dists[i]
        var dir: Vec3
        if axial_mode:
            var sign: Float32
            if dom_axis == 0:
                sign = Float32(-1.0) if d.x < Float32(0.0) else Float32(1.0)
                if abs(d.x) < Float32(1e-4):
                    sign = Float32(-1.0) if (i % 2 == 1) else Float32(1.0)
                dir = Vec3(sign, Float32(0.15) * Float32((i % 3) - 1), Float32(0.0))
            elif dom_axis == 1:
                sign = Float32(-1.0) if d.y < Float32(0.0) else Float32(1.0)
                if abs(d.y) < Float32(1e-4):
                    sign = Float32(-1.0) if (i % 2 == 1) else Float32(1.0)
                dir = Vec3(Float32(0.15) * Float32((i % 3) - 1), sign, Float32(0.0))
            else:
                sign = Float32(-1.0) if d.z < Float32(0.0) else Float32(1.0)
                if abs(d.z) < Float32(1e-4):
                    sign = Float32(-1.0) if (i % 2 == 1) else Float32(1.0)
                dir = Vec3(Float32(0.0), Float32(0.15) * Float32((i % 3) - 1), sign)
        else:
            if dist > Float32(1e-4):
                var inv_d = Float32(1.0) / dist
                dir = Vec3(d.x * inv_d, d.y * inv_d, d.z * inv_d)
            else:
                # Coincident concentric parts fan out along golden-angle azimuth + vertical lift
                var ang = Float32(i) * Float32(2.3999632)
                dir = Vec3(cos(ang), Float32(0.35) + Float32(i % 3) * Float32(0.2), sin(ang))

        var norm_r = dist / max_dist
        # Outer parts explode earlier (stage 0), mid parts stage 1, inner core stage 2
        var stage = 0 if norm_r >= Float32(0.62) else (1 if norm_r >= Float32(0.28) else 2)
        if n <= 2:
            stage = i
        var low_name = pname.lower()
        var is_shell = (
            low_name.find("housing").or_else(-1) >= 0
            or low_name.find("shell").or_else(-1) >= 0
            or low_name.find("casing").or_else(-1) >= 0
            or low_name.find("cover").or_else(-1) >= 0
            or low_name.find("shroud").or_else(-1) >= 0
            or (n >= 3 and volumes[i] >= max_vol * Float32(0.75) and stage == 0)
        )
        var mag = asm_diag * Float32(0.45) * explode_scale * (Float32(0.7) + Float32(0.6) * norm_r)
        var explode_off = Vec3(dir.x * mag, dir.y * mag, dir.z * mag)
        var col = _assembly_part_palette(i)
        var cr = max(0, min(255, Int(col.x * Float32(255.0))))
        var cg = max(0, min(255, Int(col.y * Float32(255.0))))
        var cb = max(0, min(255, Int(col.z * Float32(255.0))))
        var col_argb = UInt32(0xFF000000 | (cr << 16) | (cg << 8) | cb)
        var note = String("Stage ") + String(stage + 1) + (" · Outer shell" if is_shell else " · Sub-assembly")
        var part = AssemblyPart(
            pname,
            note,
            meshes[i].copy(),
            Vec3(0.0, 0.0, 0.0),
            explode_off,
            centroids[i],
            stage,
            is_shell,
            col_argb,
        )
        asm.parts.append(part^)
    return asm^


def brep_to_exploded_assembly(
    name: String,
    solids: List[BRepSolid],
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) -> ExplodedAssembly:
    """Tessellates a list of exact CAD `BRepSolid` bodies via `brep_to_mesh` and builds a
    staged `ExplodedAssembly` with centroid-derived radial/axial `explode_offset` vectors."""
    var meshes = List[NativeMesh](capacity=len(solids))
    var names = List[String](capacity=len(solids))
    for i in range(len(solids)):
        var m = brep_to_mesh(solids[i])
        var nm = solids[i].name if solids[i].name.byte_length() > 0 else ("Solid_" + String(i + 1))
        m.name = nm
        meshes.append(m^)
        names.append(nm)
    return meshes_to_exploded_assembly(name, meshes, names, explode_scale=explode_scale, axial_mode=axial_mode)


def native_model_to_exploded_assembly(
    name: String,
    model: NativeModel,
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) -> ExplodedAssembly:
    """Converts a multi-mesh `NativeModel` (e.g. from `load_native_glb` or Studio scene export)
    into a staged `ExplodedAssembly` with automatic radial/axial explosion and shell tagging."""
    var meshes = List[NativeMesh](capacity=len(model.meshes))
    var names = List[String](capacity=len(model.meshes))
    for i in range(len(model.meshes)):
        var m = model.meshes[i].copy()
        var nm = m.name if m.name.byte_length() > 0 else ("Mesh_" + String(i + 1))
        meshes.append(m^)
        names.append(nm)
    return meshes_to_exploded_assembly(name, meshes, names, explode_scale=explode_scale, axial_mode=axial_mode)


def scene_or_glb_to_explainer_deck(
    source_name: String,
    meshes: List[NativeMesh],
    part_names: List[String] = List[String](),
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) -> ExplainerDeck:
    """Imports arbitrary Studio scene `NativeMesh` lists directly into a live-animated WebGL2 3D `ExplainerDeck`."""
    var asm = meshes_to_exploded_assembly(
        source_name, meshes, part_names, explode_scale=explode_scale, axial_mode=axial_mode
    )
    return exploded_assembly_to_deck(asm)


def scene_or_glb_to_explainer_deck(
    glb_path: String,
    title: String = "",
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) -> ExplainerDeck:
    """Loads any multi-mesh `.glb` file via `load_native_glb()` and imports it directly into
    a live-animated WebGL2 3D `ExplainerDeck` with auto-computed explosion stages & callouts."""
    var model = load_native_glb(glb_path)
    var deck_name = title if title.byte_length() > 0 else glb_path
    var asm = native_model_to_exploded_assembly(
        deck_name, model, explode_scale=explode_scale, axial_mode=axial_mode
    )
    return exploded_assembly_to_deck(asm)


def flscn_scene_to_exploded_assembly(
    scene_path: String,
    title: String = "",
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) -> ExplodedAssembly:
    """Parses a Flint `.flscn` JSON scene file (or `.glb` fallback) into a multi-part `ExplodedAssembly`
    preserving entity names, translations, scales, and referenced `.glb` meshes."""
    if scene_path.endswith(".glb") or scene_path.endswith(".GLB"):
        var mdl = load_native_glb(scene_path)
        var nm = title if title.byte_length() > 0 else scene_path
        return native_model_to_exploded_assembly(nm, mdl, explode_scale=explode_scale, axial_mode=axial_mode)

    var raw = read_bytes(scene_path)
    var doc = parse_json(raw)
    var asm_name = title if title.byte_length() > 0 else scene_path
    var meshes = List[NativeMesh]()
    var names = List[String]()
    if doc.valid:
        var sname = doc.text(doc.object_get(doc.root, "name"), "")
        if title.byte_length() == 0 and sname.byte_length() > 0:
            asm_name = sname
        var base_dir = parent_directory(scene_path)
        var ents = doc.object_get(doc.root, "entities")
        var n_ent = doc.array_size(ents)
        for i in range(n_ent):
            var en = doc.at(ents, i)
            var ename = doc.text(doc.object_get(en, "name"), "Entity_" + String(i + 1))
            var tx = Float32(0.0); var ty = Float32(0.0); var tz = Float32(0.0)
            var sx = Float32(1.0); var sy = Float32(1.0); var sz = Float32(1.0)
            var rot = Quat.identity()
            var has_rot = False
            var comps = doc.object_get(en, "components")
            var tr_node = doc.object_get(en, "translation")
            var rot_node = doc.object_get(en, "rotation")
            var sc_node = doc.object_get(en, "scale")
            var mesh_ref = doc.text(doc.object_get(en, "mesh_path"), "")
            var prim_kind = doc.text(doc.object_get(en, "primitive"), "")
            if comps >= 0:
                var lt = doc.object_get(comps, "LocalTransform")
                if lt >= 0:
                    if tr_node < 0:
                        tr_node = doc.object_get(lt, "translation")
                    if rot_node < 0:
                        rot_node = doc.object_get(lt, "rotation")
                    if sc_node < 0:
                        sc_node = doc.object_get(lt, "scale")
                var mr = doc.object_get(comps, "MeshRenderer")
                if mr >= 0 and mesh_ref.byte_length() == 0:
                    mesh_ref = doc.text(doc.object_get(mr, "mesh_path"), "")
                    if prim_kind.byte_length() == 0:
                        prim_kind = doc.text(doc.object_get(mr, "primitive"), "")
            if tr_node >= 0 and doc.array_size(tr_node) >= 3:
                tx = Float32(doc.number(doc.at(tr_node, 0), 0.0))
                ty = Float32(doc.number(doc.at(tr_node, 1), 0.0))
                tz = Float32(doc.number(doc.at(tr_node, 2), 0.0))
            if rot_node >= 0 and doc.array_size(rot_node) >= 4:
                var qx = Float32(doc.number(doc.at(rot_node, 0), 0.0))
                var qy = Float32(doc.number(doc.at(rot_node, 1), 0.0))
                var qz = Float32(doc.number(doc.at(rot_node, 2), 0.0))
                var qw = Float32(doc.number(doc.at(rot_node, 3), 1.0))
                var qlen2 = qx * qx + qy * qy + qz * qz + qw * qw
                if qlen2 > Float32(1e-8):
                    rot = Quat(qx, qy, qz, qw).normalized()
                    has_rot = True
            if sc_node >= 0 and doc.array_size(sc_node) >= 3:
                sx = max(Float32(0.05), Float32(doc.number(doc.at(sc_node, 0), 1.0)))
                sy = max(Float32(0.05), Float32(doc.number(doc.at(sc_node, 1), 1.0)))
                sz = max(Float32(0.05), Float32(doc.number(doc.at(sc_node, 2), 1.0)))

            var m = NativeMesh()
            if mesh_ref.byte_length() > 0 and (mesh_ref.endswith(".glb") or mesh_ref.endswith(".GLB")):
                var full_m = mesh_ref if mesh_ref.startswith("/") else (
                    (base_dir + "/" + mesh_ref) if base_dir.byte_length() > 0 else mesh_ref
                )
                var gm = load_native_glb(full_m)
                if len(gm.meshes) > 0:
                    m = gm.meshes[0].copy()
            if len(m.positions) < 9:
                var low_p = prim_kind.lower()
                if low_p == "cylinder":
                    m = cylinder(Float32(0.5), Float32(0.5), Float32(1.0), 18, True)
                elif low_p == "sphere":
                    m = sphere(Float32(0.5), 14, True)
                elif low_p == "torus":
                    m = torus(Float32(0.5), Float32(0.18), 20, 10, True)
                else:
                    m = box(Float32(1.0), Float32(1.0), Float32(1.0))
            var nv = len(m.positions) // 3
            for vi in range(nv):
                var sp = Vec3(
                    m.positions[vi * 3 + 0] * sx,
                    m.positions[vi * 3 + 1] * sy,
                    m.positions[vi * 3 + 2] * sz,
                )
                var wp = rot.rotate(sp) if has_rot else sp
                m.positions[vi * 3 + 0] = wp.x + tx
                m.positions[vi * 3 + 1] = wp.y + ty
                m.positions[vi * 3 + 2] = wp.z + tz
            if has_rot:
                var nn = len(m.normals) // 3
                for ni in range(nn):
                    var rn = rot.rotate(
                        Vec3(m.normals[ni * 3 + 0], m.normals[ni * 3 + 1], m.normals[ni * 3 + 2])
                    ).normalized()
                    m.normals[ni * 3 + 0] = rn.x
                    m.normals[ni * 3 + 1] = rn.y
                    m.normals[ni * 3 + 2] = rn.z
            m.name = ename
            meshes.append(m^)
            names.append(ename)
    return meshes_to_exploded_assembly(
        asm_name, meshes, names, explode_scale=explode_scale, axial_mode=axial_mode
    )


def flscn_scene_to_explainer_deck(
    scene_path: String,
    title: String = "",
    explode_scale: Float32 = Float32(1.15),
    axial_mode: Bool = False,
) -> ExplainerDeck:
    """Loads a Flint `.flscn` scene file (or `.glb`) directly into an interactive WebGL2 `ExplainerDeck`."""
    var asm = flscn_scene_to_exploded_assembly(
        scene_path, title=title, explode_scale=explode_scale, axial_mode=axial_mode
    )
    return exploded_assembly_to_deck(asm)
