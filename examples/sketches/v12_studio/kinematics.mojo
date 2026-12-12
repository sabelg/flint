"""Shared dimensions and slider-crank solution for the 65-degree V12 study."""
from std.math import cos, sin, sqrt
from flint.core.detmath import det_atan2

comptime CRANK_Y: Float32 = 1.24
comptime THROW: Float32 = 0.29
comptime ROD_LENGTH: Float32 = 1.0
comptime BANK_ANGLE: Float32 = 32.5
comptime DEG: Float32 = 0.017453292519943295


def pulley_radius(wheel: Int) -> Float32:
    # The belt uses the same pitch radii in the geometry and drive calculation.
    var radii: Array[Float32, 6] = [0.32, 0.145, 0.137, 0.20, 0.135, 0.15]
    return radii[wheel]


def bank(cylinder: Int) -> Float32:
    return -1 if cylinder % 2 == 0 else 1


def journal_z(journal: Int) -> Float32:
    return 1.40 - 0.56 * Float32(journal)


def cylinder_z(cylinder: Int) -> Float32:
    return journal_z(cylinder // 2) + 0.05 * bank(cylinder)


def phasing(journal: Int) -> Float32:
    # The centre pair share a plane, with matching throws at the opposite ends.
    var plane = journal if journal < 3 else 5-journal
    return Float32(plane) * 120


@fieldwise_init
struct Linkage(Copyable, Movable):
    var pin_x: Float32
    var pin_y: Float32
    var wrist_x: Float32
    var wrist_y: Float32
    var rod_deg: Float32


def linkage(cylinder: Int, crank_degrees: Float32) -> Linkage:
    var theta = (crank_degrees + phasing(cylinder // 2)) * DEG
    var pin_x = THROW * sin(theta)
    var pin_y = THROW * cos(theta)
    var beta = bank(cylinder) * BANK_ANGLE * DEG
    var axis_x = sin(beta)
    var axis_y = cos(beta)
    # The wrist lies on the bore axis at exactly one rod length from the pin.
    var projected = axis_x * pin_x + axis_y * pin_y
    var along = projected + sqrt(ROD_LENGTH * ROD_LENGTH - THROW * THROW + projected * projected)
    var wrist_x = along * axis_x
    var wrist_y = along * axis_y
    return Linkage(pin_x, CRANK_Y + pin_y, wrist_x, CRANK_Y + wrist_y,
                   -det_atan2(wrist_x - pin_x, wrist_y - pin_y) / DEG)
