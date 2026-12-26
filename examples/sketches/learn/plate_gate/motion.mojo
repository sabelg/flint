"""The counterweight falls onto the plate and latches the gate."""
from flint.core.math import Vec3
from flint.core.detmath import det_cos, det_sin
from flint.sketch.prop_physics import PropBody
from flint.sketch.mechanisms import Hinge, PressurePlate, step_gate
from interaction_layout import plate_top, gate_hinge

def step_link(mut elapsed: Float32, mut opening: Float32, release: Bool, dt: Float32) -> Vec3:
    if release or elapsed > 0:
        elapsed = min(Float32(2), elapsed + max(Float32(0), min(Float32(.06), dt)))
    var top = plate_top()
    var height = max(Float32(.25), 2.25 - 9 * elapsed * elapsed)
    var weight = PropBody(top + Vec3(0, height, 0), Vec3(.25, .25, .25))
    if PressurePlate(top, .6, .6).pressed(weight):
        opening = step_gate(opening, 1.25, dt)
    return weight.center

def gate_angle(opening: Float32) -> Float32:
    return Hinge(0,90).angle(opening)

def gate_center(opening: Float32) -> Vec3:
    var angle = gate_angle(opening) * Float32(.01745329252)
    return gate_hinge() + Vec3(.8 * det_cos(angle), 1, -.8 * det_sin(angle))
