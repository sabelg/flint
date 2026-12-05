from flint.sketch.browser import find_draw, key_down, pointer_down, set_controls, set_position, set_rotation, state_get, state_set
from motion import gate_angle, gate_center, step_link

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    if state_get(2) == 0:
        set_controls("Tap the scene or press Space to release the counterweight.")
        state_set(2, 1)
    var elapsed = state_get(0)
    var opening = state_get(1)
    var weight = step_link(elapsed, opening, key_down(32) or pointer_down(), dt)
    var center = gate_center(opening)
    set_position(find_draw("Counterweight"), weight.x, weight.y, weight.z)
    var gate = find_draw("Hinged gate")
    set_position(gate, center.x, center.y, center.z)
    set_rotation(gate, 0, gate_angle(opening), 0)
    state_set(0, elapsed)
    state_set(1, opening)
