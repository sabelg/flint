"""Browser performance score for Tidal Loom."""
from std.math import max, min, sin
from flint.sketch.browser import (
    key_down, pointer_down, pointer_x, pointer_y, set_color, set_position, set_rotation, state_get, state_set,
)
from score import SHUTTLES, TAU, VANES, shuttle_point, vane_palette


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    # Store the switch, its previous key state, the eased tide and the continuous phase.
    var high = state_get(0)
    var pressed = key_down(66)
    if pressed and state_get(1) < 0.5:
        high = 1 - high
    state_set(0, high)
    state_set(1, Float32(1) if pressed else Float32(0))
    var tide = state_get(2)
    tide += (high-tide) * min(Float32(1), 3*dt)
    state_set(2, tide)
    var phase = state_get(3) + dt*(0.80 + 1.42*tide)
    state_set(3, phase)
    var touching = pointer_down()
    var touch_x = pointer_x()
    var touch_y = pointer_y()
    for i in range(VANES):
        var u = Float32(i)/Float32(VANES-1)
        var wave = sin(phase*1.42 - TAU*u)
        var crest = max(Float32(0), 1 - abs(u-touch_x)*4.5) if touching else Float32(0)
        var roll = (19+40*tide)*wave + crest*(43+39*touch_y)
        set_rotation(i, roll, 0, 3.2*sin(phase*0.74 + TAU*u))
        var warmth = min(Float32(1), tide*(0.70+0.23*wave) + crest*0.93)
        var rgb = vane_palette(i, warmth)
        set_color(i, rgb[0], rgb[1], rgb[2])
    for i in range(SHUTTLES):
        var p = shuttle_point(i, phase)
        set_position(VANES+i, p[0], p[1], p[2])
    _ = time
