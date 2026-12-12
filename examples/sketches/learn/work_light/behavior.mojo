from flint.sketch.browser import state_get, state_set
from flint.sketch.browser_lights import set_spot_pose, set_spot_shadow


@export("flint_control")
def control(key: Int32, value: Float32) abi("C"):
    if key == 1:
        _ = set_spot_shadow(0, value)
    elif key == 2:
        _ = set_spot_pose(0, value, 3.6, 2.7, 0, .25, 0)


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    if state_get(0) == 0:
        _ = set_spot_shadow(0)
        state_set(0, 1)
