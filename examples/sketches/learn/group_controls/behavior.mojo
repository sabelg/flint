from flint.sketch.browser import orbit_controls, opacity_control, visibility_control, state_get_int, state_set_int


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    if state_get_int(0) == 0:
        orbit_controls()
        _ = visibility_control("Housing", "Show housing")
        _ = opacity_control("Cover", "Cover opacity")
        state_set_int(0, 1)
