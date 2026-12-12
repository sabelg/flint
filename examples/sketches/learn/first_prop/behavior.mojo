from flint.sketch.browser import orbit_controls, opacity_control, state_get_int, state_set_int

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    if state_get_int(0)==0:
        orbit_controls()
        _=opacity_control("Workshop prop","Prop opacity")
        state_set_int(0,1)
