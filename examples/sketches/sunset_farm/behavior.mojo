"""Expose Flint camera rays and mesh picking to the farm editor."""
@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    pass
