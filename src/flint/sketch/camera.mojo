"""A named sketch can keep several camera views and switch between them."""
from flint.core.math import Vec3


struct StageCamera(Copyable, ImplicitlyCopyable, Movable):
    """A camera pose with a vertical FOV in degrees or a positive parallel span in world units."""
    var eye: Vec3
    var target: Vec3
    var fov_deg: Float32
    var ortho_height: Float32

    def __init__(out self, eye: Vec3, target: Vec3, fov_deg: Float32 = 55.0, ortho_height: Float32 = 0.0):
        self.eye = eye
        self.target = target
        self.fov_deg = fov_deg
        self.ortho_height = ortho_height
