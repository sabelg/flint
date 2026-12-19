"""Picking rays through the current WebGL sketch camera, including orbit and zoom."""
from std.ffi import external_call
from std.math import isfinite
from flint.core.math import Vec3
from flint.sketch.browser import pointer_x, pointer_y


@fieldwise_init
struct PointerRay(Copyable, ImplicitlyCopyable, Movable):
    var origin: Vec3
    var direction: Vec3

    def intersect_y(self, height: Float32) -> Optional[Vec3]:
        """Intersect the forward ray with the horizontal world plane y = height."""
        if not isfinite(height) or abs(self.direction.y) <= 1e-6:
            return None
        var distance = (height - self.origin.y) / self.direction.y
        if distance < 0 or not isfinite(distance):
            return None
        var x = self.origin.x + self.direction.x * distance
        var z = self.origin.z + self.direction.z * distance
        if not isfinite(x) or not isfinite(z):
            return None
        return Vec3(x, height, z)


def pointer_ray() -> Optional[PointerRay]:
    """Read a world-space ray through the pointer, or None outside the canvas."""
    var data = Array[Float32, 6](fill=0)
    if external_call["flint_pointer_ray", Int32](pointer_x(), pointer_y(), Pointer(to=data[0])) == 0:
        return None
    return PointerRay(Vec3(data[0], data[1], data[2]), Vec3(data[3], data[4], data[5]))
