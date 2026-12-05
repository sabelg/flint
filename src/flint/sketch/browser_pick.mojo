"""Nearest two-sided triangle hits on the current browser sketch geometry."""
from std.ffi import external_call
from flint.core.math import Vec2, Vec3
from flint.sketch.browser_camera import PointerRay, pointer_ray


@fieldwise_init
struct MeshHit(Copyable, ImplicitlyCopyable, Movable):
    """A stable draw handle, zero-based triangle, world hit, distance and interpolated mesh UV."""
    var draw: Int
    var triangle: Int
    var position: Vec3
    var distance: Float32
    var uv: Vec2
    var has_uv: Bool


def pick_ray(ray: PointerRay) -> Optional[MeshHit]:
    """Find the closest forward geometric hit. UVs are measured before material UV scale."""
    var ids = Array[Int32, 3](fill=0)
    var values = Array[Float32, 6](fill=0)
    if external_call["flint_pick_ray", Int32](
        ray.origin.x, ray.origin.y, ray.origin.z,
        ray.direction.x, ray.direction.y, ray.direction.z,
        Pointer(to=ids[0]), Pointer(to=values[0]),
    ) == 0:
        return None
    return MeshHit(
        Int(ids[0]), Int(ids[1]), Vec3(values[0], values[1], values[2]),
        values[3], Vec2(values[4], values[5]), ids[2] != 0,
    )


def pick_pointer() -> Optional[MeshHit]:
    """Pick through the pointer using the current orbit, zoom and projection."""
    var ray = pointer_ray()
    if ray:
        return pick_ray(ray.value())
    return None
