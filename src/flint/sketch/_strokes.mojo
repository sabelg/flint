"""Camera-facing ribbons with widths measured at the output framebuffer."""
from std.math import isfinite, tan
from flint.anim.pose import invert_affine_mat4
from flint.assets.model import NativeMesh
from flint.core.math import Mat4, Vec3
from flint.ecs.world import Entity
from flint.render.render_world import RenderCameraPacket
from flint.sketch.geometry import _triangle, _valid_points, _vertex


@fieldwise_init
struct StrokeView(Copyable, Movable):
    var transform: Mat4
    var camera: RenderCameraPacket
    var height: Int

    def matches(self, other: Self) -> Bool:
        if self.height != other.height or self.transform.values != other.transform.values:
            return False
        var a = self.camera
        var b = other.camera
        return (
            (a.eye - b.eye).length_squared() == 0
            and (a.target - b.target).length_squared() == 0
            and a.ortho_height == b.ortho_height
            and a.fov_y_deg == b.fov_y_deg and a.near_z == b.near_z
        )


@fieldwise_init
struct StrokePath(Copyable, Movable):
    var entity: Entity
    var points: List[Vec3]
    var width_px: Float32
    var tip_width_px: Float32
    var view: StrokeView


def stroke_geometry(points: List[Vec3], width_px: Float32, tip_width_px: Float32, view: StrokeView) -> NativeMesh:
    var mesh = NativeMesh()
    if len(points) < 2 or not _valid_points(points, width_px) or not isfinite(tip_width_px) or tip_width_px < 0:
        return mesh^
    var camera = view.camera
    var forward = (camera.target - camera.eye).normalized()
    var inv = invert_affine_mat4(view.transform)
    var normal = Vec3(
        view.transform.transform_vector(Vec3(1, 0, 0)).dot(-forward),
        view.transform.transform_vector(Vec3(0, 1, 0)).dot(-forward),
        view.transform.transform_vector(Vec3(0, 0, 1)).dot(-forward),
    ).normalized()
    var unit_span = 2 * tan(camera.fov_y_deg * Float32(0.00872664626))
    var arc = List[Float32]()
    var pixel_sizes = List[Float32]()
    var sides = List[Vec3]()
    var previous = Vec3()
    var total: Float32 = 0
    for i in range(len(points)):
        var rel = view.transform.transform_point(points[i]) - camera.eye
        var depth = max(camera.near_z, rel.dot(forward))
        var span = camera.ortho_height if camera.ortho_height > 0 else depth * unit_span
        pixel_sizes.append(span / Float32(max(1, view.height)))
        var projected = rel if camera.ortho_height > 0 else rel * (1 / depth)
        if i > 0:
            total += view.transform.transform_vector(points[i] - points[i-1]).length()
            sides.append(forward.cross(projected - previous).normalized())
        arc.append(total)
        previous = projected
    mesh.double_sided = True
    for i in range(len(points)):
        var incoming = sides[max(0, i-1)]
        var outgoing = sides[min(i, len(sides)-1)]
        var side = (incoming + outgoing).normalized()
        if side.length_squared() == 0:
            side = outgoing
        # Limit miter length at acute turns. Adjacent segments share this vertex pair.
        var miter = 1 / max(Float32(0.5), max(side.dot(incoming), side.dot(outgoing)))
        var width = width_px + (tip_width_px - width_px) * (arc[i] / max(total, Float32(1e-12)))
        var offset = inv.transform_vector(side * (width * pixel_sizes[i] * miter * Float32(0.5)))
        var left = points[i] - offset
        var right = points[i] + offset
        if not (isfinite(left.x) and isfinite(left.y) and isfinite(left.z)
                and isfinite(right.x) and isfinite(right.y) and isfinite(right.z)):
            return NativeMesh()
        _vertex(mesh, left, normal)
        _vertex(mesh, right, normal)
        if i > 0:
            var a = 2 * i - 2
            _triangle(mesh, a, a+1, a+2)
            _triangle(mesh, a+1, a+3, a+2)
    return mesh^
