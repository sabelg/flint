"""Named, timed camera stops with validated travel intervals and a portable packed representation."""
from std.math import isfinite, tan, abs, atan2
from flint.core.json import JsonDocument
from flint.core.math import Vec3
from flint.core.json_write import json_quote
from flint.camera.guided_tour import TourCursor, TourPtr, TOUR_LIMIT, TOUR_STRIDE


@fieldwise_init
struct TourPose(Copyable, ImplicitlyCopyable, Movable):
    """Y-up camera parameters suitable for Flint's Camera3D constructor."""

    var eye: Vec3
    var target: Vec3
    var fov_deg: Float32
    var stop: Int


struct TourPath(Copyable, Movable):
    var names: List[String]
    var rows: List[Float32]

    def __init__(out self):
        self.names = List[String]()
        self.rows = List[Float32]()

    def add(
        mut self, name: String, at: Float32, eye: Vec3, target: Vec3, fov: Float32, hold: Float32 = 0
    ) raises:
        """Add a stop in world coordinates. Time starts at zero. FOV is in degrees."""
        var n = len(self.names)
        if n >= TOUR_LIMIT or name.byte_length() == 0 or name.byte_length() > 128 or name in self.names:
            raise Error("Expected a unique stop name of 1–128 bytes and at most 128 stops")
        if not (at >= 0 and at <= 86400 and hold >= 0 and hold <= 86400 and fov >= 1 and fov < 179) or (
            n == 0 and at != 0
        ):
            raise Error("Invalid tour time, hold or field of view")
        for x in [eye.x, eye.y, eye.z, target.x, target.y, target.z]:
            if not isfinite(x) or abs(x) > 1e8:
                raise Error("Invalid tour coordinate")
        # The projected look vector may cross zero *between* valid stops.
        # Check the nearest point on the entire segment, not just its ends.
        var d = Vec3(target.x - eye.x, 0, target.z - eye.z)
        if n > 0:
            var i = (n - 1) * TOUR_STRIDE
            if at - self.rows[i] - self.rows[i + 1] < 0.001:
                raise Error("Tour arrivals must follow the previous hold")
            var prior = Vec3(self.rows[i + 5] - self.rows[i + 2], 0, self.rows[i + 7] - self.rows[i + 4])
            var delta = prior - d
            var t = max(Float32(0), min(Float32(1), -d.dot(delta) / max(Float32(1e-18), delta.dot(delta))))
            d = d + delta * t
        if d.dot(d) < 1e-8:
            raise Error("Camera crosses a vertical sightline. Add an intermediate stop")
        self.names.append(name.copy())
        for x in [
            at,
            hold,
            eye.x,
            eye.y,
            eye.z,
            target.x,
            target.y,
            target.z,
            tan(fov * 0.008726646259971648),
        ]:
            self.rows.append(x)

    def validate(self) raises:
        if (
            len(self.names) < 2
            or len(self.rows) != TOUR_STRIDE * len(self.names)
            or self.rows[len(self.rows) - 8] != 0
        ):
            raise Error("Use at least two tour stops and no hold at the final stop")

    def duration(self) -> Float32:
        return self.rows[len(self.rows) - TOUR_STRIDE] if len(self.rows) else Float32(0)

    def update(
        self,
        mut cursor: TourCursor,
        op: Int,
        value: Float32 = 0,
        y: Float32 = 0,
        pointer: Int32 = 0,
        reduced: Bool = False,
    ) raises -> Bool:
        self.validate()
        if not isfinite(value) or not isfinite(y):
            raise Error("Non-finite tour event")
        return cursor.event(
            TourPtr(unsafe_from_address=Int(self.rows.unsafe_ptr())),
            len(self.names),
            op,
            value,
            y,
            pointer,
            reduced,
        )

    def sample_into(self, cursor: TourCursor, mut out: List[Float32]) raises -> Int:
        """Reuse a camera buffer and return the index of the most recent stop."""
        self.validate()
        if len(out) < 16:
            raise Error("Tour camera requires 16 floats")
        return cursor.sample(
            TourPtr(unsafe_from_address=Int(self.rows.unsafe_ptr())),
            len(self.names),
            TourPtr(unsafe_from_address=Int(out.unsafe_ptr())),
        )

    def sample(self, cursor: TourCursor) raises -> List[Float32]:
        var out = List[Float32](length=16, fill=0)
        _ = self.sample_into(cursor, out)
        return out^

    def pose(self, cursor: TourCursor) raises -> TourPose:
        self.validate()
        var buf = SIMD[DType.float32, 16](0)
        var index = cursor.sample(
            TourPtr(unsafe_from_address=Int(self.rows.unsafe_ptr())),
            len(self.names),
            TourPtr(unsafe_from_address=Int(Pointer(to=buf))),
        )
        return TourPose(
            Vec3(buf[0], buf[1], buf[2]),
            Vec3(buf[13], buf[14], buf[15]),
            2 * atan2(buf[12], Float32(1)) * 57.29577951308232,
            index,
        )

    def web_json(self) raises -> String:
        if len(self.names) == 0:
            return "null"
        self.validate()
        var names = List[String]()
        for name in self.names:
            names.append(json_quote(name).replace("<", "\\u003c"))
        var coordinates = List[String]()
        for x in self.rows:
            coordinates.append(String(x))
        return '{"names":[' + ",".join(names) + '],"rows":[' + ",".join(coordinates) + "]}"


def _check_keys(doc: JsonDocument, node: Int, allowed: List[String]) raises:
    if node < 0 or node >= len(doc.nodes) or doc.nodes[node].kind != 5:
        raise Error("Expected a tour object")
    var seen = List[String]()
    for key in doc.nodes[node].keys:
        if key not in allowed or key in seen:
            raise Error("Unexpected or duplicate tour key " + key)
        seen.append(key.copy())


def _number(doc: JsonDocument, node: Int) raises -> Float32:
    if node < 0 or doc.nodes[node].kind != 2:
        raise Error("Expected a number in tour")
    return Float32(doc.number(node))


def _point(doc: JsonDocument, node: Int) raises -> Vec3:
    if doc.array_size(node) != 3:
        raise Error("Expected an XYZ tour coordinate")
    return Vec3(_number(doc, doc.at(node, 0)), _number(doc, doc.at(node, 1)), _number(doc, doc.at(node, 2)))


def load_tour(doc: JsonDocument, node: Int) raises -> TourPath:
    """Read a route from a parsed JSON document or an embedded object in a scene."""
    var path = TourPath()
    if not doc.valid:
        raise Error("Invalid tour document")
    _check_keys(doc, node, ["stops"])
    var keys = doc.object_get(node, "stops")
    if not 2 <= doc.array_size(keys) <= TOUR_LIMIT:
        raise Error("Tour requires 2–128 stops")
    for i in range(doc.array_size(keys)):
        var k = doc.at(keys, i)
        _check_keys(doc, k, ["name", "at", "hold", "eye", "target", "fov"])
        var hold = doc.object_get(k, "hold")
        path.add(
            doc.text(doc.object_get(k, "name")),
            _number(doc, doc.object_get(k, "at")),
            _point(doc, doc.object_get(k, "eye")),
            _point(doc, doc.object_get(k, "target")),
            _number(doc, doc.object_get(k, "fov")),
            _number(doc, hold) if hold >= 0 else Float32(0),
        )
    path.validate()
    return path^
