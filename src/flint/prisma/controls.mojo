"""Prisma viewer/camera.mjs gesture math in normalized, top-left-origin coordinates."""
from std.math import sin, cos, sqrt, min, max, exp


@fieldwise_init
struct Contact(Copyable, ImplicitlyCopyable, Movable):
    var id: Int32
    var x: Float32
    var y: Float32


struct Controls(Copyable, ImplicitlyCopyable, Movable):
    var a: Contact
    var b: Contact
    var zoom: Float32
    var x: Float32
    var y: Float32
    var yaw: Float32
    var pitch: Float32

    def __init__(out self):
        self.a = Contact(-1, 0, 0)
        self.b = Contact(-1, 0, 0)
        self.zoom = 1
        self.x = 0
        self.y = 0
        self.yaw = 0
        self.pitch = 0

    def change(mut self, factor: Float32, cx: Float32, cy: Float32, dx: Float32, dy: Float32):
        var old = self.zoom
        self.zoom = max(Float32(0.5), min(Float32(5), old * factor))
        self.x = max(Float32(-1), min(Float32(1), self.x + (cx - dx) / old - cx / self.zoom))
        self.y = max(Float32(-1), min(Float32(1), self.y + (cy - dy) / old - cy / self.zoom))

    def rotate(mut self, dx: Float32, dy: Float32):
        self.yaw -= dx
        self.pitch = max(Float32(-1.43), min(Float32(1.43), self.pitch + dy))

    def distance(self) -> Float32:
        var x = self.a.x - self.b.x
        var y = self.a.y - self.b.y
        return max(Float32(0.01), sqrt(x * x + y * y))

    def event(mut self, op: Int32, id: Int32, x: Float32, y: Float32, z: Float32) -> Bool:
        """0 down, 1 move, 2 release/cancel, 3 wheel, 4 reset, 5 keyboard, 6 cancel all."""
        if op == 4:
            self = Controls()
            return True
        if op == 6:
            self.a.id = -1
            self.b.id = -1
            return False
        if op == 3:
            self.change(exp(max(Float32(-0.4), min(Float32(0.4), z))), x, y, 0, 0)
            return True
        if op == 5:
            if z != 0:
                self.change(1, 0, 0, x * 0.1, y * 0.1)
            else:
                self.rotate(x * 0.15, y * 0.15)
            return True
        if id < 0:
            return False
        if op == 0:
            if id != self.a.id and id != self.b.id:
                if self.a.id < 0:
                    self.a = Contact(id, x, y)
                elif self.b.id < 0:
                    self.b = Contact(id, x, y)
            return False
        if id != self.a.id and id != self.b.id:
            return False
        if op == 2:
            if id == self.a.id:
                self.a = self.b
            self.b.id = -1
            return False
        if op != 1:
            return False
        if self.b.id >= 0:
            var old = self.distance()
            var cx = (self.a.x + self.b.x) * 0.5
            var cy = (self.a.y + self.b.y) * 0.5
            if id == self.a.id:
                self.a = Contact(id, x, y)
            else:
                self.b = Contact(id, x, y)
            var u = (self.a.x + self.b.x) * 0.5
            var v = (self.a.y + self.b.y) * 0.5
            self.change(self.distance() / old, u, v, u - cx, v - cy)
        else:
            var dx = x - self.a.x
            var dy = y - self.a.y
            self.a = Contact(id, x, y)
            if z != 0:
                self.change(1, 0, 0, dx, dy)
            else:
                self.rotate(dx * 2.136283 / self.zoom, dy * 2.136283 / self.zoom)
        return True


def camera_basis[a: MutOrigin, o: MutOrigin](c: Controls, b: Pointer[Float32, a], d: Pointer[Float32, o]):
    """Read 13 camera floats plus the target and write the transformed 13-float camera."""
    var radius: Float32 = 0
    comptime for i in range(3):
        var delta = b[unsafe_offset=13 + i] - b[unsafe_offset=i]
        radius += delta * delta
    radius = sqrt(radius)
    var sy = sin(c.yaw)
    var cy = cos(c.yaw)
    var sp = sin(c.pitch)
    var cp = cos(c.pitch)
    comptime for i in range(3):
        var f = b[unsafe_offset=3 + i]
        var r = b[unsafe_offset=6 + i]
        var u = b[unsafe_offset=9 + i]
        var right = r * cy + f * sy
        var forward = f * cy - r * sy
        var up = u * cp + forward * sp
        var dir = forward * cp - u * sp
        var offset = (right * c.x - up * c.y) * radius * b[unsafe_offset=12]
        d[unsafe_offset=i] = (
            b[unsafe_offset=i] if c.yaw == 0
            and c.pitch == 0
            and c.x == 0
            and c.y == 0 else b[unsafe_offset=13 + i] + offset - dir * radius
        )
        d[unsafe_offset=3 + i] = dir
        d[unsafe_offset=6 + i] = right
        d[unsafe_offset=9 + i] = up
    d[unsafe_offset=12] = b[unsafe_offset=12] / c.zoom
