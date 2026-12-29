"""Deterministic, allocation-free guided camera controller for native and wasm32 hosts.

Rows contain arrival seconds, hold seconds, eye XYZ, target XYZ and tan(vertical
half FOV). Each leg eases to a complete stop without overshooting an authored
straight segment. Build and validate rows with flint.camera.tour_path.TourPath.
"""
from std.math import abs, min, max, sqrt, exp

comptime TOUR_STRIDE = 9
comptime TOUR_LIMIT = 128
comptime TOUR_SEEK = 1
comptime TOUR_SCRUB = 2
comptime TOUR_STEP = 3
comptime TOUR_TICK = 4
comptime TOUR_DOWN = 5
comptime TOUR_MOVE = 6
comptime TOUR_UP = 7
comptime TOUR_PLAY = 8
comptime TOUR_PAUSE = 9
comptime TourPtr = Pointer[Float32, MutAnyOrigin]


struct TourCursor(Copyable, ImplicitlyCopyable, Movable):
    var seconds: Float32
    var goal: Float32
    var playing: Bool
    var pointer: Int32
    var x: Float32
    var y: Float32

    def __init__(out self):
        self.seconds = 0
        self.goal = 0
        self.playing = False
        self.pointer = -1
        self.x = 0
        self.y = 0

    def event(
        mut self,
        keys: TourPtr,
        count: Int,
        op: Int,
        value: Float32 = 0,
        y: Float32 = 0,
        pointer: Int32 = 0,
        reduced: Bool = False,
    ) -> Bool:
        """Seek in seconds, scrub by a fraction, step by sign or tick by elapsed seconds.
        Drag coordinates are fractions of the viewport. Negative pointer IDs cancel.
        """
        if count < 2 or count > TOUR_LIMIT:
            return False
        var end = keys[unsafe_offset=(count - 1) * TOUR_STRIDE]
        var old = self.seconds
        if op == TOUR_TICK:
            var dt = max(Float32(0), min(value, Float32(0.1)))
            if self.playing:
                self.goal = min(end, self.seconds + dt)
                self.seconds = self.goal
                self.playing = self.goal < end
            elif not reduced:
                self.seconds += (self.goal - self.seconds) * (1 - exp(-14 * dt))
                # At long timestamps Float32 rounding can stall a sub-frame ease.
                if dt > 0 and self.seconds == old:
                    self.seconds = self.goal
        elif op == TOUR_DOWN:
            if self.pointer < 0 and pointer >= 0:
                self.pointer = pointer
                self.x = value
                self.y = y
                self.playing = False
                self.goal = self.seconds
        elif op == TOUR_UP:
            if pointer < 0 or pointer == self.pointer:
                self.pointer = -1
        elif op == TOUR_MOVE:
            if pointer >= 0 and pointer == self.pointer:
                var dx = value - self.x
                var dy = y - self.y
                self.goal += end * (dx if abs(dx) > abs(dy) else -dy)
                self.x = value
                self.y = y
                self.seconds = self.goal
        elif op == TOUR_PLAY:
            self.pointer = -1
            if self.seconds >= end:
                self.seconds = 0
            self.goal = self.seconds
            self.playing = True
        elif op == TOUR_PAUSE:
            self.playing = False
            self.pointer = -1
            self.goal = self.seconds
        else:
            self.playing = False
            if op == TOUR_SEEK:
                self.goal = value
                self.seconds = value
            elif op == TOUR_SCRUB:
                self.goal += end * value
            elif op == TOUR_STEP:
                if value > 0:
                    for i in range(count):
                        if keys[unsafe_offset=i * TOUR_STRIDE] > self.goal + 0.0001:
                            self.goal = keys[unsafe_offset=i * TOUR_STRIDE]
                            break
                elif value < 0:
                    for j in range(count):
                        var i = count - 1 - j
                        if keys[unsafe_offset=i * TOUR_STRIDE] < self.goal - 0.0001:
                            self.goal = keys[unsafe_offset=i * TOUR_STRIDE]
                            break
        self.goal = max(Float32(0), min(end, self.goal))
        self.seconds = max(Float32(0), min(end, self.seconds))
        if reduced or abs(self.seconds - self.goal) < 0.0001:
            self.seconds = self.goal
        return old != self.seconds

    def sample(self, keys: TourPtr, count: Int, dest: TourPtr) -> Int:
        """Write eye, forward, right, up, tan half FOV, target. Return current stop."""
        if count < 2 or count > TOUR_LIMIT:
            return -1
        var index = 0
        while index + 1 < count and keys[unsafe_offset=(index + 1) * TOUR_STRIDE] <= self.seconds:
            index += 1
        var a = index * TOUR_STRIDE
        var b = min(index + 1, count - 1) * TOUR_STRIDE
        var start = keys[unsafe_offset=a] + keys[unsafe_offset=a + 1]
        var t = Float32(0)
        if b != a and self.seconds > start:
            t = (self.seconds - start) / (keys[unsafe_offset=b] - start)
            t = t * t * (3 - 2 * t)
        var radius: Float32 = 0
        comptime for j in range(3):
            var eye = keys[unsafe_offset=a + 2 + j] * (1 - t) + keys[unsafe_offset=b + 2 + j] * t
            var target = keys[unsafe_offset=a + 5 + j] * (1 - t) + keys[unsafe_offset=b + 5 + j] * t
            dest[unsafe_offset=j] = eye
            dest[unsafe_offset=13 + j] = target
            dest[unsafe_offset=3 + j] = target - eye
            radius += (target - eye) * (target - eye)
        var x = dest[unsafe_offset=3]
        var z = dest[unsafe_offset=5]
        var inv = 1 / sqrt(max(Float32(1e-20), x * x + z * z))
        var length = sqrt(max(Float32(1e-20), radius))
        comptime for j in range(3):
            dest[unsafe_offset=3 + j] /= length
        dest[unsafe_offset=6] = -z * inv
        dest[unsafe_offset=7] = 0
        dest[unsafe_offset=8] = x * inv
        dest[unsafe_offset=9] = -dest[unsafe_offset=8] * dest[unsafe_offset=4]
        dest[unsafe_offset=10] = (x * x + z * z) * inv / length
        dest[unsafe_offset=11] = dest[unsafe_offset=6] * dest[unsafe_offset=4]
        dest[unsafe_offset=12] = keys[unsafe_offset=a + 8] * (1 - t) + keys[unsafe_offset=b + 8] * t
        return index
