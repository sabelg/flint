"""Seeded normal samples compatible with the PyTorch CPU float32 generator."""
from std.math import sqrt, log, sin, cos

struct TorchCpuRandom(Movable):
    """`torch.manual_seed` / torch.randn on the CPU generator (MT19937, float32 Box-Muller)."""

    var state: List[UInt32]
    var index: Int

    def __init__(out self, seed: UInt32):
        self.state = List[UInt32](length=624, fill=0)
        self.state[0] = seed
        for i in range(1, 624):
            self.state[i] = UInt32(1812433253) * (self.state[i - 1] ^ (self.state[i - 1] >> 30)) + UInt32(i)
        self.index = 624

    def _next(mut self) -> UInt32:
        if self.index == 624:
            for i in range(624):
                var y = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7FFFFFFF)
                self.state[i] = self.state[(i + 397) % 624] ^ (y >> 1) ^ ((UInt32(0) - (y & 1)) & 0x9908B0DF)
            self.index = 0
        var y = self.state[self.index]
        self.index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y

    def _uniform(mut self) -> Float32:
        return Float32(self._next() & 0xFFFFFF) / 16777216

    def randn(mut self, count: Int) raises -> List[Float32]:
        if count < 16:
            raise Error("TorchCpuRandom.randn needs at least 16 values")
        var data = List[Float32](capacity=count)
        for _ in range(count):
            data.append(self._uniform())
        for first in range(0, count - 15, 16):
            _fill16(data, first)
        if count % 16 != 0:
            var first = count - 16
            for j in range(16):
                data[first + j] = self._uniform()
            _fill16(data, first)
        return data^


def _fill16(mut data: List[Float32], first: Int):
    for j in range(8):
        var u1 = 1 - data[first + j]
        var u2 = data[first + 8 + j]
        var radius = sqrt(-2 * log(u1))
        var theta = Float32(6.283185307179586 * Float64(u2))
        data[first + j] = radius * cos(theta)
        data[first + 8 + j] = radius * sin(theta)
