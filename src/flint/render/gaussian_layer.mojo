"""Compact, oriented surface Gaussians for mesh residuals and moving details."""
from std.math import isfinite
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.platform.os import write_file_durable


struct GaussianLayer(Movable):
    var buffer: BlobWriter

    def __init__(out self):
        self.buffer=BlobWriter()
        self.buffer.begin(0x32534746,1)

    def add(mut self, center: Vec3, tangent: Vec3, bitangent: Vec3, linear: Vec3,
            opacity: Float32, travel: Vec3 = Vec3(), frequency: Float32=0, phase: Float32=0) raises:
        """Tangents are one sigma. Travel is displacement per cycle along a falling arc."""
        if not isfinite(center.length_squared()+tangent.length_squared()+bitangent.length_squared()+
                        linear.length_squared()+opacity+travel.length_squared()+frequency+phase):
            raise Error("non-finite Gaussian")
        if tangent.cross(bitangent).length_squared()<=1e-16 or opacity<0 or opacity>1 or frequency<0:
            raise Error("invalid Gaussian attributes")
        self.buffer.vec3(center)
        self.buffer.vec3(tangent)
        self.buffer.vec3(bitangent)
        self.buffer.vec3(linear)
        self.buffer.f32(opacity)
        self.buffer.vec3(travel)
        self.buffer.f32(frequency)
        self.buffer.f32(phase)

    def save(mut self, path: String) raises:
        self.buffer.end()
        if not write_file_durable(path,self.buffer.data):
            raise Error("cannot save Gaussian layer")
