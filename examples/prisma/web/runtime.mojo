"""Freestanding Mojo camera, touch interpreter and progressive frame scheduler."""
from std.sys import size_of
from std.math import min
from flint.prisma.controls import Controls, camera_basis
from flint.camera.guided_tour import TourCursor, TOUR_LIMIT
from flint.core.lz4 import lz4_decompress_into

comptime F = Pointer[Float32, MutAnyOrigin]
comptime C = Pointer[Controls, MutAnyOrigin]


@export("unpack")
def unpack(src: Int, length: Int, dst: Int, capacity: Int) abi("C") -> Int32:
    if src <= 0 or length <= 0 or dst < src + length or capacity <= 0:
        return -1
    return Int32(lz4_decompress_into(src, length, dst, capacity))


@export("init")
def init(state: Int) abi("C") -> Int32:
    C(unsafe_from_address=state)[] = Controls()
    return Int32(size_of[Controls]())


@export("event")
def event(state: Int, op: Int32, id: Int32, x: Float32, y: Float32, z: Float32) abi("C") -> Int32:
    ref c = C(unsafe_from_address=state)[]
    return Int32(Int(c.event(op, id, x, y, z)))


@export("camera")
def camera(state: Int, base: Int, dest: Int) abi("C") -> Float32:
    # base = authored camera followed by the 3D target. Never compound the previous matrix.
    ref c = C(unsafe_from_address=state)[]
    var b = F(unsafe_from_address=base)
    var d = F(unsafe_from_address=dest)
    camera_basis(c, b, d)
    return c.zoom


@export("schedule")
def schedule(dest: Int, start: Int, total: Int, width: Int, batch: Int, moving: Int) abi("C") -> Int32:
    if start < 0 or start >= total or total > 65536 or width < 1 or width > 4096 or batch < 1:
        return -1
    var d = F(unsafe_from_address=dest)
    var end = min(total, start + (1 if moving != 0 or start == 0 else batch))
    for k in range(4):
        var checkpoint = 1 << (2 * k)
        if start < checkpoint:
            end = min(end, checkpoint)
    d[unsafe_offset=13] = Float32(start)
    d[unsafe_offset=14] = Float32(end)
    d[unsafe_offset=15] = Float32(width)
    return Int32(end)


@export("tour")
def tour(
    state: Int,
    keys: Int,
    count: Int,
    camera_out: Int,
    status: Int,
    op: Int,
    x: Float32,
    y: Float32,
    id: Int32,
    reduced: Int32,
) abi("C") -> Int32:
    if count < 2 or count > TOUR_LIMIT or size_of[TourCursor]() > 64:
        return -1
    ref c = Pointer[TourCursor, MutAnyOrigin](unsafe_from_address=state)[]
    var rows = F(unsafe_from_address=keys)
    var out = F(unsafe_from_address=status)
    if op == 0:
        c = TourCursor()
    _ = c.event(rows, count, op, x, y, id, reduced != 0)
    var stop = c.sample(rows, count, F(unsafe_from_address=camera_out))
    out[unsafe_offset=0] = c.seconds
    out[unsafe_offset=1] = c.goal
    out[unsafe_offset=2] = Float32(Int(c.playing))
    return Int32(stop)
