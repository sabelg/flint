"""Replay the Oxford/Swamp matrix, Yokohama camera, or DeepSong voxel samples."""


@export("check_samples")
def check_samples() abi("C") -> Int32:
    var header = Pointer[Int32, MutAnyOrigin](unsafe_from_address=4096)
    var n = header[]
    var kind = header[unsafe_offset=1]
    var row = Pointer[Float64, MutAnyOrigin](unsafe_from_address=4104)
    for _ in range(Int(n)):
        if kind == 0:
            for col in range(4):
                var b = row.unsafe_offset(16 + 4*col)
                for r in range(4):
                    var value = row[unsafe_offset=r]*b[] + row[unsafe_offset=4+r]*b[unsafe_offset=1] + row[unsafe_offset=8+r]*b[unsafe_offset=2] + row[unsafe_offset=12+r]*b[unsafe_offset=3]
                    if Float64(Float32(value)) != row[unsafe_offset=32+4*col+r]:
                        return -1
            row = row.unsafe_offset(48)
        elif kind == 1:
            var a = row[]
            var b = row[unsafe_offset=1]
            var c = row[unsafe_offset=2]
            var d = row[unsafe_offset=3]
            var t = row[unsafe_offset=4]
            var t2 = t*t
            var t3 = t2*t
            var value = 0.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t2+(-a+3*b-3*c+d)*t3)
            if value != row[unsafe_offset=5]:
                return -1
            row = row.unsafe_offset(6)
        elif kind == 2:
            var h = (UInt32(row[])*UInt32(73856093)) ^ (UInt32(row[unsafe_offset=1])*UInt32(19349663)) ^ (UInt32(row[unsafe_offset=2])*UInt32(83492791))
            var value = 0.86 + Float64(h % 91)/90.0*0.20
            if value != row[unsafe_offset=3]:
                return -1
            row = row.unsafe_offset(4)
        else:
            return -1
    return n
