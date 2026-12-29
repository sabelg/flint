"""Freestanding browser artwork calculations. Keep Float64 JS arithmetic order."""


@export("box_visible")
def box_visible(
    address: Int, count: Int,
    x: Float64, y: Float64, z: Float64, ex: Float64, ey: Float64, ez: Float64,
    ax: Float64, ay: Float64, az: Float64, bx: Float64, by: Float64, bz: Float64,
    cx: Float64, cy: Float64, cz: Float64, tx: Float64, ty: Float64, tz: Float64,
) abi("C") -> Int32:
    var planes = Pointer[Array[Float64, 24], MutAnyOrigin](unsafe_from_address=address)
    var wx = ax*x + bx*y + cx*z + tx
    var wy = ay*x + by*y + cy*z + ty
    var wz = az*x + bz*y + cz*z + tz
    for i in range(count):
        var offset = 4*i
        var a = planes[][offset + 0]
        var b = planes[][offset + 1]
        var c = planes[][offset + 2]
        var d = planes[][offset + 3]
        var radius = ex*abs(a*ax+b*ay+c*az) + ey*abs(a*bx+b*by+c*bz) + ez*abs(a*cx+b*cy+c*cz)
        var distance = a*wx + b*wy + c*wz + d
        var epsilon = 0.0001 + 1e-6*(abs(a*wx)+abs(b*wy)+abs(c*wz)+abs(d)+radius)
        if distance + radius < -epsilon:
            return 0
    return 1


@inline(.always)
def checked_visible_count(data: Int) -> Int32:
    """Read the packed count, six planes and 19-double draw records from native_scene.pack."""
    var count = Pointer[Int32, MutAnyOrigin](unsafe_from_address=data)[]
    var row = Pointer[Float64, MutAnyOrigin](unsafe_from_address=data + 200)
    var total: Int32 = 0
    for _ in range(Int(count)):
        var visible = box_visible(data + 8, 6,
            row[unsafe_offset=0], row[unsafe_offset=1], row[unsafe_offset=2],
            row[unsafe_offset=3], row[unsafe_offset=4], row[unsafe_offset=5],
            row[unsafe_offset=6], row[unsafe_offset=7], row[unsafe_offset=8],
            row[unsafe_offset=9], row[unsafe_offset=10], row[unsafe_offset=11],
            row[unsafe_offset=12], row[unsafe_offset=13], row[unsafe_offset=14],
            row[unsafe_offset=15], row[unsafe_offset=16], row[unsafe_offset=17])
        if visible != Int32(row[unsafe_offset=18]):
            return -1
        total += visible
        row = row.unsafe_offset(19)
    return total
