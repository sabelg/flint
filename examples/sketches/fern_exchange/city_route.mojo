"""The shared street plan used by the city meshes, walking controls and camera."""
from std.math import abs, max, min

comptime ROOM_COUNT = 7
comptime ROOM_SPACING = Float32(24)
comptime FIRST_CENTER = Float32(-30)
comptime LAST_WALK_Z = Float32(-159.20)
comptime START_WALK_Z = Float32(6.80)

def room_center(room: Int) -> Float32:
    if room == 0: return 0
    return FIRST_CENTER-Float32(room-1)*ROOM_SPACING

def district_at(z: Float32) -> Int:
    if z > -18.77: return 0
    return min(ROOM_COUNT-1, 1+max(0,Int((FIRST_CENTER+12-z)/ROOM_SPACING)))

def floor_height(z: Float32) -> Float32:
    if z > -8.94 or z <= -20: return 0
    if z > -11.42: return Float32(1+min(3,Int((-8.94-z)/.62)))*.10
    if z > -17.55: return .406
    return .406*(z+20)/2.45

def lane_width(z: Float32) -> Float32:
    # The two urns by the clock gate flank a narrower set of treads.
    if z > -20:
        if z >= -6.6: return 3.12
        if z >= -8: return 1.49+(z+8)*(1.63/1.4)
        if z >= -11.45: return 1.49
        if z >= -13.53: return 1.04
        return 1.49
    var offset=abs(z-room_center(district_at(z)))
    return max(Float32(1.54),min(Float32(3.10),1.54+(10-offset)*.83))
