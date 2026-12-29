"""Live WASM32 harbor motion: synchronized boat + water-reflection swell, sea ripple shimmer,
wheeling gulls & viewpoint-specific crisp sun shadow framing."""
from flint.core.detmath import det_cos, det_sin
from flint.sketch.browser import (
    find_draw,
    set_position,
    set_rotation,
    state_get,
    state_get_int,
    state_set,
    state_set_int,
)
from flint.sketch.browser_lights import set_sun_shadow


def shadow_for(shot: Int):
    # Focus shadow map crisply on whichever district the visitor is walking through!
    if shot == 1:
        _ = set_sun_shadow(0, 2, 15, 36, 0.72)      # Timber Pier & Crane
    elif shot == 2:
        _ = set_sun_shadow(9, 2, 6, 38, 0.72)       # Seafront Quay & Fishmarket
    elif shot == 3:
        _ = set_sun_shadow(0, 2, -13, 34, 0.72)     # Shipwright's Yard
    elif shot == 4:
        _ = set_sun_shadow(25, 5, 15, 34, 0.74)     # Market Square, Guildhall & Smithy
    elif shot == 5:
        _ = set_sun_shadow(19, 9, -14, 38, 0.74)    # Grande Rue & St. Jude's Chapel
    elif shot == 6:
        _ = set_sun_shadow(16, 18, -56, 46, 0.72)   # Gatehouse & Castle Bailey
    elif shot == 7:
        _ = set_sun_shadow(10, 22, -54, 52, 0.72)   # Castle Battlement Walk
    else:
        _ = set_sun_shadow(8, 7, -10, 68, 0.72)     # Full Harbor Aerial Overview


@export("flint_control")
def control(key: Int32, value: Float32) abi("C"):
    if key == 1:
        shadow_for(Int(value))
        return
    if key != 0:
        return
    shadow_for(0)
    # Cache 7 boat hulls (2..8), 7 masts (10..16), 7 sails (18..24)
    # and mirrored reflections: hulls (26..32), masts (34..40), sails (42..48)
    for i in range(7):
        var hull = find_draw("Harbor boat hull", i)
        var mast = find_draw("Harbor boat mast", i)
        var sail = find_draw("Harbor boat sail", i)
        var rhull = find_draw("Boat hull reflection", i)
        var rmast = find_draw("Boat mast reflection", i)
        var rsail = find_draw("Boat sail reflection", i)
        state_set_int(2 + i, hull)
        state_set_int(10 + i, mast)
        state_set_int(18 + i, sail)
        state_set_int(26 + i, rhull)
        state_set_int(34 + i, rmast)
        state_set_int(42 + i, rsail)
    # Water ripples (slot 50) & 6 gulls (slots 52..57)
    state_set_int(50, find_draw("Harbor sea ripples"))
    for g in range(6):
        state_set_int(52 + g, find_draw("Harbor gull", g))
    state_set(0, value)


def _boat_yaw(i: Int) -> Float32:
    if i == 0:
        return Float32(64.0)
    if i == 1:
        return Float32(72.0)
    if i == 2:
        return Float32(78.0)
    if i == 3:
        return Float32(66.0)
    if i == 4:
        return Float32(48.0)
    if i == 5:
        return Float32(-22.0)
    return Float32(-30.0)


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    _ = dt
    if state_get(0) == 0:
        return
    # Gentle coastal swell rocking every boat AND its mirrored water reflection in sync!
    for i in range(7):
        var ph = time * Float32(1.45) + Float32(i) * Float32(1.37)
        var roll = Float32(1.25) * det_cos(ph * Float32(0.85))
        var pitch = Float32(0.45) * det_sin(ph * Float32(0.62) + Float32(0.7))
        var yaw = _boat_yaw(i)
        set_rotation(state_get_int(2 + i), pitch, yaw, roll)
        set_rotation(state_get_int(10 + i), pitch, yaw, roll)
        set_rotation(state_get_int(18 + i), pitch, yaw, roll)
        set_rotation(state_get_int(26 + i), -pitch, yaw, -roll)
        set_rotation(state_get_int(34 + i), -pitch, yaw, -roll)
        set_rotation(state_get_int(42 + i), -pitch, yaw, -roll)
    # Subtle coastal ripple shimmer on water surface
    set_position(state_get_int(50), Float32(0.16) * det_sin(time * Float32(0.24)), Float32(0.0), Float32(0.22) * det_sin(time * Float32(0.35)))
    # Circling coastal gulls
    for g in range(6):
        var speed = Float32(0.32) + Float32(g % 3) * Float32(0.06)
        var ang = time * speed + Float32(g) * Float32(1.05)
        var cx = Float32(-10.0) - Float32(g) * Float32(3.5)
        var cy = Float32(12.0) + Float32(g % 3) * Float32(2.2)
        var cz = Float32(-18.0) - Float32(g) * Float32(6.5)
        var rx = Float32(7.5) + Float32(g % 3) * Float32(3.5)
        var rz = Float32(5.5) + Float32(g % 2) * Float32(3.0)
        var gx = cx + det_cos(ang) * rx
        var gz = cz + det_sin(ang) * rz
        var gy = cy + det_sin(ang * Float32(2.0)) * Float32(0.75)
        var heading = -(ang * Float32(57.29578))
        set_position(state_get_int(52 + g), gx, gy, gz)
        set_rotation(state_get_int(52 + g), Float32(0.0), heading, Float32(12.0))
