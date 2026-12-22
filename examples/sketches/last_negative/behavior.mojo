"""Six glass plates. Focus at the right depth and expose during Vellum's pose."""
from std.math import abs, min, max
from flint.core.detmath import det_cos as cos, det_sin as sin
from flint.sketch.browser import (
    crossfade_clip, find_draw, set_position, set_rotation, state_get as get, state_set as put,
    state_get_int as slot, state_set_int as bind,
)
from flint.sketch.browser_lights import set_sun_shadow

comptime PHASE = 0  # title, stalking, print review, complete, out of glass, paused
comptime SHOT = 1
comptime PLATES = 2
comptime FOCUS = 3
comptime CLOCK = 4
comptime POSE = 5
comptime RESULT = 6  # 1 sharp, 2 focus missed, 3 pose missed
comptime SCORE = 7
comptime EVENT = 8
comptime TARGET = 9
comptime PRINT_SCORE = 10
comptime GROUP_SIZE = 40

def cache(group: Int, name: StaticString):
    var count = 0
    while count < GROUP_SIZE:
        var draw = find_draw(name, count)
        if draw < 0:
            break
        bind(40 + GROUP_SIZE * group + count, draw)
        count += 1
    bind(30 + group, count)

def place(group: Int, x: Float32, y: Float32, z: Float32, pitch: Float32, yaw: Float32, roll: Float32):
    for i in range(slot(30 + group)):
        var draw = slot(40 + group * GROUP_SIZE + i)
        set_position(draw, x, y, z)
        set_rotation(draw, pitch, yaw, roll)

def prepare():
    if get(20) > 0:
        return
    var photographer = find_draw("Ione")
    if photographer >= 0:
        _ = crossfade_clip(photographer, "Observe", 0, loop=True)
    cache(1, "Vellum")
    cache(2, "Near pinion")
    cache(3, "Far pinion")
    _ = set_sun_shadow(0,2,0,13,.46)
    put(20, 1)

def begin():
    put(PHASE, 1)
    put(SHOT, 0)
    put(PLATES, 6)
    put(FOCUS, .50)
    put(CLOCK, 0)
    put(POSE, 0)
    put(RESULT, 0)
    put(SCORE, 0)
    put(PRINT_SCORE, 0)
    put(TARGET, .32)
    put(EVENT, get(EVENT)+1)

@export("flint_control")
def control(key: Int32, value: Float32) abi("C"):
    prepare()
    var phase = Int(get(PHASE))
    if key == 0:
        begin()
    elif key == 1 and phase == 1:
        put(FOCUS, min(Float32(1), max(Float32(0), value)))
    elif key == 2 and phase == 1:
        var difference = abs(get(FOCUS) - get(TARGET))
        put(PLATES, get(PLATES) - 1)
        put(EVENT, get(EVENT) + 1)
        if difference <= .085 and get(POSE) >= .70:
            var quality = Float32(100) - difference * 135 - (1 - get(POSE)) * 32
            put(PRINT_SCORE, quality)
            put(SCORE, get(SCORE) + quality)
            put(SHOT, get(SHOT) + 1)
            put(RESULT, 1)
            put(PHASE, 2)
        else:
            put(RESULT, Float32(2) if difference > .085 else Float32(3))
            if get(PLATES) < 1:
                put(PHASE, 4)
    elif key == 3 and phase == 2:
        if get(SHOT) >= 3:
            put(PHASE, 3)
        elif get(PLATES) < 1:
            put(PHASE, 4)
        else:
            put(PHASE, 1)
            put(TARGET, Float32(.73) if get(SHOT) == 1 else Float32(.46))
            put(CLOCK, 0)
            put(POSE, 0)
            put(RESULT, 0)
    elif key == 4:
        if phase == 1:
            put(PHASE, 5)
        elif phase == 5:
            put(PHASE, 1)

@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    return get(Int(key))

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    prepare()
    var phase = Int(get(PHASE))
    if phase != 0 and phase != 1:
        return
    var t = get(CLOCK) + min(Float32(.10), max(Float32(0), dt))
    put(CLOCK,t)
    var shot = get(SHOT)
    var beat = t * (1.42 + shot*.24)
    var pose = .5 - .5*cos(beat)
    put(POSE, pose)
    var breath = sin(t*1.6)
    var lift: Float32 = .032 * breath
    if shot == 2:
        lift += pose*.63
    var drift = Float32(.07) * sin(beat)
    place(1, 2+drift, lift, -1, 0, 0, 0)
    var spread = 4 + pose*(12 + 17*shot)
    place(2, 2.08+drift, 3.31+lift, -.63, -spread, 2*pose, -3*pose)
    place(3, 2.08+drift, 3.31+lift, -1.37, spread, -2*pose, -3*pose)
