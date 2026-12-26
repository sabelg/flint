"""Exercise the callback storage ABI and optional control/read exports."""

from flint.core.math import Vec3
from flint.sketch.browser import state_get, state_set
from flint.sketch.browser_props import load_prop, store_prop
from flint.sketch.browser_storage import CAPACITY, persistent_bytes
from flint.sketch.prop_physics import PROP_SLOTS, PropBody


@export("flint_control")
def control(key: Int32, value: Float32) abi("C"):
    if key == 1:
        state_set(255, value)
        store_prop(PROP_SLOTS - 1, PropBody(Vec3(), Vec3(1, 1, 1), value + 1))
        var bytes = persistent_bytes()
        bytes[0] = UInt8(value + 2)
        bytes[CAPACITY - 1] = UInt8(value + 3)


@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    if key == 0:
        return state_get(255)
    if key == 1:
        return load_prop(PROP_SLOTS - 1, PropBody(Vec3(), Vec3(1, 1, 1))).mass
    if key == 2:
        return Float32(persistent_bytes()[0])
    return Float32(persistent_bytes()[CAPACITY - 1])


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    state_set(255, state_get(255) + dt)
