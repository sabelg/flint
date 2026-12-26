"""Freestanding scene and input API for a --web-runtime Mojo frame callback.

Draw indices follow the visible draw order in the exported scene. Rotation
(degrees) and scale apply in authored local space; position is world-space.
The 256 float state slots persist in the sketch's own WebAssembly memory.
"""
from std.ffi import external_call


def set_controls(description: StaticString):
    """Display the sketch's input instructions beside the viewer controls."""
    var bytes = description.as_bytes()
    external_call["flint_set_controls", NoneType](bytes.unsafe_ptr(), Int32(len(bytes)))


def orbit_controls():
    """Give the exported scene one-finger orbit, pinch zoom and arrow-key orbit."""
    external_call["flint_orbit_controls", NoneType]()


def _group_control(name: StaticString, label: StaticString, fade: Bool) -> Bool:
    var group = name.as_bytes()
    var caption = label.as_bytes()
    return external_call["flint_group_control", Int32](
        group.unsafe_ptr(), Int32(len(group)), caption.unsafe_ptr(), Int32(len(caption)), Int32(fade)
    ) != 0


def visibility_control(name: StaticString, label: StaticString = "") -> Bool:
    """Add a checkbox for this named mesh or group once. Returns False if absent."""
    return _group_control(name, label, False)


def opacity_control(name: StaticString, label: StaticString = "") -> Bool:
    """Add a slider that fades the named meshes and their descendants together."""
    return _group_control(name, label, True)


def find_draw(name: StaticString, index: Int = 0) -> Int:
    """Find a captured mesh or group member by name and creation order, or -1."""
    var bytes = name.as_bytes()
    return Int(external_call["flint_find_draw", Int32](bytes.unsafe_ptr(), Int32(len(bytes)), Int32(index)))


def crossfade_clip(draw: Int, name: StaticString, seconds: Float32 = 0.25, loop: Bool = True) -> Bool:
    """Start a captured skeleton clip. Any skinned draw of the model selects its instance."""
    var label = name.as_bytes()
    return external_call["flint_crossfade_clip", Int32](
        Int32(draw), label.unsafe_ptr(), Int32(len(label)), seconds, Int32(loop)
    ) != 0


def seek_clip(draw: Int, seconds: Float32) -> Bool:
    """Sample the active clip at the simulation time on the next render."""
    return external_call["flint_seek_clip", Int32](Int32(draw), seconds) != 0


def set_clip_rate(draw: Int, rate: Float32) -> Bool:
    """Scale sampled clip time for this instance; transitions still use wall time."""
    return external_call["flint_set_clip_rate", Int32](Int32(draw),rate)!=0


def set_rotation(draw: Int, x: Float32, y: Float32, z: Float32):
    external_call["flint_set_rotation", NoneType](Int32(draw), x, y, z)


def set_position(draw: Int, x: Float32, y: Float32, z: Float32):
    external_call["flint_set_position", NoneType](Int32(draw), x, y, z)


def set_scale(draw: Int, x: Float32, y: Float32, z: Float32):
    external_call["flint_set_scale", NoneType](Int32(draw), x, y, z)


def set_color(draw: Int, r: Float32, g: Float32, b: Float32):
    external_call["flint_set_color", NoneType](Int32(draw), r, g, b)


def set_emission(draw: Int, r: Float32, g: Float32, b: Float32):
    """Set the material's emitted radiance in linear RGB."""
    external_call["flint_set_emission", NoneType](Int32(draw), r, g, b)


def set_surface(draw: Int, roughness: Float32, metallic: Float32):
    """Set the two PBR factors in [0, 1], preserving opacity and alpha cutoff."""
    external_call["flint_set_surface", NoneType](Int32(draw), roughness, metallic)


def copy_material(draw: Int, source_draw: Int) -> Bool:
    """Copy the current material and texture bindings of another draw."""
    return external_call["flint_copy_material", Int32](Int32(draw), Int32(source_draw)) != 0


def key_down(code: Int) -> Bool:
    return external_call["flint_key_down", Int32](Int32(code)) != 0


def pointer_down() -> Bool:
    return external_call["flint_pointer_down", Int32]() != 0


def pointer_button_down(button: Int) -> Bool:
    """True while pointer button `button` (`0=left, 1=middle, 2=right`) is held."""
    return external_call["flint_pointer_button_down", Int32](Int32(button)) != 0


def pointer_right_down() -> Bool:
    """True while the secondary (right) mouse button is held."""
    return pointer_button_down(2)


def pointer_middle_down() -> Bool:
    """True while the auxiliary (middle) mouse button is held."""
    return pointer_button_down(1)


def pointer_x() -> Float32:
    return external_call["flint_pointer_x", Float32]()


def pointer_y() -> Float32:
    return external_call["flint_pointer_y", Float32]()


def pointer_delta_x() -> Float32:
    """Relative horizontal pointer motion since the previous frame (pointer-lock friendly)."""
    return external_call["flint_pointer_delta_x", Float32]()


def pointer_delta_y() -> Float32:
    """Relative vertical pointer motion since the previous frame (pointer-lock friendly)."""
    return external_call["flint_pointer_delta_y", Float32]()


def wheel_x() -> Float32:
    """Horizontal scroll wheel delta accumulated this frame."""
    return external_call["flint_wheel_x", Float32]()


def wheel_y() -> Float32:
    """Vertical scroll wheel delta accumulated this frame."""
    return external_call["flint_wheel_y", Float32]()


def request_pointer_lock():
    """Requests browser Pointer Lock (`canvas.requestPointerLock()`) for FPS/orbit mouse capture."""
    external_call["flint_request_pointer_lock", NoneType]()


def exit_pointer_lock():
    """Releases browser Pointer Lock (`document.exitPointerLock()`)."""
    external_call["flint_exit_pointer_lock", NoneType]()


def pointer_locked() -> Bool:
    """True while the browser canvas currently holds Pointer Lock."""
    return external_call["flint_pointer_locked", Int32]() != 0


def touch_count() -> Int:
    """Number of active multi-touch contact points on the canvas."""
    return Int(external_call["flint_touch_count", Int32]())


def touch_id(index: Int) -> Int:
    """Browser `Touch.identifier` for active touch `index` (`0 .. touch_count()-1`)."""
    return Int(external_call["flint_touch_id", Int32](Int32(index)))


def touch_x(index: Int) -> Float32:
    """Canvas X coordinate of active touch `index`."""
    return external_call["flint_touch_x", Float32](Int32(index))


def touch_y(index: Int) -> Float32:
    """Canvas Y coordinate of active touch `index`."""
    return external_call["flint_touch_y", Float32](Int32(index))


def gamepad_connected(slot: Int = 0) -> Bool:
    """True when a Web Gamepad API controller is connected in `slot` (`0..3`)."""
    return external_call["flint_gamepad_connected", Int32](Int32(slot)) != 0


def gamepad_button(slot: Int, button: Int) -> Bool:
    """True while standard Web Gamepad button `button` is pressed on controller `slot`."""
    return external_call["flint_gamepad_button", Int32](Int32(slot), Int32(button)) != 0


def gamepad_axis(slot: Int, axis: Int) -> Float32:
    """Normalized `[-1, 1]` value of Web Gamepad axis `axis` on controller `slot`."""
    return external_call["flint_gamepad_axis", Float32](Int32(slot), Int32(axis))


def viewport_width() -> Int:
    """Current CSS/logical viewport width in pixels."""
    return Int(external_call["flint_viewport_width", Int32]())


def viewport_height() -> Int:
    """Current CSS/logical viewport height in pixels."""
    return Int(external_call["flint_viewport_height", Int32]())


def device_pixel_ratio() -> Float32:
    """Current `window.devicePixelRatio` HiDPI scale factor."""
    return external_call["flint_device_pixel_ratio", Float32]()


def _state_slots() -> Pointer[Float32, MutAnyOrigin]:
    return external_call["flint_state_slots", Pointer[Float32, MutAnyOrigin]]()


def state_get(slot: Int) -> Float32:
    if 0 <= slot < 256:
        return _state_slots()[unsafe_offset=slot]
    return 0


def state_set(slot: Int, value: Float32):
    if 0 <= slot < 256:
        _state_slots()[unsafe_offset=slot] = value


def state_get_int(slot: Int) -> Int:
    """Read a signed 32-bit value written by state_set_int, including a mesh or light handle."""
    if 0 <= slot < 256:
        return Int(_state_slots().unsafe_bitcast[Int32]()[unsafe_offset=slot])
    return 0


def state_set_int(slot: Int, value: Int):
    """Store an integer exactly. Integer and float accessors share the same 256 slots."""
    if 0 <= slot < 256:
        _state_slots().unsafe_bitcast[Int32]()[unsafe_offset=slot] = Int32(value)
