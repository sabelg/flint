"""Exchange input and finished native frames with the loopback browser preview."""
from std.ffi import external_call

from flint.input.plugin import InputStateResource
from flint.platform.os import EINTR, last_errno
from flint.render.plugin import RenderPluginStateResource
from flint.render.render_world import ScalableRenderer
from flint.sketch.host import SketchHostContext


def _transfer(fd: Int, data: Pointer[UInt8, _], length: Int, sending: Bool) -> Bool:
    var offset = 0
    while offset < length:
        var p = data.unsafe_offset(offset)
        var n: Int64
        if sending:
            n = external_call["send", Int64](Int32(fd), p, Int64(length - offset), Int32(0x4000))  # MSG_NOSIGNAL
        else:
            n = external_call["read", Int64](Int32(fd), p, Int64(length - offset))
        if n < 0 and last_errno() == EINTR:
            continue
        if n <= 0:
            return False
        offset += Int(n)
    return True


def read_browser_input(fd: Int, mut host: SketchHostContext) -> Bool:
    var count = Int32(0)
    if not _transfer(fd, Pointer(to=count).unsafe_bitcast[UInt8](), 4, False) or count < 0 or count > 256:
        return False
    var resource = host.stage.app.resources.get_ptr_mut[InputStateResource]()
    if not resource:
        return False
    ref input = resource.value()[].input
    var events = List[Int32](length=Int(count) * 3, fill=0)
    if not _transfer(fd, events.unsafe_ptr().unsafe_bitcast[UInt8](), len(events) * 4, False):
        return False
    for i in range(Int(count)):
        var kind = events[i * 3]
        var a = Int(events[i * 3 + 1])
        var b = Int(events[i * 3 + 2])
        if kind == 1:
            input.move_mouse(Float32(a), Float32(b))
        elif kind == 2:
            input.set_mouse(a, b != 0)
        elif kind == 3:
            input.set_key(a, b != 0)
        elif kind == 4:
            input.wheel += Float32(a)
        elif kind == 5:
            input.release_held()
            for button in range(8):
                input.set_mouse(button, False)
            input.begin_frame()
            input.has_mouse_position = False
    return True


def send_browser_frame(fd: Int, mut host: SketchHostContext) -> Bool:
    var rr = host.stage.app.resources.get_ptr[ScalableRenderer]()
    var stats = host.stage.app.resources.get_ptr[RenderPluginStateResource]()
    if not rr or not stats or not stats.value()[].last_render_ok or host._guest_step_status != 0:
        return False
    ref renderer = rr.value()[]
    var pixels = renderer.readback_pixels()
    var w = renderer.width
    var h = renderer.height
    if w <= 0 or h <= 0 or len(pixels) != w * h:
        return False
    var extent = SIMD[DType.int32, 2](Int32(w), Int32(h))
    if not _transfer(fd, Pointer(to=extent).unsafe_bitcast[UInt8](), 8, True):
        return False
    return _transfer(fd, pixels.unsafe_ptr().unsafe_bitcast[UInt8](), len(pixels) * 4, True)
