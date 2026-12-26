"""Prisma viewer/camera.mjs controls on Flint's native window and MAX film."""
from flint.prisma.controls import Controls, camera_basis
from std.ffi import external_call
from std.os import getenv
from flint.platform.os import get_time
from flint.camera.tour_path import TourPath
from flint.camera.guided_tour import (
    TourCursor,
    TOUR_SEEK,
    TOUR_TICK,
    TOUR_PLAY,
    TOUR_PAUSE,
    TOUR_SCRUB,
    TOUR_STEP,
)
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from flint.platform.max_context import open_max_context
from flint.platform.input import InputState
from flint.platform.wayland import WaylandWindow
from flint.core.math import Vec3
from flint.prisma.accel import HEADER, put3
from flint.prisma.geometry import PI, require
from flint.prisma.render import _kernel, channel
from flint.prisma.trace import FP, xyz

comptime ScreenPtr = Pointer[UInt32, MutAnyOrigin]


def _display(dst: ScreenPtr, film: FP, count: Int32, scale: Float32, photo: Int32):
    var i = Int(global_idx.x)
    if i < Int(count):
        var c = xyz(film, i * 9) * scale
        dst[unsafe_offset=i] = (
            UInt32(0xFF000000)
            | (channel(c.x, photo > 0) << 16)
            | (channel(c.y, photo > 0) << 8)
            | channel(c.z, photo > 0)
        )


struct Orbit(Movable):
    """Offsets in units of half the frame at the target plane."""

    var controls: Controls

    def __init__(out self):
        self.controls = Controls()

    def update(mut self, input: InputState, width: Int) -> Bool:
        if input.key_pressed(82) or input.key_pressed(268) or input.key_pressed(48):
            self = Orbit()
            return True
        var scale = 2 / Float32(width)
        var left = input.mouse_down(0)
        var pan = input.mouse_down(1) or input.mouse_down(2)
        var dx = input.mouse_delta_x() * scale if left or pan else Float32(0)
        var dy = input.mouse_delta_y() * scale if left or pan else Float32(0)
        var ax = Float32(Int(input.key_pressed(262)) - Int(input.key_pressed(263)))
        var ay = Float32(Int(input.key_pressed(264)) - Int(input.key_pressed(265)))
        var wheel = input.mouse_wheel()
        var z = Float32(Int(input.key_pressed(61)) - Int(input.key_pressed(45)))
        if dx == 0 and dy == 0 and ax == 0 and ay == 0 and z == 0 and wheel == 0:
            return False
        if pan or input.key_down(340) or input.key_down(344):
            self.controls.change(1, 0, 0, dx + ax * 0.1, dy + ay * 0.1)
        else:
            self.controls.rotate(
                dx * PI * 0.68 / self.controls.zoom + 0.15 * ax,
                dy * PI * 0.68 / self.controls.zoom + 0.15 * ay,
            )
        if wheel != 0:
            _ = self.controls.event(
                3, 0, input.last_mouse_x * scale - 1, input.last_mouse_y * scale - 1, wheel * 0.14
            )
        if z != 0:
            self.controls.change(Float32(1.25 if z > 0 else 0.8), 0, 0, 0, 0)
        return True

    def camera(self, data: List[Float32], target: Vec3) -> List[Float32]:
        var base = List[Float32](length=16, fill=0)
        for i in range(13):
            base[i] = data[i]
        put3(base, 13, target)
        var result = List[Float32](length=13, fill=0)
        camera_basis(self.controls, base.unsafe_ptr(), result.unsafe_ptr())
        return result^


def view(
    data: List[Float32],
    target: Vec3,
    width: Int,
    spp: Int,
    frames: Int = 0,
    headless: Bool = False,
    route: TourPath = TourPath(),
    at: Float32 = 0,
) raises -> List[UInt32]:
    """Keep the BVH, maps and film on device. Transfer only changed camera and display pixels."""
    require(1 <= width <= 4096 and 1 <= spp <= 65536 and 0 <= frames <= spp, "Invalid viewer dimensions")
    require(len(data) >= HEADER and data[13] >= 1 and data[28] >= 1, "Invalid viewer scene")
    var window = WaylandWindow()
    var input = InputState()
    var orbit = Orbit()
    var guided = len(route.names) > 0
    var reduced = getenv("FLINT_REDUCED_MOTION", "0") == "1"
    var cursor = TourCursor()
    var free_base = List[Float32](length=16, fill=0)
    for i in range(13):
        free_base[i] = data[i]
    put3(free_base, 13, target)
    if guided:
        _ = route.update(cursor, TOUR_SEEK, at)
        _ = route.sample_into(cursor, free_base)
    var current_camera = List[Float32](length=13, fill=0)
    var count = width * width
    var ctx = open_max_context()
    var host = ctx.enqueue_create_host_buffer[DType.float32](len(data))
    for i in range(len(data)):
        host[i] = data[i]
    # Continuous display uses raw accumulated samples. Skip the still-image guides.
    host[24] = 0
    for i in range(13):
        host[i] = free_base[i]
    var scene = ctx.enqueue_create_buffer[DType.float32](len(data))
    var film = ctx.enqueue_create_buffer[DType.float32](count * 9)
    var pixels = ctx.enqueue_create_buffer[DType.uint32](count)
    var staging = ctx.enqueue_create_host_buffer[DType.uint32](count)
    var screen = List[UInt32](length=count, fill=0)
    ctx.enqueue_copy(scene, host)
    ctx.synchronize()
    if not headless:
        window.set_title("Flint Prisma | Drag to orbit | Shift to pan | Wheel to zoom | R reset | Esc quit")
        if guided:
            window.set_title("Flint tour | Scroll to move | Arrows: stops | Space: play/pause | T: explore")
        require(window.initialize(width, width), "Viewer needs a display or --headless")
    var sample = 0
    var shown = 0
    var previous = get_time()
    while True:
        if not headless:
            input.begin_frame()
            window.poll(input)
            if window.close_requested or input.key_pressed(256):
                break
            var now = get_time()
            var dt = Float32(now - previous)
            previous = now
            var changed = False
            var old = cursor.seconds
            if len(route.names) > 0 and input.key_pressed(84):
                guided = not guided
                _ = route.update(cursor, TOUR_PAUSE)
                orbit = Orbit()
                changed = True
            if guided:
                if input.key_pressed(32):
                    _ = route.update(cursor, TOUR_PAUSE if cursor.playing else TOUR_PLAY)
                if input.key_pressed(262) or input.key_pressed(263):
                    _ = route.update(
                        cursor, TOUR_STEP, Float32(1 if input.key_pressed(262) else -1), reduced=reduced
                    )
                if input.key_pressed(268) or input.key_pressed(82) or input.key_pressed(269):
                    _ = route.update(
                        cursor, TOUR_SEEK, route.duration() if input.key_pressed(269) else Float32(0)
                    )
                var shift = -input.mouse_wheel() * 0.04
                if input.mouse_down(0):
                    shift += (input.mouse_delta_x() - input.mouse_delta_y()) / Float32(width)
                if shift != 0:
                    _ = route.update(cursor, TOUR_SCRUB, shift, reduced=reduced)
                _ = route.update(cursor, TOUR_TICK, dt, reduced=reduced)
                changed = changed or old != cursor.seconds
                if changed:
                    _ = route.sample_into(cursor, free_base)
            elif orbit.update(input, width):
                changed = True
            if changed:
                # Holds advance the timeline without moving the camera. Keep
                # refining the film until the transform actually changes.
                camera_basis(orbit.controls, free_base.unsafe_ptr(), current_camera.unsafe_ptr())
                var moved = False
                for i in range(13):
                    if host[i] != current_camera[i]:
                        moved = True
                        host[i] = current_camera[i]
                if moved:
                    ctx.enqueue_copy(
                        scene.create_sub_buffer[DType.float32](0, 13),
                        host.create_sub_buffer[DType.float32](0, 13),
                    )
                    sample = 0
        if sample < spp:
            ctx.enqueue_function[_kernel](
                FP(unsafe_from_address=Int(scene.unsafe_ptr())),
                FP(unsafe_from_address=Int(film.unsafe_ptr())),
                Int32(width),
                Int32(sample),
                Int32(sample + 1),
                grid_dim=(count + 127) // 128,
                block_dim=128,
            )
            sample += 1
            ctx.enqueue_function[_display](
                ScreenPtr(unsafe_from_address=Int(pixels.unsafe_ptr())),
                FP(unsafe_from_address=Int(film.unsafe_ptr())),
                Int32(count),
                data[21] / Float32(sample),
                Int32(data[16]),
                grid_dim=(count + 127) // 128,
                block_dim=128,
            )
            ctx.enqueue_copy(staging, pixels)
            ctx.synchronize()
            for i in range(count):
                screen[i] = staging[i]
            shown += 1
        else:
            _ = external_call["usleep", Int32](UInt32(20000))
        if not headless:
            window.present(screen, width, width)
        if (frames > 0 and shown >= frames) or (headless and sample >= spp):
            break
    if not headless:
        window.close()
    _ = host[0]
    require(shown > 0, "Closed before first frame")
    return screen^
