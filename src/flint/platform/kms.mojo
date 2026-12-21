"""Direct Linux DRM/KMS window backend: fullscreen frames with no display server.

Talks to `/dev/dri/card*` with raw ioctls (no libdrm): reads the mode resources,
picks the first connected connector and its preferred mode, finds an encoder and
CRTC, allocates two dumb buffers (CREATE_DUMB / MAP_DUMB + mmap), wraps them in
framebuffers and page-flips between them, waiting for the flip event on the fd.

The game's canvas is scaled to the display mode, keeping its aspect ratio
(black bars where the shapes differ).

Input, with no compositor to deliver it:
  * keyboard: the virtual terminal itself, in K_MEDIUMRAW mode (raw Linux key
    codes, no permissions beyond owning the TTY). When there is no VT, evdev
    keyboards from `/dev/input/event*` are used instead.
  * mouse: evdev devices with REL_X/REL_Y. Opened directly when readable (the
    `input` group); otherwise systemd-logind hands them over (platform/logind.mojo,
    `TakeControl` + `TakeDevice`), as it does for display servers. Then keys come
    from evdev too, since logind turns the VT keyboard off. A small software cursor
    is drawn while the pointer is not locked.
  * gamepads: `EvdevHub` (`/dev/input/event*`), as on every backend.

The console is always given back. The VT is put in KD_GRAPHICS so the text
console stops drawing over the frames; on `close()`, at process exit
(`atexit`), on SIGINT/SIGTERM/SIGHUP/SIGQUIT and on a crash (SIGSEGV, SIGABRT,
...) the previous CRTC is restored, DRM master is dropped and the VT keyboard
mode, termios and KD_TEXT mode are put back. Mojo has no global variables and
a signal handler gets no pointer, so that state lives in a dynamically mapped
anonymous page published through a lock-free `FLINT_KMS_RESCUE_CTRL` global
control block, like the crash anchor (`core/anchor.mojo`).

Ctrl+C quits (the TTY no longer turns it into SIGINT); so does a SIGINT or
SIGTERM sent from elsewhere, through `close_requested`. A second signal
restores the console and exits at once.

Select it with FLINT_BACKEND=kms, or run from a text console (Ctrl+Alt+F3) with
neither WAYLAND_DISPLAY nor DISPLAY set.

GPU mode (`for_vulkan = True` before `initialize`, or `WaylandWindow.wants_kms_vulkan`):
everything above except the CPU buffers and the first modeset, so Vulkan can take the
connector for a swapchain (`VulkanGpu.attach_surface(drm_fd=..., drm_connector=...)`,
VK_EXT_acquire_drm_display). `present()` then does nothing; `start_cpu_present()`
falls back to the CPU path when Vulkan cannot have the display.
"""
from std.ffi import external_call, _Global
from std.atomic import Atomic, Ordering
from flint.platform.input import InputState
from flint.platform.traits import (
    WindowBackend,
    LifecycleEvent,
    LIFECYCLE_NONE,
    LIFECYCLE_PAUSE,
    LIFECYCLE_RESUME,
    LIFECYCLE_SURFACE_LOST,
    LIFECYCLE_SURFACE_RESTORED,
)
from flint.platform.evdev import EvdevHub
from flint.platform.os import set_signal_action, open_path_fd, env_value, env_flag, close_fd, get_time, list_directory, last_errno
from flint.platform.wayland import evdev_key
from flint.platform.logind import (
    LogindSession,
    LogindDeviceEvent,
    LOGIND_EVENT_NONE,
    LOGIND_EVENT_PAUSE_DEVICE,
    LOGIND_EVENT_RESUME_DEVICE,
    DRM_MAJOR_DEFAULT,
    device_numbers,
    drm_device_numbers,
)
from flint.platform.vulkan import VulkanGpu, SwapchainHandle
from flint.core.anchor import sys, IS_X86, SYS_GETPID

comptime SYS_IOCTL: Int = 16 if IS_X86 else 29

# ---------------------------------------------------------------------------
# DRM uapi (include/uapi/drm/drm.h, drm_mode.h). Same layout on x86-64 and aarch64.
# ---------------------------------------------------------------------------

comptime IOC_WRITE: Int = 1
comptime IOC_READ: Int = 2


def ioc(direction: Int, kind: Int, number: Int, size: Int) -> Int:
    """The Linux `_IOC` request number."""
    return (direction << 30) | (size << 16) | (kind << 8) | number


def drm_iowr(number: Int, size: Int) -> Int:
    return ioc(IOC_READ | IOC_WRITE, 0x64, number, size)


comptime DRM_MODEINFO_BYTES: Int = 68
comptime DRM_CARD_RES_BYTES: Int = 64
comptime DRM_CRTC_BYTES: Int = 104
comptime DRM_ENCODER_BYTES: Int = 20
comptime DRM_CONNECTOR_BYTES: Int = 80
comptime DRM_FB_CMD_BYTES: Int = 28
comptime DRM_PAGE_FLIP_BYTES: Int = 24
comptime DRM_CREATE_DUMB_BYTES: Int = 32
comptime DRM_MAP_DUMB_BYTES: Int = 16
comptime DRM_GET_CAP_BYTES: Int = 16
comptime DRM_GET_PROP_BYTES: Int = 64
comptime DRM_SET_PROP_BYTES: Int = 16
comptime DRM_GET_BLOB_BYTES: Int = 16
comptime DRM_CREATE_BLOB_BYTES: Int = 16
comptime DRM_DESTROY_BLOB_BYTES: Int = 4
comptime DRM_HDR_OUTPUT_METADATA_BYTES: Int = 32
comptime DRM_SET_CLIENT_CAP_BYTES: Int = 16
comptime DRM_OBJ_GETPROPS_BYTES: Int = 32
comptime DRM_OBJ_SETPROP_BYTES: Int = 24
comptime DRM_MODE_ATOMIC_BYTES: Int = 56
comptime DRM_MODE_CURSOR2_BYTES: Int = 36
comptime DRM_PLANE_RES_BYTES: Int = 16
comptime DRM_PLANE_BYTES: Int = 32

comptime DRM_IOCTL_SET_MASTER: Int = 0x641E
comptime DRM_IOCTL_DROP_MASTER: Int = 0x641F
comptime DRM_CAP_DUMB_BUFFER: Int = 0x1
comptime DRM_CLIENT_CAP_UNIVERSAL_PLANES: Int = 2
comptime DRM_CLIENT_CAP_ATOMIC: Int = 3
comptime DRM_MODE_OBJECT_CRTC: Int = 0xCCCCCCCC
comptime DRM_MODE_OBJECT_CONNECTOR: Int = 0xC0C0C0C0
comptime DRM_MODE_OBJECT_PLANE: Int = 0xEEEEEEEE
comptime DRM_PLANE_TYPE_OVERLAY: Int = 0
comptime DRM_PLANE_TYPE_PRIMARY: Int = 1
comptime DRM_PLANE_TYPE_CURSOR: Int = 2
comptime DRM_MODE_ATOMIC_TEST_ONLY: Int = 0x0100
comptime DRM_MODE_ATOMIC_NONBLOCK: Int = 0x0200
comptime DRM_MODE_ATOMIC_ALLOW_MODESET: Int = 0x0400
comptime DRM_MODE_CURSOR_BO: Int = 0x01
comptime DRM_MODE_CURSOR_MOVE: Int = 0x02
comptime DRM_MODE_CONNECTED: Int = 1
comptime DRM_MODE_TYPE_PREFERRED: Int = 1 << 3
comptime DRM_MODE_PAGE_FLIP_EVENT: Int = 0x01
comptime DRM_EVENT_FLIP_COMPLETE: Int = 0x02
comptime DRM_HDR_METADATA_TYPE1: UInt32 = 0
comptime DRM_EOTF_SDR: UInt8 = 0
comptime DRM_EOTF_SMPTE_ST2084: UInt8 = 2
comptime DRM_EOTF_BT2100_HLG: UInt8 = 3
comptime DRM_COLORSPACE_BT2020_RGB: Int = 9


def drm_ioctl_get_cap() -> Int:
    return drm_iowr(0x0C, DRM_GET_CAP_BYTES)


def drm_ioctl_get_resources() -> Int:
    return drm_iowr(0xA0, DRM_CARD_RES_BYTES)


def drm_ioctl_get_crtc() -> Int:
    return drm_iowr(0xA1, DRM_CRTC_BYTES)


def drm_ioctl_set_crtc() -> Int:
    return drm_iowr(0xA2, DRM_CRTC_BYTES)


def drm_ioctl_get_encoder() -> Int:
    return drm_iowr(0xA6, DRM_ENCODER_BYTES)


def drm_ioctl_get_connector() -> Int:
    return drm_iowr(0xA7, DRM_CONNECTOR_BYTES)


def drm_ioctl_get_property() -> Int:
    return drm_iowr(0xAA, DRM_GET_PROP_BYTES)


def drm_ioctl_set_connector_property() -> Int:
    return drm_iowr(0xAB, DRM_SET_PROP_BYTES)


def drm_ioctl_get_prop_blob() -> Int:
    return drm_iowr(0xAC, DRM_GET_BLOB_BYTES)


def drm_ioctl_create_prop_blob() -> Int:
    return drm_iowr(0xBD, DRM_CREATE_BLOB_BYTES)


def drm_ioctl_destroy_prop_blob() -> Int:
    return drm_iowr(0xBE, DRM_DESTROY_BLOB_BYTES)


def drm_ioctl_set_client_cap() -> Int:
    return drm_iowr(0x0D, DRM_SET_CLIENT_CAP_BYTES)


def drm_ioctl_obj_get_properties() -> Int:
    return drm_iowr(0xB9, DRM_OBJ_GETPROPS_BYTES)


def drm_ioctl_obj_set_property() -> Int:
    return drm_iowr(0xBA, DRM_OBJ_SETPROP_BYTES)


def drm_ioctl_mode_cursor2() -> Int:
    return drm_iowr(0xBB, DRM_MODE_CURSOR2_BYTES)


def drm_ioctl_mode_atomic() -> Int:
    return drm_iowr(0xBC, DRM_MODE_ATOMIC_BYTES)


def drm_ioctl_get_plane_resources() -> Int:
    return drm_iowr(0xB5, DRM_PLANE_RES_BYTES)


def drm_ioctl_get_plane() -> Int:
    return drm_iowr(0xB6, DRM_PLANE_BYTES)


@fieldwise_init
struct KmsOutputInfo(Copyable, Movable):
    """Enumerated connected DRM/KMS monitor output (connector + encoder + CRTC + preferred mode)."""
    var connector_id: Int
    var encoder_id: Int
    var crtc_id: Int
    var crtc_index: Int
    var width: Int
    var height: Int
    var refresh_hz: Float32
    var mode: KmsMode

    def __init__(out self):
        self.connector_id = 0
        self.encoder_id = 0
        self.crtc_id = 0
        self.crtc_index = -1
        self.width = 0
        self.height = 0
        self.refresh_hz = Float32(60.0)
        self.mode = KmsMode()


def pack_drm_get_plane_res(plane_id_ptr: Int, count_planes: Int) -> List[UInt8]:
    """Packs 16-byte Linux uapi `struct drm_mode_get_plane_res`."""
    var buf = List[UInt8](length=DRM_PLANE_RES_BYTES, fill=0)
    kput64(buf, 0, plane_id_ptr)
    kput32(buf, 8, count_planes)
    return buf^


def pack_drm_get_plane(plane_id: Int, format_type_ptr: Int = 0, count_format_types: Int = 0) -> List[UInt8]:
    """Packs 32-byte Linux uapi `struct drm_mode_get_plane`."""
    var buf = List[UInt8](length=DRM_PLANE_BYTES, fill=0)
    kput32(buf, 0, plane_id)
    kput32(buf, 20, count_format_types)
    kput64(buf, 24, format_type_ptr)
    return buf^


def pack_drm_set_client_cap(capability: Int, value: Int) -> List[UInt8]:
    """Packs 16-byte Linux uapi `struct drm_set_client_cap`."""
    var buf = List[UInt8](length=DRM_SET_CLIENT_CAP_BYTES, fill=0)
    kput64(buf, 0, capability)
    kput64(buf, 8, value)
    return buf^


def pack_drm_mode_cursor2(
    flags: Int,
    crtc_id: Int,
    x: Int,
    y: Int,
    width: Int,
    height: Int,
    handle: Int,
    hot_x: Int = 0,
    hot_y: Int = 0,
) -> List[UInt8]:
    """Packs 36-byte Linux uapi `struct drm_mode_cursor2` for `DRM_IOCTL_MODE_CURSOR2`."""
    var buf = List[UInt8](length=DRM_MODE_CURSOR2_BYTES, fill=0)
    kput32(buf, 0, flags)
    kput32(buf, 4, crtc_id)
    kput32(buf, 8, x)
    kput32(buf, 12, y)
    kput32(buf, 16, width)
    kput32(buf, 20, height)
    kput32(buf, 24, handle)
    kput32(buf, 28, hot_x)
    kput32(buf, 32, hot_y)
    return buf^


def pack_drm_atomic_req(
    flags: Int,
    count_objs: Int,
    objs_ptr: Int,
    count_props_ptr: Int,
    props_ptr: Int,
    prop_values_ptr: Int,
    user_data: Int = 0,
) -> List[UInt8]:
    """Packs 56-byte Linux uapi `struct drm_mode_atomic` for `DRM_IOCTL_MODE_ATOMIC`."""
    var buf = List[UInt8](length=DRM_MODE_ATOMIC_BYTES, fill=0)
    kput32(buf, 0, flags)
    kput32(buf, 4, count_objs)
    kput64(buf, 8, objs_ptr)
    kput64(buf, 16, count_props_ptr)
    kput64(buf, 24, props_ptr)
    kput64(buf, 32, prop_values_ptr)
    kput64(buf, 40, 0)  # reserved
    kput64(buf, 48, user_data)
    return buf^


def pack_drm_hdr_output_metadata(
    eotf: UInt8 = DRM_EOTF_SMPTE_ST2084,
    max_luminance_nits: Float32 = 1000.0,
    min_luminance_nits: Float32 = 0.005,
    max_cll_nits: Float32 = 1000.0,
    max_fall_nits: Float32 = 400.0,
    bt2020_primaries: Bool = True,
) -> List[UInt8]:
    """Packs 32-byte Linux uapi `struct hdr_output_metadata` (CTA-861.3 Static Metadata Type 1)."""
    var buf = List[UInt8](length=DRM_HDR_OUTPUT_METADATA_BYTES, fill=0)
    kput32(buf, 0, Int(DRM_HDR_METADATA_TYPE1))
    buf[4] = eotf
    buf[5] = UInt8(0)  # metadata_type = Static Metadata Type 1
    # Display primaries (in 0.00002 units: 50000 * chromaticity).
    if bt2020_primaries:
        # Rec. 2020: R(0.708, 0.292), G(0.170, 0.797), B(0.131, 0.046), D65(0.3127, 0.3290)
        kput16(buf, 6, 35400); kput16(buf, 8, 14600)
        kput16(buf, 10, 8500); kput16(buf, 12, 39850)
        kput16(buf, 14, 6550); kput16(buf, 16, 2300)
    else:
        # Rec. 709 / sRGB: R(0.64, 0.33), G(0.30, 0.60), B(0.15, 0.06), D65(0.3127, 0.3290)
        kput16(buf, 6, 32000); kput16(buf, 8, 16500)
        kput16(buf, 10, 15000); kput16(buf, 12, 30000)
        kput16(buf, 14, 7500); kput16(buf, 16, 3000)
    kput16(buf, 18, 15635); kput16(buf, 20, 16450)
    var max_master = max(1, min(65535, Int(max_luminance_nits + Float32(0.5))))
    var min_master = max(0, min(65535, Int(min_luminance_nits * Float32(10000.0) + Float32(0.5))))
    var max_cll = max(0, min(65535, Int(max_cll_nits + Float32(0.5))))
    var max_fall = max(0, min(65535, Int(max_fall_nits + Float32(0.5))))
    kput16(buf, 22, max_master)
    kput16(buf, 24, min_master)
    kput16(buf, 26, max_cll)
    kput16(buf, 28, max_fall)
    return buf^


def drm_ioctl_add_fb() -> Int:
    return drm_iowr(0xAE, DRM_FB_CMD_BYTES)


def drm_ioctl_rm_fb() -> Int:
    return drm_iowr(0xAF, 4)


def drm_ioctl_page_flip() -> Int:
    return drm_iowr(0xB0, DRM_PAGE_FLIP_BYTES)


def drm_ioctl_create_dumb() -> Int:
    return drm_iowr(0xB2, DRM_CREATE_DUMB_BYTES)


def drm_ioctl_map_dumb() -> Int:
    return drm_iowr(0xB3, DRM_MAP_DUMB_BYTES)


def drm_ioctl_destroy_dumb() -> Int:
    return drm_iowr(0xB4, 4)


# ---------------------------------------------------------------------------
# VT, termios and evdev uapi
# ---------------------------------------------------------------------------

comptime KDSETMODE: Int = 0x4B3A
comptime KDGETMODE: Int = 0x4B3B
comptime KDGKBMODE: Int = 0x4B44
comptime KDSKBMODE: Int = 0x4B45
comptime KD_TEXT: Int = 0
comptime KD_GRAPHICS: Int = 1
comptime K_MEDIUMRAW: Int = 2
comptime TCGETS: Int = 0x5401
comptime TCSETS: Int = 0x5402
comptime TERMIOS_BYTES: Int = 64  # struct termios is 36 bytes; room to spare
comptime VT_GETMODE: Int = 0x5601
comptime VT_SETMODE: Int = 0x5602
comptime VT_RELDISP: Int = 0x5605
comptime VT_AUTO: Int = 0x00
comptime VT_PROCESS: Int = 0x01
comptime VT_ACKACQ: Int = 0x02
comptime VT_MODE_BYTES: Int = 8  # struct vt_mode: u8 mode, u8 waitv, s16 relsig, s16 acqsig, s16 frsig
comptime KMS_SIGUSR1: Int = 10
comptime KMS_SIGUSR2: Int = 12
comptime HW_CURSOR_DIM: Int = 64


def pack_vt_mode(mode: Int, relsig: Int = 0, acqsig: Int = 0, waitv: Int = 0, frsig: Int = 0) -> List[UInt8]:
    """Packs 8-byte Linux `struct vt_mode` for `VT_SETMODE` (`VT_PROCESS` / `VT_AUTO`)."""
    var buf = List[UInt8](length=VT_MODE_BYTES, fill=0)
    buf[0] = UInt8(mode & 0xFF)
    buf[1] = UInt8(waitv & 0xFF)
    kput16(buf, 2, relsig)
    kput16(buf, 4, acqsig)
    kput16(buf, 6, frsig)
    return buf^

comptime EV_SYN: Int = 0
comptime EV_KEY: Int = 1
comptime EV_REL: Int = 2
comptime REL_X: Int = 0
comptime REL_Y: Int = 1
comptime REL_WHEEL: Int = 8
comptime BTN_LEFT: Int = 0x110
comptime BTN_RIGHT: Int = 0x111
comptime BTN_MIDDLE: Int = 0x112
comptime INPUT_EVENT_BYTES: Int = 24  # struct input_event on 64-bit Linux
comptime LINUX_KEY_A: Int = 30
comptime LINUX_KEY_Z: Int = 44
comptime LINUX_KEY_C: Int = 46
comptime LINUX_KEY_LEFTCTRL: Int = 29
comptime LINUX_KEY_RIGHTCTRL: Int = 97


def eviocgbit(event_type: Int, length: Int) -> Int:
    """EVIOCGBIT(ev, len): the capability bits of one event type."""
    return ioc(IOC_READ, 0x45, 0x20 + event_type, length)


comptime O_RDWR_CLOEXEC: Int = 2 | 0x80000
comptime O_RDONLY_NONBLOCK_CLOEXEC: Int = 0 | 2048 | 0x80000
comptime O_RDWR_NONBLOCK_CLOEXEC: Int = 2 | 2048 | 0x80000

comptime KMS_MOUSE_BUTTONS: Int = 3
comptime KMS_RELEASE_HELD: Int = -1

# ---------------------------------------------------------------------------
# Little-endian struct packing
# ---------------------------------------------------------------------------


def kput16(mut data: List[UInt8], offset: Int, value: Int):
    data[offset] = UInt8(value & 0xFF)
    data[offset + 1] = UInt8((value >> 8) & 0xFF)


def kput32(mut data: List[UInt8], offset: Int, value: Int):
    for index in range(4):
        data[offset + index] = UInt8((value >> (index * 8)) & 0xFF)


def kput64(mut data: List[UInt8], offset: Int, value: Int):
    for index in range(8):
        data[offset + index] = UInt8((value >> (index * 8)) & 0xFF)


def kget16(data: List[UInt8], offset: Int) -> Int:
    return Int(data[offset]) | (Int(data[offset + 1]) << 8)


def kget32(data: List[UInt8], offset: Int) -> Int:
    var value = 0
    for index in range(4):
        value |= Int(data[offset + index]) << (index * 8)
    return value


def kgets32(data: List[UInt8], offset: Int) -> Int:
    var value = kget32(data, offset)
    if value >= 0x80000000:
        value -= 0x100000000
    return value


def kget64(data: List[UInt8], offset: Int) -> Int:
    var value = 0
    for index in range(8):
        value |= Int(data[offset + index]) << (index * 8)
    return value


def drm_ioctl(fd: Int, request: Int, mut data: List[UInt8]) -> Bool:
    """An ioctl on a packed struct, retried on EINTR/EAGAIN like drmIoctl does."""
    for _ in range(16):
        var result = sys(SYS_IOCTL, fd, request, Int(data.unsafe_ptr()))
        if result == 0:
            return True
        if result != -4 and result != -11:  # EINTR, EAGAIN
            return False
    return False


def ioctl_value(fd: Int, request: Int, value: Int) -> Bool:
    """An ioctl whose argument is a plain integer (KDSETMODE, KDSKBMODE, SET_MASTER)."""
    return sys(SYS_IOCTL, fd, request, Int(value)) == 0


def ioctl_read_int(fd: Int, request: Int) -> Int:
    """An ioctl that writes one int (KDGETMODE, KDGKBMODE). -1 on failure."""
    var out = List[UInt8](length=8, fill=0)
    if sys(SYS_IOCTL, fd, request, Int(out.unsafe_ptr())) != 0:
        return -1
    return kgets32(out, 0)


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


struct KmsMode(Copyable, Movable):
    """One `struct drm_mode_modeinfo`, decoded, plus its raw bytes for SETCRTC."""
    var clock: Int
    var hdisplay: Int
    var vdisplay: Int
    var htotal: Int
    var vtotal: Int
    var vrefresh: Int
    var flags: Int
    var type: Int
    var name: String
    var raw: List[UInt8]

    def __init__(out self):
        self.clock = 0
        self.hdisplay = 0
        self.vdisplay = 0
        self.htotal = 0
        self.vtotal = 0
        self.vrefresh = 0
        self.flags = 0
        self.type = 0
        self.name = ""
        self.raw = List[UInt8](length=DRM_MODEINFO_BYTES, fill=0)

    def preferred(self) -> Bool:
        return (self.type & DRM_MODE_TYPE_PREFERRED) != 0

    def refresh_hz(self) -> Float64:
        """The refresh rate, from the timings when vrefresh is missing."""
        if self.vrefresh > 0:
            return Float64(self.vrefresh)
        if self.htotal > 0 and self.vtotal > 0 and self.clock > 0:
            return Float64(self.clock) * 1000.0 / Float64(self.htotal * self.vtotal)
        return 60.0


def parse_mode(data: List[UInt8], offset: Int) -> KmsMode:
    """Decode a drm_mode_modeinfo: u32 clock; u16 h{display,sync_start,sync_end,total,skew};
    u16 v{display,sync_start,sync_end,total,scan}; u32 vrefresh, flags, type; char name[32]."""
    var mode = KmsMode()
    for index in range(DRM_MODEINFO_BYTES):
        mode.raw[index] = data[offset + index]
    mode.clock = kget32(data, offset)
    mode.hdisplay = kget16(data, offset + 4)
    mode.htotal = kget16(data, offset + 10)
    mode.vdisplay = kget16(data, offset + 14)
    mode.vtotal = kget16(data, offset + 20)
    mode.vrefresh = kget32(data, offset + 24)
    mode.flags = kget32(data, offset + 28)
    mode.type = kget32(data, offset + 32)
    var name = List[UInt8]()
    for index in range(32):
        var byte = data[offset + 36 + index]
        if byte == 0:
            break
        if byte < 128:
            name.append(byte)
    mode.name = String(unsafe_from_utf8=name)
    return mode^


def pack_mode(mut data: List[UInt8], offset: Int, clock: Int, hdisplay: Int, vdisplay: Int, vrefresh: Int, type: Int, name: String):
    """Encode a minimal drm_mode_modeinfo (used by tests and by nothing that reaches a driver)."""
    kput32(data, offset, clock)
    kput16(data, offset + 4, hdisplay)
    kput16(data, offset + 6, hdisplay + 48)
    kput16(data, offset + 8, hdisplay + 80)
    kput16(data, offset + 10, hdisplay + 160)
    kput16(data, offset + 14, vdisplay)
    kput16(data, offset + 16, vdisplay + 3)
    kput16(data, offset + 18, vdisplay + 8)
    kput16(data, offset + 20, vdisplay + 30)
    kput32(data, offset + 24, vrefresh)
    kput32(data, offset + 32, type)
    var bytes = name.as_bytes()
    for index in range(min(31, len(bytes))):
        data[offset + 36 + index] = bytes[index]


def pick_mode(modes: List[KmsMode]) -> Int:
    """The connector's preferred resolution at its fastest refresh (TVs often flag a 30 Hz
    mode as preferred while also offering 60 Hz); without one, the largest, then the fastest.
    -1 if there are no modes."""
    var preferred = -1
    for index in range(len(modes)):
        if modes[index].preferred():
            preferred = index
            break
    var best = -1
    for index in range(len(modes)):
        if preferred >= 0:
            if modes[index].hdisplay != modes[preferred].hdisplay or modes[index].vdisplay != modes[preferred].vdisplay:
                continue
            if best < 0 or modes[index].refresh_hz() > modes[best].refresh_hz() + 0.5:
                best = index
            continue
        if best < 0:
            best = index
            continue
        var area = modes[index].hdisplay * modes[index].vdisplay
        var best_area = modes[best].hdisplay * modes[best].vdisplay
        if area > best_area or (area == best_area and modes[index].refresh_hz() > modes[best].refresh_hz() + 0.5):
            best = index
    return best


def fit_rect(source_width: Int, source_height: Int, target_width: Int, target_height: Int) -> Tuple[Int, Int, Int, Int]:
    """Where a canvas lands on the screen, scaled to fit with its aspect ratio: x, y, w, h."""
    if source_width <= 0 or source_height <= 0 or target_width <= 0 or target_height <= 0:
        return (0, 0, max(0, target_width), max(0, target_height))
    var w = target_width
    var h = (source_height * target_width) // source_width
    if h > target_height:
        h = target_height
        w = (source_width * target_height) // source_height
    w = max(1, min(target_width, w))
    h = max(1, min(target_height, h))
    return ((target_width - w) // 2, (target_height - h) // 2, w, h)


def kms_pointer_axis(pos: Float32, delta: Float32, extent: Int) -> Float32:
    """One pointer axis after a relative evdev motion: framebuffer pixels (one count is one pixel,
    like an unaccelerated compositor pointer), clamped to `[0, extent - 1]`."""
    var hi = Float32(max(0, extent - 1))
    var p = pos + delta if (delta == delta) else pos  # NaN guard
    return max(Float32(0.0), min(hi, p))


def kms_pointer_rescale(pos: Float32, old_extent: Int, new_extent: Int) -> Float32:
    """Keeps the pointer at the same place on screen when the framebuffer changes size
    (a Vulkan swapchain taking the display at another mode, or giving it back)."""
    if new_extent <= 0:
        return Float32(0.0)
    if old_extent <= 0:
        return Float32(new_extent) * Float32(0.5)
    var p = pos * Float32(new_extent) / Float32(old_extent)
    return max(Float32(0.0), min(Float32(new_extent - 1), p))


def possible_crtc_ids(possible_mask: Int, crtc_ids: List[Int]) -> List[Int]:
    """An encoder's `possible_crtcs` bitmask indexes the resources' CRTC list."""
    var result = List[Int]()
    for index in range(len(crtc_ids)):
        if index < 32 and (possible_mask >> index) & 1 == 1:
            result.append(crtc_ids[index])
    return result^


# ---------------------------------------------------------------------------
# Keyboard decoding
# ---------------------------------------------------------------------------


struct MediumRawDecoder(Copyable, Movable):
    """Bytes from a VT in K_MEDIUMRAW mode to Linux key codes.

    A code below 128 is one byte, bit 7 set on release. A larger one is three:
    `0x00` or `0x80` (release), then the high and low 7 bits, each with bit 7 set.
    """
    var pending: Int
    var release: Bool
    var high: Int
    var codes: List[Int]
    var downs: List[Bool]

    def __init__(out self):
        self.pending = 0
        self.release = False
        self.high = 0
        self.codes = List[Int]()
        self.downs = List[Bool]()

    def feed(mut self, byte: Int):
        if self.pending == 2:
            self.high = byte & 0x7F
            self.pending = 1
            return
        if self.pending == 1:
            self.codes.append((self.high << 7) | (byte & 0x7F))
            self.downs.append(not self.release)
            self.pending = 0
            return
        var code = byte & 0x7F
        self.release = (byte & 0x80) != 0
        if code == 0:
            self.pending = 2
            return
        self.codes.append(code)
        self.downs.append(not self.release)

    def clear(mut self):
        self.codes.clear()
        self.downs.clear()


def parse_input_events(data: List[UInt8], count: Int) -> List[Int]:
    """Whole `struct input_event` records as flat (type, code, value) triples."""
    var out = List[Int]()
    var offset = 0
    while offset + INPUT_EVENT_BYTES <= count:
        out.append(kget16(data, offset + 16))
        out.append(kget16(data, offset + 18))
        out.append(kgets32(data, offset + 20))
        offset += INPUT_EVENT_BYTES
    return out^


def bit_set(bits: List[UInt8], index: Int) -> Bool:
    var byte = index // 8
    return byte < len(bits) and (Int(bits[byte]) >> (index % 8)) & 1 == 1


# ---------------------------------------------------------------------------
# The rescue page: what a signal handler or atexit needs to give the console back
# ---------------------------------------------------------------------------

comptime KMS_RESCUE_BYTES: Int = 4096
comptime KMS_MAGIC: Int = 0x31534D4B544C46  # "FLTKMS1"
comptime _KMS_RESCUE_CTRL_KEY: StaticString = "FLINT_KMS_RESCUE_CTRL"
comptime R_MAGIC: Int = 0
comptime R_PID: Int = 8
comptime R_TTY_FD: Int = 16
comptime R_OLD_KD_MODE: Int = 24
comptime R_OLD_KB_MODE: Int = 32
comptime R_DRM_FD: Int = 40
comptime R_CRTC_SAVED: Int = 48
comptime R_ACTIVE: Int = 56  # 1 while the console is ours
comptime R_STOP: Int = 64  # termination signals received
comptime R_TERMIOS_SAVED: Int = 72
comptime R_HANDLERS: Int = 80
comptime R_CONNECTOR: Int = 96  # u32, the connector list SETCRTC points at
comptime R_VT_MODE_SAVED: Int = 104  # 1 when R_SAVED_VT_MODE holds the previous struct vt_mode
comptime R_VT_RELEASE_REQ: Int = 112  # 1 when SIGUSR1 (VT_PROCESS release) arrived
comptime R_VT_ACQUIRE_REQ: Int = 120  # 1 when SIGUSR2 (VT_PROCESS acquire) arrived
comptime R_SAVED_CRTC: Int = 128  # DRM_CRTC_BYTES
comptime R_SAVED_TERMIOS: Int = 256  # TERMIOS_BYTES
comptime R_SAVED_VT_MODE: Int = 320  # VT_MODE_BYTES (8 bytes)
comptime R_OLD_ACTIONS: Int = 512  # one struct sigaction (152 bytes) per signal slot
comptime SIGACTION_BYTES: Int = 152
comptime R_ZERO_ACTION: Int = 2560  # a zeroed struct sigaction: SIG_DFL
comptime SA_SIGINFO: Int = 4
comptime SA_ONSTACK: Int = 0x08000000

comptime KmsSignalHandler = def(Int32, Int, Int) abi("C") thin -> None
comptime KmsExitHandler = def() abi("C") thin -> None


# Control block layout (64B aligned, process-immortal so signal handlers and
# atexit teardown can never hit a use-after-free):
#   slot 0 (offset 0): base address of dynamically mapped rescue page (0 = unmapped)
def _init_kms_rescue_ctrl() -> Int:
    var ctrl = external_call["aligned_alloc", Int](Int(64), Int(64))
    if ctrl == 0:
        return 0
    var p = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=ctrl)
    for i in range(8):
        p[unsafe_offset=i] = 0
    return ctrl


comptime _KMS_RESCUE_GLOBAL = _Global["FLINT_KMS_RESCUE_CTRL", _init_kms_rescue_ctrl]


@always_inline
def _kms_rescue_ctrl_addr() -> Int:
    var slot = external_call["KGEN_CompilerRT_GetGlobalOrNull", Int](
        Int(_KMS_RESCUE_CTRL_KEY.unsafe_ptr()), _KMS_RESCUE_CTRL_KEY.byte_length()
    )
    if slot == 0:
        return 0
    return Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=slot)[unsafe_offset=0]


@always_inline
def _kms_rescue_ctrl_addr_or_create() -> Int:
    try:
        return _KMS_RESCUE_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


@always_inline
def _rescue_base_raw() -> Int:
    """Async-signal-safe, zero-alloc base address of the rescue page, or 0 if uninstalled."""
    var ctrl = _kms_rescue_ctrl_addr()
    if ctrl == 0:
        return 0
    return Int(
        Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)[
            unsafe_offset=0
        ].load[ordering=Ordering.acquire]()
    )


def _rescue_base() -> Int:
    """Async-signal-safe lookup of the active rescue page for this process."""
    var addr = _rescue_base_raw()
    if addr == 0:
        return 0
    var magic = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=addr + R_MAGIC)[unsafe_offset=0]
    var owner = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=addr + R_PID)[unsafe_offset=0]
    if magic == KMS_MAGIC and owner == Int(sys(SYS_GETPID)):
        return addr
    return 0


def rload(offset: Int) -> Int:
    var base = _rescue_base()
    if base == 0:
        return 0
    return Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + offset)[unsafe_offset=0]


def rstore(offset: Int, value: Int):
    var base = _rescue_base()
    if base == 0:
        return
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + offset)[unsafe_offset=0] = value


def rstore_byte(offset: Int, value: UInt8):
    var base = _rescue_base()
    if base == 0:
        return
    Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=base + offset)[unsafe_offset=0] = value


def rescue_signals() -> List[Int]:
    """Slot order for saved actions: termination signals first, then crashes."""
    return [2, 15, 1, 3, 11, 7, 8, 4, 6, 5]  # INT TERM HUP QUIT SEGV BUS FPE ILL ABRT TRAP


def rescue_slot(signal: Int) -> Int:
    """The signal's index in `rescue_signals()`, without allocating (it runs in a handler)."""
    if signal == 2:
        return 0
    if signal == 15:
        return 1
    if signal == 1:
        return 2
    if signal == 3:
        return 3
    if signal == 11:
        return 4
    if signal == 7:
        return 5
    if signal == 8:
        return 6
    if signal == 4:
        return 7
    if signal == 6:
        return 8
    if signal == 5:
        return 9
    return -1


def is_stop_signal(signal: Int) -> Bool:
    return signal == 2 or signal == 15 or signal == 1 or signal == 3


def rescue_mapped() -> Bool:
    return _rescue_base() != 0


def rescue_ready() -> Bool:
    return _rescue_base() != 0


def install_rescue() -> Bool:
    """Map the console rescue page dynamically for this process. Safe to repeat and to race."""
    if rescue_ready():
        return True
    var ctrl = _kms_rescue_ctrl_addr_or_create()
    if ctrl == 0:
        return False
    var pid = Int(sys(SYS_GETPID))
    var base_ptr = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)
    var existing = Int(base_ptr[unsafe_offset=0].load[ordering=Ordering.acquire]())
    if existing != 0:
        var magic = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=existing + R_MAGIC)[unsafe_offset=0]
        var owner = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=existing + R_PID)[unsafe_offset=0]
        if magic == KMS_MAGIC and owner == pid:
            return True
    # Dynamic OS anonymous mmap (no fixed virtual address)
    var mapped = external_call["mmap", Int](Int(0), KMS_RESCUE_BYTES, Int32(3), Int32(0x22), Int32(-1), Int(0))
    if mapped == 0 or mapped == -1:
        return False
    for offset in range(0, KMS_RESCUE_BYTES, 8):
        Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=mapped + offset)[unsafe_offset=0] = 0
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=mapped + R_TTY_FD)[unsafe_offset=0] = -1
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=mapped + R_DRM_FD)[unsafe_offset=0] = -1
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=mapped + R_OLD_KD_MODE)[unsafe_offset=0] = -1
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=mapped + R_OLD_KB_MODE)[unsafe_offset=0] = -1
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=mapped + R_PID)[unsafe_offset=0] = pid
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=mapped + R_MAGIC)[unsafe_offset=0] = KMS_MAGIC
    var expected = Int64(existing)
    if not base_ptr[unsafe_offset=0].compare_exchange[
        failure_ordering=Ordering.relaxed, success_ordering=Ordering.sequential
    ](expected, Int64(mapped)):
        _ = external_call["munmap", Int32](mapped, Int(KMS_RESCUE_BYTES))
    return rescue_ready()


def kms_restore_console():
    """Give the screen and the keyboard back. Async-signal-safe: plain ioctls on saved
    bytes, no allocation. Runs once; later calls do nothing."""
    var base = _rescue_base()
    if base == 0 or Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_ACTIVE)[unsafe_offset=0] == 0:
        return
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_ACTIVE)[unsafe_offset=0] = 0
    var drm = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_DRM_FD)[unsafe_offset=0]
    if drm >= 0:
        if Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_CRTC_SAVED)[unsafe_offset=0] == 1:
            # The CRTC as it was (usually the text console's framebuffer).
            _ = sys(SYS_IOCTL, drm, drm_ioctl_set_crtc(), base + R_SAVED_CRTC)
        _ = sys(SYS_IOCTL, drm, DRM_IOCTL_DROP_MASTER, Int(0))
    var tty = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_TTY_FD)[unsafe_offset=0]
    if tty >= 0:
        if Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_VT_MODE_SAVED)[unsafe_offset=0] == 1:
            _ = sys(SYS_IOCTL, tty, VT_SETMODE, base + R_SAVED_VT_MODE)
        if Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_TERMIOS_SAVED)[unsafe_offset=0] == 1:
            _ = sys(SYS_IOCTL, tty, TCSETS, base + R_SAVED_TERMIOS)
        var kb = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_OLD_KB_MODE)[unsafe_offset=0]
        if kb >= 0:
            _ = sys(SYS_IOCTL, tty, KDSKBMODE, Int(kb))
        var kd = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_OLD_KD_MODE)[unsafe_offset=0]
        _ = sys(SYS_IOCTL, tty, KDSETMODE, Int(kd if kd >= 0 else KD_TEXT))


def kms_on_vt_signal(signal: Int32, info: Int, context: Int) abi("C"):
    """Async-signal-safe `VT_PROCESS` handler for `SIGUSR1` (release) and `SIGUSR2` (acquire)."""
    _ = info
    _ = context
    var base = _rescue_base()
    if base == 0:
        return
    var num = Int(signal)
    if num == KMS_SIGUSR1:
        Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_VT_RELEASE_REQ)[unsafe_offset=0] = 1
    elif num == KMS_SIGUSR2:
        Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_VT_ACQUIRE_REQ)[unsafe_offset=0] = 1


def kms_on_signal(signal: Int32, info: Int, context: Int) abi("C"):
    var number = Int(signal)
    var base = _rescue_base()
    if is_stop_signal(number) and base != 0 and Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_ACTIVE)[unsafe_offset=0] == 1 and Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_STOP)[unsafe_offset=0] == 0:
        # First request: let the game leave its loop and close the window itself.
        Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_STOP)[unsafe_offset=0] = 1
        return
    kms_restore_console()
    # Put back whatever handled this signal before (the crash reporter, or SIG_DFL).
    var slot = rescue_slot(number)
    if slot >= 0 and base != 0:
        _ = set_signal_action(signal, base + R_OLD_ACTIONS + slot * SIGACTION_BYTES, Int(0))
    elif base != 0:
        _ = set_signal_action(signal, base + R_ZERO_ACTION, Int(0))
    var code = Int(Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=info + 8)[unsafe_offset=0]) if info != 0 else 0
    if code <= 0 or is_stop_signal(number) or number == 6:
        # Sent, not a fault: send it again so the earlier action runs.
        _ = external_call["raise", Int32](signal)
    # A fault re-runs its instruction on return and reaches the earlier action then.


def kms_at_exit() abi("C"):
    kms_restore_console()


def install_rescue_handlers() -> Bool:
    var base = _rescue_base()
    if base == 0:
        return False
    if Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_HANDLERS)[unsafe_offset=0] == 1:
        return True
    var action = List[Int](length=19, fill=0)
    Pointer[KmsSignalHandler, origin=MutAnyOrigin](unsafe_from_address=Int(action.unsafe_ptr()))[unsafe_offset=0] = kms_on_signal
    action[17] = SA_SIGINFO | SA_ONSTACK
    var signals = rescue_signals()
    var ok = True
    for slot in range(len(signals)):
        if set_signal_action(Int32(signals[slot]), Int(action.unsafe_ptr()), base + R_OLD_ACTIONS + slot * SIGACTION_BYTES) != 0:
            ok = False
    _ = action^
    var exit_slot = List[Int](length=1, fill=0)
    Pointer[KmsExitHandler, origin=MutAnyOrigin](unsafe_from_address=Int(exit_slot.unsafe_ptr()))[unsafe_offset=0] = kms_at_exit
    _ = external_call["atexit", Int32](exit_slot[0])
    _ = exit_slot^
    Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=base + R_HANDLERS)[unsafe_offset=0] = 1
    return ok


def kms_stop_requested() -> Bool:
    return rescue_ready() and rload(R_STOP) != 0


def open_controlling_vt() -> Int:
    """A read-write fd on this process's VT, or -1 when it is not on one (ssh, a
    terminal emulator, a pipe). KDGETMODE only succeeds on a virtual console."""
    var candidates = List[String]()
    candidates.append("/proc/self/fd/0")
    candidates.append("/dev/tty")
    for path in candidates:
        var owned = path
        var fd = open_path_fd(owned, Int32(O_RDWR_NONBLOCK_CLOEXEC))
        if fd < 0:
            continue
        if ioctl_read_int(fd, KDGETMODE) >= 0:
            return fd
        close_fd(fd)
    return -1


def on_virtual_console() -> Bool:
    """True when stdin or the controlling terminal is a Linux VT (a text console)."""
    var fd = open_controlling_vt()
    if fd < 0:
        return False
    close_fd(fd)
    return True


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------


struct KmsWindow(WindowBackend):
    var drm_fd: Int
    var tty_fd: Int
    var card_path: String
    var connector_id: Int
    var encoder_id: Int
    var crtc_id: Int
    var mode: KmsMode
    var width: Int
    var height: Int
    var logical_width: Int
    var logical_height: Int
    var close_requested: Bool
    var focused: Bool
    var fullscreen: Bool
    var pointer_locked: Bool
    var cursor_visible: Bool
    var handles: List[Int]
    var fb_ids: List[Int]
    var maps: List[Int]
    var pitch: Int
    var buffer_size: Int
    var front: Int
    var flip_pending: Bool
    var flips: Int
    var last_flip_at: Float64
    var uncapped: Bool
    var x_map: List[Int]
    var x_map_source: Int
    var x_map_target: Int
    var keyboard_from_tty: Bool
    var decoder: MediumRawDecoder
    var input_fds: List[Int]
    var input_is_keyboard: List[Bool]
    var logind: LogindSession
    var using_logind: Bool
    var drm_via_logind: Bool
    var drm_major: Int
    var drm_minor: Int
    var session_paused: Bool
    var vt_switch_count: Int
    var input_majors: List[Int]
    var input_minors: List[Int]
    var evdev_majors: List[Int]
    var evdev_minors: List[Int]
    var evdev_paused: Bool
    var lifecycle_queue: List[LifecycleEvent]
    var input_note: String
    var cursor_x: Float32
    var cursor_y: Float32
    var pending_rel_x: Float32
    var pending_rel_y: Float32
    var pending_moved: Bool
    var pointer_rebased: Bool  # the framebuffer changed size: report the position without a delta
    var pending_wheel: Float32
    var pending_keys: List[Int]
    var pending_key_down: List[Bool]
    var pending_buttons: List[Int]
    var pending_button_down: List[Bool]
    var ctrl_down: Bool
    var for_vulkan: Bool
    var last_error: String
    var clipboard_text: String
    var evdev: EvdevHub
    var edid_bytes: List[UInt8]
    var colorspace_prop_id: Int
    var hdr_metadata_prop_id: Int
    var hdr_metadata_blob_id: Int
    var vrr_capable: Bool
    var atomic_enabled: Bool
    var vrr_enabled: Bool
    var vrr_prop_id: Int
    var hw_cursor_handle: Int
    var hw_cursor_map: Int
    var hw_cursor_size: Int
    var hw_cursor_pitch: Int
    var hw_cursor_w: Int
    var hw_cursor_h: Int
    var hw_cursor_active: Bool
    var hw_cursor_shown: Bool
    var hw_cursor_last_x: Int
    var hw_cursor_last_y: Int
    var vt_process_active: Bool
    var crtc_index: Int
    var primary_plane_id: Int
    var cursor_plane_id: Int
    var prop_plane_fb_id: Int
    var prop_plane_crtc_id: Int
    var prop_plane_src_x: Int
    var prop_plane_src_y: Int
    var prop_plane_src_w: Int
    var prop_plane_src_h: Int
    var prop_plane_crtc_x: Int
    var prop_plane_crtc_y: Int
    var prop_plane_crtc_w: Int
    var prop_plane_crtc_h: Int
    var prop_crtc_active: Int
    var prop_crtc_mode_id: Int
    var prop_conn_crtc_id: Int
    var mode_blob_id: Int
    var atomic_flips: Int

    def __init__(out self):
        self.drm_fd = -1
        self.tty_fd = -1
        self.card_path = ""
        self.connector_id = 0
        self.encoder_id = 0
        self.crtc_id = 0
        self.mode = KmsMode()
        self.width = 0
        self.height = 0
        self.logical_width = 1280
        self.logical_height = 720
        self.close_requested = False
        self.focused = True
        self.fullscreen = True
        self.pointer_locked = False
        self.cursor_visible = True
        self.handles = List[Int]()
        self.fb_ids = List[Int]()
        self.maps = List[Int]()
        self.pitch = 0
        self.buffer_size = 0
        self.front = 0
        self.flip_pending = False
        self.flips = 0
        self.last_flip_at = 0
        self.uncapped = False
        self.x_map = List[Int]()
        self.x_map_source = 0
        self.x_map_target = 0
        self.keyboard_from_tty = False
        self.decoder = MediumRawDecoder()
        self.input_fds = List[Int]()
        self.input_is_keyboard = List[Bool]()
        self.logind = LogindSession()
        self.using_logind = False
        self.drm_via_logind = False
        self.drm_major = -1
        self.drm_minor = -1
        self.session_paused = False
        self.vt_switch_count = 0
        self.input_majors = List[Int]()
        self.input_minors = List[Int]()
        self.evdev_majors = List[Int]()
        self.evdev_minors = List[Int]()
        self.evdev_paused = False
        self.lifecycle_queue = List[LifecycleEvent]()
        self.input_note = ""
        self.cursor_x = 0
        self.cursor_y = 0
        self.pending_rel_x = 0
        self.pending_rel_y = 0
        self.pending_moved = False
        self.pointer_rebased = False
        self.pending_wheel = 0
        self.pending_keys = List[Int]()
        self.pending_key_down = List[Bool]()
        self.pending_buttons = List[Int]()
        self.pending_button_down = List[Bool]()
        self.ctrl_down = False
        self.for_vulkan = False
        self.last_error = ""
        self.clipboard_text = ""
        self.evdev = EvdevHub(enable_hotplug=False)
        self.edid_bytes = List[UInt8]()
        self.colorspace_prop_id = 0
        self.hdr_metadata_prop_id = 0
        self.hdr_metadata_blob_id = 0
        self.vrr_capable = False
        self.atomic_enabled = False
        self.vrr_enabled = False
        self.vrr_prop_id = 0
        self.hw_cursor_handle = 0
        self.hw_cursor_map = 0
        self.hw_cursor_size = 0
        self.hw_cursor_pitch = 0
        self.hw_cursor_w = 0
        self.hw_cursor_h = 0
        self.hw_cursor_active = False
        self.hw_cursor_shown = False
        self.hw_cursor_last_x = -1
        self.hw_cursor_last_y = -1
        self.vt_process_active = False
        self.crtc_index = -1
        self.primary_plane_id = 0
        self.cursor_plane_id = 0
        self.prop_plane_fb_id = 0
        self.prop_plane_crtc_id = 0
        self.prop_plane_src_x = 0
        self.prop_plane_src_y = 0
        self.prop_plane_src_w = 0
        self.prop_plane_src_h = 0
        self.prop_plane_crtc_x = 0
        self.prop_plane_crtc_y = 0
        self.prop_plane_crtc_w = 0
        self.prop_plane_crtc_h = 0
        self.prop_crtc_active = 0
        self.prop_crtc_mode_id = 0
        self.prop_conn_crtc_id = 0
        self.mode_blob_id = 0
        self.atomic_flips = 0

    def __init__(out self, *, deinit move: Self):
        self.drm_fd = move.drm_fd
        self.tty_fd = move.tty_fd
        self.card_path = move.card_path^
        self.connector_id = move.connector_id
        self.encoder_id = move.encoder_id
        self.crtc_id = move.crtc_id
        self.mode = move.mode^
        self.width = move.width
        self.height = move.height
        self.logical_width = move.logical_width
        self.logical_height = move.logical_height
        self.close_requested = move.close_requested
        self.focused = move.focused
        self.fullscreen = move.fullscreen
        self.pointer_locked = move.pointer_locked
        self.cursor_visible = move.cursor_visible
        self.handles = move.handles^
        self.fb_ids = move.fb_ids^
        self.maps = move.maps^
        self.pitch = move.pitch
        self.buffer_size = move.buffer_size
        self.front = move.front
        self.flip_pending = move.flip_pending
        self.flips = move.flips
        self.last_flip_at = move.last_flip_at
        self.uncapped = move.uncapped
        self.x_map = move.x_map^
        self.x_map_source = move.x_map_source
        self.x_map_target = move.x_map_target
        self.keyboard_from_tty = move.keyboard_from_tty
        self.decoder = move.decoder^
        self.input_fds = move.input_fds^
        self.input_is_keyboard = move.input_is_keyboard^
        self.logind = move.logind^
        self.using_logind = move.using_logind
        self.drm_via_logind = move.drm_via_logind
        self.drm_major = move.drm_major
        self.drm_minor = move.drm_minor
        self.session_paused = move.session_paused
        self.vt_switch_count = move.vt_switch_count
        self.input_majors = move.input_majors^
        self.input_minors = move.input_minors^
        self.evdev_majors = move.evdev_majors^
        self.evdev_minors = move.evdev_minors^
        self.evdev_paused = move.evdev_paused
        self.lifecycle_queue = move.lifecycle_queue^
        self.input_note = move.input_note^
        self.cursor_x = move.cursor_x
        self.cursor_y = move.cursor_y
        self.pending_rel_x = move.pending_rel_x
        self.pending_rel_y = move.pending_rel_y
        self.pending_moved = move.pending_moved
        self.pointer_rebased = move.pointer_rebased
        self.pending_wheel = move.pending_wheel
        self.pending_keys = move.pending_keys^
        self.pending_key_down = move.pending_key_down^
        self.pending_buttons = move.pending_buttons^
        self.pending_button_down = move.pending_button_down^
        self.ctrl_down = move.ctrl_down
        self.for_vulkan = move.for_vulkan
        self.last_error = move.last_error^
        self.clipboard_text = move.clipboard_text^
        self.evdev = move.evdev^
        self.edid_bytes = move.edid_bytes^
        self.colorspace_prop_id = move.colorspace_prop_id
        self.hdr_metadata_prop_id = move.hdr_metadata_prop_id
        self.hdr_metadata_blob_id = move.hdr_metadata_blob_id
        self.vrr_capable = move.vrr_capable
        self.atomic_enabled = move.atomic_enabled
        self.vrr_enabled = move.vrr_enabled
        self.vrr_prop_id = move.vrr_prop_id
        self.hw_cursor_handle = move.hw_cursor_handle
        self.hw_cursor_map = move.hw_cursor_map
        self.hw_cursor_size = move.hw_cursor_size
        self.hw_cursor_pitch = move.hw_cursor_pitch
        self.hw_cursor_w = move.hw_cursor_w
        self.hw_cursor_h = move.hw_cursor_h
        self.hw_cursor_active = move.hw_cursor_active
        self.hw_cursor_shown = move.hw_cursor_shown
        self.hw_cursor_last_x = move.hw_cursor_last_x
        self.hw_cursor_last_y = move.hw_cursor_last_y
        self.vt_process_active = move.vt_process_active
        self.crtc_index = move.crtc_index
        self.primary_plane_id = move.primary_plane_id
        self.cursor_plane_id = move.cursor_plane_id
        self.prop_plane_fb_id = move.prop_plane_fb_id
        self.prop_plane_crtc_id = move.prop_plane_crtc_id
        self.prop_plane_src_x = move.prop_plane_src_x
        self.prop_plane_src_y = move.prop_plane_src_y
        self.prop_plane_src_w = move.prop_plane_src_w
        self.prop_plane_src_h = move.prop_plane_src_h
        self.prop_plane_crtc_x = move.prop_plane_crtc_x
        self.prop_plane_crtc_y = move.prop_plane_crtc_y
        self.prop_plane_crtc_w = move.prop_plane_crtc_w
        self.prop_plane_crtc_h = move.prop_plane_crtc_h
        self.prop_crtc_active = move.prop_crtc_active
        self.prop_crtc_mode_id = move.prop_crtc_mode_id
        self.prop_conn_crtc_id = move.prop_conn_crtc_id
        self.mode_blob_id = move.mode_blob_id
        self.atomic_flips = move.atomic_flips

    def __deinit__(deinit self):
        self.close()

    def active(self) -> Bool:
        return self.drm_fd >= 0 and (self.for_vulkan or len(self.fb_ids) == 2)

    def backend_name(self) -> String:
        if not self.active():
            return "Headless"
        return "KMS-Vulkan" if self.for_vulkan and len(self.fb_ids) == 0 else "KMS"

    def refresh_mhz(self) -> Int:
        """The mode's refresh rate in millihertz, as Vulkan display modes count it."""
        return Int(self.mode.refresh_hz() * 1000.0 + 0.5)

    def start_cpu_present(mut self) -> Bool:
        """Leave GPU mode: make the CPU buffers and light the screen with them, for when
        Vulkan could not take the display. Refuses to modeset while `session_paused` is True."""
        if self.drm_fd < 0 or self.session_paused:
            return False
        if len(self.fb_ids) == 2:
            self.for_vulkan = False
            return True
        if not self.create_buffers() or not self.set_crtc(0):
            self.destroy_buffers()
            return False
        self.front = 0
        self.last_flip_at = get_time()
        self.for_vulkan = False
        return True

    def attach_vulkan(mut self, mut vk: VulkanGpu, width: Int, height: Int, prefer_hdr10: Bool = False) -> SwapchainHandle:
        """Hand the screen to a Vulkan swapchain of width x height, the renderer's output
        size: Vulkan sets a display mode of exactly that size (the monitor or TV scales it)
        at the current refresh when the size is the current mode's, else the one closest to
        60 Hz. The CPU buffers go once it has the screen, and present() becomes a no-op.
        Without such a mode, or when Vulkan cannot take the display, the handle is empty
        and the CPU path carries on. Close the swapchain (`vk.close_swapchain()`) before
        close(): Vulkan gives the display back through our DRM fd."""
        if self.drm_fd < 0 or width <= 0 or height <= 0:
            return SwapchainHandle()
        self.wait_flip(100)
        var want_mhz = self.refresh_mhz() if width == self.width and height == self.height else 60000
        var sc = vk.attach_surface(
            width=width,
            height=height,
            prefer_mailbox=False,
            prefer_hdr10=prefer_hdr10,
            drm_fd=self.drm_fd,
            drm_connector=self.connector_id,
            drm_refresh_mhz=want_mhz,
            drm_exact_size=True,
        )
        if sc.swapchain == 0 or sc.width != width or sc.height != height:
            var why = vk.error
            vk.close_swapchain()
            vk.release_display()
            self.last_error = "Vulkan could not take the display: " + why
            # Light the screen again with our buffers, in case Vulkan touched the CRTC.
            if len(self.fb_ids) == 2:
                _ = self.set_crtc(self.front)
            elif self.for_vulkan:
                _ = self.start_cpu_present()
            return SwapchainHandle()
        self.destroy_buffers()
        self.for_vulkan = True
        self.flip_pending = False
        self.resize_pointer_space(sc.width, sc.height)
        if not self.atomic_enabled:
            _ = self.enable_atomic_modeset()
        if self.vrr_capable and not self.vrr_enabled and not env_flag("FLINT_KMS_NO_VRR"):
            _ = self.set_vrr_enabled(True)
        if self.hw_cursor_handle == 0:
            _ = self.create_hw_cursor()
        self.sync_hardware_cursor()
        return sc^

    def detach_vulkan(mut self, mut vk: VulkanGpu) -> Bool:
        """Take the screen back from a swapchain made by attach_vulkan: close it, let Vulkan
        release the display, and present CPU frames again at this window's KMS mode (for a
        game switching to a CPU-drawn view). While `session_paused` is True (VT switched away),
        defers `start_cpu_present()` until DRM master resumes."""
        vk.close_swapchain()
        vk.release_display()
        if self.session_paused:
            self.for_vulkan = False
            self.flip_pending = False
            self.resize_pointer_space(self.mode.hdisplay, self.mode.vdisplay)
            return False
        if self.drm_fd < 0:
            return False
        if len(self.fb_ids) == 2:
            return True
        self.resize_pointer_space(self.mode.hdisplay, self.mode.vdisplay)
        self.for_vulkan = True  # start_cpu_present: make the buffers and set our mode
        return self.start_cpu_present()

    def resize_pointer_space(mut self, width: Int, height: Int):
        """The framebuffer becomes `width x height`: the pointer keeps its place on screen."""
        self.cursor_x = kms_pointer_rescale(self.cursor_x, self.width, width)
        self.cursor_y = kms_pointer_rescale(self.cursor_y, self.height, height)
        self.width = width
        self.height = height
        self.pointer_rebased = True

    def apply_relative_motion(mut self, dx: Float32, dy: Float32):
        """Relative evdev motion: accumulated for a locked pointer's delta, and moves the
        framebuffer-pixel cursor (clamped to the framebuffer) for an unlocked one."""
        self.pending_rel_x += dx
        self.pending_rel_y += dy
        self.cursor_x = kms_pointer_axis(self.cursor_x, dx, self.width)
        self.cursor_y = kms_pointer_axis(self.cursor_y, dy, self.height)
        self.pending_moved = True

    def set_title(mut self, title: String):
        """No window title on a bare display."""
        pass

    # -- device discovery ---------------------------------------------------

    def card_candidates(self) -> List[String]:
        var explicit = env_value("FLINT_KMS_DEVICE")
        var out = List[String]()
        if explicit.byte_length() > 0:
            out.append(explicit)
            return out^
        var names = list_directory("/dev/dri")
        var numbers = List[Int]()
        for name in names:
            if name.byte_length() > 4 and name.startswith("card"):
                var number = 0
                var ok = True
                for index in range(4, name.byte_length()):
                    var byte = Int(name.as_bytes()[index])
                    if byte < 48 or byte > 57:
                        ok = False
                        break
                    number = number * 10 + byte - 48
                if ok:
                    numbers.append(number)
        for i in range(1, len(numbers)):
            var j = i
            while j > 0 and numbers[j - 1] > numbers[j]:
                var t = numbers[j]
                numbers[j] = numbers[j - 1]
                numbers[j - 1] = t
                j -= 1
        for number in numbers:
            out.append("/dev/dri/card" + String(number))
        return out^

    def get_resources(self, fd: Int, mut crtcs: List[Int], mut connectors: List[Int]) -> Bool:
        var res = List[UInt8](length=DRM_CARD_RES_BYTES, fill=0)
        if not drm_ioctl(fd, drm_ioctl_get_resources(), res):
            return False
        var count_crtcs = kget32(res, 36)
        var count_connectors = kget32(res, 40)
        var count_encoders = kget32(res, 44)
        if count_crtcs == 0 or count_connectors == 0:
            return False
        var crtc_buf = List[UInt8](length=count_crtcs * 4, fill=0)
        var conn_buf = List[UInt8](length=count_connectors * 4, fill=0)
        var enc_buf = List[UInt8](length=max(1, count_encoders) * 4, fill=0)
        var fb_buf = List[UInt8](length=max(1, kget32(res, 32)) * 4, fill=0)
        res = List[UInt8](length=DRM_CARD_RES_BYTES, fill=0)
        kput64(res, 0, Int(fb_buf.unsafe_ptr()))
        kput64(res, 8, Int(crtc_buf.unsafe_ptr()))
        kput64(res, 16, Int(conn_buf.unsafe_ptr()))
        kput64(res, 24, Int(enc_buf.unsafe_ptr()))
        kput32(res, 32, len(fb_buf) // 4)
        kput32(res, 36, count_crtcs)
        kput32(res, 40, count_connectors)
        kput32(res, 44, len(enc_buf) // 4)
        var ok = drm_ioctl(fd, drm_ioctl_get_resources(), res)
        if ok:
            for index in range(min(count_crtcs, kget32(res, 36))):
                crtcs.append(kget32(crtc_buf, index * 4))
            for index in range(min(count_connectors, kget32(res, 40))):
                connectors.append(kget32(conn_buf, index * 4))
        _ = fb_buf^
        _ = crtc_buf^
        _ = conn_buf^
        _ = enc_buf^
        return ok

    def probe_connector(self, fd: Int, connector: Int, mut modes: List[KmsMode], mut encoders: List[Int]) -> Tuple[Int, Int]:
        """Modes and encoders of a connector. Returns (connection, current encoder id)."""
        var buf = List[UInt8](length=DRM_CONNECTOR_BYTES, fill=0)
        kput32(buf, 48, connector)
        if not drm_ioctl(fd, drm_ioctl_get_connector(), buf):
            return (0, 0)
        # The counts can change between the two calls (hotplug); retry a few times.
        for _ in range(4):
            var count_modes = kget32(buf, 32)
            var count_props = kget32(buf, 36)
            var count_encoders = kget32(buf, 40)
            var mode_buf = List[UInt8](length=max(1, count_modes) * DRM_MODEINFO_BYTES, fill=0)
            var enc_buf = List[UInt8](length=max(1, count_encoders) * 4, fill=0)
            var prop_buf = List[UInt8](length=max(1, count_props) * 4, fill=0)
            var value_buf = List[UInt8](length=max(1, count_props) * 8, fill=0)
            var call = List[UInt8](length=DRM_CONNECTOR_BYTES, fill=0)
            kput64(call, 0, Int(enc_buf.unsafe_ptr()))
            kput64(call, 8, Int(mode_buf.unsafe_ptr()))
            kput64(call, 16, Int(prop_buf.unsafe_ptr()))
            kput64(call, 24, Int(value_buf.unsafe_ptr()))
            kput32(call, 32, count_modes)
            kput32(call, 36, count_props)
            kput32(call, 40, count_encoders)
            kput32(call, 48, connector)
            var ok = drm_ioctl(fd, drm_ioctl_get_connector(), call)
            _ = prop_buf^
            _ = value_buf^
            if not ok:
                return (0, 0)
            if kget32(call, 32) > count_modes or kget32(call, 40) > count_encoders:
                buf = call^
                continue
            modes.clear()
            encoders.clear()
            for index in range(kget32(call, 32)):
                modes.append(parse_mode(mode_buf, index * DRM_MODEINFO_BYTES))
            for index in range(kget32(call, 40)):
                encoders.append(kget32(enc_buf, index * 4))
            _ = mode_buf^
            _ = enc_buf^
            return (kget32(call, 60), kget32(call, 44))
        return (0, 0)

    def encoder_info(self, fd: Int, encoder: Int) -> Tuple[Int, Int]:
        """(current crtc id, possible_crtcs mask) of an encoder, or (-1, 0)."""
        var buf = List[UInt8](length=DRM_ENCODER_BYTES, fill=0)
        kput32(buf, 0, encoder)
        if not drm_ioctl(fd, drm_ioctl_get_encoder(), buf):
            return (-1, 0)
        return (kget32(buf, 8), kget32(buf, 12))

    def _read_prop_name(self, fd: Int, prop_id: Int) -> String:
        """Queries a DRM property name via `DRM_IOCTL_MODE_GETPROPERTY`."""
        var prop = List[UInt8](length=DRM_GET_PROP_BYTES, fill=0)
        kput32(prop, 16, prop_id)
        if not drm_ioctl(fd, drm_ioctl_get_property(), prop):
            return ""
        var chars = List[UInt8]()
        for i in range(32):
            var b = prop[24 + i]
            if b == 0:
                break
            chars.append(b)
        return String(unsafe_from_utf8=chars)

    def _read_prop_blob(self, fd: Int, blob_id: Int) -> List[UInt8]:
        """Reads a DRM property blob (e.g. connector `EDID`) via `DRM_IOCTL_MODE_GETPROPBLOB`."""
        if blob_id <= 0:
            return List[UInt8]()
        var req = List[UInt8](length=DRM_GET_BLOB_BYTES, fill=0)
        kput32(req, 0, blob_id)
        if not drm_ioctl(fd, drm_ioctl_get_prop_blob(), req):
            return List[UInt8]()
        var length = kget32(req, 4)
        if length <= 0 or length > 65536:
            return List[UInt8]()
        var data = List[UInt8](length=length, fill=0)
        kput32(req, 0, blob_id)
        kput32(req, 4, length)
        kput64(req, 8, Int(data.unsafe_ptr()))
        if not drm_ioctl(fd, drm_ioctl_get_prop_blob(), req):
            return List[UInt8]()
        return data^

    def read_connector_edid_and_hdr_props(mut self, fd: Int, connector: Int) -> Bool:
        """Reads connector properties via `DRM_IOCTL_MODE_GETCONNECTOR` + `GETPROPERTY` + `GETPROPBLOB`,
        populating `self.edid_bytes`, `self.colorspace_prop_id`, `self.hdr_metadata_prop_id`, and `self.vrr_capable`."""
        self.edid_bytes.clear()
        self.colorspace_prop_id = 0
        self.hdr_metadata_prop_id = 0
        self.vrr_capable = False
        if fd < 0 or connector <= 0:
            return False
        var buf = List[UInt8](length=DRM_CONNECTOR_BYTES, fill=0)
        kput32(buf, 48, connector)
        if not drm_ioctl(fd, drm_ioctl_get_connector(), buf):
            return False
        var count_props = kget32(buf, 36)
        if count_props <= 0 or count_props > 256:
            return False
        var prop_buf = List[UInt8](length=count_props * 4, fill=0)
        var value_buf = List[UInt8](length=count_props * 8, fill=0)
        var call = List[UInt8](length=DRM_CONNECTOR_BYTES, fill=0)
        kput64(call, 16, Int(prop_buf.unsafe_ptr()))
        kput64(call, 24, Int(value_buf.unsafe_ptr()))
        kput32(call, 36, count_props)
        kput32(call, 48, connector)
        if not drm_ioctl(fd, drm_ioctl_get_connector(), call):
            _ = prop_buf^
            _ = value_buf^
            return False
        var n_props = min(count_props, kget32(call, 36))
        for i in range(n_props):
            var pid = kget32(prop_buf, i * 4)
            var pval = kget64(value_buf, i * 8)
            var pname = self._read_prop_name(fd, pid)
            if pname == "EDID" and pval > 0:
                self.edid_bytes = self._read_prop_blob(fd, pval)
            elif pname == "Colorspace":
                self.colorspace_prop_id = pid
            elif pname == "HDR_OUTPUT_METADATA":
                self.hdr_metadata_prop_id = pid
            elif pname == "vrr_capable":
                self.vrr_capable = pval != 0
        _ = prop_buf^
        _ = value_buf^
        return len(self.edid_bytes) >= 128

    def set_hdr_output_metadata(
        mut self,
        eotf: UInt8 = DRM_EOTF_SMPTE_ST2084,
        max_luminance_nits: Float32 = 1000.0,
        min_luminance_nits: Float32 = 0.005,
        max_cll_nits: Float32 = 1000.0,
        max_fall_nits: Float32 = 400.0,
        colorspace_value: Int = DRM_COLORSPACE_BT2020_RGB,
    ) -> Bool:
        """Uploads a DRM `HDR_OUTPUT_METADATA` property blob and sets `Colorspace` + `HDR_OUTPUT_METADATA` on the connector."""
        if self.drm_fd < 0 or self.connector_id <= 0 or self.hdr_metadata_prop_id <= 0:
            return False
        var payload = pack_drm_hdr_output_metadata(
            eotf=eotf,
            max_luminance_nits=max_luminance_nits,
            min_luminance_nits=min_luminance_nits,
            max_cll_nits=max_cll_nits,
            max_fall_nits=max_fall_nits,
            bt2020_primaries=(colorspace_value == DRM_COLORSPACE_BT2020_RGB),
        )
        var create = List[UInt8](length=DRM_CREATE_BLOB_BYTES, fill=0)
        kput64(create, 0, Int(payload.unsafe_ptr()))
        kput32(create, 8, len(payload))
        var created = drm_ioctl(self.drm_fd, drm_ioctl_create_prop_blob(), create)
        _ = payload^
        if not created:
            return False
        var new_blob = kget32(create, 12)
        if new_blob <= 0:
            return False
        if self.colorspace_prop_id > 0:
            var set_cs = List[UInt8](length=DRM_SET_PROP_BYTES, fill=0)
            kput64(set_cs, 0, colorspace_value)
            kput32(set_cs, 8, self.colorspace_prop_id)
            kput32(set_cs, 12, self.connector_id)
            _ = drm_ioctl(self.drm_fd, drm_ioctl_set_connector_property(), set_cs)
        var set_hdr = List[UInt8](length=DRM_SET_PROP_BYTES, fill=0)
        kput64(set_hdr, 0, new_blob)
        kput32(set_hdr, 8, self.hdr_metadata_prop_id)
        kput32(set_hdr, 12, self.connector_id)
        var ok = drm_ioctl(self.drm_fd, drm_ioctl_set_connector_property(), set_hdr)
        if ok:
            if self.hdr_metadata_blob_id > 0:
                var old_blob = List[UInt8](length=DRM_DESTROY_BLOB_BYTES, fill=0)
                kput32(old_blob, 0, self.hdr_metadata_blob_id)
                _ = drm_ioctl(self.drm_fd, drm_ioctl_destroy_prop_blob(), old_blob)
            self.hdr_metadata_blob_id = new_blob
            return True
        var drop_blob = List[UInt8](length=DRM_DESTROY_BLOB_BYTES, fill=0)
        kput32(drop_blob, 0, new_blob)
        _ = drm_ioctl(self.drm_fd, drm_ioctl_destroy_prop_blob(), drop_blob)
        return False

    def enable_atomic_modeset(mut self) -> Bool:
        """Enables DRM universal planes + atomic modesetting client capabilities on `self.drm_fd`
        and discovers primary/cursor planes and atomic property IDs."""
        if self.drm_fd < 0 or self.session_paused:
            return False
        var planes = pack_drm_set_client_cap(DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1)
        _ = drm_ioctl(self.drm_fd, drm_ioctl_set_client_cap(), planes)
        var atomic = pack_drm_set_client_cap(DRM_CLIENT_CAP_ATOMIC, 1)
        var ok = drm_ioctl(self.drm_fd, drm_ioctl_set_client_cap(), atomic)
        self.atomic_enabled = ok
        if ok:
            _ = self.discover_atomic_planes()
        return ok

    def has_atomic_primary_plane(self) -> Bool:
        return (
            self.primary_plane_id > 0
            and self.prop_plane_fb_id > 0
            and self.prop_plane_crtc_id > 0
            and self.prop_plane_src_x > 0
            and self.prop_plane_src_y > 0
            and self.prop_plane_src_w > 0
            and self.prop_plane_src_h > 0
            and self.prop_plane_crtc_x > 0
            and self.prop_plane_crtc_y > 0
            and self.prop_plane_crtc_w > 0
            and self.prop_plane_crtc_h > 0
        )

    def discover_atomic_planes(mut self) -> Bool:
        """Discovers primary & cursor planes via `DRM_IOCTL_MODE_GETPLANERESOURCES` / `GETPLANE`
        and resolves plane (`FB_ID`, `CRTC_ID`, `SRC_*`, `CRTC_*`), CRTC (`ACTIVE`, `MODE_ID`,
        `VRR_ENABLED`), and connector (`CRTC_ID`) atomic property IDs."""
        self.primary_plane_id = 0
        self.cursor_plane_id = 0
        self.prop_plane_fb_id = 0
        self.prop_plane_crtc_id = 0
        self.prop_plane_src_x = 0
        self.prop_plane_src_y = 0
        self.prop_plane_src_w = 0
        self.prop_plane_src_h = 0
        self.prop_plane_crtc_x = 0
        self.prop_plane_crtc_y = 0
        self.prop_plane_crtc_w = 0
        self.prop_plane_crtc_h = 0
        self.prop_crtc_active = 0
        self.prop_crtc_mode_id = 0
        self.prop_conn_crtc_id = 0
        if self.drm_fd < 0 or self.crtc_id <= 0:
            return False

        # 1. Discover CRTC properties (`ACTIVE`, `MODE_ID`, `VRR_ENABLED`)
        var crtc_probe = List[UInt8](length=DRM_OBJ_GETPROPS_BYTES, fill=0)
        kput32(crtc_probe, 20, self.crtc_id)
        kput32(crtc_probe, 24, DRM_MODE_OBJECT_CRTC)
        if drm_ioctl(self.drm_fd, drm_ioctl_obj_get_properties(), crtc_probe):
            var cnt = kget32(crtc_probe, 16)
            if cnt > 0 and cnt <= 256:
                var props = List[UInt8](length=cnt * 4, fill=0)
                var vals = List[UInt8](length=cnt * 8, fill=0)
                var req = List[UInt8](length=DRM_OBJ_GETPROPS_BYTES, fill=0)
                kput64(req, 0, Int(props.unsafe_ptr()))
                kput64(req, 8, Int(vals.unsafe_ptr()))
                kput32(req, 16, cnt)
                kput32(req, 20, self.crtc_id)
                kput32(req, 24, DRM_MODE_OBJECT_CRTC)
                if drm_ioctl(self.drm_fd, drm_ioctl_obj_get_properties(), req):
                    var n = min(cnt, kget32(req, 16))
                    for i in range(n):
                        var pid = kget32(props, i * 4)
                        var pname = self._read_prop_name(self.drm_fd, pid)
                        if pname == "ACTIVE":
                            self.prop_crtc_active = pid
                        elif pname == "MODE_ID":
                            self.prop_crtc_mode_id = pid
                        elif pname == "VRR_ENABLED":
                            self.vrr_prop_id = pid
                            self.vrr_enabled = kget64(vals, i * 8) != 0
                _ = props^
                _ = vals^

        # 2. Discover Connector `CRTC_ID` property
        if self.connector_id > 0:
            var conn_probe = List[UInt8](length=DRM_OBJ_GETPROPS_BYTES, fill=0)
            kput32(conn_probe, 20, self.connector_id)
            kput32(conn_probe, 24, DRM_MODE_OBJECT_CONNECTOR)
            if drm_ioctl(self.drm_fd, drm_ioctl_obj_get_properties(), conn_probe):
                var cnt = kget32(conn_probe, 16)
                if cnt > 0 and cnt <= 256:
                    var props = List[UInt8](length=cnt * 4, fill=0)
                    var vals = List[UInt8](length=cnt * 8, fill=0)
                    var req = List[UInt8](length=DRM_OBJ_GETPROPS_BYTES, fill=0)
                    kput64(req, 0, Int(props.unsafe_ptr()))
                    kput64(req, 8, Int(vals.unsafe_ptr()))
                    kput32(req, 16, cnt)
                    kput32(req, 20, self.connector_id)
                    kput32(req, 24, DRM_MODE_OBJECT_CONNECTOR)
                    if drm_ioctl(self.drm_fd, drm_ioctl_obj_get_properties(), req):
                        var n = min(cnt, kget32(req, 16))
                        for i in range(n):
                            var pid = kget32(props, i * 4)
                            if self._read_prop_name(self.drm_fd, pid) == "CRTC_ID":
                                self.prop_conn_crtc_id = pid
                                break
                    _ = props^
                    _ = vals^

        # 3. Enumerate planes via `DRM_IOCTL_MODE_GETPLANERESOURCES`
        var pres = pack_drm_get_plane_res(0, 0)
        if not drm_ioctl(self.drm_fd, drm_ioctl_get_plane_resources(), pres):
            return False
        var n_planes = kget32(pres, 8)
        if n_planes <= 0 or n_planes > 256:
            return False
        var plane_ids_buf = List[UInt8](length=n_planes * 4, fill=0)
        var pres2 = pack_drm_get_plane_res(Int(plane_ids_buf.unsafe_ptr()), n_planes)
        if not drm_ioctl(self.drm_fd, drm_ioctl_get_plane_resources(), pres2):
            _ = plane_ids_buf^
            return False
        var actual_planes = min(n_planes, kget32(pres2, 8))
        var crtc_mask = (1 << self.crtc_index) if (self.crtc_index >= 0 and self.crtc_index < 32) else 0

        for idx in range(actual_planes):
            var plane_id = kget32(plane_ids_buf, idx * 4)
            if plane_id <= 0:
                continue
            var pinfo = pack_drm_get_plane(plane_id)
            if not drm_ioctl(self.drm_fd, drm_ioctl_get_plane(), pinfo):
                continue
            var possible_crtcs = kget32(pinfo, 12)
            if crtc_mask != 0 and (possible_crtcs & crtc_mask) == 0:
                continue

            var pprobe = List[UInt8](length=DRM_OBJ_GETPROPS_BYTES, fill=0)
            kput32(pprobe, 20, plane_id)
            kput32(pprobe, 24, DRM_MODE_OBJECT_PLANE)
            if not drm_ioctl(self.drm_fd, drm_ioctl_obj_get_properties(), pprobe):
                continue
            var pcnt = kget32(pprobe, 16)
            if pcnt <= 0 or pcnt > 256:
                continue
            var pprops = List[UInt8](length=pcnt * 4, fill=0)
            var pvals = List[UInt8](length=pcnt * 8, fill=0)
            var preq = List[UInt8](length=DRM_OBJ_GETPROPS_BYTES, fill=0)
            kput64(preq, 0, Int(pprops.unsafe_ptr()))
            kput64(preq, 8, Int(pvals.unsafe_ptr()))
            kput32(preq, 16, pcnt)
            kput32(preq, 20, plane_id)
            kput32(preq, 24, DRM_MODE_OBJECT_PLANE)
            if drm_ioctl(self.drm_fd, drm_ioctl_obj_get_properties(), preq):
                var pn = min(pcnt, kget32(preq, 16))
                var ptype = -1
                var p_fb = 0
                var p_crtc = 0
                var p_sx = 0
                var p_sy = 0
                var p_sw = 0
                var p_sh = 0
                var p_cx = 0
                var p_cy = 0
                var p_cw = 0
                var p_ch = 0
                for j in range(pn):
                    var pid = kget32(pprops, j * 4)
                    var pval = kget64(pvals, j * 8)
                    var pname = self._read_prop_name(self.drm_fd, pid)
                    if pname == "type":
                        ptype = pval
                    elif pname == "FB_ID":
                        p_fb = pid
                    elif pname == "CRTC_ID":
                        p_crtc = pid
                    elif pname == "SRC_X":
                        p_sx = pid
                    elif pname == "SRC_Y":
                        p_sy = pid
                    elif pname == "SRC_W":
                        p_sw = pid
                    elif pname == "SRC_H":
                        p_sh = pid
                    elif pname == "CRTC_X":
                        p_cx = pid
                    elif pname == "CRTC_Y":
                        p_cy = pid
                    elif pname == "CRTC_W":
                        p_cw = pid
                    elif pname == "CRTC_H":
                        p_ch = pid
                if ptype == DRM_PLANE_TYPE_PRIMARY and self.primary_plane_id == 0:
                    self.primary_plane_id = plane_id
                    self.prop_plane_fb_id = p_fb
                    self.prop_plane_crtc_id = p_crtc
                    self.prop_plane_src_x = p_sx
                    self.prop_plane_src_y = p_sy
                    self.prop_plane_src_w = p_sw
                    self.prop_plane_src_h = p_sh
                    self.prop_plane_crtc_x = p_cx
                    self.prop_plane_crtc_y = p_cy
                    self.prop_plane_crtc_w = p_cw
                    self.prop_plane_crtc_h = p_ch
                elif ptype == DRM_PLANE_TYPE_CURSOR and self.cursor_plane_id == 0:
                    self.cursor_plane_id = plane_id
            _ = pprops^
            _ = pvals^
        _ = plane_ids_buf^
        return self.has_atomic_primary_plane()

    def _ensure_mode_blob(mut self) -> Int:
        if self.mode_blob_id > 0:
            return self.mode_blob_id
        if self.drm_fd < 0 or len(self.mode.raw) != DRM_MODEINFO_BYTES:
            return 0
        var create = List[UInt8](length=DRM_CREATE_BLOB_BYTES, fill=0)
        kput64(create, 0, Int(self.mode.raw.unsafe_ptr()))
        kput32(create, 8, DRM_MODEINFO_BYTES)
        if not drm_ioctl(self.drm_fd, drm_ioctl_create_prop_blob(), create):
            return 0
        self.mode_blob_id = kget32(create, 12)
        return self.mode_blob_id

    def atomic_commit_fb(
        mut self,
        fb_id: Int,
        allow_modeset: Bool = False,
        request_flip_event: Bool = True,
        user_data: Int = 0,
    ) -> Bool:
        """Executes a `DRM_IOCTL_MODE_ATOMIC` commit binding `fb_id` to `self.primary_plane_id`
        (`FB_ID`, `CRTC_ID`, `SRC_*`, `CRTC_*`) with `DRM_MODE_ATOMIC_NONBLOCK | DRM_MODE_PAGE_FLIP_EVENT`
        (or `DRM_MODE_ATOMIC_ALLOW_MODESET` during initial modeset)."""
        if self.drm_fd < 0 or self.session_paused or fb_id <= 0 or not self.has_atomic_primary_plane():
            return False
        var objs = List[UInt32](capacity=3)
        var counts = List[UInt32](capacity=3)
        var props = List[UInt32](capacity=14)
        var vals = List[UInt64](capacity=14)
        var flags: Int
        if allow_modeset:
            flags = DRM_MODE_ATOMIC_ALLOW_MODESET
            if self.prop_conn_crtc_id > 0 and self.connector_id > 0:
                objs.append(UInt32(self.connector_id))
                counts.append(UInt32(1))
                props.append(UInt32(self.prop_conn_crtc_id))
                vals.append(UInt64(self.crtc_id))
            var mblob = self._ensure_mode_blob()
            if self.prop_crtc_active > 0 and self.prop_crtc_mode_id > 0 and mblob > 0:
                objs.append(UInt32(self.crtc_id))
                counts.append(UInt32(2))
                props.append(UInt32(self.prop_crtc_active))
                vals.append(UInt64(1))
                props.append(UInt32(self.prop_crtc_mode_id))
                vals.append(UInt64(mblob))
        else:
            flags = DRM_MODE_ATOMIC_NONBLOCK
            if request_flip_event:
                flags |= DRM_MODE_PAGE_FLIP_EVENT

        objs.append(UInt32(self.primary_plane_id))
        counts.append(UInt32(10))
        props.append(UInt32(self.prop_plane_fb_id));   vals.append(UInt64(fb_id))
        props.append(UInt32(self.prop_plane_crtc_id)); vals.append(UInt64(self.crtc_id))
        props.append(UInt32(self.prop_plane_src_x));   vals.append(UInt64(0))
        props.append(UInt32(self.prop_plane_src_y));   vals.append(UInt64(0))
        props.append(UInt32(self.prop_plane_src_w));   vals.append(UInt64(self.width) << UInt64(16))
        props.append(UInt32(self.prop_plane_src_h));   vals.append(UInt64(self.height) << UInt64(16))
        props.append(UInt32(self.prop_plane_crtc_x));  vals.append(UInt64(0))
        props.append(UInt32(self.prop_plane_crtc_y));  vals.append(UInt64(0))
        props.append(UInt32(self.prop_plane_crtc_w));  vals.append(UInt64(self.width))
        props.append(UInt32(self.prop_plane_crtc_h));  vals.append(UInt64(self.height))

        var req = pack_drm_atomic_req(
            flags,
            len(objs),
            Int(objs.unsafe_ptr()),
            Int(counts.unsafe_ptr()),
            Int(props.unsafe_ptr()),
            Int(vals.unsafe_ptr()),
            user_data,
        )
        var ok = drm_ioctl(self.drm_fd, drm_ioctl_mode_atomic(), req)
        _ = objs^
        _ = counts^
        _ = props^
        _ = vals^
        if ok:
            self.atomic_flips += 1
        return ok

    def query_crtc_vrr_prop(mut self) -> Int:
        """Discovers the CRTC `VRR_ENABLED` property ID via `DRM_IOCTL_MODE_OBJ_GETPROPERTIES`."""
        if self.drm_fd < 0 or self.crtc_id <= 0:
            return self.vrr_prop_id
        var probe = List[UInt8](length=DRM_OBJ_GETPROPS_BYTES, fill=0)
        kput32(probe, 20, self.crtc_id)
        kput32(probe, 24, DRM_MODE_OBJECT_CRTC)
        if not drm_ioctl(self.drm_fd, drm_ioctl_obj_get_properties(), probe):
            return self.vrr_prop_id
        var count = kget32(probe, 16)
        if count <= 0 or count > 256:
            return self.vrr_prop_id
        var props = List[UInt8](length=count * 4, fill=0)
        var vals = List[UInt8](length=count * 8, fill=0)
        var req = List[UInt8](length=DRM_OBJ_GETPROPS_BYTES, fill=0)
        kput64(req, 0, Int(props.unsafe_ptr()))
        kput64(req, 8, Int(vals.unsafe_ptr()))
        kput32(req, 16, count)
        kput32(req, 20, self.crtc_id)
        kput32(req, 24, DRM_MODE_OBJECT_CRTC)
        if drm_ioctl(self.drm_fd, drm_ioctl_obj_get_properties(), req):
            var n = min(count, kget32(req, 16))
            for i in range(n):
                var pid = kget32(props, i * 4)
                if self._read_prop_name(self.drm_fd, pid) == "VRR_ENABLED":
                    self.vrr_prop_id = pid
                    self.vrr_enabled = kget64(vals, i * 8) != 0
                    break
        _ = props^
        _ = vals^
        return self.vrr_prop_id

    def atomic_commit_property(
        mut self,
        obj_id: Int,
        prop_id: Int,
        value: Int,
        flags: Int = DRM_MODE_ATOMIC_NONBLOCK,
    ) -> Bool:
        """Commits a single DRM atomic property update via `DRM_IOCTL_MODE_ATOMIC` (or falls back to `OBJ_SETPROPERTY`)."""
        if self.drm_fd < 0 or self.session_paused or obj_id <= 0 or prop_id <= 0:
            return False
        if self.atomic_enabled:
            var objs = List[UInt32](length=1, fill=UInt32(obj_id))
            var counts = List[UInt32](length=1, fill=UInt32(1))
            var props = List[UInt32](length=1, fill=UInt32(prop_id))
            var vals = List[UInt64](length=1, fill=UInt64(value))
            var req = pack_drm_atomic_req(
                flags,
                1,
                Int(objs.unsafe_ptr()),
                Int(counts.unsafe_ptr()),
                Int(props.unsafe_ptr()),
                Int(vals.unsafe_ptr()),
            )
            var ok = drm_ioctl(self.drm_fd, drm_ioctl_mode_atomic(), req)
            _ = objs^
            _ = counts^
            _ = props^
            _ = vals^
            return ok
        var legacy = List[UInt8](length=DRM_OBJ_SETPROP_BYTES, fill=0)
        kput64(legacy, 0, value)
        kput32(legacy, 8, prop_id)
        kput32(legacy, 12, obj_id)
        kput32(legacy, 16, DRM_MODE_OBJECT_CRTC)
        return drm_ioctl(self.drm_fd, drm_ioctl_obj_set_property(), legacy)

    def set_vrr_enabled(mut self, enabled: Bool) -> Bool:
        """Toggles Variable Refresh Rate (`VRR_ENABLED`) on the active CRTC via atomic/object property ioctl."""
        if not self.vrr_capable and enabled:
            return False
        if self.drm_fd < 0 or self.session_paused or self.crtc_id <= 0:
            return False
        if self.vrr_prop_id <= 0:
            _ = self.query_crtc_vrr_prop()
        if self.vrr_prop_id <= 0:
            return False
        var ok = self.atomic_commit_property(
            self.crtc_id, self.vrr_prop_id, 1 if enabled else 0, DRM_MODE_ATOMIC_ALLOW_MODESET
        )
        if ok:
            self.vrr_enabled = enabled
        return ok

    def set_hardware_cursor(
        mut self,
        bo_handle: Int,
        width: Int,
        height: Int,
        x: Int,
        y: Int,
        hot_x: Int = 0,
        hot_y: Int = 0,
        move_only: Bool = False,
    ) -> Bool:
        """Sets or moves the DRM hardware cursor plane via `DRM_IOCTL_MODE_CURSOR2` (with hotspot support)."""
        if self.drm_fd < 0 or self.session_paused or self.crtc_id <= 0:
            return False
        var flags = DRM_MODE_CURSOR_MOVE if move_only else (DRM_MODE_CURSOR_BO | DRM_MODE_CURSOR_MOVE)
        var req = pack_drm_mode_cursor2(flags, self.crtc_id, x, y, width, height, bo_handle, hot_x, hot_y)
        var ok = drm_ioctl(self.drm_fd, drm_ioctl_mode_cursor2(), req)
        if ok:
            if not move_only:
                self.hw_cursor_handle = bo_handle
                self.hw_cursor_w = width
                self.hw_cursor_h = height
            self.hw_cursor_active = bo_handle != 0
            self.hw_cursor_shown = bo_handle != 0
            if bo_handle != 0:
                self.hw_cursor_last_x = x
                self.hw_cursor_last_y = y
        return ok

    def create_hw_cursor(mut self) -> Bool:
        """Allocates a 64x64 ARGB8888 dumb BO, rasterizes an arrow pointer, and binds it via `set_hardware_cursor`."""
        if self.drm_fd < 0 or self.session_paused or self.crtc_id <= 0:
            return False
        if self.hw_cursor_handle != 0:
            return True
        var create = List[UInt8](length=DRM_CREATE_DUMB_BYTES, fill=0)
        kput32(create, 0, HW_CURSOR_DIM)
        kput32(create, 4, HW_CURSOR_DIM)
        kput32(create, 8, 32)
        if not drm_ioctl(self.drm_fd, drm_ioctl_create_dumb(), create):
            return False
        var handle = kget32(create, 16)
        var pitch = kget32(create, 20)
        var size = kget64(create, 24)
        var map_req = List[UInt8](length=DRM_MAP_DUMB_BYTES, fill=0)
        kput32(map_req, 0, handle)
        if not drm_ioctl(self.drm_fd, drm_ioctl_map_dumb(), map_req):
            var drop = List[UInt8](length=4, fill=0)
            kput32(drop, 0, handle)
            _ = drm_ioctl(self.drm_fd, drm_ioctl_destroy_dumb(), drop)
            return False
        var addr = external_call["mmap", Int](Int(0), size, Int32(3), Int32(1), Int32(self.drm_fd), kget64(map_req, 8))
        if addr == -1 or addr == 0:
            var drop = List[UInt8](length=4, fill=0)
            kput32(drop, 0, handle)
            _ = drm_ioctl(self.drm_fd, drm_ioctl_destroy_dumb(), drop)
            return False
        _ = external_call["memset", Int](addr, Int32(0), size)
        # Rasterize a crisp 20px premultiplied ARGB8888 arrow with dark outline (hotspot 0, 0).
        var arrow_h = 20
        for dy in range(arrow_h):
            var span = (dy * 2) // 3 + 1
            for dx in range(span):
                if dx >= HW_CURSOR_DIM or dy >= HW_CURSOR_DIM:
                    continue
                var edge = dx == 0 or dx == span - 1 or dy == arrow_h - 1
                var px = UInt32(0xFF101010) if edge else UInt32(0xFFF2F5F8)
                Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=addr + dy * pitch + dx * 4)[unsafe_offset=0] = px
        self.hw_cursor_handle = handle
        self.hw_cursor_map = addr
        self.hw_cursor_size = size
        self.hw_cursor_pitch = pitch
        self.hw_cursor_w = HW_CURSOR_DIM
        self.hw_cursor_h = HW_CURSOR_DIM
        var want_show = not self.pointer_locked and self.cursor_visible
        if want_show:
            var ok = self.set_hardware_cursor(
                handle, HW_CURSOR_DIM, HW_CURSOR_DIM, Int(self.cursor_x), Int(self.cursor_y), 0, 0, False
            )
            if not ok:
                self.destroy_hw_cursor()
                return False
        return True

    def sync_hardware_cursor(mut self):
        """Synchronizes DRM hardware cursor plane visibility and position (works in both CPU KMS and KMS-Vulkan)."""
        if self.drm_fd < 0 or self.session_paused or self.crtc_id <= 0 or self.hw_cursor_handle == 0:
            return
        var want_show = not self.pointer_locked and self.cursor_visible
        if not want_show:
            if self.hw_cursor_shown:
                _ = self.set_hardware_cursor(0, 0, 0, 0, 0, 0, 0, False)
                self.hw_cursor_shown = False
                self.hw_cursor_active = False
            return
        var ix = Int(self.cursor_x)
        var iy = Int(self.cursor_y)
        if not self.hw_cursor_shown:
            _ = self.set_hardware_cursor(
                self.hw_cursor_handle, self.hw_cursor_w, self.hw_cursor_h, ix, iy, 0, 0, False
            )
        elif ix != self.hw_cursor_last_x or iy != self.hw_cursor_last_y:
            _ = self.set_hardware_cursor(
                self.hw_cursor_handle, self.hw_cursor_w, self.hw_cursor_h, ix, iy, 0, 0, True
            )

    def destroy_hw_cursor(mut self):
        """Hides and frees the 64x64 ARGB8888 hardware cursor dumb BO."""
        if self.drm_fd >= 0 and self.crtc_id > 0 and self.hw_cursor_shown:
            _ = self.set_hardware_cursor(0, 0, 0, 0, 0, 0, 0, False)
        if self.hw_cursor_map != 0 and self.hw_cursor_size > 0:
            _ = external_call["munmap", Int32](self.hw_cursor_map, self.hw_cursor_size)
        if self.drm_fd >= 0 and self.hw_cursor_handle != 0:
            var drop = List[UInt8](length=4, fill=0)
            kput32(drop, 0, self.hw_cursor_handle)
            _ = drm_ioctl(self.drm_fd, drm_ioctl_destroy_dumb(), drop)
        self.hw_cursor_handle = 0
        self.hw_cursor_map = 0
        self.hw_cursor_size = 0
        self.hw_cursor_pitch = 0
        self.hw_cursor_w = 0
        self.hw_cursor_h = 0
        self.hw_cursor_active = False
        self.hw_cursor_shown = False
        self.hw_cursor_last_x = -1
        self.hw_cursor_last_y = -1

    def list_connected_outputs(self, fd: Int) -> List[KmsOutputInfo]:
        """Enumerates all connected DRM/KMS connectors that have a valid mode and usable CRTC."""
        var results = List[KmsOutputInfo]()
        if fd < 0:
            return results^
        var crtcs = List[Int]()
        var connectors = List[Int]()
        if not self.get_resources(fd, crtcs, connectors):
            return results^
        var override = env_value("FLINT_KMS_MODE")  # e.g. 1280x720
        for connector in connectors:
            var modes = List[KmsMode]()
            var encoders = List[Int]()
            var state = self.probe_connector(fd, connector, modes, encoders)
            if state[0] != DRM_MODE_CONNECTED or len(modes) == 0:
                continue
            var chosen = pick_mode(modes)
            if override.byte_length() > 0:
                var matched = -1
                for index in range(len(modes)):
                    if String(modes[index].hdisplay) + "x" + String(modes[index].vdisplay) == override:
                        if matched < 0 or modes[index].refresh_hz() > modes[matched].refresh_hz() + 0.5:
                            matched = index
                if matched >= 0:
                    chosen = matched
            var crtc = 0
            var encoder = 0
            if state[1] != 0:
                var info = self.encoder_info(fd, state[1])
                if info[0] > 0:
                    crtc = info[0]
                    encoder = state[1]
            if crtc == 0:
                for candidate in encoders:
                    var info = self.encoder_info(fd, candidate)
                    if info[0] < 0:
                        continue
                    var options = possible_crtc_ids(info[1], crtcs)
                    if len(options) > 0:
                        crtc = info[0] if info[0] > 0 else options[0]
                        encoder = candidate
                        break
            if crtc == 0:
                continue
            var cidx = -1
            for ci in range(len(crtcs)):
                if crtcs[ci] == crtc:
                    cidx = ci
                    break
            var m = modes[chosen].copy()
            results.append(
                KmsOutputInfo(
                    connector,
                    encoder,
                    crtc,
                    cidx,
                    m.hdisplay,
                    m.vdisplay,
                    Float32(m.refresh_hz()),
                    m^,
                )
            )
        return results^

    def list_connected_outputs(self) -> List[KmsOutputInfo]:
        """Enumerates all connected outputs on the currently opened `drm_fd`."""
        return self.list_connected_outputs(self.drm_fd)

    def choose_output(mut self, fd: Int, preferred_index: Int = 0) -> Bool:
        """Selects the `preferred_index`-th connected connector (or `FLINT_KMS_OUTPUT` env override),
        falling back to the first connected display with a usable CRTC."""
        var outputs = self.list_connected_outputs(fd)
        if len(outputs) == 0:
            self.last_error = "no connected display with a usable CRTC"
            return False
        var idx = preferred_index
        if idx == 0:
            var env_idx = env_value("FLINT_KMS_OUTPUT")
            if env_idx.byte_length() > 0:
                var parsed = 0
                var ok = True
                var eb = env_idx.as_bytes()
                for i in range(len(eb)):
                    if eb[i] >= 48 and eb[i] <= 57:
                        parsed = parsed * 10 + Int(eb[i] - 48)
                    else:
                        ok = False
                        break
                if ok:
                    idx = parsed
        if idx < 0 or idx >= len(outputs):
            idx = 0
        self.connector_id = outputs[idx].connector_id
        self.encoder_id = outputs[idx].encoder_id
        self.crtc_id = outputs[idx].crtc_id
        self.crtc_index = outputs[idx].crtc_index
        self.mode = outputs[idx].mode.copy()
        self.width = self.mode.hdisplay
        self.height = self.mode.vdisplay
        _ = self.read_connector_edid_and_hdr_props(fd, self.connector_id)
        return True

    # -- buffers --------------------------------------------------------------

    def create_buffers(mut self) -> Bool:
        for _ in range(2):
            var create = List[UInt8](length=DRM_CREATE_DUMB_BYTES, fill=0)
            kput32(create, 0, self.height)
            kput32(create, 4, self.width)
            kput32(create, 8, 32)
            if not drm_ioctl(self.drm_fd, drm_ioctl_create_dumb(), create):
                self.last_error = "DRM_IOCTL_MODE_CREATE_DUMB failed"
                return False
            var handle = kget32(create, 16)
            self.pitch = kget32(create, 20)
            self.buffer_size = kget64(create, 24)
            self.handles.append(handle)
            var fb = List[UInt8](length=DRM_FB_CMD_BYTES, fill=0)
            kput32(fb, 4, self.width)
            kput32(fb, 8, self.height)
            kput32(fb, 12, self.pitch)
            kput32(fb, 16, 32)
            kput32(fb, 20, 24)
            kput32(fb, 24, handle)
            if not drm_ioctl(self.drm_fd, drm_ioctl_add_fb(), fb):
                self.last_error = "DRM_IOCTL_MODE_ADDFB failed"
                return False
            self.fb_ids.append(kget32(fb, 0))
            var map_req = List[UInt8](length=DRM_MAP_DUMB_BYTES, fill=0)
            kput32(map_req, 0, handle)
            if not drm_ioctl(self.drm_fd, drm_ioctl_map_dumb(), map_req):
                self.last_error = "DRM_IOCTL_MODE_MAP_DUMB failed"
                return False
            var address = external_call["mmap", Int](Int(0), self.buffer_size, Int32(3), Int32(1), Int32(self.drm_fd), kget64(map_req, 8))
            if address == -1 or address == 0:
                self.last_error = "mmap of a dumb buffer failed"
                return False
            self.maps.append(address)
            _ = external_call["memset", Int](address, Int32(0), self.buffer_size)
        return True

    def destroy_buffers(mut self):
        for address in self.maps:
            _ = external_call["munmap", Int32](address, self.buffer_size)
        self.maps.clear()
        if self.drm_fd >= 0:
            for fb in self.fb_ids:
                var buf = List[UInt8](length=4, fill=0)
                kput32(buf, 0, fb)
                _ = drm_ioctl(self.drm_fd, drm_ioctl_rm_fb(), buf)
            for handle in self.handles:
                var buf = List[UInt8](length=4, fill=0)
                kput32(buf, 0, handle)
                _ = drm_ioctl(self.drm_fd, drm_ioctl_destroy_dumb(), buf)
        self.fb_ids.clear()
        self.handles.clear()

    def set_crtc(mut self, buffer: Int) -> Bool:
        if self.atomic_enabled and self.has_atomic_primary_plane():
            if self.atomic_commit_fb(self.fb_ids[buffer], allow_modeset=True, request_flip_event=False):
                return True
        var connectors = List[UInt8](length=4, fill=0)
        kput32(connectors, 0, self.connector_id)
        var crtc = List[UInt8](length=DRM_CRTC_BYTES, fill=0)
        kput64(crtc, 0, Int(connectors.unsafe_ptr()))
        kput32(crtc, 8, 1)
        kput32(crtc, 12, self.crtc_id)
        kput32(crtc, 16, self.fb_ids[buffer])
        kput32(crtc, 32, 1)  # mode_valid
        for index in range(DRM_MODEINFO_BYTES):
            crtc[36 + index] = self.mode.raw[index]
        var ok = drm_ioctl(self.drm_fd, drm_ioctl_set_crtc(), crtc)
        _ = connectors^
        return ok

    def save_crtc(mut self):
        """Keep the CRTC as it is now, to put back on exit (the text console's mode)."""
        var crtc = List[UInt8](length=DRM_CRTC_BYTES, fill=0)
        kput32(crtc, 12, self.crtc_id)
        if not drm_ioctl(self.drm_fd, drm_ioctl_get_crtc(), crtc):
            return
        if kget32(crtc, 16) == 0 or kget32(crtc, 32) == 0:
            return  # nothing was shown; dropping master lets the fbdev console restore itself
        var base = _rescue_base()
        if base == 0:
            return
        Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=base + R_CONNECTOR)[unsafe_offset=0] = UInt32(self.connector_id)
        kput64(crtc, 0, base + R_CONNECTOR)
        kput32(crtc, 8, 1)
        for index in range(DRM_CRTC_BYTES):
            rstore_byte(R_SAVED_CRTC + index, crtc[index])
        rstore(R_CRTC_SAVED, 1)

    # -- console --------------------------------------------------------------

    def save_console(mut self):
        """Remember the VT's display mode, keyboard mode, VT mode, and termios before anything changes them."""
        self.tty_fd = open_controlling_vt()
        rstore(R_TTY_FD, self.tty_fd)
        if self.tty_fd < 0:
            return
        rstore(R_OLD_KD_MODE, ioctl_read_int(self.tty_fd, KDGETMODE))
        rstore(R_OLD_KB_MODE, ioctl_read_int(self.tty_fd, KDGKBMODE))
        var vtm = List[UInt8](length=VT_MODE_BYTES, fill=0)
        if drm_ioctl(self.tty_fd, VT_GETMODE, vtm):
            for index in range(VT_MODE_BYTES):
                rstore_byte(R_SAVED_VT_MODE + index, vtm[index])
            rstore(R_VT_MODE_SAVED, 1)
        var termios = List[UInt8](length=TERMIOS_BYTES, fill=0)
        if drm_ioctl(self.tty_fd, TCGETS, termios):
            for index in range(TERMIOS_BYTES):
                rstore_byte(R_SAVED_TERMIOS + index, termios[index])
            rstore(R_TERMIOS_SAVED, 1)
        rstore(R_VT_RELEASE_REQ, 0)
        rstore(R_VT_ACQUIRE_REQ, 0)
        rstore(R_ACTIVE, 1)

    def claim_console(mut self):
        """KD_GRAPHICS so the text console stops drawing; raw key codes from the VT unless
        the keyboard comes from evdev (always the case under logind, which turns it off).
        When running without logind, installs `VT_SETMODE` (`VT_PROCESS`) with `SIGUSR1`/`SIGUSR2`
        so Ctrl+Alt+Fn VT switches drop/re-acquire DRM master cleanly via `VT_RELDISP`."""
        if self.tty_fd < 0:
            return
        var termios = List[UInt8](length=TERMIOS_BYTES, fill=0)
        if drm_ioctl(self.tty_fd, TCGETS, termios):
            var raw = termios.copy()
            # cfmakeraw: no signals from Ctrl+C, no echo, no line editing, no CR mapping.
            kput32(raw, 0, kget32(raw, 0) & ~(0x1 | 0x2 | 0x8 | 0x20 | 0x40 | 0x80 | 0x100 | 0x400))
            kput32(raw, 4, kget32(raw, 4) & ~0x1)
            kput32(raw, 12, kget32(raw, 12) & ~(0x1 | 0x2 | 0x8 | 0x40 | 0x8000))
            raw[17 + 5] = 0  # VTIME
            raw[17 + 6] = 0  # VMIN
            _ = drm_ioctl(self.tty_fd, TCSETS, raw)
        var has_evdev_keyboard = False
        for index in range(len(self.input_fds)):
            if self.input_is_keyboard[index]:
                has_evdev_keyboard = True
        if not self.using_logind and not has_evdev_keyboard:
            if rload(R_OLD_KB_MODE) >= 0 and ioctl_value(self.tty_fd, KDSKBMODE, K_MEDIUMRAW):
                self.keyboard_from_tty = True
        elif not self.using_logind:
            # evdev keyboards are readable: keep the VT from also turning them into text.
            _ = ioctl_value(self.tty_fd, KDSKBMODE, 0x04)  # K_OFF
        if not self.using_logind:
            var action = List[Int](length=19, fill=0)
            Pointer[KmsSignalHandler, origin=MutAnyOrigin](unsafe_from_address=Int(action.unsafe_ptr()))[unsafe_offset=0] = kms_on_vt_signal
            action[17] = SA_SIGINFO | SA_ONSTACK
            var sig1_ok = set_signal_action(Int32(KMS_SIGUSR1), Int(action.unsafe_ptr()), Int(0)) == 0
            var sig2_ok = set_signal_action(Int32(KMS_SIGUSR2), Int(action.unsafe_ptr()), Int(0)) == 0
            _ = action^
            if sig1_ok and sig2_ok:
                var vtm = pack_vt_mode(VT_PROCESS, KMS_SIGUSR1, KMS_SIGUSR2)
                if drm_ioctl(self.tty_fd, VT_SETMODE, vtm):
                    self.vt_process_active = True
        _ = ioctl_value(self.tty_fd, KDSETMODE, KD_GRAPHICS)

    def _pause_session_devices(mut self):
        """Symmetrically hides HW cursor, pauses evdev devices, and drops DRM master on VT pause."""
        if self.hw_cursor_shown:
            if self.drm_fd >= 0:
                _ = self.set_hardware_cursor(0, 0, 0, 0, 0, 0, 0, False)
            self.hw_cursor_shown = False
            self.hw_cursor_active = False
        if self.drm_fd >= 0:
            _ = ioctl_value(self.drm_fd, DRM_IOCTL_DROP_MASTER, 0)
        if not self.session_paused:
            self.vt_switch_count += 1
        self.session_paused = True
        self.focused = False
        self.flip_pending = False
        if not self.evdev_paused:
            if len(self.evdev_majors) == 0:
                self.evdev.close()
            else:
                for i in range(min(len(self.evdev_majors), len(self.evdev_minors))):
                    _ = self.evdev.pause_device(self.evdev_majors[i], self.evdev_minors[i])
            self.evdev_paused = True

    def _resume_session_devices(mut self):
        """Symmetrically re-acquires DRM master, resumes evdev, restores VRR, modeset & HW cursor on VT resume."""
        if self.drm_fd >= 0:
            _ = ioctl_value(self.drm_fd, DRM_IOCTL_SET_MASTER, 0)
        self.session_paused = False
        self.focused = True
        if self.evdev_paused:
            self.evdev_paused = False
            if len(self.evdev_majors) == 0 and not self.using_logind:
                _ = self.evdev.discover_initial()
        if self.vrr_capable and self.vrr_enabled:
            _ = self.set_vrr_enabled(True)
        if not self.for_vulkan and self.drm_fd >= 0:
            if len(self.fb_ids) == 2:
                _ = self.set_crtc(self.front)
            elif self.crtc_id > 0 and self.connector_id > 0:
                _ = self.start_cpu_present()
        self.sync_hardware_cursor()

    def handle_vt_signals(mut self):
        """Processes pending `VT_PROCESS` release (`SIGUSR1`) and acquire (`SIGUSR2`) VT switches."""
        if self.using_logind or not rescue_ready():
            return
        if rload(R_VT_RELEASE_REQ) != 0:
            rstore(R_VT_RELEASE_REQ, 0)
            self._pause_session_devices()
            if self.tty_fd >= 0:
                _ = ioctl_value(self.tty_fd, VT_RELDISP, 1)
            self._push_lifecycle(LIFECYCLE_PAUSE, self.width, self.height, KMS_SIGUSR1)
            self._push_lifecycle(LIFECYCLE_SURFACE_LOST, 0, 0, KMS_SIGUSR1)
        if rload(R_VT_ACQUIRE_REQ) != 0:
            rstore(R_VT_ACQUIRE_REQ, 0)
            if self.tty_fd >= 0:
                _ = ioctl_value(self.tty_fd, VT_RELDISP, VT_ACKACQ)
            self._resume_session_devices()
            self._push_lifecycle(LIFECYCLE_RESUME, self.width, self.height, KMS_SIGUSR2)
            self._push_lifecycle(LIFECYCLE_SURFACE_RESTORED, self.width, self.height, KMS_SIGUSR2)

    def keep_input_device(mut self, fd: Int) -> Bool:
        """Keep a mouse or keyboard; close anything else. True when kept."""
        var types = List[UInt8](length=8, fill=0)
        var keys = List[UInt8](length=96, fill=0)
        var rels = List[UInt8](length=8, fill=0)
        _ = sys(SYS_IOCTL, fd, eviocgbit(0, 8), Int(types.unsafe_ptr()))
        if bit_set(types, EV_KEY):
            _ = sys(SYS_IOCTL, fd, eviocgbit(EV_KEY, 96), Int(keys.unsafe_ptr()))
        if bit_set(types, EV_REL):
            _ = sys(SYS_IOCTL, fd, eviocgbit(EV_REL, 8), Int(rels.unsafe_ptr()))
        var is_mouse = bit_set(rels, REL_X) and bit_set(rels, REL_Y) and bit_set(keys, BTN_LEFT)
        var is_keyboard = bit_set(keys, LINUX_KEY_A) and bit_set(keys, LINUX_KEY_Z) and bit_set(keys, 57)
        if is_mouse or is_keyboard:
            self.input_fds.append(fd)
            self.input_is_keyboard.append(is_keyboard and not is_mouse)
            return True
        close_fd(fd)
        return False

    def open_input_devices(mut self):
        """Mice and keyboards: opened directly when readable, else handed over by logind."""
        var names = list_directory("/dev/input")
        var denied = List[String]()
        for name in names:
            if not name.startswith("event"):
                continue
            var path = "/dev/input/" + name
            var fd = open_path_fd(path, Int32(O_RDONLY_NONBLOCK_CLOEXEC))
            if fd < 0:
                var error = Int(last_errno())
                if error == 13 or error == 1:  # EACCES, EPERM
                    denied.append(name)
                continue
            _ = self.keep_input_device(fd)
        if len(denied) == 0 or env_flag("FLINT_KMS_NO_LOGIND"):
            if len(denied) > 0:
                self.input_note = "no access to " + String(len(denied)) + " input devices (FLINT_KMS_NO_LOGIND is set)"
            return
        if not self.logind.controlled and not self.logind.take_control():
            self.input_note = "mouse unavailable: /dev/input is not readable and logind refused (" + self.logind.last_error + "); run from the text console you logged in on, or join the input group"
            self.logind.close()
            return
        self.using_logind = True
        var kept = 0
        for name in denied:
            var numbers = device_numbers(name)
            if numbers[0] < 0:
                continue
            var fd = self.logind.take_device(numbers[0], numbers[1])
            if fd >= 0 and self.keep_input_device(fd):
                self.input_majors.append(numbers[0])
                self.input_minors.append(numbers[1])
                kept += 1
            elif fd >= 0 and self.evdev.adopt_fd(fd, "/dev/input/" + name, numbers[0], numbers[1]):
                self.evdev_majors.append(numbers[0])
                self.evdev_minors.append(numbers[1])
                kept += 1
            elif fd >= 0:
                close_fd(fd)
                _ = self.logind.release_device(numbers[0], numbers[1])
        self.input_note = "input via logind: " + String(kept) + " devices"

    # -- lifecycle --------------------------------------------------------------

    def _push_lifecycle(mut self, kind: Int, w: Int = 0, h: Int = 0, reason: Int = 0):
        self.lifecycle_queue.append(LifecycleEvent(kind, 0, w, h, reason))

    def handle_logind_event(mut self, ev: LogindDeviceEvent):
        """Arbitrates `PauseDevice`/`ResumeDevice` VT-switch events from `LogindSession`."""
        if ev.kind == LOGIND_EVENT_PAUSE_DEVICE:
            var is_drm = (
                (self.drm_major >= 0 and ev.major == self.drm_major and ev.minor == self.drm_minor)
                or ev.major == DRM_MAJOR_DEFAULT
            )
            if is_drm:
                self._pause_session_devices()
                self._push_lifecycle(LIFECYCLE_PAUSE, self.width, self.height, ev.major)
                self._push_lifecycle(LIFECYCLE_SURFACE_LOST, 0, 0, ev.minor)
            else:
                for i in range(min(len(self.input_majors), len(self.input_fds))):
                    if self.input_majors[i] == ev.major and self.input_minors[i] == ev.minor:
                        if self.input_fds[i] >= 0:
                            close_fd(self.input_fds[i])
                            self.input_fds[i] = -1
                        break
                _ = self.evdev.pause_device(ev.major, ev.minor)
        elif ev.kind == LOGIND_EVENT_RESUME_DEVICE:
            var is_drm = (
                (self.drm_major >= 0 and ev.major == self.drm_major and ev.minor == self.drm_minor)
                or ev.major == DRM_MAJOR_DEFAULT
            )
            if is_drm:
                if ev.fd >= 0 and ev.fd != self.drm_fd:
                    if self.drm_fd >= 0:
                        close_fd(self.drm_fd)
                    self.drm_fd = ev.fd
                    if rescue_ready():
                        rstore(R_DRM_FD, self.drm_fd)
                self._resume_session_devices()
                self._push_lifecycle(LIFECYCLE_RESUME, self.width, self.height, ev.major)
                self._push_lifecycle(LIFECYCLE_SURFACE_RESTORED, self.width, self.height, ev.minor)
            elif ev.fd >= 0:
                # Re-adopt resumed evdev input or gamepad device fd if we track this major:minor
                var matched = False
                for i in range(min(len(self.input_majors), len(self.input_fds))):
                    if self.input_majors[i] == ev.major and self.input_minors[i] == ev.minor:
                        if self.input_fds[i] != ev.fd:
                            if self.input_fds[i] >= 0:
                                close_fd(self.input_fds[i])
                            self.input_fds[i] = ev.fd
                        matched = True
                        break
                if not matched:
                    matched = self.evdev.resume_device(ev.major, ev.minor, ev.fd)
                if not matched:
                    close_fd(ev.fd)

    def initialize(mut self, width: Int, height: Int) -> Bool:
        if env_flag("FLINT_HEADLESS"):
            return False
        self.logical_width = max(1, width)
        self.logical_height = max(1, height)
        self.cursor_x = Float32(self.logical_width) * 0.5
        self.cursor_y = Float32(self.logical_height) * 0.5
        self.uncapped = env_flag("FLINT_UNCAPPED")
        if not install_rescue():
            self.last_error = "could not map the console rescue page"
            return False
        # Attempt systemd-logind session control before opening `/dev/dri/card*` so unprivileged
        # seats acquire DRM master via `TakeDevice(226, minor)` with clean rootless/non-logind fallback.
        if not env_flag("FLINT_KMS_NO_LOGIND"):
            if self.logind.take_control():
                self.using_logind = True
            else:
                self.logind.close()
        var opened = False
        var errors = String("")
        for candidate in self.card_candidates():
            var path = candidate
            var nums = drm_device_numbers(path)
            var fd = -1
            var via_logind = False
            if self.using_logind and nums[0] >= 0:
                fd = self.logind.take_device(nums[0], nums[1])
                if fd >= 0:
                    via_logind = True
            if fd < 0:
                fd = open_path_fd(path, Int32(O_RDWR_CLOEXEC))
            if fd < 0:
                errors += path + ": cannot open (errno " + String(Int(last_errno())) + "); "
                continue
            var cap = List[UInt8](length=DRM_GET_CAP_BYTES, fill=0)
            kput64(cap, 0, DRM_CAP_DUMB_BUFFER)
            if not drm_ioctl(fd, drm_ioctl_get_cap(), cap) or kget64(cap, 8) == 0:
                errors += path + ": no dumb buffers; "
                close_fd(fd)
                if via_logind:
                    _ = self.logind.release_device(nums[0], nums[1])
                continue
            if not self.choose_output(fd):
                errors += path + ": " + self.last_error + "; "
                close_fd(fd)
                if via_logind:
                    _ = self.logind.release_device(nums[0], nums[1])
                continue
            # logind's TakeDevice already grants DRM master; direct open verifies SET_MASTER.
            if not via_logind and not ioctl_value(fd, DRM_IOCTL_SET_MASTER, 0):
                errors += path + ": DRM master is held by another client (a display server on this GPU?); "
                close_fd(fd)
                continue
            self.drm_fd = fd
            self.card_path = path
            self.drm_via_logind = via_logind
            self.drm_major = nums[0]
            self.drm_minor = nums[1]
            opened = True
            # The pointer lives in framebuffer pixels (the mode), centred to start.
            self.cursor_x = Float32(max(1, self.width)) * 0.5
            self.cursor_y = Float32(max(1, self.height)) * 0.5
            break
        if not opened:
            self.last_error = "KMS unavailable: " + errors
            return False
        rstore(R_DRM_FD, self.drm_fd)
        rstore(R_STOP, 0)
        _ = install_rescue_handlers()
        self.save_crtc()
        self.save_console()
        rstore(R_ACTIVE, 1)
        self.open_input_devices()
        self.claim_console()
        _ = self.evdev.enable_hotplug()
        _ = self.evdev.discover_initial()
        if self.input_note.byte_length() > 0:
            print("FLINT_KMS_INPUT " + self.input_note)
        # Enable DRM atomic modesetting, VRR (when panel advertises vrr_capable), and 64x64 ARGB hardware cursor.
        _ = self.enable_atomic_modeset()
        if self.vrr_capable and not env_flag("FLINT_KMS_NO_VRR"):
            _ = self.set_vrr_enabled(True)
        _ = self.create_hw_cursor()
        if self.for_vulkan:
            # Vulkan takes the connector itself; the first modeset is its swapchain's.
            self.last_flip_at = get_time()
            return True
        if not self.create_buffers():
            self.close()
            return False
        if not self.set_crtc(0):
            self.last_error = "DRM_IOCTL_MODE_SETCRTC failed (errno " + String(Int(last_errno())) + ")"
            self.close()
            return False
        self.sync_hardware_cursor()
        self.front = 0
        self.last_flip_at = get_time()
        return True

    def close(mut self):
        var had_console_or_drm = self.drm_fd >= 0 or self.tty_fd >= 0
        if self.drm_fd >= 0:
            self.wait_flip(100)
            self.destroy_hw_cursor()
            if self.hdr_metadata_blob_id > 0:
                var drop_blob = List[UInt8](length=DRM_DESTROY_BLOB_BYTES, fill=0)
                kput32(drop_blob, 0, self.hdr_metadata_blob_id)
                _ = drm_ioctl(self.drm_fd, drm_ioctl_destroy_prop_blob(), drop_blob)
                self.hdr_metadata_blob_id = 0
            if self.mode_blob_id > 0:
                var drop_mblob = List[UInt8](length=DRM_DESTROY_BLOB_BYTES, fill=0)
                kput32(drop_mblob, 0, self.mode_blob_id)
                _ = drm_ioctl(self.drm_fd, drm_ioctl_destroy_prop_blob(), drop_mblob)
                self.mode_blob_id = 0
        if had_console_or_drm:
            kms_restore_console()
        self.destroy_buffers()
        self.evdev.close()
        for fd in self.input_fds:
            close_fd(fd)
        self.input_fds.clear()
        self.input_is_keyboard.clear()
        if self.using_logind:
            for i in range(min(len(self.input_majors), len(self.input_minors))):
                _ = self.logind.release_device(self.input_majors[i], self.input_minors[i])
            for i in range(min(len(self.evdev_majors), len(self.evdev_minors))):
                _ = self.logind.release_device(self.evdev_majors[i], self.evdev_minors[i])
            if self.drm_via_logind and self.drm_major >= 0 and self.drm_minor >= 0:
                _ = self.logind.release_device(self.drm_major, self.drm_minor)
        self.input_majors.clear()
        self.input_minors.clear()
        self.evdev_majors.clear()
        self.evdev_minors.clear()
        self.evdev_paused = False
        self.logind.close()  # logind also puts the VT back when control is released
        self.using_logind = False
        self.drm_via_logind = False
        self.drm_major = -1
        self.drm_minor = -1
        self.session_paused = False
        close_fd(self.drm_fd)
        self.drm_fd = -1
        close_fd(self.tty_fd)
        self.tty_fd = -1
        if had_console_or_drm and rescue_ready():
            rstore(R_DRM_FD, -1)
            rstore(R_TTY_FD, -1)
            rstore(R_CRTC_SAVED, 0)
            rstore(R_TERMIOS_SAVED, 0)
            rstore(R_VT_MODE_SAVED, 0)
            rstore(R_VT_RELEASE_REQ, 0)
            rstore(R_VT_ACQUIRE_REQ, 0)
        self.vt_process_active = False
        self.flip_pending = False

    # -- presenting --------------------------------------------------------------

    def read_drm_events(mut self):
        var buf = List[UInt8](length=1024, fill=0)
        while True:
            var count = Int(external_call["read", Int64](Int32(self.drm_fd), buf.unsafe_ptr(), Int64(len(buf))))
            if count <= 0:
                return
            var offset = 0
            while offset + 8 <= count:
                var kind = kget32(buf, offset)
                var length = kget32(buf, offset + 4)
                if length < 8:
                    break
                if kind == DRM_EVENT_FLIP_COMPLETE:
                    self.flip_pending = False
                offset += length
            if not self.flip_pending:
                return

    def wait_flip(mut self, timeout_ms: Int):
        """Block until the pending page flip completes (the next vblank)."""
        var deadline = get_time() + Float64(timeout_ms) * 0.001
        while self.flip_pending:
            var remaining = Int((deadline - get_time()) * 1000.0)
            if remaining <= 0:
                self.flip_pending = False  # a lost event must not stall the game forever
                return
            var descriptor = List[UInt8](length=8, fill=0)
            kput32(descriptor, 0, self.drm_fd)
            kput16(descriptor, 4, 1)  # POLLIN
            if external_call["poll", Int32](descriptor.unsafe_ptr(), UInt64(1), Int32(remaining)) > 0:
                self.read_drm_events()

    def blit(mut self, mut pixels: List[UInt32], source_width: Int, source_height: Int, buffer: Int):
        var rect = fit_rect(source_width, source_height, self.width, self.height)
        var rx = rect[0]
        var ry = rect[1]
        var rw = rect[2]
        var rh = rect[3]
        var base = self.maps[buffer]
        var src = pixels.unsafe_ptr()
        if rw == source_width:
            for y in range(rh):
                var sy = min(source_height - 1, (y * source_height) // rh)
                _ = external_call["memcpy", Int](base + (ry + y) * self.pitch + rx * 4, Int(src.unsafe_offset(sy * source_width)), rw * 4)
            return
        if self.x_map_source != source_width or self.x_map_target != rw or len(self.x_map) != rw:
            self.x_map = List[Int](length=rw, fill=0)
            for x in range(rw):
                self.x_map[x] = min(source_width - 1, (x * source_width) // rw)
            self.x_map_source = source_width
            self.x_map_target = rw
        var xmap = self.x_map.unsafe_ptr()
        # Build each row in ordinary memory, then copy it out in one go: dumb buffers are
        # often write-combined, where scattered stores are slow.
        var row = List[UInt32](length=rw, fill=0)
        var row_ptr = row.unsafe_ptr()
        var last_sy = -1
        for y in range(rh):
            var sy = min(source_height - 1, (y * source_height) // rh)
            if sy != last_sy:
                var srow = sy * source_width
                for x in range(rw):
                    row_ptr[unsafe_offset=x] = src[unsafe_offset=srow + xmap[unsafe_offset=x]]
                last_sy = sy
            _ = external_call["memcpy", Int](base + (ry + y) * self.pitch + rx * 4, Int(row_ptr), rw * 4)
        _ = row^

    def draw_cursor(mut self, source_width: Int, source_height: Int, buffer: Int):
        """A small arrow at the pointer, since a bare display has no cursor of its own."""
        if self.hw_cursor_active and self.hw_cursor_shown:
            return
        if self.pointer_locked or not self.cursor_visible or len(self.input_fds) == 0:
            return
        var has_mouse = False
        for index in range(len(self.input_fds)):
            if not self.input_is_keyboard[index]:
                has_mouse = True
        if not has_mouse:
            return
        var rect = fit_rect(source_width, source_height, self.width, self.height)
        # The pointer is in framebuffer pixels (`framebuffer_size()`, the mode's), so it is a screen pixel.
        var px = Int(self.cursor_x)
        var py = Int(self.cursor_y)
        var base = self.maps[buffer]
        var size = max(12, self.height // 60)
        for dy in range(size):
            var span = dy * 2 // 3 + 1
            for dx in range(span):
                var x = px + dx
                var y = py + dy
                if x < rect[0] or y < rect[1] or x >= rect[0] + rect[2] or y >= rect[1] + rect[3]:
                    continue
                var edge = dx == 0 or dx == span - 1 or dy == size - 1
                Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=base + y * self.pitch + x * 4)[unsafe_offset=0] = UInt32(0x101010) if edge else UInt32(0xF2F5F8)

    def present(mut self, mut pixels: List[UInt32], source_width: Int, source_height: Int):
        if self.session_paused:
            return
        self.sync_hardware_cursor()
        if len(self.fb_ids) != 2:
            if kms_stop_requested():
                self.close_requested = True
            return  # GPU mode: the Vulkan swapchain presents
        if not self.active() or source_width <= 0 or source_height <= 0 or len(pixels) < source_width * source_height:
            return
        if kms_stop_requested():
            self.close_requested = True
        if self.flip_pending:
            self.wait_flip(100)
        # Drivers without vblank interrupts (simpledrm) complete flips at once; keep to the refresh rate.
        if not self.uncapped:
            var interval = 1.0 / max(24.0, self.mode.refresh_hz())
            var wait_ms = Int((interval - (get_time() - self.last_flip_at)) * 1000.0) - 1
            if wait_ms > 0 and wait_ms < 100:
                var idle = List[UInt8](length=8, fill=0)
                kput32(idle, 0, -1)  # a negative fd is ignored: a plain sleep
                _ = external_call["poll", Int32](idle.unsafe_ptr(), UInt64(1), Int32(wait_ms))
        var back = 1 - self.front
        self.blit(pixels, source_width, source_height, back)
        self.draw_cursor(source_width, source_height, back)
        var flipped = False
        if self.atomic_enabled and self.has_atomic_primary_plane():
            if self.atomic_commit_fb(
                self.fb_ids[back],
                allow_modeset=False,
                request_flip_event=True,
                user_data=self.flips + 1,
            ):
                self.flip_pending = True
                flipped = True
        if not flipped:
            var flip = List[UInt8](length=DRM_PAGE_FLIP_BYTES, fill=0)
            kput32(flip, 0, self.crtc_id)
            kput32(flip, 4, self.fb_ids[back])
            kput32(flip, 8, DRM_MODE_PAGE_FLIP_EVENT)
            kput64(flip, 16, self.flips + 1)
            if drm_ioctl(self.drm_fd, drm_ioctl_page_flip(), flip):
                self.flip_pending = True
            elif not self.set_crtc(back):
                self.last_error = "page flip and SETCRTC both failed (errno " + String(Int(last_errno())) + ")"
                return
        self.front = back
        self.flips += 1
        self.last_flip_at = get_time()

    def wait_for_frame(mut self, max_wait_ms: Int = 20):
        if self.flip_pending and max_wait_ms > 0:
            self.wait_flip(max_wait_ms)

    # -- input ------------------------------------------------------------------

    def queue_key(mut self, linux_code: Int, down: Bool):
        if linux_code == LINUX_KEY_LEFTCTRL or linux_code == LINUX_KEY_RIGHTCTRL:
            self.ctrl_down = down
        if down and self.ctrl_down and linux_code == LINUX_KEY_C:
            self.close_requested = True  # what Ctrl+C would have done on the console
        var key = evdev_key(linux_code)
        if key >= 0:
            self.pending_keys.append(key)
            self.pending_key_down.append(down)

    def read_tty(mut self):
        if self.tty_fd < 0 or not self.keyboard_from_tty:
            return
        var buf = List[UInt8](length=256, fill=0)
        while True:
            var count = Int(external_call["read", Int64](Int32(self.tty_fd), buf.unsafe_ptr(), Int64(len(buf))))
            if count <= 0:
                break
            for index in range(count):
                self.decoder.feed(Int(buf[index]))
        for index in range(len(self.decoder.codes)):
            self.queue_key(self.decoder.codes[index], self.decoder.downs[index])
        self.decoder.clear()

    def read_evdev(mut self):
        var buf = List[UInt8](length=INPUT_EVENT_BYTES * 64, fill=0)
        for device in range(len(self.input_fds)):
            if self.input_fds[device] < 0:
                continue
            while True:
                var count = Int(external_call["read", Int64](Int32(self.input_fds[device]), buf.unsafe_ptr(), Int64(len(buf))))
                if count <= 0:
                    break
                var events = parse_input_events(buf, count)
                for index in range(0, len(events), 3):
                    var kind = events[index]
                    var code = events[index + 1]
                    var value = events[index + 2]
                    if kind == EV_REL:
                        if code == REL_X:
                            self.apply_relative_motion(Float32(value), Float32(0.0))
                        elif code == REL_Y:
                            self.apply_relative_motion(Float32(0.0), Float32(value))
                        elif code == REL_WHEEL:
                            self.pending_wheel += Float32(value)
                    elif kind == EV_KEY and value != 2:
                        if code >= BTN_LEFT and code <= BTN_MIDDLE:
                            self.pending_buttons.append(code - BTN_LEFT)
                            self.pending_button_down.append(value != 0)
                        elif not self.keyboard_from_tty:
                            self.queue_key(code, value != 0)

    def poll(mut self, mut input: InputState):
        if self.using_logind:
            self.logind.drain()
            while True:
                var ev = self.logind.pop_device_event()
                if ev.kind == LOGIND_EVENT_NONE:
                    break
                self.handle_logind_event(ev)
        else:
            self.handle_vt_signals()
        if self.session_paused:
            return
        self.evdev.poll(input)
        if not self.active():
            return
        if kms_stop_requested():
            self.close_requested = True
        if self.flip_pending:
            self.read_drm_events()
        self.read_tty()
        self.read_evdev()
        if self.pointer_rebased and not self.pointer_locked:
            input.pointer_entered(self.cursor_x, self.cursor_y)
        self.pointer_rebased = False
        if self.pending_moved:
            if self.pointer_locked:
                input.add_mouse_delta(self.pending_rel_x, self.pending_rel_y)
            else:
                input.move_mouse(self.cursor_x, self.cursor_y)
            self.pending_moved = False
        self.sync_hardware_cursor()
        self.pending_rel_x = 0
        self.pending_rel_y = 0
        for index in range(len(self.pending_buttons)):
            if self.pending_buttons[index] == KMS_RELEASE_HELD:
                for button in range(KMS_MOUSE_BUTTONS):
                    if input.mouse_down(button):
                        input.set_mouse(button, False)
            else:
                input.set_mouse(self.pending_buttons[index], self.pending_button_down[index])
        self.pending_buttons.clear()
        self.pending_button_down.clear()
        input.wheel += self.pending_wheel
        self.pending_wheel = 0
        for index in range(len(self.pending_keys)):
            input.set_key(self.pending_keys[index], self.pending_key_down[index])
        self.pending_keys.clear()
        self.pending_key_down.clear()

    def set_pointer_lock(mut self, active: Bool):
        self.pointer_locked = active
        self.pending_rel_x = 0
        self.pending_rel_y = 0
        self.sync_hardware_cursor()

    def hide_cursor(mut self):
        self.cursor_visible = False
        self.sync_hardware_cursor()

    def toggle_fullscreen(mut self):
        """Always fullscreen: there is nothing else on a bare display."""
        pass

    def poll_events(mut self, mut input: InputState):
        self.poll(input)

    def present_argb(mut self, pixels: List[UInt32], width: Int, height: Int):
        var copy_px = pixels.copy()
        self.present(copy_px, width, height)

    def should_close(self) -> Bool:
        return self.close_requested

    def framebuffer_size(self) -> Tuple[Int, Int]:
        return (max(1, self.width), max(1, self.height))

    def content_scale(self) -> Float32:
        return Float32(1.0)

    def clipboard_get(mut self) -> String:
        return self.clipboard_text

    def clipboard_set(mut self, text: String):
        self.clipboard_text = text

    def poll_lifecycle_event(mut self) -> LifecycleEvent:
        if len(self.lifecycle_queue) == 0:
            return LifecycleEvent()
        var ev = self.lifecycle_queue[0]
        var rest = List[LifecycleEvent](capacity=max(0, len(self.lifecycle_queue) - 1))
        for i in range(1, len(self.lifecycle_queue)):
            rest.append(self.lifecycle_queue[i])
        self.lifecycle_queue = rest^
        return ev

    def shutdown(mut self):
        self.close()


def kms_probe() -> String:
    """A report of every card's connectors and modes, read-only: no master, no modeset.
    Safe to run beside a display server."""
    var report = String("")
    var probe = KmsWindow()
    for candidate in probe.card_candidates():
        var path = candidate
        var fd = open_path_fd(path, Int32(O_RDWR_CLOEXEC))
        if fd < 0:
            report += path + ": cannot open (errno " + String(Int(last_errno())) + ")\n"
            continue
        var cap = List[UInt8](length=DRM_GET_CAP_BYTES, fill=0)
        kput64(cap, 0, DRM_CAP_DUMB_BUFFER)
        var dumb = drm_ioctl(fd, drm_ioctl_get_cap(), cap) and kget64(cap, 8) != 0
        var crtcs = List[Int]()
        var connectors = List[Int]()
        if not probe.get_resources(fd, crtcs, connectors):
            report += path + ": no KMS resources (modesetting off for this driver?)\n"
            close_fd(fd)
            continue
        report += path + ": " + String(len(crtcs)) + " CRTCs, " + String(len(connectors)) + " connectors, dumb buffers " + ("yes" if dumb else "no") + "\n"
        for connector in connectors:
            var modes = List[KmsMode]()
            var encoders = List[Int]()
            var state = probe.probe_connector(fd, connector, modes, encoders)
            var status = "connected" if state[0] == DRM_MODE_CONNECTED else ("disconnected" if state[0] == 2 else "unknown")
            report += "  connector " + String(connector) + ": " + status + ", " + String(len(modes)) + " modes"
            var chosen = pick_mode(modes)
            var override = env_value("FLINT_KMS_MODE")
            if override.byte_length() > 0:
                var matched = -1
                for index in range(len(modes)):
                    if String(modes[index].hdisplay) + "x" + String(modes[index].vdisplay) == override:
                        if matched < 0 or modes[index].refresh_hz() > modes[matched].refresh_hz() + 0.5:
                            matched = index
                if matched >= 0:
                    chosen = matched
            if chosen >= 0:
                report += ", would use " + String(modes[chosen].hdisplay) + "x" + String(modes[chosen].vdisplay) + "@" + String(Int(modes[chosen].refresh_hz() + 0.5))
            report += "\n"
        close_fd(fd)
    if report.byte_length() == 0:
        report = "no /dev/dri/card* devices\n"
    return report
