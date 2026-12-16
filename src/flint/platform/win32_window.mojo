"""Pure-Mojo Win32 window, input, clipboard, GDI present & Vulkan WSI backend (`flint.platform.win32_window`).

Zero C/C++ wrapper libraries: dynamically loads `user32.dll`, `gdi32.dll`, `kernel32.dll`,
and `shcore.dll` via `LoadLibraryW`/`GetProcAddress` when compiled for Windows, while
keeping pure-Mojo Win64 ABI struct packers, UTF-8 <-> UTF-16LE codecs, virtual-key
translators, and Win32 message dispatchers testable across all host platforms.
"""
from std.atomic import Atomic, Ordering
from std.collections import List
from std.ffi import external_call
from std.sys.defines import is_defined
from std.sys.info import CompilationTarget
from flint.platform.input import (
    InputState,
    MAX_PADS,
    PAD_A,
    PAD_B,
    PAD_X,
    PAD_Y,
    PAD_LB,
    PAD_RB,
    PAD_BACK,
    PAD_START,
    PAD_LEFT_STICK,
    PAD_RIGHT_STICK,
    PAD_UP,
    PAD_DOWN,
    PAD_LEFT,
    PAD_RIGHT,
    PAD_AXIS_LEFT_X,
    PAD_AXIS_LEFT_Y,
    PAD_AXIS_RIGHT_X,
    PAD_AXIS_RIGHT_Y,
    PAD_AXIS_LT,
    PAD_AXIS_RT,
)
from flint.platform.traits import (
    WindowBackend,
    LifecycleEvent,
    LIFECYCLE_NONE,
    LIFECYCLE_PAUSE,
    LIFECYCLE_RESUME,
    LIFECYCLE_SURFACE_LOST,
    LIFECYCLE_SURFACE_RESTORED,
    LIFECYCLE_TERMINATE,
    SafeAreaInsets,
    ThermalPowerState,
    VKB_TYPE_TEXT,
)
from flint.platform.vulkan import VulkanGpu, SwapchainHandle
from flint.core.utf8 import REPLACEMENT, decode_utf8, encode_codepoint

comptime IS_WINDOWS: Bool = (
    is_defined["_WIN32"]()
    or is_defined["FLINT_TARGET_WINDOWS"]()
    or (
        (not CompilationTarget.is_linux())
        and (not CompilationTarget.is_macos())
        and (not is_defined["TARGET_OS_IPHONE"]())
        and (not is_defined["FLINT_TARGET_IOS"]())
        and (not is_defined["__ANDROID__"]())
        and (not is_defined["FLINT_TARGET_ANDROID"]())
        and (not is_defined["__wasm__"]())
        and (not is_defined["FLINT_TARGET_WASM"]())
    )
)

# Win32 ABI struct sizes (64-bit Windows)
comptime WIN32_WNDCLASSEXW_BYTES: Int = 80
comptime WIN32_MSG_BYTES: Int = 48
comptime WIN32_RECT_BYTES: Int = 16
comptime WIN32_PAINTSTRUCT_BYTES: Int = 72
comptime WIN32_BITMAPINFOHEADER_BYTES: Int = 40

# Win32 window messages
comptime WM_DESTROY: Int = 0x0002
comptime WM_SIZE: Int = 0x0005
comptime WM_SETFOCUS: Int = 0x0007
comptime WM_KILLFOCUS: Int = 0x0008
comptime WM_PAINT: Int = 0x000F
comptime WM_CLOSE: Int = 0x0010
comptime WM_QUIT: Int = 0x0012
comptime WM_KEYDOWN: Int = 0x0100
comptime WM_KEYUP: Int = 0x0101
comptime WM_CHAR: Int = 0x0102
comptime WM_SYSKEYDOWN: Int = 0x0104
comptime WM_SYSKEYUP: Int = 0x0105
comptime WM_UNICHAR: Int = 0x0109
comptime WM_IME_STARTCOMPOSITION: Int = 0x010D
comptime WM_IME_ENDCOMPOSITION: Int = 0x010E
comptime WM_IME_COMPOSITION: Int = 0x010F
comptime WM_INPUT: Int = 0x00FF
comptime WM_ACTIVATEAPP: Int = 0x001C
comptime WM_SETCURSOR: Int = 0x0020
comptime HTCLIENT: Int = 1

# Per-window WndProc state block + SPSC message ring layout
comptime _W32_RING_CAP: Int = 64
comptime _W32_RING_SLOT_BYTES: Int = 40
comptime _W32_STATE_HDR_BYTES: Int = 64
comptime _W32_STATE_TOTAL_BYTES: Int = _W32_STATE_HDR_BYTES + _W32_RING_CAP * _W32_RING_SLOT_BYTES
comptime WM_MOUSEMOVE: Int = 0x0200
comptime WM_LBUTTONDOWN: Int = 0x0201
comptime WM_LBUTTONUP: Int = 0x0202
comptime WM_RBUTTONDOWN: Int = 0x0204
comptime WM_RBUTTONUP: Int = 0x0205
comptime WM_MBUTTONDOWN: Int = 0x0207
comptime WM_MBUTTONUP: Int = 0x0208
comptime WM_MOUSEWHEEL: Int = 0x020A
comptime WM_MOUSEHWHEEL: Int = 0x020E
comptime WM_DROPFILES: Int = 0x0233
comptime WM_DPICHANGED: Int = 0x02E0

# Raw Input, IME, Monitor, XInput & DXGI ABI constants
comptime WIN32_RAWINPUTDEVICE_BYTES: Int = 16
comptime WIN32_RAWINPUT_HEADER_BYTES: Int = 24
comptime WIN32_RAWINPUT_MOUSE_BYTES: Int = 48
comptime WIN32_MONITORINFO_BYTES: Int = 40
comptime WIN32_XINPUT_STATE_BYTES: Int = 16
comptime WIN32_XINPUT_VIBRATION_BYTES: Int = 4
comptime WIN32_DXGI_ADAPTER_DESC1_BYTES: Int = 312
comptime WIN32_DXGI_SWAP_CHAIN_DESC1_BYTES: Int = 48

comptime RIM_TYPEMOUSE: UInt32 = 0
comptime RID_INPUT: UInt32 = 0x10000003
comptime RIDEV_REMOVE: UInt32 = 0x00000001
comptime HID_USAGE_PAGE_GENERIC: UInt16 = 0x01
comptime HID_USAGE_GENERIC_MOUSE: UInt16 = 0x02
comptime MOUSE_MOVE_ABSOLUTE: UInt16 = 0x0001

comptime GCS_COMPSTR: UInt32 = 0x0008
comptime GCS_CURSORPOS: UInt32 = 0x0080
comptime GCS_RESULTSTR: UInt32 = 0x0800
comptime CFS_POINT: UInt32 = 0x0002
comptime CFS_CANDIDATEPOS: UInt32 = 0x0040
comptime CFS_EXCLUDE: UInt32 = 0x0080
comptime WIN32_COMPOSITIONFORM_BYTES: Int = 28
comptime WIN32_CANDIDATEFORM_BYTES: Int = 32

comptime MONITOR_DEFAULTTONEAREST: UInt32 = 2
comptime SIZE_MINIMIZED: UInt64 = 1

comptime XINPUT_GAMEPAD_DPAD_UP: UInt16 = 0x0001
comptime XINPUT_GAMEPAD_DPAD_DOWN: UInt16 = 0x0002
comptime XINPUT_GAMEPAD_DPAD_LEFT: UInt16 = 0x0004
comptime XINPUT_GAMEPAD_DPAD_RIGHT: UInt16 = 0x0008
comptime XINPUT_GAMEPAD_START: UInt16 = 0x0010
comptime XINPUT_GAMEPAD_BACK: UInt16 = 0x0020
comptime XINPUT_GAMEPAD_LEFT_THUMB: UInt16 = 0x0040
comptime XINPUT_GAMEPAD_RIGHT_THUMB: UInt16 = 0x0080
comptime XINPUT_GAMEPAD_LEFT_SHOULDER: UInt16 = 0x0100
comptime XINPUT_GAMEPAD_RIGHT_SHOULDER: UInt16 = 0x0200
comptime XINPUT_GAMEPAD_A: UInt16 = 0x1000
comptime XINPUT_GAMEPAD_B: UInt16 = 0x2000
comptime XINPUT_GAMEPAD_X: UInt16 = 0x4000
comptime XINPUT_GAMEPAD_Y: UInt16 = 0x8000

comptime DXGI_FORMAT_B8G8R8A8_UNORM: UInt32 = 87
comptime DXGI_FORMAT_R16G16B16A16_FLOAT: UInt32 = 10
comptime DXGI_USAGE_RENDER_TARGET_OUTPUT: UInt32 = 0x00000020
comptime DXGI_SWAP_EFFECT_FLIP_DISCARD: UInt32 = 4
comptime DXGI_ADAPTER_FLAG_SOFTWARE: UInt32 = 2

# Window styles, GDI, Clipboard & DPI constants
comptime WS_OVERLAPPEDWINDOW: UInt32 = 0x00CF0000
comptime WS_VISIBLE: UInt32 = 0x10000000
comptime WS_POPUP: UInt32 = 0x80000000
comptime WS_CLIPSIBLINGS: UInt32 = 0x04000000
comptime WS_CLIPCHILDREN: UInt32 = 0x02000000
comptime CS_HREDRAW: UInt32 = 0x0002
comptime CS_VREDRAW: UInt32 = 0x0001
comptime CS_OWNDC: UInt32 = 0x0020
comptime CW_USEDEFAULT: Int32 = -2147483648
comptime PM_REMOVE: UInt32 = 0x0001
comptime SW_SHOW: Int32 = 5
comptime GWL_STYLE: Int32 = -16
comptime GWLP_USERDATA: Int32 = -21
comptime SWP_NOMOVE: UInt32 = 0x0002
comptime SWP_NOZORDER: UInt32 = 0x0004
comptime SWP_NOACTIVATE: UInt32 = 0x0010
comptime SWP_NOOWNERZORDER: UInt32 = 0x0200
comptime SWP_FRAMECHANGED: UInt32 = 0x0020
comptime CF_UNICODETEXT: UInt32 = 13
comptime GMEM_MOVEABLE: UInt32 = 0x0002
comptime BI_RGB: UInt32 = 0
comptime DIB_RGB_COLORS: UInt32 = 0
comptime SRCCOPY: UInt32 = 0x00CC0020
comptime DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: Int = -4
comptime UNICODE_NOCHAR: UInt64 = 0xFFFF
comptime IDC_ARROW: Int = 32512
comptime IDC_IBEAM: Int = 32513
comptime IDC_WAIT: Int = 32514
comptime IDC_CROSS: Int = 32515
comptime IDC_SIZENWSE: Int = 32642
comptime IDC_SIZENESW: Int = 32643
comptime IDC_SIZEWE: Int = 32644
comptime IDC_SIZENS: Int = 32645
comptime IDC_SIZEALL: Int = 32646
comptime IDC_NO: Int = 32648
comptime IDC_HAND: Int = 32649


@always_inline
def _w32_put16(mut buf: List[UInt8], off: Int, val: UInt16):
    buf[off] = UInt8(val & 0xFF)
    buf[off + 1] = UInt8((val >> 8) & 0xFF)


@always_inline
def _w32_put32(mut buf: List[UInt8], off: Int, val: UInt32):
    buf[off] = UInt8(val & 0xFF)
    buf[off + 1] = UInt8((val >> 8) & 0xFF)
    buf[off + 2] = UInt8((val >> 16) & 0xFF)
    buf[off + 3] = UInt8((val >> 24) & 0xFF)


@always_inline
def _w32_put64(mut buf: List[UInt8], off: Int, val: UInt64):
    for i in range(8):
        buf[off + i] = UInt8((val >> UInt64(i * 8)) & 0xFF)


@always_inline
def _w32_get32(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


@always_inline
def _w32_get16(buf: List[UInt8], off: Int) -> UInt16:
    return UInt16(buf[off]) | (UInt16(buf[off + 1]) << 8)


@always_inline
def _w32_get64(buf: List[UInt8], off: Int) -> UInt64:
    var out = UInt64(0)
    for i in range(8):
        out |= UInt64(buf[off + i]) << UInt64(i * 8)
    return out


def win32_pack_wndclassexw(
    style: UInt32,
    wndproc_addr: UInt64,
    hinstance: UInt64,
    hcursor: UInt64,
    class_name_ptr: UInt64,
    hicon: UInt64 = 0,
    hbr_background: UInt64 = 0,
) -> List[UInt8]:
    """Packs an 80-byte Win64 `WNDCLASSEXW` structure."""
    var buf = List[UInt8](length=WIN32_WNDCLASSEXW_BYTES, fill=0)
    _w32_put32(buf, 0, UInt32(WIN32_WNDCLASSEXW_BYTES))  # cbSize
    _w32_put32(buf, 4, style)                             # style
    _w32_put64(buf, 8, wndproc_addr)                      # lpfnWndProc
    _w32_put32(buf, 16, 0)                                # cbClsExtra
    _w32_put32(buf, 20, 0)                                # cbWndExtra
    _w32_put64(buf, 24, hinstance)                        # hInstance
    _w32_put64(buf, 32, hicon)                            # hIcon
    _w32_put64(buf, 40, hcursor)                          # hCursor
    _w32_put64(buf, 48, hbr_background)                   # hbrBackground
    _w32_put64(buf, 56, 0)                                # lpszMenuName
    _w32_put64(buf, 64, class_name_ptr)                   # lpszClassName
    _w32_put64(buf, 72, hicon)                            # hIconSm
    return buf^


def win32_pack_bitmapinfoheader(width: Int, height: Int) -> List[UInt8]:
    """Packs a 40-byte top-down 32-bpp ARGB `BITMAPINFOHEADER` (`biHeight = -height`)."""
    var w = max(1, width)
    var h = max(1, height)
    var buf = List[UInt8](length=WIN32_BITMAPINFOHEADER_BYTES, fill=0)
    _w32_put32(buf, 0, UInt32(WIN32_BITMAPINFOHEADER_BYTES))  # biSize
    _w32_put32(buf, 4, UInt32(Int32(w)))                      # biWidth
    _w32_put32(buf, 8, UInt32(Int32(-h)))                     # biHeight (negative = top-down)
    _w32_put16(buf, 12, 1)                                    # biPlanes
    _w32_put16(buf, 14, 32)                                   # biBitCount (ARGB 32-bit)
    _w32_put32(buf, 16, BI_RGB)                               # biCompression
    _w32_put32(buf, 20, UInt32(w * h * 4))                    # biSizeImage
    return buf^


def win32_pack_rect(left: Int32, top: Int32, right: Int32, bottom: Int32) -> List[UInt8]:
    """Packs a 16-byte Win32 `RECT` structure."""
    var buf = List[UInt8](length=WIN32_RECT_BYTES, fill=0)
    _w32_put32(buf, 0, UInt32(left))
    _w32_put32(buf, 4, UInt32(top))
    _w32_put32(buf, 8, UInt32(right))
    _w32_put32(buf, 12, UInt32(bottom))
    return buf^


def win32_parse_rect(buf: List[UInt8]) -> Tuple[Int32, Int32, Int32, Int32]:
    """Unpacks a 16-byte Win32 `RECT` into `(left, top, right, bottom)`."""
    if len(buf) < WIN32_RECT_BYTES:
        return (Int32(0), Int32(0), Int32(0), Int32(0))
    return (
        Int32(_w32_get32(buf, 0)),
        Int32(_w32_get32(buf, 4)),
        Int32(_w32_get32(buf, 8)),
        Int32(_w32_get32(buf, 12)),
    )


def win32_pack_compositionform(x: Int32, y: Int32, w: Int32 = 1, h: Int32 = 16) -> List[UInt8]:
    """Packs a 28-byte Win32 `COMPOSITIONFORM` structure (`CFS_POINT`)."""
    var buf = List[UInt8](length=WIN32_COMPOSITIONFORM_BYTES, fill=0)
    _w32_put32(buf, 0, CFS_POINT)
    _w32_put32(buf, 4, UInt32(x))
    _w32_put32(buf, 8, UInt32(y))
    _w32_put32(buf, 12, UInt32(x))
    _w32_put32(buf, 16, UInt32(y))
    _w32_put32(buf, 20, UInt32(x + max(Int32(1), w)))
    _w32_put32(buf, 24, UInt32(y + max(Int32(1), h)))
    return buf^


def win32_pack_candidateform(
    x: Int32, y: Int32, w: Int32 = 1, h: Int32 = 16, index: UInt32 = 0
) -> List[UInt8]:
    """Packs a 32-byte Win32 `CANDIDATEFORM` structure (`CFS_EXCLUDE` with caret exclusion rect)."""
    var buf = List[UInt8](length=WIN32_CANDIDATEFORM_BYTES, fill=0)
    _w32_put32(buf, 0, index)
    _w32_put32(buf, 4, CFS_EXCLUDE)
    _w32_put32(buf, 8, UInt32(x))
    _w32_put32(buf, 12, UInt32(y + max(Int32(1), h)))
    _w32_put32(buf, 16, UInt32(x))
    _w32_put32(buf, 20, UInt32(y))
    _w32_put32(buf, 24, UInt32(x + max(Int32(1), w)))
    _w32_put32(buf, 28, UInt32(y + max(Int32(1), h)))
    return buf^


def win32_cursor_shape_to_idc(shape: Int) -> Int:
    """Maps Wayland `wp_cursor_shape_device_v1` shape IDs to Win32 `IDC_*` system cursor IDs."""
    if shape == 9:    # pointer / hand
        return IDC_HAND
    if shape == 11:   # text / ibeam
        return IDC_IBEAM
    if shape == 7:    # crosshair
        return IDC_CROSS
    if shape == 5:    # wait
        return IDC_WAIT
    if shape == 13 or shape == 14:  # move / all-scroll
        return IDC_SIZEALL
    if shape == 17 or shape == 18 or shape == 27:  # ew-resize
        return IDC_SIZEWE
    if shape == 19 or shape == 20 or shape == 26:  # ns-resize
        return IDC_SIZENS
    if shape == 21 or shape == 22 or shape == 28:  # nesw-resize
        return IDC_SIZENESW
    if shape == 23 or shape == 24 or shape == 29:  # nwse-resize
        return IDC_SIZENWSE
    if shape == 12:   # not-allowed
        return IDC_NO
    return IDC_ARROW


def win32_pack_msg(hwnd: UInt64, message: UInt32, wparam: UInt64, lparam: Int64) -> List[UInt8]:
    """Packs a 48-byte Win64 `MSG` structure."""
    var buf = List[UInt8](length=WIN32_MSG_BYTES, fill=0)
    _w32_put64(buf, 0, hwnd)
    _w32_put32(buf, 8, message)
    _w32_put64(buf, 16, wparam)
    _w32_put64(buf, 24, UInt64(lparam))
    return buf^


def utf8_to_utf16le(s: String, null_terminate: Bool = True) -> List[UInt16]:
    """Encodes UTF-8 `String` into UTF-16LE code units with full supplementary surrogate pairs."""
    var codes = decode_utf8(s)
    var out = List[UInt16](capacity=len(codes) + 1)
    for i in range(len(codes)):
        var cp = codes[i]
        if cp < 0 or cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF):
            cp = REPLACEMENT
        if cp < 0x10000:
            out.append(UInt16(cp))
        else:
            var u = cp - 0x10000
            out.append(UInt16(0xD800 + (u >> 10)))
            out.append(UInt16(0xDC00 + (u & 0x3FF)))
    if null_terminate:
        out.append(UInt16(0))
    return out^


def utf16le_to_utf8(units: List[UInt16]) -> String:
    """Decodes UTF-16LE code units (up to NUL if present) into strict UTF-8 `String`."""
    var bytes = List[UInt8](capacity=len(units) * 2)
    var i = 0
    var n = len(units)
    while i < n:
        var u0 = Int(units[i])
        if u0 == 0:
            break
        if u0 >= 0xD800 and u0 <= 0xDBFF:
            if i + 1 < n:
                var u1 = Int(units[i + 1])
                if u1 >= 0xDC00 and u1 <= 0xDFFF:
                    var cp = 0x10000 + ((u0 - 0xD800) << 10) + (u1 - 0xDC00)
                    encode_codepoint(bytes, cp)
                    i += 2
                    continue
            encode_codepoint(bytes, REPLACEMENT)
            i += 1
        elif u0 >= 0xDC00 and u0 <= 0xDFFF:
            encode_codepoint(bytes, REPLACEMENT)
            i += 1
        else:
            encode_codepoint(bytes, u0)
            i += 1
    return String(unsafe_from_utf8=bytes) if len(bytes) > 0 else String()


def utf16le_ptr_to_utf8(ptr: Int, max_units: Int = 65536) -> String:
    """Reads a NUL-terminated UTF-16LE buffer from `ptr` and converts it to UTF-8."""
    if ptr == 0 or max_units <= 0:
        return String()
    var units = List[UInt16]()
    var p = Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=ptr)
    for i in range(max_units):
        var u = p[unsafe_offset=i]
        if u == 0:
            break
        units.append(u)
    return utf16le_to_utf8(units)


def win32_vk_to_flint_key(vk: Int) -> Int:
    """Maps Win32 Virtual-Key (`VK_*`) codes to Flint `InputState` physical key slots."""
    if vk >= 0x41 and vk <= 0x5A:
        return vk  # 'A'..'Z' == 65..90
    if vk >= 0x30 and vk <= 0x39:
        return vk  # '0'..'9' == 48..57
    if vk == 0x20:
        return 32   # VK_SPACE
    if vk == 0x1B:
        return 256  # VK_ESCAPE
    if vk == 0x0D:
        return 257  # VK_RETURN
    if vk == 0x09:
        return 258  # VK_TAB
    if vk == 0x08:
        return 259  # VK_BACK
    if vk == 0x2D:
        return 260  # VK_INSERT
    if vk == 0x2E:
        return 261  # VK_DELETE
    if vk == 0x27:
        return 262  # VK_RIGHT
    if vk == 0x25:
        return 263  # VK_LEFT
    if vk == 0x28:
        return 264  # VK_DOWN
    if vk == 0x26:
        return 265  # VK_UP
    if vk == 0x21:
        return 266  # VK_PRIOR (PageUp)
    if vk == 0x22:
        return 267  # VK_NEXT (PageDown)
    if vk == 0x24:
        return 268  # VK_HOME
    if vk == 0x23:
        return 269  # VK_END
    if vk == 0x14:
        return 280  # VK_CAPITAL (CapsLock)
    if vk >= 0x70 and vk <= 0x7B:
        return 290 + (vk - 0x70)  # VK_F1..VK_F12
    if vk == 0xA0 or vk == 0x10:
        return 340  # VK_LSHIFT / VK_SHIFT
    if vk == 0xA2 or vk == 0x11:
        return 341  # VK_LCONTROL / VK_CONTROL
    if vk == 0xA4 or vk == 0x12:
        return 342  # VK_LMENU / VK_MENU
    if vk == 0x5B:
        return 343  # VK_LWIN
    if vk == 0xA1:
        return 344  # VK_RSHIFT
    if vk == 0xA3:
        return 345  # VK_RCONTROL
    if vk == 0xA5:
        return 346  # VK_RMENU
    if vk == 0x5C:
        return 347  # VK_RWIN
    if vk == 0xBA:
        return 59   # VK_OEM_1 (;)
    if vk == 0xBB:
        return 61   # VK_OEM_PLUS (=)
    if vk == 0xBC:
        return 44   # VK_OEM_COMMA (,)
    if vk == 0xBD:
        return 45   # VK_OEM_MINUS (-)
    if vk == 0xBE:
        return 46   # VK_OEM_PERIOD (.)
    if vk == 0xBF:
        return 47   # VK_OEM_2 (/)
    if vk == 0xC0:
        return 96   # VK_OEM_3 (`)
    if vk == 0xDB:
        return 91   # VK_OEM_4 ([)
    if vk == 0xDC:
        return 92   # VK_OEM_5 (\)
    if vk == 0xDD:
        return 93   # VK_OEM_6 (])
    if vk == 0xDE:
        return 39   # VK_OEM_7 (')
    return -1


def win32_resolve_vk(vk: Int, lparam: Int64) -> Int:
    """Resolves generic Win32 `VK_SHIFT`/`VK_CONTROL`/`VK_MENU` using extended-key & scan bits."""
    var extended = (Int(lparam) & (1 << 24)) != 0
    var scancode = (Int(lparam) >> 16) & 0xFF
    if vk == 0x10:
        return 344 if scancode == 0x36 else 340
    if vk == 0x11:
        return 345 if extended else 341
    if vk == 0x12:
        return 346 if extended else 342
    return win32_vk_to_flint_key(vk)


def _win32_load_dll(name: String) -> Int:
    comptime if IS_WINDOWS:
        var wide = utf8_to_utf16le(name, True)
        var h = external_call["LoadLibraryW", Int](wide.unsafe_ptr())
        _ = len(wide)
        return h
    else:
        return 0


def _win32_get_proc(lib: Int, sym: String) -> Int:
    comptime if IS_WINDOWS:
        if lib == 0:
            return 0
        var owned = sym
        var addr = external_call["GetProcAddress", Int](lib, owned.as_c_string_span().ptr())
        _ = owned.byte_length()
        return addr
    else:
        return 0


def _win32_free_dll(lib: Int):
    comptime if IS_WINDOWS:
        if lib != 0:
            _ = external_call["FreeLibrary", Int32](lib)


def _win32_get_module_handle(name: String) -> Int:
    comptime if IS_WINDOWS:
        var wide = utf8_to_utf16le(name, True)
        var h = external_call["GetModuleHandleW", Int](wide.unsafe_ptr())
        _ = len(wide)
        return h
    else:
        return 0


def win32_pack_rawinputdevice(
    usage_page: UInt16, usage: UInt16, flags: UInt32, hwnd_target: UInt64
) -> List[UInt8]:
    """Packs a 16-byte Win64 `RAWINPUTDEVICE` structure for `RegisterRawInputDevices`."""
    var buf = List[UInt8](length=WIN32_RAWINPUTDEVICE_BYTES, fill=0)
    _w32_put16(buf, 0, usage_page)
    _w32_put16(buf, 2, usage)
    _w32_put32(buf, 4, flags)
    _w32_put64(buf, 8, hwnd_target)
    return buf^


def win32_parse_raw_mouse_delta(raw_buf: List[UInt8]) -> Tuple[Bool, Int, Int]:
    """Parses a Win64 `RAWINPUT` (`RAWINPUTHEADER` 24B + `RAWMOUSE` 24B) buffer.
    Returns `(is_relative_mouse, dx, dy)`."""
    if len(raw_buf) < WIN32_RAWINPUT_MOUSE_BYTES:
        return (False, 0, 0)
    var dw_type = _w32_get32(raw_buf, 0)
    if dw_type != RIM_TYPEMOUSE:
        return (False, 0, 0)
    var us_flags = _w32_get16(raw_buf, 24)
    if (us_flags & MOUSE_MOVE_ABSOLUTE) != 0:
        return (False, 0, 0)
    var dx = Int(Int32(_w32_get32(raw_buf, 36)))
    var dy = Int(Int32(_w32_get32(raw_buf, 40)))
    return (True, dx, dy)


def win32_pack_monitorinfo() -> List[UInt8]:
    """Packs an initialized 40-byte Win32 `MONITORINFO` buffer (`cbSize = 40`)."""
    var buf = List[UInt8](length=WIN32_MONITORINFO_BYTES, fill=0)
    _w32_put32(buf, 0, UInt32(WIN32_MONITORINFO_BYTES))
    return buf^


def win32_parse_monitorinfo_rect(buf: List[UInt8]) -> Tuple[Int32, Int32, Int32, Int32]:
    """Extracts `rcMonitor` `(left, top, right, bottom)` from a 40-byte `MONITORINFO`."""
    if len(buf) < WIN32_MONITORINFO_BYTES:
        return (Int32(0), Int32(0), Int32(0), Int32(0))
    return (
        Int32(_w32_get32(buf, 4)),
        Int32(_w32_get32(buf, 8)),
        Int32(_w32_get32(buf, 12)),
        Int32(_w32_get32(buf, 16)),
    )


def win32_pack_xinput_vibration(weak_motor: Float32, strong_motor: Float32) -> List[UInt8]:
    """Packs a 4-byte `XINPUT_VIBRATION` (`wLeftMotorSpeed`, `wRightMotorSpeed`)."""
    var buf = List[UInt8](length=WIN32_XINPUT_VIBRATION_BYTES, fill=0)
    var strong_u16 = UInt16(min(65535, max(0, Int(max(Float32(0.0), min(Float32(1.0), strong_motor)) * Float32(65535.0)))))
    var weak_u16 = UInt16(min(65535, max(0, Int(max(Float32(0.0), min(Float32(1.0), weak_motor)) * Float32(65535.0)))))
    _w32_put16(buf, 0, strong_u16)
    _w32_put16(buf, 2, weak_u16)
    return buf^


def win32_parse_xinput_state(slot: Int, buf: List[UInt8], mut input: InputState) -> Bool:
    """Applies a 16-byte `XINPUT_STATE` packet (`dwPacketNumber` + `XINPUT_GAMEPAD`) into `input.pads[slot]`."""
    if slot < 0 or slot >= MAX_PADS or len(buf) < WIN32_XINPUT_STATE_BYTES:
        return False
    input.pads[slot].connected = True
    input.pads[slot].sony_layout = False
    var buttons = _w32_get16(buf, 4)
    var lt = Int(buf[6]) * 128
    var rt = Int(buf[7]) * 128
    var lx = Int(Int16(_w32_get16(buf, 8)))
    var ly = -Int(Int16(_w32_get16(buf, 10)))  # XInput +Y is up; Flint stick +Y is down
    var rx = Int(Int16(_w32_get16(buf, 12)))
    var ry = -Int(Int16(_w32_get16(buf, 14)))
    input.pads[slot].set_mapped(PAD_A, (buttons & XINPUT_GAMEPAD_A) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_mapped(PAD_B, (buttons & XINPUT_GAMEPAD_B) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_mapped(PAD_X, (buttons & XINPUT_GAMEPAD_X) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_mapped(PAD_Y, (buttons & XINPUT_GAMEPAD_Y) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_mapped(PAD_LB, (buttons & XINPUT_GAMEPAD_LEFT_SHOULDER) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_mapped(PAD_RB, (buttons & XINPUT_GAMEPAD_RIGHT_SHOULDER) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_mapped(PAD_BACK, (buttons & XINPUT_GAMEPAD_BACK) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_mapped(PAD_START, (buttons & XINPUT_GAMEPAD_START) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_mapped(PAD_LEFT_STICK, (buttons & XINPUT_GAMEPAD_LEFT_THUMB) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_mapped(PAD_RIGHT_STICK, (buttons & XINPUT_GAMEPAD_RIGHT_THUMB) != 0, input.pad_map, input.toggle_pads)
    input.pads[slot].set_control(PAD_UP, (buttons & XINPUT_GAMEPAD_DPAD_UP) != 0)
    input.pads[slot].set_control(PAD_DOWN, (buttons & XINPUT_GAMEPAD_DPAD_DOWN) != 0)
    input.pads[slot].set_control(PAD_LEFT, (buttons & XINPUT_GAMEPAD_DPAD_LEFT) != 0)
    input.pads[slot].set_control(PAD_RIGHT, (buttons & XINPUT_GAMEPAD_DPAD_RIGHT) != 0)
    input.pads[slot].apply_event_with(2, PAD_AXIS_LEFT_X, lx, input.pad_map, input.toggle_pads, input.deadzone_left, input.deadzone_right)
    input.pads[slot].apply_event_with(2, PAD_AXIS_LEFT_Y, ly, input.pad_map, input.toggle_pads, input.deadzone_left, input.deadzone_right)
    input.pads[slot].apply_event_with(2, PAD_AXIS_RIGHT_X, rx, input.pad_map, input.toggle_pads, input.deadzone_left, input.deadzone_right)
    input.pads[slot].apply_event_with(2, PAD_AXIS_RIGHT_Y, ry, input.pad_map, input.toggle_pads, input.deadzone_left, input.deadzone_right)
    input.pads[slot].apply_event_with(2, PAD_AXIS_LT, lt, input.pad_map, input.toggle_pads, input.deadzone_left, input.deadzone_right)
    input.pads[slot].apply_event_with(2, PAD_AXIS_RT, rt, input.pad_map, input.toggle_pads, input.deadzone_left, input.deadzone_right)
    return True


@fieldwise_init
struct Win32DxgiAdapterInfo(Copyable, Movable):
    """Decoded DXGI 1.1 adapter diagnostic descriptor (`DXGI_ADAPTER_DESC1`)."""
    var description: String
    var vendor_id: UInt32
    var device_id: UInt32
    var dedicated_video_memory: UInt64
    var shared_system_memory: UInt64
    var flags: UInt32
    var is_software: Bool

    def __init__(out self):
        self.description = ""
        self.vendor_id = 0
        self.device_id = 0
        self.dedicated_video_memory = 0
        self.shared_system_memory = 0
        self.flags = 0
        self.is_software = False


def win32_pack_dxgi_swapchain_desc1(
    width: Int,
    height: Int,
    hdr10: Bool = False,
    buffer_count: UInt32 = 2,
) -> List[UInt8]:
    """Packs a 48-byte `DXGI_SWAP_CHAIN_DESC1` for DXGI swapchain diagnostics & HDR10 negotiation."""
    var buf = List[UInt8](length=WIN32_DXGI_SWAP_CHAIN_DESC1_BYTES, fill=0)
    _w32_put32(buf, 0, UInt32(max(1, width)))
    _w32_put32(buf, 4, UInt32(max(1, height)))
    _w32_put32(buf, 8, DXGI_FORMAT_R16G16B16A16_FLOAT if hdr10 else DXGI_FORMAT_B8G8R8A8_UNORM)
    _w32_put32(buf, 12, 0)                                # Stereo = FALSE
    _w32_put32(buf, 16, 1)                                # SampleDesc.Count = 1
    _w32_put32(buf, 20, 0)                                # SampleDesc.Quality = 0
    _w32_put32(buf, 24, DXGI_USAGE_RENDER_TARGET_OUTPUT)  # BufferUsage
    _w32_put32(buf, 28, max(UInt32(2), buffer_count))     # BufferCount
    _w32_put32(buf, 32, 0)                                # Scaling = DXGI_SCALING_STRETCH
    _w32_put32(buf, 36, DXGI_SWAP_EFFECT_FLIP_DISCARD)    # SwapEffect
    _w32_put32(buf, 40, 0)                                # AlphaMode = UNSPECIFIED
    _w32_put32(buf, 44, 0)                                # Flags
    return buf^


def win32_parse_dxgi_adapter_desc1(buf: List[UInt8]) -> Win32DxgiAdapterInfo:
    """Decodes a 312-byte Win64 `DXGI_ADAPTER_DESC1` structure."""
    var info = Win32DxgiAdapterInfo()
    if len(buf) < WIN32_DXGI_ADAPTER_DESC1_BYTES:
        return info^
    var units = List[UInt16](capacity=128)
    for i in range(128):
        var u = _w32_get16(buf, i * 2)
        if u == 0:
            break
        units.append(u)
    info.description = utf16le_to_utf8(units)
    info.vendor_id = _w32_get32(buf, 256)
    info.device_id = _w32_get32(buf, 260)
    info.dedicated_video_memory = _w32_get64(buf, 272)
    info.shared_system_memory = _w32_get64(buf, 288)
    info.flags = _w32_get32(buf, 304)
    info.is_software = (info.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0
    return info^


struct Win32ProcTable(Copyable, Movable):
    """Cached Win32 DLL function pointers resolved once at `initialize()` (zero hot-loop `GetProcAddress`)."""
    var resolved_count: Int
    var fn_peek_message: Int
    var fn_translate_message: Int
    var fn_dispatch_message: Int
    var fn_def_window_proc: Int
    var fn_post_quit_message: Int
    var fn_get_window_long_ptr: Int
    var fn_set_window_long_ptr: Int
    var fn_set_window_pos: Int
    var fn_get_window_rect: Int
    var fn_get_client_rect: Int
    var fn_monitor_from_window: Int
    var fn_get_monitor_info: Int
    var fn_register_raw_input_devices: Int
    var fn_get_raw_input_data: Int
    var fn_show_cursor: Int
    var fn_clip_cursor: Int
    var fn_load_cursor: Int
    var fn_set_cursor: Int
    var fn_adjust_window_rect_ex_for_dpi: Int
    var fn_get_dpi_for_system: Int
    var fn_stretch_dibits: Int
    var fn_imm_get_context: Int
    var fn_imm_release_context: Int
    var fn_imm_get_composition_string: Int
    var fn_imm_set_composition_window: Int
    var fn_imm_set_candidate_window: Int
    var fn_xinput_get_state: Int
    var fn_xinput_set_state: Int
    var fn_create_dxgi_factory1: Int
    var fn_drag_accept_files: Int
    var fn_drag_query_file: Int
    var fn_drag_finish: Int

    def __init__(out self):
        self.resolved_count = 0
        self.fn_peek_message = 0
        self.fn_translate_message = 0
        self.fn_dispatch_message = 0
        self.fn_def_window_proc = 0
        self.fn_post_quit_message = 0
        self.fn_get_window_long_ptr = 0
        self.fn_set_window_long_ptr = 0
        self.fn_set_window_pos = 0
        self.fn_get_window_rect = 0
        self.fn_get_client_rect = 0
        self.fn_monitor_from_window = 0
        self.fn_get_monitor_info = 0
        self.fn_register_raw_input_devices = 0
        self.fn_get_raw_input_data = 0
        self.fn_show_cursor = 0
        self.fn_clip_cursor = 0
        self.fn_load_cursor = 0
        self.fn_set_cursor = 0
        self.fn_adjust_window_rect_ex_for_dpi = 0
        self.fn_get_dpi_for_system = 0
        self.fn_stretch_dibits = 0
        self.fn_imm_get_context = 0
        self.fn_imm_release_context = 0
        self.fn_imm_get_composition_string = 0
        self.fn_imm_set_composition_window = 0
        self.fn_imm_set_candidate_window = 0
        self.fn_xinput_get_state = 0
        self.fn_xinput_set_state = 0
        self.fn_create_dxgi_factory1 = 0
        self.fn_drag_accept_files = 0
        self.fn_drag_query_file = 0
        self.fn_drag_finish = 0

    def resolve(
        mut self,
        user32: Int,
        gdi32: Int,
        imm32: Int,
        xinput: Int,
        dxgi: Int,
        shell32: Int,
    ):
        self.resolved_count = 0
        if user32 != 0:
            self.fn_peek_message = _win32_get_proc(user32, "PeekMessageW")
            self.fn_translate_message = _win32_get_proc(user32, "TranslateMessage")
            self.fn_dispatch_message = _win32_get_proc(user32, "DispatchMessageW")
            self.fn_def_window_proc = _win32_get_proc(user32, "DefWindowProcW")
            self.fn_post_quit_message = _win32_get_proc(user32, "PostQuitMessage")
            self.fn_get_window_long_ptr = _win32_get_proc(user32, "GetWindowLongPtrW")
            self.fn_set_window_long_ptr = _win32_get_proc(user32, "SetWindowLongPtrW")
            self.fn_set_window_pos = _win32_get_proc(user32, "SetWindowPos")
            self.fn_get_window_rect = _win32_get_proc(user32, "GetWindowRect")
            self.fn_get_client_rect = _win32_get_proc(user32, "GetClientRect")
            self.fn_monitor_from_window = _win32_get_proc(user32, "MonitorFromWindow")
            self.fn_get_monitor_info = _win32_get_proc(user32, "GetMonitorInfoW")
            self.fn_register_raw_input_devices = _win32_get_proc(user32, "RegisterRawInputDevices")
            self.fn_get_raw_input_data = _win32_get_proc(user32, "GetRawInputData")
            self.fn_show_cursor = _win32_get_proc(user32, "ShowCursor")
            self.fn_clip_cursor = _win32_get_proc(user32, "ClipCursor")
            self.fn_load_cursor = _win32_get_proc(user32, "LoadCursorW")
            self.fn_set_cursor = _win32_get_proc(user32, "SetCursor")
            self.fn_adjust_window_rect_ex_for_dpi = _win32_get_proc(user32, "AdjustWindowRectExForDpi")
            self.fn_get_dpi_for_system = _win32_get_proc(user32, "GetDpiForSystem")
        if gdi32 != 0:
            self.fn_stretch_dibits = _win32_get_proc(gdi32, "StretchDIBits")
        if imm32 != 0:
            self.fn_imm_get_context = _win32_get_proc(imm32, "ImmGetContext")
            self.fn_imm_release_context = _win32_get_proc(imm32, "ImmReleaseContext")
            self.fn_imm_get_composition_string = _win32_get_proc(imm32, "ImmGetCompositionStringW")
            self.fn_imm_set_composition_window = _win32_get_proc(imm32, "ImmSetCompositionWindow")
            self.fn_imm_set_candidate_window = _win32_get_proc(imm32, "ImmSetCandidateWindow")
        if xinput != 0:
            self.fn_xinput_get_state = _win32_get_proc(xinput, "XInputGetState")
            self.fn_xinput_set_state = _win32_get_proc(xinput, "XInputSetState")
        if dxgi != 0:
            self.fn_create_dxgi_factory1 = _win32_get_proc(dxgi, "CreateDXGIFactory1")
        if shell32 != 0:
            self.fn_drag_accept_files = _win32_get_proc(shell32, "DragAcceptFiles")
            self.fn_drag_query_file = _win32_get_proc(shell32, "DragQueryFileW")
            self.fn_drag_finish = _win32_get_proc(shell32, "DragFinish")
        for p in [
            self.fn_peek_message,
            self.fn_translate_message,
            self.fn_dispatch_message,
            self.fn_def_window_proc,
            self.fn_post_quit_message,
            self.fn_get_window_long_ptr,
            self.fn_set_window_long_ptr,
            self.fn_set_window_pos,
            self.fn_get_window_rect,
            self.fn_get_client_rect,
            self.fn_monitor_from_window,
            self.fn_get_monitor_info,
            self.fn_register_raw_input_devices,
            self.fn_get_raw_input_data,
            self.fn_show_cursor,
            self.fn_clip_cursor,
            self.fn_load_cursor,
            self.fn_set_cursor,
            self.fn_adjust_window_rect_ex_for_dpi,
            self.fn_get_dpi_for_system,
            self.fn_stretch_dibits,
            self.fn_imm_get_context,
            self.fn_imm_release_context,
            self.fn_imm_get_composition_string,
            self.fn_imm_set_composition_window,
            self.fn_imm_set_candidate_window,
            self.fn_xinput_get_state,
            self.fn_xinput_set_state,
            self.fn_create_dxgi_factory1,
            self.fn_drag_accept_files,
            self.fn_drag_query_file,
            self.fn_drag_finish,
        ]:
            if p != 0:
                self.resolved_count += 1


@always_inline
def _win32_is_wndproc_forwarded_msg(msg: Int) -> Bool:
    return (
        msg == WM_DPICHANGED
        or msg == WM_SIZE
        or msg == WM_SETFOCUS
        or msg == WM_KILLFOCUS
        or msg == WM_ACTIVATEAPP
        or msg == WM_IME_STARTCOMPOSITION
        or msg == WM_IME_COMPOSITION
        or msg == WM_IME_ENDCOMPOSITION
        or msg == WM_SETCURSOR
    )


def _win32_ring_push(
    state_addr: Int,
    msg: UInt32,
    wparam: UInt64,
    lparam: Int64,
    has_rect: Bool = False,
    r_left: Int32 = 0,
    r_top: Int32 = 0,
    r_right: Int32 = 0,
    r_bottom: Int32 = 0,
) -> Bool:
    """Lock-free SPSC ring push for non-queued Win32 `WndProc` messages (`_W32_RING_CAP` slots)."""
    if state_addr == 0:
        return False
    var w_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=state_addr + 48)
    var r_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=state_addr + 52)
    var w = Int(w_ptr[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
    var r = Int(r_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
    if (w - r) >= _W32_RING_CAP:
        return False
    var slot_addr = state_addr + _W32_STATE_HDR_BYTES + (w % _W32_RING_CAP) * _W32_RING_SLOT_BYTES
    Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=slot_addr)[unsafe_offset=0] = msg
    Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=slot_addr + 4)[unsafe_offset=0] = UInt32(1) if has_rect else UInt32(0)
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=slot_addr + 8)[unsafe_offset=0] = wparam
    Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=slot_addr + 16)[unsafe_offset=0] = lparam
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=slot_addr + 24)[unsafe_offset=0] = r_left
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=slot_addr + 28)[unsafe_offset=0] = r_top
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=slot_addr + 32)[unsafe_offset=0] = r_right
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=slot_addr + 36)[unsafe_offset=0] = r_bottom
    w_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(w + 1))
    return True


def _win32_wndproc_trampoline(
    hwnd: Int, msg: UInt32, wparam: UInt64, lparam: Int64
) abi("C") -> Int64:
    """Win32 `WNDPROC` callback: routes non-queued messages (`WM_DPICHANGED`, `WM_SIZE`,
    `WM_SETFOCUS`, `WM_KILLFOCUS`, `WM_ACTIVATEAPP`, `WM_IME_*`, `WM_SETCURSOR`) into the
    window-associated ring buffer and applies the cached `HCURSOR` directly on `WM_SETCURSOR`."""
    comptime if IS_WINDOWS:
        # Layout of `wndproc_state_ptr` header (`_W32_STATE_HDR_BYTES` = 64B):
        # [0..7]:   Atomic[Int32] close_flag
        # [8..15]:  fn_def_window_proc (Int)
        # [16..23]: fn_post_quit_message (Int)
        # [24..31]: fn_get_window_long_ptr (Int)
        # [32..39]: fn_set_cursor (Int)
        # [40..47]: cached_hcursor (UInt64)
        # [48..51]: Atomic[Int32] ring_write_idx
        # [52..55]: Atomic[Int32] ring_read_idx
        var h_user32 = _win32_get_module_handle("user32.dll")
        if h_user32 == 0:
            return 0
        var fn_get_long = _win32_get_proc(h_user32, "GetWindowLongPtrW")
        var state_addr = 0
        if fn_get_long != 0:
            comptime GetLongFn = def(Int, Int32) thin abi("C") -> Int64
            state_addr = Int(
                Pointer(to=fn_get_long).unsafe_bitcast[GetLongFn]()[unsafe_offset=0](
                    hwnd, GWLP_USERDATA
                )
            )
        if msg == UInt32(WM_CLOSE) or msg == UInt32(WM_DESTROY):
            if state_addr != 0:
                Pointer[Atomic[Int32], origin=MutAnyOrigin](
                    unsafe_from_address=state_addr
                )[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(1))
                if msg == UInt32(WM_DESTROY):
                    var fn_post_quit = Pointer[Int, origin=ImmutAnyOrigin](
                        unsafe_from_address=state_addr + 16
                    )[unsafe_offset=0]
                    if fn_post_quit != 0:
                        comptime PostQuitFn = def(Int32) thin abi("C") -> None
                        Pointer(to=fn_post_quit).unsafe_bitcast[PostQuitFn]()[unsafe_offset=0](0)
            return 0
        if msg == UInt32(WM_SETCURSOR) and state_addr != 0:
            var ht = Int(UInt64(lparam) & 0xFFFF)
            if ht == HTCLIENT:
                var fn_set_cur = Pointer[Int, origin=ImmutAnyOrigin](
                    unsafe_from_address=state_addr + 32
                )[unsafe_offset=0]
                var hcur = Pointer[UInt64, origin=ImmutAnyOrigin](
                    unsafe_from_address=state_addr + 40
                )[unsafe_offset=0]
                if fn_set_cur != 0 and hcur != 0:
                    comptime SetCurFn = def(UInt64) thin abi("C") -> UInt64
                    _ = Pointer(to=fn_set_cur).unsafe_bitcast[SetCurFn]()[unsafe_offset=0](hcur)
                    _ = _win32_ring_push(state_addr, msg, wparam, lparam)
                    return 1
        var msg_i = Int(msg)
        if state_addr != 0 and _win32_is_wndproc_forwarded_msg(msg_i):
            if msg_i == WM_DPICHANGED and lparam != 0:
                # Copy suggested RECT synchronously while Windows' stack pointer is valid.
                var rp = Pointer[Int32, origin=ImmutAnyOrigin](unsafe_from_address=Int(lparam))
                _ = _win32_ring_push(
                    state_addr,
                    msg,
                    wparam,
                    lparam,
                    True,
                    rp[unsafe_offset=0],
                    rp[unsafe_offset=1],
                    rp[unsafe_offset=2],
                    rp[unsafe_offset=3],
                )
                return 0
            _ = _win32_ring_push(state_addr, msg, wparam, lparam)
        var def_proc = (
            Pointer[Int, origin=ImmutAnyOrigin](unsafe_from_address=state_addr + 8)[unsafe_offset=0]
            if state_addr != 0
            else _win32_get_proc(h_user32, "DefWindowProcW")
        )
        if def_proc != 0:
            comptime DefFn = def(Int, UInt32, UInt64, Int64) thin abi("C") -> Int64
            return Pointer(to=def_proc).unsafe_bitcast[DefFn]()[unsafe_offset=0](
                hwnd, msg, wparam, lparam
            )
    return 0


struct Win32Window(WindowBackend):
    """Pure-Mojo Win32 `WindowBackend` (`user32.dll` + `gdi32.dll` + `VK_KHR_win32_surface`)."""
    var hwnd: UInt64
    var hinstance: UInt64
    var hdc: UInt64
    var width: Int
    var height: Int
    var dpi: Int
    var close_requested: Bool
    var focused: Bool
    var fullscreen: Bool
    var pointer_locked: Bool
    var window_title: String
    var clipboard_text: String
    var clipboard_owned: Bool
    var high_surrogate: UInt16
    var saved_style: UInt32
    var saved_rect: List[Int32]
    var gpu_swapchain: UInt64
    var user32_lib: Int
    var gdi32_lib: Int
    var kernel32_lib: Int
    var shcore_lib: Int
    var imm32_lib: Int
    var xinput_lib: Int
    var dxgi_lib: Int
    var shell32_lib: Int
    var procs: Win32ProcTable
    var raw_mouse_registered: Bool
    var dxgi_adapter: Win32DxgiAdapterInfo
    var lifecycle_queue: List[LifecycleEvent]
    var vkb_visible: Bool
    var safe_insets: SafeAreaInsets
    var thermal_state: ThermalPowerState
    var pending_text_utf8: String
    var pending_dropped_files: List[String]
    var dib_header: List[UInt8]
    var wndproc_state_ptr: Int
    var active_flag: Bool
    var cursor_hidden: Bool
    var cursor_shape: Int
    var cached_hcursor: UInt64
    var ime_active: Bool
    var ime_caret_x: Int
    var ime_caret_y: Int
    var ime_caret_w: Int
    var ime_caret_h: Int

    def __init__(out self):
        self.hwnd = 0
        self.hinstance = 0
        self.hdc = 0
        self.width = 1280
        self.height = 720
        self.dpi = 96
        self.close_requested = False
        self.focused = True
        self.fullscreen = False
        self.pointer_locked = False
        self.window_title = "FLINT ENGINE"
        self.clipboard_text = ""
        self.clipboard_owned = False
        self.high_surrogate = 0
        self.saved_style = WS_OVERLAPPEDWINDOW
        self.saved_rect = List[Int32](length=4, fill=0)
        self.gpu_swapchain = 0
        self.user32_lib = 0
        self.gdi32_lib = 0
        self.kernel32_lib = 0
        self.shcore_lib = 0
        self.imm32_lib = 0
        self.xinput_lib = 0
        self.dxgi_lib = 0
        self.shell32_lib = 0
        self.procs = Win32ProcTable()
        self.raw_mouse_registered = False
        self.dxgi_adapter = Win32DxgiAdapterInfo()
        self.lifecycle_queue = List[LifecycleEvent]()
        self.vkb_visible = False
        self.safe_insets = SafeAreaInsets()
        self.thermal_state = ThermalPowerState()
        self.pending_text_utf8 = ""
        self.pending_dropped_files = List[String]()
        self.dib_header = win32_pack_bitmapinfoheader(1280, 720)
        self.wndproc_state_ptr = 0
        self.active_flag = False
        self.cursor_hidden = False
        self.cursor_shape = 1
        self.cached_hcursor = 0
        self.ime_active = False
        self.ime_caret_x = 0
        self.ime_caret_y = 0
        self.ime_caret_w = 1
        self.ime_caret_h = 16

    def __moveinit__(out self, deinit existing: Self):
        self.hwnd = existing.hwnd
        self.hinstance = existing.hinstance
        self.hdc = existing.hdc
        self.width = existing.width
        self.height = existing.height
        self.dpi = existing.dpi
        self.close_requested = existing.close_requested
        self.focused = existing.focused
        self.fullscreen = existing.fullscreen
        self.pointer_locked = existing.pointer_locked
        self.window_title = existing.window_title^
        self.clipboard_text = existing.clipboard_text^
        self.clipboard_owned = existing.clipboard_owned
        self.high_surrogate = existing.high_surrogate
        self.saved_style = existing.saved_style
        self.saved_rect = existing.saved_rect^
        self.gpu_swapchain = existing.gpu_swapchain
        self.user32_lib = existing.user32_lib
        self.gdi32_lib = existing.gdi32_lib
        self.kernel32_lib = existing.kernel32_lib
        self.shcore_lib = existing.shcore_lib
        self.imm32_lib = existing.imm32_lib
        self.xinput_lib = existing.xinput_lib
        self.dxgi_lib = existing.dxgi_lib
        self.shell32_lib = existing.shell32_lib
        self.procs = existing.procs^
        self.raw_mouse_registered = existing.raw_mouse_registered
        self.dxgi_adapter = existing.dxgi_adapter^
        self.lifecycle_queue = existing.lifecycle_queue^
        self.vkb_visible = existing.vkb_visible
        self.safe_insets = existing.safe_insets
        self.thermal_state = existing.thermal_state
        self.pending_text_utf8 = existing.pending_text_utf8^
        self.pending_dropped_files = existing.pending_dropped_files^
        self.dib_header = existing.dib_header^
        self.wndproc_state_ptr = existing.wndproc_state_ptr
        self.active_flag = existing.active_flag
        self.cursor_hidden = existing.cursor_hidden
        self.cursor_shape = existing.cursor_shape
        self.cached_hcursor = existing.cached_hcursor
        self.ime_active = existing.ime_active
        self.ime_caret_x = existing.ime_caret_x
        self.ime_caret_y = existing.ime_caret_y
        self.ime_caret_w = existing.ime_caret_w
        self.ime_caret_h = existing.ime_caret_h
        existing.hwnd = 0
        existing.hinstance = 0
        existing.hdc = 0
        existing.user32_lib = 0
        existing.gdi32_lib = 0
        existing.kernel32_lib = 0
        existing.shcore_lib = 0
        existing.imm32_lib = 0
        existing.xinput_lib = 0
        existing.dxgi_lib = 0
        existing.shell32_lib = 0
        existing.gpu_swapchain = 0
        existing.wndproc_state_ptr = 0
        existing.cached_hcursor = 0
        existing.active_flag = False

    def __deinit__(deinit self):
        self.shutdown()

    def active(self) -> Bool:
        return self.active_flag and self.hwnd != 0

    def initialize(mut self, width: Int, height: Int) -> Bool:
        var title = self.window_title
        return self.initialize(width, height, title)

    def initialize(mut self, width: Int, height: Int, title: String) -> Bool:
        self.shutdown()
        self.width = max(1, width)
        self.height = max(1, height)
        self.window_title = title
        self.dib_header = win32_pack_bitmapinfoheader(self.width, self.height)
        comptime if IS_WINDOWS:
            self.kernel32_lib = _win32_load_dll("kernel32.dll")
            self.user32_lib = _win32_load_dll("user32.dll")
            self.gdi32_lib = _win32_load_dll("gdi32.dll")
            self.shcore_lib = _win32_load_dll("shcore.dll")
            self.imm32_lib = _win32_load_dll("imm32.dll")
            self.xinput_lib = _win32_load_dll("xinput1_4.dll")
            if self.xinput_lib == 0:
                self.xinput_lib = _win32_load_dll("xinput9_1_0.dll")
            self.dxgi_lib = _win32_load_dll("dxgi.dll")
            self.shell32_lib = _win32_load_dll("shell32.dll")
            if self.user32_lib == 0 or self.gdi32_lib == 0 or self.kernel32_lib == 0:
                self.shutdown()
                return False
            self.procs.resolve(
                self.user32_lib,
                self.gdi32_lib,
                self.imm32_lib,
                self.xinput_lib,
                self.dxgi_lib,
                self.shell32_lib,
            )

            var fn_dpi_ctx = _win32_get_proc(self.user32_lib, "SetProcessDpiAwarenessContext")
            if fn_dpi_ctx != 0:
                comptime SetDpiCtxFn = def(Int) thin abi("C") -> Int32
                _ = Pointer(to=fn_dpi_ctx).unsafe_bitcast[SetDpiCtxFn]()[unsafe_offset=0](
                    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
                )

            var fn_mod = _win32_get_proc(self.kernel32_lib, "GetModuleHandleW")
            if fn_mod != 0:
                comptime GetModFn = def(Int) thin abi("C") -> UInt64
                self.hinstance = Pointer(to=fn_mod).unsafe_bitcast[GetModFn]()[unsafe_offset=0](0)

            var class_utf16 = utf8_to_utf16le("FlintEngineWin32Window", True)
            var title_utf16 = utf8_to_utf16le(title, True)

            var fn_load_cursor = _win32_get_proc(self.user32_lib, "LoadCursorW")
            var hcursor = UInt64(0)
            if fn_load_cursor != 0:
                comptime LoadCursorFn = def(UInt64, Int) thin abi("C") -> UInt64
                hcursor = Pointer(to=fn_load_cursor).unsafe_bitcast[LoadCursorFn]()[unsafe_offset=0](
                    0, IDC_ARROW
                )

            comptime WndProcFn = def(Int, UInt32, UInt64, Int64) thin abi("C") -> Int64
            var cb: WndProcFn = _win32_wndproc_trampoline
            var cb_addr = UInt64(Pointer(to=cb).unsafe_bitcast[Int]()[unsafe_offset=0])
            var wc = win32_pack_wndclassexw(
                CS_HREDRAW | CS_VREDRAW | CS_OWNDC,
                cb_addr,
                self.hinstance,
                hcursor,
                UInt64(Int(class_utf16.unsafe_ptr())),
            )
            var fn_reg = _win32_get_proc(self.user32_lib, "RegisterClassExW")
            if fn_reg != 0:
                comptime RegFn = def(Int) thin abi("C") -> UInt16
                _ = Pointer(to=fn_reg).unsafe_bitcast[RegFn]()[unsafe_offset=0](Int(wc.unsafe_ptr()))
            _ = len(wc)

            if self.procs.fn_get_dpi_for_system != 0:
                comptime GetSysDpiFn = def() thin abi("C") -> UInt32
                var fn_sys_dpi = self.procs.fn_get_dpi_for_system
                var sd = Int(Pointer(to=fn_sys_dpi).unsafe_bitcast[GetSysDpiFn]()[unsafe_offset=0]())
                if sd >= 96:
                    self.dpi = sd

            var rect = win32_pack_rect(0, 0, Int32(self.width), Int32(self.height))
            var style = WS_OVERLAPPEDWINDOW | WS_CLIPSIBLINGS | WS_CLIPCHILDREN
            if self.procs.fn_adjust_window_rect_ex_for_dpi != 0:
                comptime AdjDpiFn = def(Int, UInt32, Int32, UInt32, UInt32) thin abi("C") -> Int32
                var fn_adj_dpi = self.procs.fn_adjust_window_rect_ex_for_dpi
                _ = Pointer(to=fn_adj_dpi).unsafe_bitcast[AdjDpiFn]()[unsafe_offset=0](
                    Int(rect.unsafe_ptr()), style, 0, 0, UInt32(max(96, self.dpi))
                )
            else:
                var fn_adj = _win32_get_proc(self.user32_lib, "AdjustWindowRectEx")
                if fn_adj != 0:
                    comptime AdjFn = def(Int, UInt32, Int32, UInt32) thin abi("C") -> Int32
                    _ = Pointer(to=fn_adj).unsafe_bitcast[AdjFn]()[unsafe_offset=0](
                        Int(rect.unsafe_ptr()), style, 0, 0
                    )
            var win_w = Int32(_w32_get32(rect, 8) - _w32_get32(rect, 0))
            var win_h = Int32(_w32_get32(rect, 12) - _w32_get32(rect, 4))

            var fn_create = _win32_get_proc(self.user32_lib, "CreateWindowExW")
            if fn_create == 0:
                self.shutdown()
                return False
            comptime CreateWinFn = def(
                UInt32, Int, Int, UInt32, Int32, Int32, Int32, Int32, UInt64, UInt64, UInt64, Int
            ) thin abi("C") -> UInt64
            self.hwnd = Pointer(to=fn_create).unsafe_bitcast[CreateWinFn]()[unsafe_offset=0](
                0,
                Int(class_utf16.unsafe_ptr()),
                Int(title_utf16.unsafe_ptr()),
                style | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                win_w,
                win_h,
                0,
                0,
                self.hinstance,
                0,
            )
            _ = len(class_utf16)
            _ = len(title_utf16)
            if self.hwnd == 0:
                self.shutdown()
                return False

            self.cached_hcursor = hcursor
            self.wndproc_state_ptr = external_call["calloc", Int](Int(1), Int(_W32_STATE_TOTAL_BYTES))
            if self.wndproc_state_ptr != 0:
                Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=self.wndproc_state_ptr + 8)[unsafe_offset=0] = self.procs.fn_def_window_proc
                Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=self.wndproc_state_ptr + 16)[unsafe_offset=0] = self.procs.fn_post_quit_message
                Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=self.wndproc_state_ptr + 24)[unsafe_offset=0] = self.procs.fn_get_window_long_ptr
                Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=self.wndproc_state_ptr + 32)[unsafe_offset=0] = self.procs.fn_set_cursor
                Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=self.wndproc_state_ptr + 40)[unsafe_offset=0] = hcursor
                if self.procs.fn_set_window_long_ptr != 0:
                    comptime SetLongPtrFn = def(UInt64, Int32, Int64) thin abi("C") -> Int64
                    _ = Pointer(to=self.procs.fn_set_window_long_ptr).unsafe_bitcast[SetLongPtrFn]()[unsafe_offset=0](
                        self.hwnd, GWLP_USERDATA, Int64(self.wndproc_state_ptr)
                    )

            var fn_get_dc = _win32_get_proc(self.user32_lib, "GetDC")
            if fn_get_dc != 0:
                comptime GetDcFn = def(UInt64) thin abi("C") -> UInt64
                self.hdc = Pointer(to=fn_get_dc).unsafe_bitcast[GetDcFn]()[unsafe_offset=0](self.hwnd)

            var fn_dpi_win = _win32_get_proc(self.user32_lib, "GetDpiForWindow")
            if fn_dpi_win != 0:
                comptime DpiWinFn = def(UInt64) thin abi("C") -> UInt32
                var d = Int(Pointer(to=fn_dpi_win).unsafe_bitcast[DpiWinFn]()[unsafe_offset=0](self.hwnd))
                if d >= 96:
                    self.dpi = d

            var fn_show = _win32_get_proc(self.user32_lib, "ShowWindow")
            if fn_show != 0:
                comptime ShowFn = def(UInt64, Int32) thin abi("C") -> Int32
                _ = Pointer(to=fn_show).unsafe_bitcast[ShowFn]()[unsafe_offset=0](self.hwnd, SW_SHOW)

            if self.procs.fn_drag_accept_files != 0:
                comptime DragAcceptFn = def(UInt64, Int32) thin abi("C") -> None
                var fn_da = self.procs.fn_drag_accept_files
                Pointer(to=fn_da).unsafe_bitcast[DragAcceptFn]()[unsafe_offset=0](self.hwnd, Int32(1))

            self.active_flag = True
            return True
        else:
            return False

    def _push_lifecycle(mut self, kind: Int, w: Int = 0, h: Int = 0, reason: Int = 0):
        self.lifecycle_queue.append(LifecycleEvent(kind, 0, w, h, reason))

    def set_pointer_lock(mut self, locked: Bool):
        self.pointer_locked = locked
        comptime if IS_WINDOWS:
            if not self.active():
                return
            if locked and not self.raw_mouse_registered and self.procs.fn_register_raw_input_devices != 0:
                var rid = win32_pack_rawinputdevice(
                    HID_USAGE_PAGE_GENERIC, HID_USAGE_GENERIC_MOUSE, 0, self.hwnd
                )
                comptime RegRidFn = def(Int, UInt32, UInt32) thin abi("C") -> Int32
                var fn_r = self.procs.fn_register_raw_input_devices
                if Pointer(to=fn_r).unsafe_bitcast[RegRidFn]()[unsafe_offset=0](
                    Int(rid.unsafe_ptr()), 1, UInt32(WIN32_RAWINPUTDEVICE_BYTES)
                ) != 0:
                    self.raw_mouse_registered = True
                _ = len(rid)
            if self.procs.fn_show_cursor != 0:
                comptime ShowCurFn = def(Int32) thin abi("C") -> Int32
                var fn_sc = self.procs.fn_show_cursor
                if locked:
                    for _ in range(16):
                        if Pointer(to=fn_sc).unsafe_bitcast[ShowCurFn]()[unsafe_offset=0](Int32(0)) < Int32(0):
                            break
                    self.cursor_hidden = True
                else:
                    for _ in range(16):
                        if Pointer(to=fn_sc).unsafe_bitcast[ShowCurFn]()[unsafe_offset=0](Int32(1)) >= Int32(0):
                            break
                    self.cursor_hidden = False
            if self.procs.fn_clip_cursor != 0:
                comptime ClipFn = def(Int) thin abi("C") -> Int32
                var fn_cc = self.procs.fn_clip_cursor
                if locked and self.procs.fn_get_window_rect != 0:
                    var rect = win32_pack_rect(0, 0, 0, 0)
                    comptime GetRectFn = def(UInt64, Int) thin abi("C") -> Int32
                    var fn_gr = self.procs.fn_get_window_rect
                    if Pointer(to=fn_gr).unsafe_bitcast[GetRectFn]()[unsafe_offset=0](
                        self.hwnd, Int(rect.unsafe_ptr())
                    ) != 0:
                        _ = Pointer(to=fn_cc).unsafe_bitcast[ClipFn]()[unsafe_offset=0](Int(rect.unsafe_ptr()))
                    _ = len(rect)
                else:
                    _ = Pointer(to=fn_cc).unsafe_bitcast[ClipFn]()[unsafe_offset=0](0)

    def apply_raw_mouse_bytes(mut self, raw_buf: List[UInt8], mut input: InputState) -> Bool:
        """Decodes a `WM_INPUT` `RAWINPUT` payload and feeds relative motion when `pointer_locked`."""
        var parsed = win32_parse_raw_mouse_delta(raw_buf)
        if not parsed[0]:
            return False
        if self.pointer_locked:
            input.add_mouse_delta(Float32(parsed[1]), Float32(parsed[2]))
        return True

    def apply_ime_composition(
        mut self,
        preedit_utf16: List[UInt16],
        result_utf16: List[UInt16],
        cursor_cp: Int,
        flags: UInt32,
        mut input: InputState,
    ):
        """Applies decoded `imm32.dll` `WM_IME_COMPOSITION` preedit/commit buffers into `InputState`."""
        if (flags & GCS_RESULTSTR) != 0 and len(result_utf16) > 0:
            var committed = utf16le_to_utf8(result_utf16)
            if committed.byte_length() > 0:
                input.commit_ime_preedit(committed)
        if (flags & GCS_COMPSTR) != 0:
            var pre = utf16le_to_utf8(preedit_utf16)
            input.set_ime_preedit(pre, cursor_cp, 0)

    def poll_xinput_gamepads(mut self, mut input: InputState):
        """Polls up to 4 XInput controllers via cached `xinput1_4.dll` function pointers."""
        comptime if IS_WINDOWS:
            if self.procs.fn_xinput_get_state == 0:
                return
            comptime XInputGetFn = def(UInt32, Int) thin abi("C") -> UInt32
            comptime XInputSetFn = def(UInt32, Int) thin abi("C") -> UInt32
            var fn_get = self.procs.fn_xinput_get_state
            var fn_set = self.procs.fn_xinput_set_state
            var state_buf = List[UInt8](length=WIN32_XINPUT_STATE_BYTES, fill=0)
            for slot in range(MAX_PADS):
                var rc = Pointer(to=fn_get).unsafe_bitcast[XInputGetFn]()[unsafe_offset=0](
                    UInt32(slot), Int(state_buf.unsafe_ptr())
                )
                if rc == 0:
                    _ = win32_parse_xinput_state(slot, state_buf, input)
                    if fn_set != 0:
                        var vib = win32_pack_xinput_vibration(
                            input.pads[slot].rumble_weak, input.pads[slot].rumble_strong
                        )
                        _ = Pointer(to=fn_set).unsafe_bitcast[XInputSetFn]()[unsafe_offset=0](
                            UInt32(slot), Int(vib.unsafe_ptr())
                        )
                        _ = len(vib)
                else:
                    input.pads[slot].connected = False
            _ = len(state_buf)
        else:
            _ = input.uses_legacy_jsdev()

    def query_dxgi_diagnostics(mut self) -> Win32DxgiAdapterInfo:
        """Queries primary DXGI 1.1 adapter metadata via `dxgi.dll` (cached on `self.dxgi_adapter`)."""
        comptime if IS_WINDOWS:
            if self.procs.fn_create_dxgi_factory1 != 0:
                # IID_IDXGIFactory1 = {770AAE78-F26F-4DBA-A829-253C83D1B387}
                var iid = List[UInt8](length=16, fill=0)
                _w32_put32(iid, 0, 0x770AAE78)
                _w32_put16(iid, 4, 0xF26F)
                _w32_put16(iid, 6, 0x4DBA)
                iid[8] = 0xA8
                iid[9] = 0x29
                iid[10] = 0x25
                iid[11] = 0x3C
                iid[12] = 0x83
                iid[13] = 0xD1
                iid[14] = 0xB3
                iid[15] = 0x87
                var factory = 0
                comptime CreateFactoryFn = def(Int, Int) thin abi("C") -> Int32
                var fn_cf = self.procs.fn_create_dxgi_factory1
                var hr = Pointer(to=fn_cf).unsafe_bitcast[CreateFactoryFn]()[unsafe_offset=0](
                    Int(iid.unsafe_ptr()), Int(Pointer(to=factory))
                )
                _ = len(iid)
                if hr >= 0 and factory != 0:
                    var vtbl = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=factory)[unsafe_offset=0]
                    var fn_enum1 = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=vtbl)[unsafe_offset=12]
                    var fn_rel = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=vtbl)[unsafe_offset=2]
                    var adapter = 0
                    comptime EnumFn = def(Int, UInt32, Int) thin abi("C") -> Int32
                    comptime RelFn = def(Int) thin abi("C") -> UInt32
                    if fn_enum1 != 0 and Pointer(to=fn_enum1).unsafe_bitcast[EnumFn]()[unsafe_offset=0](
                        factory, 0, Int(Pointer(to=adapter))
                    ) >= 0 and adapter != 0:
                        var a_vtbl = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=adapter)[unsafe_offset=0]
                        var fn_desc1 = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=a_vtbl)[unsafe_offset=10]
                        var fn_arel = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=a_vtbl)[unsafe_offset=2]
                        var desc_buf = List[UInt8](length=WIN32_DXGI_ADAPTER_DESC1_BYTES, fill=0)
                        comptime DescFn = def(Int, Int) thin abi("C") -> Int32
                        if fn_desc1 != 0 and Pointer(to=fn_desc1).unsafe_bitcast[DescFn]()[unsafe_offset=0](
                            adapter, Int(desc_buf.unsafe_ptr())
                        ) >= 0:
                            self.dxgi_adapter = win32_parse_dxgi_adapter_desc1(desc_buf)
                        _ = len(desc_buf)
                        if fn_arel != 0:
                            _ = Pointer(to=fn_arel).unsafe_bitcast[RelFn]()[unsafe_offset=0](adapter)
                    if fn_rel != 0:
                        _ = Pointer(to=fn_rel).unsafe_bitcast[RelFn]()[unsafe_offset=0](factory)
        return self.dxgi_adapter.copy()

    def apply_dpi_changed_rect(
        mut self, new_dpi: Int, left: Int32, top: Int32, right: Int32, bottom: Int32
    ):
        """Applies `WM_DPICHANGED` DPI & suggested outer window `RECT`, then queries `GetClientRect`
        on live Windows surfaces so `self.width`/`self.height` track client pixels (not outer frame)."""
        if new_dpi > 0:
            self.dpi = max(96, new_dpi)
        var sw = max(1, Int(right - left))
        var sh = max(1, Int(bottom - top))
        var cw = sw
        var ch = sh
        comptime if IS_WINDOWS:
            if self.active() and self.procs.fn_set_window_pos != 0:
                comptime SetPosFn = def(UInt64, UInt64, Int32, Int32, Int32, Int32, UInt32) thin abi("C") -> Int32
                var fn_sp = self.procs.fn_set_window_pos
                _ = Pointer(to=fn_sp).unsafe_bitcast[SetPosFn]()[unsafe_offset=0](
                    self.hwnd, 0, left, top, Int32(sw), Int32(sh), SWP_NOZORDER | SWP_NOACTIVATE
                )
            if self.active() and self.procs.fn_get_client_rect != 0:
                var cr = win32_pack_rect(0, 0, 0, 0)
                comptime GetCliRectFn = def(UInt64, Int) thin abi("C") -> Int32
                var fn_gcr = self.procs.fn_get_client_rect
                if Pointer(to=fn_gcr).unsafe_bitcast[GetCliRectFn]()[unsafe_offset=0](
                    self.hwnd, Int(cr.unsafe_ptr())
                ) != 0:
                    var rw = Int(Int32(_w32_get32(cr, 8)) - Int32(_w32_get32(cr, 0)))
                    var rh = Int(Int32(_w32_get32(cr, 12)) - Int32(_w32_get32(cr, 4)))
                    if rw > 0 and rh > 0:
                        cw = rw
                        ch = rh
                _ = len(cr)
        self.width = cw
        self.height = ch
        self.dib_header = win32_pack_bitmapinfoheader(cw, ch)
        self._push_lifecycle(LIFECYCLE_SURFACE_RESTORED, self.width, self.height, WM_DPICHANGED)

    def _apply_ime_windows(self):
        """Positions Win32 IME composition & candidate windows at the active caret rect."""
        comptime if IS_WINDOWS:
            if not self.active() or self.procs.fn_imm_get_context == 0 or self.procs.fn_imm_release_context == 0:
                return
            comptime ImmGetCtxFn = def(UInt64) thin abi("C") -> UInt64
            comptime ImmRelCtxFn = def(UInt64, UInt64) thin abi("C") -> Int32
            comptime ImmSetFormFn = def(UInt64, Int) thin abi("C") -> Int32
            var fn_gc = self.procs.fn_imm_get_context
            var fn_rc = self.procs.fn_imm_release_context
            var himc = Pointer(to=fn_gc).unsafe_bitcast[ImmGetCtxFn]()[unsafe_offset=0](self.hwnd)
            if himc != 0:
                if self.procs.fn_imm_set_composition_window != 0:
                    var cf = win32_pack_compositionform(
                        Int32(self.ime_caret_x),
                        Int32(self.ime_caret_y),
                        Int32(self.ime_caret_w),
                        Int32(self.ime_caret_h),
                    )
                    var fn_scw = self.procs.fn_imm_set_composition_window
                    _ = Pointer(to=fn_scw).unsafe_bitcast[ImmSetFormFn]()[unsafe_offset=0](
                        himc, Int(cf.unsafe_ptr())
                    )
                    _ = len(cf)
                if self.procs.fn_imm_set_candidate_window != 0:
                    var cand = win32_pack_candidateform(
                        Int32(self.ime_caret_x),
                        Int32(self.ime_caret_y),
                        Int32(self.ime_caret_w),
                        Int32(self.ime_caret_h),
                    )
                    var fn_scand = self.procs.fn_imm_set_candidate_window
                    _ = Pointer(to=fn_scand).unsafe_bitcast[ImmSetFormFn]()[unsafe_offset=0](
                        himc, Int(cand.unsafe_ptr())
                    )
                    _ = len(cand)
                _ = Pointer(to=fn_rc).unsafe_bitcast[ImmRelCtxFn]()[unsafe_offset=0](self.hwnd, himc)

    def set_text_input(
        mut self,
        wanted: Bool,
        x: Float32 = 0.0,
        y: Float32 = 0.0,
        w: Float32 = 1.0,
        h: Float32 = 16.0,
    ):
        """Updates Win32 IME focus state and caret rect, flushing `ImmSetCompositionWindow`/`ImmSetCandidateWindow`."""
        self.ime_active = wanted
        if wanted:
            self.ime_caret_x = max(0, Int(x))
            self.ime_caret_y = max(0, Int(y))
            self.ime_caret_w = max(1, Int(w))
            self.ime_caret_h = max(1, Int(h))
            self._apply_ime_windows()

    def set_cursor_shape(mut self, shape: Int) -> Bool:
        """Applies a platform cursor shape via Win32 `LoadCursorW` + `SetCursor`."""
        var eff = shape if shape > 0 else 1
        self.cursor_shape = eff
        comptime if IS_WINDOWS:
            if self.active() and self.procs.fn_load_cursor != 0 and self.procs.fn_set_cursor != 0:
                var idc = win32_cursor_shape_to_idc(eff)
                comptime LoadCurFn = def(UInt64, Int) thin abi("C") -> UInt64
                comptime SetCurFn = def(UInt64) thin abi("C") -> UInt64
                var fn_lc = self.procs.fn_load_cursor
                var fn_sc = self.procs.fn_set_cursor
                var hc = Pointer(to=fn_lc).unsafe_bitcast[LoadCurFn]()[unsafe_offset=0](0, idc)
                if hc != 0:
                    self.cached_hcursor = hc
                    if self.wndproc_state_ptr != 0:
                        Pointer[UInt64, origin=MutAnyOrigin](
                            unsafe_from_address=self.wndproc_state_ptr + 40
                        )[unsafe_offset=0] = hc
                    _ = Pointer(to=fn_sc).unsafe_bitcast[SetCurFn]()[unsafe_offset=0](hc)
                    return True
        return False

    def process_win32_message(
        mut self, msg: Int, wparam: UInt64, lparam: Int64, mut input: InputState
    ):
        """Translates a Win32 message (`WM_*`) into `Win32Window` and `InputState` updates."""
        if msg == WM_CLOSE or msg == WM_DESTROY or msg == WM_QUIT:
            self.close_requested = True
            self._push_lifecycle(LIFECYCLE_TERMINATE, self.width, self.height, msg)
            return
        if msg == WM_SIZE:
            var w = Int(UInt64(lparam) & 0xFFFF)
            var h = Int((UInt64(lparam) >> 16) & 0xFFFF)
            if wparam == SIZE_MINIMIZED or (w == 0 and h == 0):
                self._push_lifecycle(LIFECYCLE_PAUSE, self.width, self.height, Int(SIZE_MINIMIZED))
                self._push_lifecycle(LIFECYCLE_SURFACE_LOST, 0, 0, Int(SIZE_MINIMIZED))
                return
            self.width = max(1, w)
            self.height = max(1, h)
            self.dib_header = win32_pack_bitmapinfoheader(self.width, self.height)
            self._push_lifecycle(LIFECYCLE_SURFACE_RESTORED, self.width, self.height, 0)
            return
        if msg == WM_ACTIVATEAPP:
            if wparam == 0:
                self.focused = False
                self._push_lifecycle(LIFECYCLE_PAUSE, self.width, self.height, WM_ACTIVATEAPP)
            else:
                self.focused = True
                self._push_lifecycle(LIFECYCLE_RESUME, self.width, self.height, WM_ACTIVATEAPP)
            return
        if msg == WM_DPICHANGED:
            var new_dpi = Int(wparam & 0xFFFF)
            if new_dpi > 0:
                self.dpi = max(96, new_dpi)
            comptime if IS_WINDOWS:
                if lparam != 0:
                    var rp = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=Int(lparam))
                    self.apply_dpi_changed_rect(
                        self.dpi,
                        rp[unsafe_offset=0],
                        rp[unsafe_offset=1],
                        rp[unsafe_offset=2],
                        rp[unsafe_offset=3],
                    )
                    return
            return
        if msg == WM_SETFOCUS:
            self.focused = True
            self._push_lifecycle(LIFECYCLE_RESUME, self.width, self.height, WM_SETFOCUS)
            return
        if msg == WM_KILLFOCUS:
            self.focused = False
            self.high_surrogate = 0
            if self.pointer_locked:
                self.set_pointer_lock(False)
            self._push_lifecycle(LIFECYCLE_PAUSE, self.width, self.height, WM_KILLFOCUS)
            return
        if msg == WM_IME_STARTCOMPOSITION:
            self._apply_ime_windows()
            input.set_ime_preedit(String(""), 0, 0)
            return
        if msg == WM_IME_ENDCOMPOSITION:
            input.clear_ime_preedit()
            return
        if msg == WM_IME_COMPOSITION:
            self._apply_ime_windows()
            comptime if IS_WINDOWS:
                if (
                    self.procs.fn_imm_get_context != 0
                    and self.procs.fn_imm_release_context != 0
                    and self.procs.fn_imm_get_composition_string != 0
                ):
                    comptime ImmGetCtxFn = def(UInt64) thin abi("C") -> UInt64
                    comptime ImmRelCtxFn = def(UInt64, UInt64) thin abi("C") -> Int32
                    comptime ImmGetStrFn = def(UInt64, UInt32, Int, UInt32) thin abi("C") -> Int32
                    var fn_gc = self.procs.fn_imm_get_context
                    var fn_rc = self.procs.fn_imm_release_context
                    var fn_gs = self.procs.fn_imm_get_composition_string
                    var himc = Pointer(to=fn_gc).unsafe_bitcast[ImmGetCtxFn]()[unsafe_offset=0](self.hwnd)
                    if himc != 0:
                        var flags = UInt32(UInt64(lparam) & 0xFFFFFFFF)
                        var res_u16 = List[UInt16]()
                        var pre_u16 = List[UInt16]()
                        var cursor_cp = -1
                        if (flags & GCS_CURSORPOS) != 0:
                            var cp = Int(Pointer(to=fn_gs).unsafe_bitcast[ImmGetStrFn]()[unsafe_offset=0](himc, GCS_CURSORPOS, 0, 0))
                            if cp >= 0:
                                cursor_cp = cp
                        if (flags & GCS_RESULTSTR) != 0:
                            var nbytes = Int(Pointer(to=fn_gs).unsafe_bitcast[ImmGetStrFn]()[unsafe_offset=0](himc, GCS_RESULTSTR, 0, 0))
                            if nbytes > 0 and nbytes < 65536:
                                res_u16.resize(nbytes // 2, UInt16(0))
                                _ = Pointer(to=fn_gs).unsafe_bitcast[ImmGetStrFn]()[unsafe_offset=0](
                                    himc, GCS_RESULTSTR, Int(res_u16.unsafe_ptr()), UInt32(nbytes)
                                )
                        if (flags & GCS_COMPSTR) != 0:
                            var nbytes = Int(Pointer(to=fn_gs).unsafe_bitcast[ImmGetStrFn]()[unsafe_offset=0](himc, GCS_COMPSTR, 0, 0))
                            if nbytes > 0 and nbytes < 65536:
                                pre_u16.resize(nbytes // 2, UInt16(0))
                                _ = Pointer(to=fn_gs).unsafe_bitcast[ImmGetStrFn]()[unsafe_offset=0](
                                    himc, GCS_COMPSTR, Int(pre_u16.unsafe_ptr()), UInt32(nbytes)
                                )
                        self.apply_ime_composition(pre_u16, res_u16, cursor_cp, flags, input)
                        _ = Pointer(to=fn_rc).unsafe_bitcast[ImmRelCtxFn]()[unsafe_offset=0](self.hwnd, himc)
            return
        if msg == WM_SETCURSOR:
            var ht = Int(UInt64(lparam) & 0xFFFF)
            if ht == HTCLIENT:
                comptime if IS_WINDOWS:
                    if self.active() and self.procs.fn_set_cursor != 0 and self.cached_hcursor != 0:
                        comptime SetCurFn = def(UInt64) thin abi("C") -> UInt64
                        var fn_sc = self.procs.fn_set_cursor
                        _ = Pointer(to=fn_sc).unsafe_bitcast[SetCurFn]()[unsafe_offset=0](self.cached_hcursor)
            return
        if msg == WM_INPUT:
            comptime if IS_WINDOWS:
                if self.procs.fn_get_raw_input_data != 0:
                    comptime GetRidFn = def(Int64, UInt32, Int, Int, UInt32) thin abi("C") -> UInt32
                    var fn_rid = self.procs.fn_get_raw_input_data
                    var sz: UInt32 = 0
                    _ = Pointer(to=fn_rid).unsafe_bitcast[GetRidFn]()[unsafe_offset=0](
                        lparam, RID_INPUT, 0, Int(Pointer(to=sz)), UInt32(WIN32_RAWINPUT_HEADER_BYTES)
                    )
                    if sz >= UInt32(WIN32_RAWINPUT_MOUSE_BYTES) and sz <= UInt32(1024):
                        var rbuf = List[UInt8](length=Int(sz), fill=0)
                        var got = Pointer(to=fn_rid).unsafe_bitcast[GetRidFn]()[unsafe_offset=0](
                            lparam, RID_INPUT, Int(rbuf.unsafe_ptr()), Int(Pointer(to=sz)), UInt32(WIN32_RAWINPUT_HEADER_BYTES)
                        )
                        if got >= UInt32(WIN32_RAWINPUT_MOUSE_BYTES):
                            _ = self.apply_raw_mouse_bytes(rbuf, input)
            return
        if msg == WM_DROPFILES:
            comptime if IS_WINDOWS:
                if self.procs.fn_drag_query_file != 0 and self.procs.fn_drag_finish != 0:
                    comptime DragQueryFn = def(UInt64, UInt32, Int, UInt32) thin abi("C") -> UInt32
                    comptime DragFinishFn = def(UInt64) thin abi("C") -> None
                    var fn_dq = self.procs.fn_drag_query_file
                    var fn_df = self.procs.fn_drag_finish
                    var count = Int(Pointer(to=fn_dq).unsafe_bitcast[DragQueryFn]()[unsafe_offset=0](wparam, 0xFFFFFFFF, 0, 0))
                    for fi in range(min(count, 64)):
                        var chars = Int(Pointer(to=fn_dq).unsafe_bitcast[DragQueryFn]()[unsafe_offset=0](wparam, UInt32(fi), 0, 0))
                        if chars > 0 and chars < 32768:
                            var wbuf = List[UInt16](length=chars + 1, fill=0)
                            _ = Pointer(to=fn_dq).unsafe_bitcast[DragQueryFn]()[unsafe_offset=0](
                                wparam, UInt32(fi), Int(wbuf.unsafe_ptr()), UInt32(chars + 1)
                            )
                            var path = utf16le_to_utf8(wbuf)
                            if path.byte_length() > 0:
                                self.pending_dropped_files.append(path)
                                input.push_dropped_file(path)
                    Pointer(to=fn_df).unsafe_bitcast[DragFinishFn]()[unsafe_offset=0](wparam)
            return
        if msg == WM_KEYDOWN or msg == WM_SYSKEYDOWN:
            var fk = win32_resolve_vk(Int(wparam & 0xFFFF), lparam)
            if fk >= 0:
                input.set_key(fk, True)
            return
        if msg == WM_KEYUP or msg == WM_SYSKEYUP:
            var fk = win32_resolve_vk(Int(wparam & 0xFFFF), lparam)
            if fk >= 0:
                input.set_key(fk, False)
            return
        if msg == WM_CHAR:
            var unit = Int(wparam & 0xFFFF)
            if unit >= 0xD800 and unit <= 0xDBFF:
                self.high_surrogate = UInt16(unit)
                return
            if unit >= 0xDC00 and unit <= 0xDFFF:
                if self.high_surrogate != 0:
                    var hi = Int(self.high_surrogate)
                    self.high_surrogate = 0
                    var cp = 0x10000 + ((hi - 0xD800) << 10) + (unit - 0xDC00)
                    var utf8 = List[UInt8](capacity=4)
                    encode_codepoint(utf8, cp)
                    input.push_text_utf8(String(unsafe_from_utf8=utf8))
                return
            self.high_surrogate = 0
            if unit >= 0x20 and unit != 0x7F:
                var utf8 = List[UInt8](capacity=4)
                encode_codepoint(utf8, unit)
                input.push_text_utf8(String(unsafe_from_utf8=utf8))
            return
        if msg == WM_UNICHAR:
            if wparam == UNICODE_NOCHAR:
                return
            var cp = Int(wparam & 0x1FFFFF)
            if cp >= 0x20 and cp != 0x7F:
                var utf8 = List[UInt8](capacity=4)
                encode_codepoint(utf8, cp)
                input.push_text_utf8(String(unsafe_from_utf8=utf8))
            return
        if msg == WM_MOUSEMOVE:
            # GET_X_LPARAM / GET_Y_LPARAM: signed 16-bit client coordinates
            var raw_u = UInt64(lparam)
            var sx = Int(Int16(UInt16(raw_u & 0xFFFF)))
            var sy = Int(Int16(UInt16((raw_u >> 16) & 0xFFFF)))
            input.move_mouse(Float32(sx), Float32(sy))
            return
        if msg == WM_LBUTTONDOWN:
            input.set_mouse(0, True)
            return
        if msg == WM_LBUTTONUP:
            input.set_mouse(0, False)
            return
        if msg == WM_RBUTTONDOWN:
            input.set_mouse(1, True)
            return
        if msg == WM_RBUTTONUP:
            input.set_mouse(1, False)
            return
        if msg == WM_MBUTTONDOWN:
            input.set_mouse(2, True)
            return
        if msg == WM_MBUTTONUP:
            input.set_mouse(2, False)
            return
        if msg == WM_MOUSEWHEEL:
            var delta = Int(Int16(UInt16((wparam >> 16) & 0xFFFF)))
            input.wheel += Float32(delta) / Float32(120.0)
            return
        if msg == WM_MOUSEHWHEEL:
            var delta = Int(Int16(UInt16((wparam >> 16) & 0xFFFF)))
            input.wheel_x += Float32(delta) / Float32(120.0)
            return

    def _drain_wndproc_ring(mut self, mut input: InputState) -> Int:
        """Drains non-queued Win32 `WndProc` messages forwarded by `_win32_wndproc_trampoline`."""
        if self.wndproc_state_ptr == 0:
            return 0
        var w_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.wndproc_state_ptr + 48)
        var r_ptr = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.wndproc_state_ptr + 52)
        var w = Int(w_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        var r = Int(r_ptr[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        var drained = 0
        while r < w:
            var slot_addr = self.wndproc_state_ptr + _W32_STATE_HDR_BYTES + (r % _W32_RING_CAP) * _W32_RING_SLOT_BYTES
            var m_id = Int(Pointer[UInt32, origin=ImmutAnyOrigin](unsafe_from_address=slot_addr)[unsafe_offset=0])
            var flags = Pointer[UInt32, origin=ImmutAnyOrigin](unsafe_from_address=slot_addr + 4)[unsafe_offset=0]
            var wp = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=slot_addr + 8)[unsafe_offset=0]
            var lp = Pointer[Int64, origin=ImmutAnyOrigin](unsafe_from_address=slot_addr + 16)[unsafe_offset=0]
            var rl = Pointer[Int32, origin=ImmutAnyOrigin](unsafe_from_address=slot_addr + 24)[unsafe_offset=0]
            var rt = Pointer[Int32, origin=ImmutAnyOrigin](unsafe_from_address=slot_addr + 28)[unsafe_offset=0]
            var rr = Pointer[Int32, origin=ImmutAnyOrigin](unsafe_from_address=slot_addr + 32)[unsafe_offset=0]
            var rb = Pointer[Int32, origin=ImmutAnyOrigin](unsafe_from_address=slot_addr + 36)[unsafe_offset=0]
            r += 1
            r_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(r))
            if m_id == WM_DPICHANGED and flags != UInt32(0):
                self.apply_dpi_changed_rect(Int(wp & 0xFFFF), rl, rt, rr, rb)
            else:
                self.process_win32_message(m_id, wp, lp, input)
            drained += 1
        return drained

    def poll_events(mut self, mut input: InputState):
        comptime if IS_WINDOWS:
            if not self.active() or self.user32_lib == 0:
                return
            if self.wndproc_state_ptr != 0:
                var flag = Pointer[Atomic[Int32], origin=MutAnyOrigin](
                    unsafe_from_address=self.wndproc_state_ptr
                )[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
                if flag != 0:
                    self.close_requested = True
            _ = self._drain_wndproc_ring(input)
            var fn_peek = self.procs.fn_peek_message
            var fn_trans = self.procs.fn_translate_message
            var fn_disp = self.procs.fn_dispatch_message
            if fn_peek == 0:
                return
            comptime PeekFn = def(Int, UInt64, UInt32, UInt32, UInt32) thin abi("C") -> Int32
            comptime TransFn = def(Int) thin abi("C") -> Int32
            comptime DispFn = def(Int) thin abi("C") -> Int64
            var msg_buf = List[UInt8](length=WIN32_MSG_BYTES, fill=0)
            var msg_ptr = Int(msg_buf.unsafe_ptr())
            for _ in range(256):
                var has_msg = Pointer(to=fn_peek).unsafe_bitcast[PeekFn]()[unsafe_offset=0](
                    msg_ptr, UInt64(0), 0, 0, PM_REMOVE
                )
                if has_msg == 0:
                    break
                var m_id = Int(_w32_get32(msg_buf, 8))
                var wp = _w32_get64(msg_buf, 16)
                var lp = Int64(_w32_get64(msg_buf, 24))
                if not _win32_is_wndproc_forwarded_msg(m_id):
                    self.process_win32_message(m_id, wp, lp, input)
                if fn_trans != 0:
                    _ = Pointer(to=fn_trans).unsafe_bitcast[TransFn]()[unsafe_offset=0](msg_ptr)
                if fn_disp != 0:
                    _ = Pointer(to=fn_disp).unsafe_bitcast[DispFn]()[unsafe_offset=0](msg_ptr)
            _ = len(msg_buf)
            _ = self._drain_wndproc_ring(input)
            self.poll_xinput_gamepads(input)
            if self.wndproc_state_ptr != 0:
                var flag = Pointer[Atomic[Int32], origin=MutAnyOrigin](
                    unsafe_from_address=self.wndproc_state_ptr
                )[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
                if flag != 0:
                    self.close_requested = True
        else:
            _ = self._drain_wndproc_ring(input)
            _ = input.uses_legacy_jsdev()

    def present_argb(mut self, pixels: List[UInt32], width: Int, height: Int):
        comptime if IS_WINDOWS:
            if (
                not self.active()
                or self.hdc == 0
                or self.gdi32_lib == 0
                or width <= 0
                or height <= 0
                or len(pixels) < width * height
            ):
                return
            var fn_stretch = self.procs.fn_stretch_dibits
            if fn_stretch == 0:
                return
            var bmi = win32_pack_bitmapinfoheader(width, height)
            comptime StretchFn = def(
                UInt64, Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int, Int, UInt32, UInt32
            ) thin abi("C") -> Int32
            _ = Pointer(to=fn_stretch).unsafe_bitcast[StretchFn]()[unsafe_offset=0](
                self.hdc,
                0,
                0,
                Int32(self.width),
                Int32(self.height),
                0,
                0,
                Int32(width),
                Int32(height),
                Int(pixels.unsafe_ptr()),
                Int(bmi.unsafe_ptr()),
                DIB_RGB_COLORS,
                SRCCOPY,
            )
            _ = len(bmi)
        else:
            pass

    def resize(mut self, width: Int, height: Int):
        """Resizes the Win32 window via `SetWindowPos` preserving origin & z-order (#031)."""
        var w = max(1, width)
        var h = max(1, height)
        self.width = w
        self.height = h
        comptime if IS_WINDOWS:
            if self.active() and self.procs.fn_set_window_pos != 0:
                var fn_set_pos = self.procs.fn_set_window_pos
                comptime SetPosFn = def(UInt64, UInt64, Int32, Int32, Int32, Int32, UInt32) thin abi("C") -> Int32
                _ = Pointer(to=fn_set_pos).unsafe_bitcast[SetPosFn]()[unsafe_offset=0](
                    self.hwnd, 0, Int32(0), Int32(0), Int32(w), Int32(h), SWP_NOMOVE | SWP_NOZORDER
                )

    def toggle_fullscreen(mut self):
        self.fullscreen = not self.fullscreen
        comptime if IS_WINDOWS:
            if not self.active() or self.user32_lib == 0:
                return
            var fn_get_long = self.procs.fn_get_window_long_ptr
            var fn_set_long = self.procs.fn_set_window_long_ptr
            var fn_set_pos = self.procs.fn_set_window_pos
            if fn_get_long == 0 or fn_set_long == 0 or fn_set_pos == 0:
                return
            comptime GetLongFn = def(UInt64, Int32) thin abi("C") -> Int64
            comptime SetLongFn = def(UInt64, Int32, Int64) thin abi("C") -> Int64
            comptime SetPosFn = def(UInt64, UInt64, Int32, Int32, Int32, Int32, UInt32) thin abi("C") -> Int32
            var style = UInt32(Pointer(to=fn_get_long).unsafe_bitcast[GetLongFn]()[unsafe_offset=0](self.hwnd, GWL_STYLE))
            if self.fullscreen:
                self.saved_style = style
                # Save pre-fullscreen window rect so exiting fullscreen restores exact monitor position & size.
                if self.procs.fn_get_window_rect != 0:
                    var rbuf = win32_pack_rect(0, 0, 0, 0)
                    comptime GetRectFn = def(UInt64, Int) thin abi("C") -> Int32
                    var fn_gr = self.procs.fn_get_window_rect
                    if Pointer(to=fn_gr).unsafe_bitcast[GetRectFn]()[unsafe_offset=0](
                        self.hwnd, Int(rbuf.unsafe_ptr())
                    ) != 0:
                        self.saved_rect[0] = Int32(_w32_get32(rbuf, 0))
                        self.saved_rect[1] = Int32(_w32_get32(rbuf, 4))
                        self.saved_rect[2] = Int32(_w32_get32(rbuf, 8))
                        self.saved_rect[3] = Int32(_w32_get32(rbuf, 12))
                    _ = len(rbuf)
                var mon_x = Int32(0)
                var mon_y = Int32(0)
                var mon_w = Int32(self.width)
                var mon_h = Int32(self.height)
                if self.procs.fn_monitor_from_window != 0 and self.procs.fn_get_monitor_info != 0:
                    comptime MonFromWinFn = def(UInt64, UInt32) thin abi("C") -> UInt64
                    comptime GetMonInfoFn = def(UInt64, Int) thin abi("C") -> Int32
                    var fn_mfw = self.procs.fn_monitor_from_window
                    var fn_gmi = self.procs.fn_get_monitor_info
                    var hmon = Pointer(to=fn_mfw).unsafe_bitcast[MonFromWinFn]()[unsafe_offset=0](
                        self.hwnd, MONITOR_DEFAULTTONEAREST
                    )
                    if hmon != 0:
                        var mi = win32_pack_monitorinfo()
                        if Pointer(to=fn_gmi).unsafe_bitcast[GetMonInfoFn]()[unsafe_offset=0](
                            hmon, Int(mi.unsafe_ptr())
                        ) != 0:
                            var mr = win32_parse_monitorinfo_rect(mi)
                            mon_x = mr[0]
                            mon_y = mr[1]
                            mon_w = max(Int32(1), mr[2] - mr[0])
                            mon_h = max(Int32(1), mr[3] - mr[1])
                        _ = len(mi)
                _ = Pointer(to=fn_set_long).unsafe_bitcast[SetLongFn]()[unsafe_offset=0](
                    self.hwnd, GWL_STYLE, Int64((style & ~WS_OVERLAPPEDWINDOW) | WS_POPUP)
                )
                _ = Pointer(to=fn_set_pos).unsafe_bitcast[SetPosFn]()[unsafe_offset=0](
                    self.hwnd, 0, mon_x, mon_y, mon_w, mon_h, SWP_NOOWNERZORDER | SWP_FRAMECHANGED
                )
            else:
                _ = Pointer(to=fn_set_long).unsafe_bitcast[SetLongFn]()[unsafe_offset=0](
                    self.hwnd, GWL_STYLE, Int64(self.saved_style | WS_OVERLAPPEDWINDOW)
                )
                var rx = self.saved_rect[0]
                var ry = self.saved_rect[1]
                var rw = max(Int32(1), self.saved_rect[2] - self.saved_rect[0])
                var rh = max(Int32(1), self.saved_rect[3] - self.saved_rect[1])
                if rw <= Int32(1) or rh <= Int32(1):
                    rw = Int32(self.width)
                    rh = Int32(self.height)
                _ = Pointer(to=fn_set_pos).unsafe_bitcast[SetPosFn]()[unsafe_offset=0](
                    self.hwnd, 0, rx, ry, rw, rh, SWP_NOOWNERZORDER | SWP_FRAMECHANGED
                )

    def poll_lifecycle_event(mut self) -> LifecycleEvent:
        if len(self.lifecycle_queue) == 0:
            return LifecycleEvent()
        var ev = self.lifecycle_queue[0]
        var next_q = List[LifecycleEvent](capacity=max(0, len(self.lifecycle_queue) - 1))
        for i in range(1, len(self.lifecycle_queue)):
            next_q.append(self.lifecycle_queue[i])
        self.lifecycle_queue = next_q^
        return ev

    def safe_area_insets(self) -> SafeAreaInsets:
        return self.safe_insets

    def thermal_power_state(self) -> ThermalPowerState:
        return self.thermal_state

    def set_virtual_keyboard(mut self, visible: Bool, input_type: Int = VKB_TYPE_TEXT):
        _ = input_type
        self.vkb_visible = visible

    def virtual_keyboard_visible(self) -> Bool:
        return self.vkb_visible

    def should_close(self) -> Bool:
        return self.close_requested

    def framebuffer_size(self) -> Tuple[Int, Int]:
        return (max(1, self.width), max(1, self.height))

    def content_scale(self) -> Float32:
        return max(Float32(1.0), Float32(self.dpi) / Float32(96.0))

    def clipboard_set(mut self, text: String):
        self.clipboard_text = text
        self.clipboard_owned = True
        comptime if IS_WINDOWS:
            if self.user32_lib == 0 or self.kernel32_lib == 0:
                return
            var fn_open = _win32_get_proc(self.user32_lib, "OpenClipboard")
            var fn_empty = _win32_get_proc(self.user32_lib, "EmptyClipboard")
            var fn_set = _win32_get_proc(self.user32_lib, "SetClipboardData")
            var fn_close = _win32_get_proc(self.user32_lib, "CloseClipboard")
            var fn_alloc = _win32_get_proc(self.kernel32_lib, "GlobalAlloc")
            var fn_lock = _win32_get_proc(self.kernel32_lib, "GlobalLock")
            var fn_unlock = _win32_get_proc(self.kernel32_lib, "GlobalUnlock")
            if (
                fn_open == 0
                or fn_empty == 0
                or fn_set == 0
                or fn_close == 0
                or fn_alloc == 0
                or fn_lock == 0
                or fn_unlock == 0
            ):
                return
            var units = utf8_to_utf16le(text, True)
            var byte_len = len(units) * 2
            comptime OpenFn = def(UInt64) thin abi("C") -> Int32
            if Pointer(to=fn_open).unsafe_bitcast[OpenFn]()[unsafe_offset=0](self.hwnd) == 0:
                return
            comptime EmptyFn = def() thin abi("C") -> Int32
            _ = Pointer(to=fn_empty).unsafe_bitcast[EmptyFn]()[unsafe_offset=0]()
            comptime AllocFn = def(UInt32, Int) thin abi("C") -> UInt64
            var hmem = Pointer(to=fn_alloc).unsafe_bitcast[AllocFn]()[unsafe_offset=0](
                GMEM_MOVEABLE, byte_len
            )
            if hmem != 0:
                comptime LockFn = def(UInt64) thin abi("C") -> Int
                comptime UnlockFn = def(UInt64) thin abi("C") -> Int32
                comptime SetFn = def(UInt32, UInt64) thin abi("C") -> UInt64
                var dst = Pointer(to=fn_lock).unsafe_bitcast[LockFn]()[unsafe_offset=0](hmem)
                if dst != 0:
                    _ = external_call["memcpy", Int](dst, Int(units.unsafe_ptr()), Int64(byte_len))
                    _ = Pointer(to=fn_unlock).unsafe_bitcast[UnlockFn]()[unsafe_offset=0](hmem)
                    _ = Pointer(to=fn_set).unsafe_bitcast[SetFn]()[unsafe_offset=0](
                        CF_UNICODETEXT, hmem
                    )
            _ = len(units)
            comptime CloseFn = def() thin abi("C") -> Int32
            _ = Pointer(to=fn_close).unsafe_bitcast[CloseFn]()[unsafe_offset=0]()

    def clipboard_get(mut self) -> String:
        comptime if IS_WINDOWS:
            if self.user32_lib != 0 and self.kernel32_lib != 0:
                var fn_open = _win32_get_proc(self.user32_lib, "OpenClipboard")
                var fn_get = _win32_get_proc(self.user32_lib, "GetClipboardData")
                var fn_close = _win32_get_proc(self.user32_lib, "CloseClipboard")
                var fn_lock = _win32_get_proc(self.kernel32_lib, "GlobalLock")
                var fn_unlock = _win32_get_proc(self.kernel32_lib, "GlobalUnlock")
                if fn_open != 0 and fn_get != 0 and fn_close != 0 and fn_lock != 0 and fn_unlock != 0:
                    comptime OpenFn = def(UInt64) thin abi("C") -> Int32
                    if Pointer(to=fn_open).unsafe_bitcast[OpenFn]()[unsafe_offset=0](self.hwnd) != 0:
                        comptime GetFn = def(UInt32) thin abi("C") -> UInt64
                        var hmem = Pointer(to=fn_get).unsafe_bitcast[GetFn]()[unsafe_offset=0](CF_UNICODETEXT)
                        var out = String()
                        if hmem != 0:
                            comptime LockFn = def(UInt64) thin abi("C") -> Int
                            comptime UnlockFn = def(UInt64) thin abi("C") -> Int32
                            var ptr = Pointer(to=fn_lock).unsafe_bitcast[LockFn]()[unsafe_offset=0](hmem)
                            if ptr != 0:
                                out = utf16le_ptr_to_utf8(ptr)
                                _ = Pointer(to=fn_unlock).unsafe_bitcast[UnlockFn]()[unsafe_offset=0](hmem)
                        comptime CloseFn = def() thin abi("C") -> Int32
                        _ = Pointer(to=fn_close).unsafe_bitcast[CloseFn]()[unsafe_offset=0]()
                        return out
        return self.clipboard_text

    def presents_on_gpu(self) -> Bool:
        return self.gpu_swapchain != 0

    def attach_vulkan(
        mut self,
        mut vk: VulkanGpu,
        width: Int = 0,
        height: Int = 0,
        prefer_mailbox: Bool = True,
        prefer_hdr10: Bool = False,
    ) -> SwapchainHandle:
        var sw = width if width > 0 else self.width
        var sh = height if height > 0 else self.height
        var sc = vk.attach_win32_surface(
            self.hwnd,
            self.hinstance,
            width=sw,
            height=sh,
            prefer_mailbox=prefer_mailbox,
            prefer_hdr10=prefer_hdr10,
        )
        self.gpu_swapchain = UInt64(sc.vk_swapchain)
        return sc^

    def detach_vulkan(mut self, mut vk: VulkanGpu) -> Bool:
        vk.close_swapchain()
        self.gpu_swapchain = 0
        return self.active()

    def shutdown(mut self):
        comptime if IS_WINDOWS:
            if self.hwnd != 0 and self.hdc != 0 and self.user32_lib != 0:
                var fn_rel = _win32_get_proc(self.user32_lib, "ReleaseDC")
                if fn_rel != 0:
                    comptime RelFn = def(UInt64, UInt64) thin abi("C") -> Int32
                    _ = Pointer(to=fn_rel).unsafe_bitcast[RelFn]()[unsafe_offset=0](self.hwnd, self.hdc)
            if self.hwnd != 0 and self.user32_lib != 0:
                var fn_set_long = _win32_get_proc(self.user32_lib, "SetWindowLongPtrW")
                if fn_set_long != 0:
                    comptime SetLongPtrFn = def(UInt64, Int32, Int64) thin abi("C") -> Int64
                    _ = Pointer(to=fn_set_long).unsafe_bitcast[SetLongPtrFn]()[unsafe_offset=0](
                        self.hwnd, GWLP_USERDATA, Int64(0)
                    )
                var fn_dest = _win32_get_proc(self.user32_lib, "DestroyWindow")
                if fn_dest != 0:
                    comptime DestFn = def(UInt64) thin abi("C") -> Int32
                    _ = Pointer(to=fn_dest).unsafe_bitcast[DestFn]()[unsafe_offset=0](self.hwnd)
            _win32_free_dll(self.shell32_lib)
            _win32_free_dll(self.dxgi_lib)
            _win32_free_dll(self.xinput_lib)
            _win32_free_dll(self.imm32_lib)
            _win32_free_dll(self.shcore_lib)
            _win32_free_dll(self.gdi32_lib)
            _win32_free_dll(self.user32_lib)
            _win32_free_dll(self.kernel32_lib)
        if self.wndproc_state_ptr != 0:
            external_call["free", NoneType](self.wndproc_state_ptr)
        self.hwnd = 0
        self.hinstance = 0
        self.hdc = 0
        self.user32_lib = 0
        self.gdi32_lib = 0
        self.kernel32_lib = 0
        self.shcore_lib = 0
        self.imm32_lib = 0
        self.xinput_lib = 0
        self.dxgi_lib = 0
        self.shell32_lib = 0
        self.procs = Win32ProcTable()
        self.raw_mouse_registered = False
        self.lifecycle_queue.clear()
        self.vkb_visible = False
        self.gpu_swapchain = 0
        self.wndproc_state_ptr = 0
        self.active_flag = False
        self.close_requested = False
        self.high_surrogate = 0
        self.pending_text_utf8 = ""
        self.pending_dropped_files = List[String]()
        self.dpi = 96
        self.fullscreen = False
        self.focused = True
        self.pointer_locked = False
        self.cursor_hidden = False
        self.cursor_shape = 1
        self.cached_hcursor = 0
        self.ime_active = False
        self.ime_caret_x = 0
        self.ime_caret_y = 0
        self.ime_caret_w = 1
        self.ime_caret_h = 16
