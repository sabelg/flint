"""Pure-Mojo macOS Cocoa / AppKit / CAMetalLayer window & Vulkan WSI backend (`flint.platform.macos_window`).

Zero C/C++ wrapper libraries: talks directly to `libobjc.A.dylib`, `AppKit.framework`,
`QuartzCore.framework`, and `CoreGraphics.framework` via `objc_msgSend` when compiled
for macOS (respecting `objc_msgSend_stret` on x86_64 for `NSRect`-returning selectors),
while keeping Cocoa geometry, `NSEvent` decoding, and AppKit Y-flip helpers testable
on Linux.
"""
from std.atomic import Atomic, Ordering
from std.collections import List
from std.ffi import external_call
from std.math import isfinite, max, min
from std.memory import bitcast
from std.sys.info import CompilationTarget
from flint.platform.dynlib import dl_open, dl_sym, dl_close
from flint.platform.input import (
    InputState,
    MAX_PADS,
    PAD_A,
    PAD_AXIS_DPAD_X,
    PAD_AXIS_DPAD_Y,
    PAD_AXIS_LEFT_X,
    PAD_AXIS_LEFT_Y,
    PAD_AXIS_LT,
    PAD_AXIS_RIGHT_X,
    PAD_AXIS_RIGHT_Y,
    PAD_AXIS_RT,
    PAD_B,
    PAD_BACK,
    PAD_GUIDE,
    PAD_LB,
    PAD_LEFT_STICK,
    PAD_RB,
    PAD_RIGHT_STICK,
    PAD_START,
    PAD_X,
    PAD_Y,
    VENDOR_ID_NINTENDO,
    VENDOR_ID_SONY,
)
from flint.platform.os import TARGET_OS_IOS, current_target_os, get_time, os_sleep_ms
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
from flint.core.utf8 import decode_utf8, encode_codepoint

# NSEventType constants (AppKit NSEvent.h)
comptime NS_EVENT_LEFT_MOUSE_DOWN: Int = 1
comptime NS_EVENT_LEFT_MOUSE_UP: Int = 2
comptime NS_EVENT_RIGHT_MOUSE_DOWN: Int = 3
comptime NS_EVENT_RIGHT_MOUSE_UP: Int = 4
comptime NS_EVENT_MOUSE_MOVED: Int = 5
comptime NS_EVENT_LEFT_MOUSE_DRAGGED: Int = 6
comptime NS_EVENT_RIGHT_MOUSE_DRAGGED: Int = 7
comptime NS_EVENT_KEY_DOWN: Int = 10
comptime NS_EVENT_KEY_UP: Int = 11
comptime NS_EVENT_FLAGS_CHANGED: Int = 12
comptime NS_EVENT_SCROLL_WHEEL: Int = 22
comptime NS_EVENT_OTHER_MOUSE_DOWN: Int = 25
comptime NS_EVENT_OTHER_MOUSE_UP: Int = 26
comptime NS_EVENT_OTHER_MOUSE_DRAGGED: Int = 27

# NSEventModifierFlags
comptime NS_MOD_CAPS_LOCK: UInt64 = 1 << 16
comptime NS_MOD_SHIFT: UInt64 = 1 << 17
comptime NS_MOD_CONTROL: UInt64 = 1 << 18
comptime NS_MOD_OPTION: UInt64 = 1 << 19
comptime NS_MOD_COMMAND: UInt64 = 1 << 20

# AppKit / IOKit device-dependent Left/Right modifier bitmasks
comptime NX_DEVICELCTLKEYMASK: UInt64 = 0x00000001
comptime NX_DEVICELSHIFTKEYMASK: UInt64 = 0x00000002
comptime NX_DEVICERSHIFTKEYMASK: UInt64 = 0x00000004
comptime NX_DEVICELCMDKEYMASK: UInt64 = 0x00000008
comptime NX_DEVICERCMDKEYMASK: UInt64 = 0x00000010
comptime NX_DEVICELALTKEYMASK: UInt64 = 0x00000020
comptime NX_DEVICERALTKEYMASK: UInt64 = 0x00000040
comptime NX_DEVICERCTLKEYMASK: UInt64 = 0x00002000

comptime NS_DRAG_OPERATION_COPY: UInt64 = 1

# NSWindowStyleMask & backing
comptime NS_WINDOW_STYLE_TITLED: UInt64 = 1
comptime NS_WINDOW_STYLE_CLOSABLE: UInt64 = 2
comptime NS_WINDOW_STYLE_MINIATURIZABLE: UInt64 = 4
comptime NS_WINDOW_STYLE_RESIZABLE: UInt64 = 8
comptime NS_WINDOW_STYLE_DEFAULT: UInt64 = 15
comptime NS_BACKING_STORE_BUFFERED: UInt64 = 2

comptime COCOA_RECT_BYTES: Int = 32
comptime COCOA_POINT_BYTES: Int = 16
comptime COCOA_SIZE_BYTES: Int = 16
comptime CG_BITMAP_ARGB32_LE: UInt32 = 0x2002  # kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst

# NSWindowDelegate callback event kinds (bitmask / event IDs)
comptime MACOS_DELEGATE_NONE: Int = 0
comptime MACOS_DELEGATE_WILL_CLOSE: Int = 1
comptime MACOS_DELEGATE_DID_RESIZE: Int = 2
comptime MACOS_DELEGATE_DID_BECOME_KEY: Int = 3
comptime MACOS_DELEGATE_DID_RESIGN_KEY: Int = 4
comptime MACOS_DELEGATE_DID_MINIATURIZE: Int = 5
comptime MACOS_DELEGATE_DID_DEMINIATURIZE: Int = 6
comptime MACOS_DELEGATE_CHANGE_BACKING: Int = 7

# 40-byte atomic delegate state block:
# [0..3]:   close_requested (Atomic[Int32])
# [4..7]:   focused         (Atomic[Int32], 1=focused, 0=unfocused, -1=unchanged)
# [8..11]:  resized         (Atomic[Int32])
# [12..15]: miniaturized    (Atomic[Int32], 1=min, 0=restored, -1=unchanged)
# [16..19]: backing_changed (Atomic[Int32])
# [20..23]: drag_drop_ready (Atomic[Int32])
# [24..31]: drag_sender_obj (UInt64, retained sender / pasteboard ref for performDragOperation:)
comptime _MACOS_DELEGATE_STATE_BYTES: Int = 64
comptime _OBJC_ASSOCIATION_ASSIGN: Int = 0
comptime NS_NOT_FOUND: UInt64 = 0x7FFFFFFFFFFFFFFF
comptime _MACOS_IME_ASSOC_KEY: Int = 0x464C494D  # "FLIM"
comptime _MACOS_IME_STATE_BYTES: Int = 640
comptime _IME_OFF_ACTIVE: Int = 0
comptime _IME_OFF_HAS_MARKED: Int = 4
comptime _IME_OFF_MARKED_LOC: Int = 8
comptime _IME_OFF_MARKED_LEN: Int = 16
comptime _IME_OFF_SEL_LOC: Int = 24
comptime _IME_OFF_SEL_LEN: Int = 32
comptime _IME_OFF_CARET_X: Int = 40
comptime _IME_OFF_CARET_Y: Int = 48
comptime _IME_OFF_CARET_W: Int = 56
comptime _IME_OFF_CARET_H: Int = 64
comptime _IME_OFF_FN_MSG_SEND: Int = 72
comptime _IME_OFF_FN_SEL_REG: Int = 80
comptime _IME_OFF_FN_GET_CLS: Int = 88
comptime _IME_OFF_MARKED_DIRTY: Int = 96
comptime _IME_OFF_INSERT_DIRTY: Int = 100
comptime _IME_OFF_UNMARK_DIRTY: Int = 104
comptime _IME_OFF_MARKED_UTF8_LEN: Int = 108
comptime _IME_OFF_INSERT_UTF8_LEN: Int = 112
comptime _IME_OFF_MARKED_BUF: Int = 128
comptime _IME_OFF_INSERT_BUF: Int = 384
comptime _IME_BUF_CAP: Int = 256


@fieldwise_init
struct CocoaRange(Copyable, ImplicitlyCopyable, Movable):
    """16-byte ABI-compatible `NSRange` (`NSUInteger location; NSUInteger length;`)."""
    var location: UInt64
    var length: UInt64

    def __init__(out self):
        self.location = 0
        self.length = 0


def macos_ime_required_selectors() -> List[String]:
    """Returns the 7 required `NSTextInputClient` ObjC selectors registered on `FlintNSView`."""
    var out = List[String](capacity=7)
    out.append("hasMarkedText")
    out.append("markedRange")
    out.append("selectedRange")
    out.append("firstRectForCharacterRange:actualRange:")
    out.append("setMarkedText:selectedRange:replacementRange:")
    out.append("insertText:replacementRange:")
    out.append("unmarkText")
    return out^


@fieldwise_init
struct CocoaSize(Copyable, ImplicitlyCopyable, Movable):
    """16-byte ABI-compatible `NSSize` / `CGSize` (`CGFloat width; CGFloat height;`)."""
    var width: Float64
    var height: Float64

    def __init__(out self):
        self.width = 0.0
        self.height = 0.0


def _cocoa_parse_hex_addr(ptr: Int) -> Int:
    if ptr == 0:
        return 0
    var acc = 0
    var i = 0
    while i < 32:
        var b = Int(Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=ptr + i)[unsafe_offset=0])
        if b == 0:
            break
        var d: Int
        if b >= 48 and b <= 57:
            d = b - 48
        elif b >= 97 and b <= 102:
            d = 10 + (b - 97)
        elif b >= 65 and b <= 70:
            d = 10 + (b - 65)
        else:
            break
        acc = (acc << 4) | d
        i += 1
    return acc


def _cocoa_format_hex_addr(val: Int) -> String:
    var hex = String("0123456789abcdef")
    var hb = hex.as_bytes()
    var out = List[UInt8](capacity=16)
    var started = False
    for shift in range(60, -1, -4):
        var nib = (val >> shift) & 0xF
        if nib != 0 or started or shift == 0:
            started = True
            out.append(hb[nib])
    return String(unsafe_from_utf8=out)


def _cocoa_cache_objc_get_assoc(lib_hint: Int = 0) -> Int:
    """Returns cached `objc_getAssociatedObject` symbol address without per-callback `dl_open`/`dl_close`."""
    comptime if CompilationTarget.is_macos():
        var env_key = String("FLINT_COCOA_OBJC_GET_ASSOC")
        var existing = external_call["getenv", Int](env_key.as_c_string_span())
        if existing != 0:
            var cached_fn = _cocoa_parse_hex_addr(existing)
            if cached_fn != 0:
                return cached_fn
        var lib = lib_hint if lib_hint != 0 else dl_open("/usr/lib/libobjc.A.dylib")
        if lib == 0:
            return 0
        var fn_get = dl_sym(lib, "objc_getAssociatedObject")
        if fn_get != 0:
            var hex_val = _cocoa_format_hex_addr(fn_get)
            _ = external_call["setenv", Int32](
                env_key.as_c_string_span(), hex_val.as_c_string_span(), Int32(1)
            )
            _ = hex_val.byte_length()
        _ = env_key.byte_length()
        return fn_get
    else:
        _ = lib_hint
        return 0


def _cocoa_delegate_state_from_self(self_obj: UInt64) -> Int:
    """Reads the heap-pinned delegate state pointer stored via `objc_getAssociatedObject` (key = 0x464C4E54)."""
    comptime if CompilationTarget.is_macos():
        var fn_get = _cocoa_cache_objc_get_assoc(0)
        if fn_get == 0:
            return 0
        comptime GetAssocFn = def(UInt64, Int) thin abi("C") -> Int
        return Pointer(to=fn_get).unsafe_bitcast[GetAssocFn]()[unsafe_offset=0](self_obj, 0x464C4E54)
    else:
        _ = self_obj
        return 0


def _cocoa_del_should_close(self_obj: UInt64, sel: UInt64, sender: UInt64) abi("C") -> UInt8:
    _ = sel
    _ = sender
    var st = _cocoa_delegate_state_from_self(self_obj)
    if st != 0:
        Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + 0)[unsafe_offset=0].store[
            ordering=Ordering.RELEASE
        ](Int32(1))
    return 0  # Let CocoaWindow.shutdown() close deterministically


def _cocoa_del_did_resize(self_obj: UInt64, sel: UInt64, note: UInt64) abi("C"):
    _ = sel
    _ = note
    var st = _cocoa_delegate_state_from_self(self_obj)
    if st != 0:
        Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + 8)[unsafe_offset=0].store[
            ordering=Ordering.RELEASE
        ](Int32(1))


def _cocoa_del_did_become_key(self_obj: UInt64, sel: UInt64, note: UInt64) abi("C"):
    _ = sel
    _ = note
    var st = _cocoa_delegate_state_from_self(self_obj)
    if st != 0:
        Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + 4)[unsafe_offset=0].store[
            ordering=Ordering.RELEASE
        ](Int32(1))


def _cocoa_del_did_resign_key(self_obj: UInt64, sel: UInt64, note: UInt64) abi("C"):
    _ = sel
    _ = note
    var st = _cocoa_delegate_state_from_self(self_obj)
    if st != 0:
        Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + 4)[unsafe_offset=0].store[
            ordering=Ordering.RELEASE
        ](Int32(0))


def _cocoa_del_did_miniaturize(self_obj: UInt64, sel: UInt64, note: UInt64) abi("C"):
    _ = sel
    _ = note
    var st = _cocoa_delegate_state_from_self(self_obj)
    if st != 0:
        Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + 12)[unsafe_offset=0].store[
            ordering=Ordering.RELEASE
        ](Int32(1))


def _cocoa_del_did_deminiaturize(self_obj: UInt64, sel: UInt64, note: UInt64) abi("C"):
    _ = sel
    _ = note
    var st = _cocoa_delegate_state_from_self(self_obj)
    if st != 0:
        Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + 12)[unsafe_offset=0].store[
            ordering=Ordering.RELEASE
        ](Int32(0))


def _cocoa_del_change_backing(self_obj: UInt64, sel: UInt64, note: UInt64) abi("C"):
    _ = sel
    _ = note
    var st = _cocoa_delegate_state_from_self(self_obj)
    if st != 0:
        Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + 16)[unsafe_offset=0].store[
            ordering=Ordering.RELEASE
        ](Int32(1))


def _cocoa_del_dragging_entered(self_obj: UInt64, sel: UInt64, sender: UInt64) abi("C") -> UInt64:
    _ = self_obj
    _ = sel
    _ = sender
    return NS_DRAG_OPERATION_COPY


def _cocoa_del_perform_drag_operation(self_obj: UInt64, sel: UInt64, sender: UInt64) abi("C") -> UInt8:
    _ = sel
    comptime if CompilationTarget.is_macos():
        var st = _cocoa_delegate_state_from_self(self_obj)
        if st != 0 and sender != 0:
            var fn_msg = Pointer[Int, origin=ImmutAnyOrigin](unsafe_from_address=st + 32)[unsafe_offset=0]
            var sel_retain = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=st + 40)[unsafe_offset=0]
            var sel_release = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=st + 48)[unsafe_offset=0]
            if fn_msg == 0 or sel_retain == 0:
                return UInt8(0)
            comptime Msg0Fn = def(UInt64, UInt64) thin abi("C") -> UInt64
            var sender_slot = Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + 24)
            var prev = sender_slot[unsafe_offset=0]
            if prev != 0 and sel_release != 0:
                _ = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](prev, sel_release)
                sender_slot[unsafe_offset=0] = 0
            # Retain `sender` before returning from AppKit's callback so `poll_events()` never
            # dereferences an autoreleased `id<NSDraggingInfo>` (prevents EXC_BAD_ACCESS UAF).
            var retained = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](sender, sel_retain)
            if retained == 0:
                return UInt8(0)
            sender_slot[unsafe_offset=0] = retained
            Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + 20)[unsafe_offset=0].store[
                ordering=Ordering.RELEASE
            ](Int32(1))
            return UInt8(1)
    else:
        _ = self_obj
        _ = sender
    return UInt8(0)


def macos_cursor_shape_selector(shape: Int) -> String:
    """Maps Wayland `wp_cursor_shape_device_v1` shape IDs to AppKit `NSCursor` class selectors."""
    if shape == 9:
        return "pointingHandCursor"
    if shape == 11:
        return "IBeamCursor"
    if shape == 7:
        return "crosshairCursor"
    if shape == 17 or shape == 18 or shape == 27:
        return "resizeLeftRightCursor"
    if shape == 19 or shape == 20 or shape == 26:
        return "resizeUpDownCursor"
    if shape == 12:
        return "operationNotAllowedCursor"
    if shape == 15:
        return "openHandCursor"
    if shape == 16:
        return "closedHandCursor"
    return "arrowCursor"


@fieldwise_init
struct CocoaRect(Copyable, ImplicitlyCopyable, Movable):
    """32-byte ABI-compatible `NSRect` / `CGRect` (`CGPoint origin; CGSize size;`)."""
    var x: Float64
    var y: Float64
    var width: Float64
    var height: Float64

    def __init__(out self):
        self.x = 0.0
        self.y = 0.0
        self.width = 0.0
        self.height = 0.0


@fieldwise_init
struct CocoaPoint(Copyable, ImplicitlyCopyable, Movable):
    """16-byte ABI-compatible `NSPoint` / `CGPoint`."""
    var x: Float64
    var y: Float64

    def __init__(out self):
        self.x = 0.0
        self.y = 0.0


def _cocoa_ime_state_from_self(self_obj: UInt64) -> Int:
    """Reads the heap-pinned `NSTextInputClient` state block associated with `FlintNSView`."""
    comptime if CompilationTarget.is_macos():
        var fn_get = _cocoa_cache_objc_get_assoc(0)
        if fn_get == 0:
            return 0
        comptime GetAssocFn = def(UInt64, Int) thin abi("C") -> Int
        return Pointer(to=fn_get).unsafe_bitcast[GetAssocFn]()[unsafe_offset=0](
            self_obj, _MACOS_IME_ASSOC_KEY
        )
    else:
        _ = self_obj
        return 0


def macos_utf8_to_utf16_len(utf8: String) -> Int:
    """Computes the exact Cocoa `NSString.length` (UTF-16 code-unit count) of a UTF-8 string."""
    var cps = decode_utf8(utf8)
    var total = 0
    for i in range(len(cps)):
        total += 2 if cps[i] > 0xFFFF else 1
    return total


def macos_utf16_offset_to_scalar(utf8: String, utf16_offset: Int) -> Int:
    """Converts a Cocoa `NSRange` UTF-16 code-unit offset to a Unicode scalar (codepoint) index."""
    if utf16_offset <= 0:
        return 0
    var cps = decode_utf8(utf8)
    var u16 = 0
    for i in range(len(cps)):
        if u16 >= utf16_offset:
            return i
        u16 += 2 if cps[i] > 0xFFFF else 1
    return len(cps)


def macos_utf16_range_to_scalar(utf8: String, loc_u16: UInt64, len_u16: UInt64) -> Tuple[Int, Int]:
    """Converts a Cocoa `NSRange` `(location, length)` in UTF-16 code units to scalar `(cursor_cp, sel_len_cp)`."""
    if loc_u16 == NS_NOT_FOUND:
        return (0, 0)
    var loc_i = Int(min(loc_u16, UInt64(1 << 28)))
    var len_i = Int(min(len_u16, UInt64(1 << 28)))
    var start_cp = macos_utf16_offset_to_scalar(utf8, loc_i)
    var end_cp = macos_utf16_offset_to_scalar(utf8, loc_i + len_i)
    return (start_cp, max(0, end_cp - start_cp))


def _utf8_safe_trunc_len_ptr(buf: Pointer[UInt8, origin=ImmutAnyOrigin], n: Int) -> Int:
    """Backs up `n` past any incomplete trailing UTF-8 multibyte sequence so truncation never splits a codepoint."""
    if n <= 0:
        return 0
    var lead_idx = n - 1
    var stepped = 0
    while lead_idx > 0 and stepped < 3 and (buf[unsafe_offset=lead_idx] & UInt8(0xC0)) == UInt8(0x80):
        lead_idx -= 1
        stepped += 1
    var lead = buf[unsafe_offset=lead_idx]
    var seq_len: Int
    if (lead & UInt8(0x80)) == UInt8(0):
        seq_len = 1
    elif (lead & UInt8(0xE0)) == UInt8(0xC0):
        seq_len = 2
    elif (lead & UInt8(0xF0)) == UInt8(0xE0):
        seq_len = 3
    elif (lead & UInt8(0xF8)) == UInt8(0xF0):
        seq_len = 4
    else:
        return lead_idx
    if n - lead_idx < seq_len:
        return lead_idx
    return n


def macos_utf8_truncate_len(utf8: String, max_bytes: Int) -> Int:
    """Returns the largest byte prefix length `<= max_bytes` of `utf8` that ends on a complete UTF-8 codepoint."""
    var b = utf8.as_bytes()
    var n = min(max(0, max_bytes), len(b))
    if n <= 0:
        return 0
    var raw = Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
    var safe_n = _utf8_safe_trunc_len_ptr(raw, n)
    _ = len(b)
    return safe_n


def _cocoa_ime_write_utf8_buf(st: Int, buf_off: Int, len_off: Int, utf8: String) -> Int:
    if st == 0:
        return 0
    var b = utf8.as_bytes()
    var n = min(_IME_BUF_CAP - 1, len(b))
    var dst = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=st + buf_off)
    for i in range(n):
        dst[unsafe_offset=i] = b[i]
    n = _utf8_safe_trunc_len_ptr(Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=st + buf_off), n)
    dst[unsafe_offset=n] = UInt8(0)
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + len_off)[unsafe_offset=0] = Int32(n)
    return n


def _cocoa_ime_read_utf8_buf(st: Int, buf_off: Int, len_off: Int) -> String:
    if st == 0:
        return String()
    var n = Int(Pointer[Int32, origin=ImmutAnyOrigin](unsafe_from_address=st + len_off)[unsafe_offset=0])
    if n <= 0:
        return String()
    n = min(_IME_BUF_CAP - 1, n)
    var src = Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=st + buf_off)
    var out = List[UInt8](capacity=n)
    for i in range(n):
        out.append(src[unsafe_offset=i])
    return String(unsafe_from_utf8=out)


def _cocoa_ime_extract_nsstring_to_buf(st: Int, ns_obj: UInt64, buf_off: Int, len_off: Int) -> Int:
    """Extracts UTF-8 bytes from an AppKit `NSString` or `NSAttributedString` into `st + buf_off`."""
    if st == 0 or ns_obj == 0:
        if st != 0:
            Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + len_off)[unsafe_offset=0] = Int32(0)
        return 0
    comptime if CompilationTarget.is_macos():
        var fn_msg = Pointer[Int, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_FN_MSG_SEND)[unsafe_offset=0]
        var fn_sel = Pointer[Int, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_FN_SEL_REG)[unsafe_offset=0]
        if fn_msg == 0 or fn_sel == 0:
            return 0
        comptime SelFn = def(Int) thin abi("C") -> UInt64
        comptime Msg0Fn = def(UInt64, UInt64) thin abi("C") -> UInt64
        comptime Msg1BoolFn = def(UInt64, UInt64, UInt64) thin abi("C") -> UInt8
        var s_resp = String("respondsToSelector:")
        var s_str = String("string")
        var s_utf8 = String("UTF8String")
        var sel_resp = Pointer(to=fn_sel).unsafe_bitcast[SelFn]()[unsafe_offset=0](Int(s_resp.as_c_string_span().ptr()))
        var sel_str = Pointer(to=fn_sel).unsafe_bitcast[SelFn]()[unsafe_offset=0](Int(s_str.as_c_string_span().ptr()))
        var sel_utf8 = Pointer(to=fn_sel).unsafe_bitcast[SelFn]()[unsafe_offset=0](Int(s_utf8.as_c_string_span().ptr()))
        _ = s_resp.byte_length()
        _ = s_str.byte_length()
        _ = s_utf8.byte_length()
        var target_str = ns_obj
        if sel_resp != 0 and sel_str != 0:
            var is_attr = Pointer(to=fn_msg).unsafe_bitcast[Msg1BoolFn]()[unsafe_offset=0](ns_obj, sel_resp, sel_str)
            if is_attr != UInt8(0):
                target_str = Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](ns_obj, sel_str)
        if target_str == 0 or sel_utf8 == 0:
            Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + len_off)[unsafe_offset=0] = Int32(0)
            return 0
        var cstr_addr = Int(Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](target_str, sel_utf8))
        if cstr_addr == 0:
            Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + len_off)[unsafe_offset=0] = Int32(0)
            return 0
        var src = Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=cstr_addr)
        var dst = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=st + buf_off)
        var n = 0
        while n < _IME_BUF_CAP - 1:
            var b = src[unsafe_offset=n]
            if b == UInt8(0):
                break
            dst[unsafe_offset=n] = b
            n += 1
        n = _utf8_safe_trunc_len_ptr(Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=st + buf_off), n)
        dst[unsafe_offset=n] = UInt8(0)
        Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + len_off)[unsafe_offset=0] = Int32(n)
        return n
    else:
        return 0


def macos_ime_state_has_marked(st: Int) -> Bool:
    if st == 0:
        return False
    return Pointer[Int32, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_HAS_MARKED)[unsafe_offset=0] != Int32(0)


def macos_ime_state_marked_range(st: Int) -> CocoaRange:
    if st == 0 or not macos_ime_state_has_marked(st):
        return CocoaRange(NS_NOT_FOUND, 0)
    var loc = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LOC)[unsafe_offset=0]
    var ln = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LEN)[unsafe_offset=0]
    return CocoaRange(loc, ln)


def macos_ime_state_selected_range(st: Int) -> CocoaRange:
    if st == 0:
        return CocoaRange(0, 0)
    var loc = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_SEL_LOC)[unsafe_offset=0]
    var ln = Pointer[UInt64, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_SEL_LEN)[unsafe_offset=0]
    return CocoaRange(loc, ln)


def macos_ime_state_first_rect(st: Int) -> CocoaRect:
    if st == 0:
        return CocoaRect()
    var x = Pointer[Float64, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_CARET_X)[unsafe_offset=0]
    var y = Pointer[Float64, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_CARET_Y)[unsafe_offset=0]
    var w = Pointer[Float64, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_CARET_W)[unsafe_offset=0]
    var h = Pointer[Float64, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_CARET_H)[unsafe_offset=0]
    return CocoaRect(x, y, w, h)


def macos_ime_state_write_marked(st: Int, utf8: String, cursor_u16: Int, sel_len_u16: Int):
    """Populates the heap-pinned `NSTextInputClient` bridge block as if `setMarkedText:selectedRange:replacementRange:` fired."""
    if st == 0:
        return
    var n = _cocoa_ime_write_utf8_buf(st, _IME_OFF_MARKED_BUF, _IME_OFF_MARKED_UTF8_LEN, utf8)
    var stored = _cocoa_ime_read_utf8_buf(st, _IME_OFF_MARKED_BUF, _IME_OFF_MARKED_UTF8_LEN) if n > 0 else String()
    var u16_len = macos_utf8_to_utf16_len(stored) if n > 0 else 0
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_HAS_MARKED)[unsafe_offset=0] = Int32(1 if u16_len > 0 else 0)
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LOC)[unsafe_offset=0] = UInt64(0) if u16_len > 0 else NS_NOT_FOUND
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LEN)[unsafe_offset=0] = UInt64(u16_len)
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_SEL_LOC)[unsafe_offset=0] = UInt64(max(0, cursor_u16))
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_SEL_LEN)[unsafe_offset=0] = UInt64(max(0, sel_len_u16))
    Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_DIRTY)[unsafe_offset=0].store[
        ordering=Ordering.RELEASE
    ](Int32(1))


def macos_ime_state_write_insert(st: Int, utf8: String):
    """Populates the heap-pinned `NSTextInputClient` bridge block as if `insertText:replacementRange:` fired."""
    if st == 0:
        return
    _ = _cocoa_ime_write_utf8_buf(st, _IME_OFF_INSERT_BUF, _IME_OFF_INSERT_UTF8_LEN, utf8)
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_HAS_MARKED)[unsafe_offset=0] = Int32(0)
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LOC)[unsafe_offset=0] = NS_NOT_FOUND
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LEN)[unsafe_offset=0] = UInt64(0)
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_UTF8_LEN)[unsafe_offset=0] = Int32(0)
    Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_INSERT_DIRTY)[unsafe_offset=0].store[
        ordering=Ordering.RELEASE
    ](Int32(1))


def macos_ime_state_write_unmark(st: Int):
    """Populates the heap-pinned `NSTextInputClient` bridge block as if `unmarkText` fired."""
    if st == 0:
        return
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_HAS_MARKED)[unsafe_offset=0] = Int32(0)
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LOC)[unsafe_offset=0] = NS_NOT_FOUND
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LEN)[unsafe_offset=0] = UInt64(0)
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_UTF8_LEN)[unsafe_offset=0] = Int32(0)
    Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_UNMARK_DIRTY)[unsafe_offset=0].store[
        ordering=Ordering.RELEASE
    ](Int32(1))


def _cocoa_ime_accepts_first_responder(self_obj: UInt64, sel: UInt64) abi("C") -> UInt8:
    _ = self_obj
    _ = sel
    return UInt8(1)


def _cocoa_ime_key_down(self_obj: UInt64, sel: UInt64, ev: UInt64) abi("C"):
    """Absorbs `-[FlintNSView keyDown:]` so AppKit's default `NSResponder` never triggers `NSBeep()`."""
    _ = self_obj
    _ = sel
    _ = ev


def _cocoa_ime_do_command_by_selector(self_obj: UInt64, sel: UInt64, cmd_sel: UInt64) abi("C"):
    _ = self_obj
    _ = sel
    _ = cmd_sel


def _cocoa_ime_has_marked_text(self_obj: UInt64, sel: UInt64) abi("C") -> UInt8:
    _ = sel
    var st = _cocoa_ime_state_from_self(self_obj)
    return UInt8(1) if macos_ime_state_has_marked(st) else UInt8(0)


def _cocoa_ime_marked_range(self_obj: UInt64, sel: UInt64) abi("C") -> CocoaRange:
    _ = sel
    return macos_ime_state_marked_range(_cocoa_ime_state_from_self(self_obj))


def _cocoa_ime_selected_range(self_obj: UInt64, sel: UInt64) abi("C") -> CocoaRange:
    _ = sel
    return macos_ime_state_selected_range(_cocoa_ime_state_from_self(self_obj))


def _cocoa_ime_first_rect_for_character_range(
    self_obj: UInt64, sel: UInt64, char_range: CocoaRange, actual_range_ptr: Int
) abi("C") -> CocoaRect:
    _ = sel
    _ = char_range
    if actual_range_ptr != 0:
        Pointer[CocoaRange, origin=MutAnyOrigin](unsafe_from_address=actual_range_ptr)[unsafe_offset=0] = CocoaRange(0, 0)
    return macos_ime_state_first_rect(_cocoa_ime_state_from_self(self_obj))


def _cocoa_ime_set_marked_text(
    self_obj: UInt64, sel: UInt64, a_string: UInt64, sel_range: CocoaRange, repl_range: CocoaRange
) abi("C"):
    _ = sel
    _ = repl_range
    var st = _cocoa_ime_state_from_self(self_obj)
    if st == 0:
        return
    var n = _cocoa_ime_extract_nsstring_to_buf(st, a_string, _IME_OFF_MARKED_BUF, _IME_OFF_MARKED_UTF8_LEN)
    var text = _cocoa_ime_read_utf8_buf(st, _IME_OFF_MARKED_BUF, _IME_OFF_MARKED_UTF8_LEN) if n > 0 else String()
    var u16_len = macos_utf8_to_utf16_len(text) if n > 0 else 0
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_HAS_MARKED)[unsafe_offset=0] = Int32(1 if u16_len > 0 else 0)
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LOC)[unsafe_offset=0] = UInt64(0) if u16_len > 0 else NS_NOT_FOUND
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LEN)[unsafe_offset=0] = UInt64(u16_len)
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_SEL_LOC)[unsafe_offset=0] = sel_range.location
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_SEL_LEN)[unsafe_offset=0] = sel_range.length
    Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_DIRTY)[unsafe_offset=0].store[
        ordering=Ordering.RELEASE
    ](Int32(1))


def _cocoa_ime_insert_text(self_obj: UInt64, sel: UInt64, a_string: UInt64, repl_range: CocoaRange) abi("C"):
    _ = sel
    _ = repl_range
    var st = _cocoa_ime_state_from_self(self_obj)
    if st == 0:
        return
    _ = _cocoa_ime_extract_nsstring_to_buf(st, a_string, _IME_OFF_INSERT_BUF, _IME_OFF_INSERT_UTF8_LEN)
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_HAS_MARKED)[unsafe_offset=0] = Int32(0)
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LOC)[unsafe_offset=0] = NS_NOT_FOUND
    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_LEN)[unsafe_offset=0] = UInt64(0)
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_UTF8_LEN)[unsafe_offset=0] = Int32(0)
    Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_INSERT_DIRTY)[unsafe_offset=0].store[
        ordering=Ordering.RELEASE
    ](Int32(1))


def _cocoa_ime_unmark_text(self_obj: UInt64, sel: UInt64) abi("C"):
    _ = sel
    macos_ime_state_write_unmark(_cocoa_ime_state_from_self(self_obj))


def _cocoa_ime_valid_attributes(self_obj: UInt64, sel: UInt64) abi("C") -> UInt64:
    _ = sel
    comptime if CompilationTarget.is_macos():
        var st = _cocoa_ime_state_from_self(self_obj)
        if st == 0:
            return 0
        var fn_cls = Pointer[Int, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_FN_GET_CLS)[unsafe_offset=0]
        var fn_sel = Pointer[Int, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_FN_SEL_REG)[unsafe_offset=0]
        var fn_msg = Pointer[Int, origin=ImmutAnyOrigin](unsafe_from_address=st + _IME_OFF_FN_MSG_SEND)[unsafe_offset=0]
        if fn_cls == 0 or fn_sel == 0 or fn_msg == 0:
            return 0
        comptime ClsFn = def(Int) thin abi("C") -> UInt64
        comptime SelFn = def(Int) thin abi("C") -> UInt64
        comptime Msg0Fn = def(UInt64, UInt64) thin abi("C") -> UInt64
        var s_arr = String("NSArray")
        var s_mk = String("array")
        var cls_arr = Pointer(to=fn_cls).unsafe_bitcast[ClsFn]()[unsafe_offset=0](Int(s_arr.as_c_string_span().ptr()))
        var sel_mk = Pointer(to=fn_sel).unsafe_bitcast[SelFn]()[unsafe_offset=0](Int(s_mk.as_c_string_span().ptr()))
        _ = s_arr.byte_length()
        _ = s_mk.byte_length()
        if cls_arr != 0 and sel_mk != 0:
            return Pointer(to=fn_msg).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](cls_arr, sel_mk)
    else:
        _ = self_obj
    return 0


def _cocoa_ime_attributed_substring(
    self_obj: UInt64, sel: UInt64, proposed_range: CocoaRange, actual_range_ptr: Int
) abi("C") -> UInt64:
    _ = self_obj
    _ = sel
    _ = proposed_range
    _ = actual_range_ptr
    return 0


def _cocoa_ime_char_index_for_point(self_obj: UInt64, sel: UInt64, pt: CocoaPoint) abi("C") -> UInt64:
    _ = self_obj
    _ = sel
    _ = pt
    return NS_NOT_FOUND


@always_inline
def _mac_put64(mut buf: List[UInt8], off: Int, val: UInt64):
    for i in range(8):
        buf[off + i] = UInt8((val >> UInt64(i * 8)) & 0xFF)


@always_inline
def _mac_get64(buf: List[UInt8], off: Int) -> UInt64:
    var out = UInt64(0)
    for i in range(8):
        out |= UInt64(buf[off + i]) << UInt64(i * 8)
    return out


def cocoa_pack_rect(x: Float64, y: Float64, width: Float64, height: Float64) -> List[UInt8]:
    """Packs a 32-byte little-endian `NSRect` / `CGRect`."""
    var out = List[UInt8](length=COCOA_RECT_BYTES, fill=0)
    _mac_put64(out, 0, bitcast[DType.uint64](x))
    _mac_put64(out, 8, bitcast[DType.uint64](y))
    _mac_put64(out, 16, bitcast[DType.uint64](width))
    _mac_put64(out, 24, bitcast[DType.uint64](height))
    return out^


def cocoa_unpack_rect(buf: List[UInt8]) -> CocoaRect:
    """Unpacks a 32-byte little-endian `NSRect` / `CGRect`."""
    if len(buf) < COCOA_RECT_BYTES:
        return CocoaRect()
    return CocoaRect(
        bitcast[DType.float64](_mac_get64(buf, 0)),
        bitcast[DType.float64](_mac_get64(buf, 8)),
        bitcast[DType.float64](_mac_get64(buf, 16)),
        bitcast[DType.float64](_mac_get64(buf, 24)),
    )


def cocoa_flip_y(appkit_y: Float64, window_height: Int) -> Float32:
    """Converts AppKit bottom-left origin Y coordinate to Flint top-left origin Y."""
    return Float32(Float64(max(1, window_height)) - appkit_y)


def cocoa_keycode_to_flint_key(keycode: Int) -> Int:
    """Maps macOS Carbon/HIToolbox virtual keycodes (`kVK_*`) to Flint `InputState` slots."""
    if keycode == 0x00:
        return 65   # A
    if keycode == 0x0B:
        return 66   # B
    if keycode == 0x08:
        return 67   # C
    if keycode == 0x02:
        return 68   # D
    if keycode == 0x0E:
        return 69   # E
    if keycode == 0x03:
        return 70   # F
    if keycode == 0x05:
        return 71   # G
    if keycode == 0x04:
        return 72   # H
    if keycode == 0x22:
        return 73   # I
    if keycode == 0x26:
        return 74   # J
    if keycode == 0x28:
        return 75   # K
    if keycode == 0x25:
        return 76   # L
    if keycode == 0x2E:
        return 77   # M
    if keycode == 0x2D:
        return 78   # N
    if keycode == 0x1F:
        return 79   # O
    if keycode == 0x23:
        return 80   # P
    if keycode == 0x0C:
        return 81   # Q
    if keycode == 0x0F:
        return 82   # R
    if keycode == 0x01:
        return 83   # S
    if keycode == 0x11:
        return 84   # T
    if keycode == 0x20:
        return 85   # U
    if keycode == 0x09:
        return 86   # V
    if keycode == 0x0D:
        return 87   # W
    if keycode == 0x07:
        return 88   # X
    if keycode == 0x10:
        return 89   # Y
    if keycode == 0x06:
        return 90   # Z
    if keycode == 0x1D:
        return 48   # 0
    if keycode == 0x12:
        return 49   # 1
    if keycode == 0x13:
        return 50   # 2
    if keycode == 0x14:
        return 51   # 3
    if keycode == 0x15:
        return 52   # 4
    if keycode == 0x17:
        return 53   # 5
    if keycode == 0x16:
        return 54   # 6
    if keycode == 0x1A:
        return 55   # 7
    if keycode == 0x1C:
        return 56   # 8
    if keycode == 0x19:
        return 57   # 9
    if keycode == 0x31:
        return 32   # Space
    if keycode == 0x27:
        return 39   # Apostrophe
    if keycode == 0x2B:
        return 44   # Comma
    if keycode == 0x1B:
        return 45   # Minus
    if keycode == 0x2F:
        return 46   # Period
    if keycode == 0x2C:
        return 47   # Slash
    if keycode == 0x29:
        return 59   # Semicolon
    if keycode == 0x18:
        return 61   # Equal
    if keycode == 0x21:
        return 91   # LeftBracket
    if keycode == 0x2A:
        return 92   # Backslash
    if keycode == 0x1E:
        return 93   # RightBracket
    if keycode == 0x32:
        return 96   # Grave
    if keycode == 0x35:
        return 256  # Escape
    if keycode == 0x24 or keycode == 0x4C:
        return 257  # Return / KeypadEnter
    if keycode == 0x30:
        return 258  # Tab
    if keycode == 0x33:
        return 259  # Delete (Backspace)
    if keycode == 0x72:
        return 260  # Help/Insert
    if keycode == 0x75:
        return 261  # ForwardDelete
    if keycode == 0x7C:
        return 262  # RightArrow
    if keycode == 0x7B:
        return 263  # LeftArrow
    if keycode == 0x7D:
        return 264  # DownArrow
    if keycode == 0x7E:
        return 265  # UpArrow
    if keycode == 0x74:
        return 266  # PageUp
    if keycode == 0x79:
        return 267  # PageDown
    if keycode == 0x73:
        return 268  # Home
    if keycode == 0x77:
        return 269  # End
    if keycode == 0x39:
        return 280  # CapsLock
    if keycode == 0x7A:
        return 290  # F1
    if keycode == 0x78:
        return 291  # F2
    if keycode == 0x63:
        return 292  # F3
    if keycode == 0x76:
        return 293  # F4
    if keycode == 0x60:
        return 294  # F5
    if keycode == 0x61:
        return 295  # F6
    if keycode == 0x62:
        return 296  # F7
    if keycode == 0x64:
        return 297  # F8
    if keycode == 0x65:
        return 298  # F9
    if keycode == 0x6D:
        return 299  # F10
    if keycode == 0x67:
        return 300  # F11
    if keycode == 0x6F:
        return 301  # F12
    if keycode == 0x38:
        return 340  # LeftShift
    if keycode == 0x3B:
        return 341  # LeftCtrl
    if keycode == 0x3A:
        return 342  # LeftOption (Alt)
    if keycode == 0x37:
        return 343  # LeftCommand (Super)
    if keycode == 0x3C:
        return 344  # RightShift
    if keycode == 0x3E:
        return 345  # RightCtrl
    if keycode == 0x3D:
        return 346  # RightOption
    if keycode == 0x36:
        return 347  # RightCommand
    return -1


def _filter_cocoa_text_utf8(chars_utf8: String) -> String:
    """Filters ASCII control characters and AppKit private-use function keys (U+F700..U+F8FF) per codepoint."""
    if chars_utf8.byte_length() == 0:
        return String()
    var cps = decode_utf8(chars_utf8)
    var out_bytes = List[UInt8](capacity=chars_utf8.byte_length())
    for i in range(len(cps)):
        var cp = cps[i]
        if cp < 0x20 or cp == 0x7F or (cp >= 0xF700 and cp <= 0xF8FF):
            continue
        encode_codepoint(out_bytes, cp)
    return String(unsafe_from_utf8=out_bytes) if len(out_bytes) > 0 else String()


# ==============================================================================
# Pure-Mojo Apple `GameController.framework` & `CoreHaptics.framework` Hub (#035)
# ==============================================================================


comptime VENDOR_ID_MICROSOFT: UInt16 = 0x045E
comptime VENDOR_ID_APPLE: UInt16 = 0x05AC


def infer_gamepad_vendor_id(product_name: String) -> UInt16:
    """Infers USB vendor ID from an Apple `GCController.vendorName`/`productCategory` or HID product name (#035)."""
    var low = product_name.lower()
    if (
        "dualsense" in low
        or "dualshock" in low
        or "playstation" in low
        or "sony" in low
    ):
        return VENDOR_ID_SONY
    if (
        "nintendo" in low
        or "switch" in low
        or "joy-con" in low
        or "joycon" in low
        or "pro controller" in low
    ):
        return VENDOR_ID_NINTENDO
    if "xbox" in low or "microsoft" in low:
        return VENDOR_ID_MICROSOFT
    if "mfi" in low or "backbone" in low or "nimbus" in low or "apple" in low or "steelseries" in low:
        return VENDOR_ID_APPLE
    return UInt16(0)


@fieldwise_init
struct AppleGamepadSnapshot(Copyable, Movable):
    """Normalized `GCExtendedGamepad` snapshot (Y+ = up per Apple GameController convention)."""
    var connected: Bool
    var left_x: Float32
    var left_y: Float32
    var right_x: Float32
    var right_y: Float32
    var left_trigger: Float32
    var right_trigger: Float32
    var dpad_x: Float32
    var dpad_y: Float32
    var button_a: Bool
    var button_b: Bool
    var button_x: Bool
    var button_y: Bool
    var left_shoulder: Bool
    var right_shoulder: Bool
    var button_menu: Bool
    var button_options: Bool
    var button_home: Bool
    var left_thumbstick_btn: Bool
    var right_thumbstick_btn: Bool
    var vendor_id: UInt16
    var product_name: String

    def __init__(out self):
        self.connected = False
        self.left_x = 0.0
        self.left_y = 0.0
        self.right_x = 0.0
        self.right_y = 0.0
        self.left_trigger = 0.0
        self.right_trigger = 0.0
        self.dpad_x = 0.0
        self.dpad_y = 0.0
        self.button_a = False
        self.button_b = False
        self.button_x = False
        self.button_y = False
        self.left_shoulder = False
        self.right_shoulder = False
        self.button_menu = False
        self.button_options = False
        self.button_home = False
        self.left_thumbstick_btn = False
        self.right_thumbstick_btn = False
        self.vendor_id = UInt16(0)
        self.product_name = String()


def _gc_clamp_axis(v: Float32) -> Int:
    var c = max(Float32(-1.0), min(Float32(1.0), v)) if isfinite(v) else Float32(0.0)
    return Int(c * Float32(32767.0))


def _gc_clamp_trigger(v: Float32) -> Int:
    var c = max(Float32(0.0), min(Float32(1.0), v)) if isfinite(v) else Float32(0.0)
    return Int(c * Float32(32767.0))


def apply_apple_gamepad_snapshot(snap: AppleGamepadSnapshot, mut input: InputState, slot: Int = 0):
    """Maps an Apple `GCExtendedGamepad` snapshot into Flint `InputState.pads[slot]` (#035).

    Inverts Apple's Y-up stick & d-pad axes into Flint's Y-down gamepad convention so
    `PAD_STICK_UP` / `PAD_UP` fire when `y > 0`, and routes buttons through `input.pad_map`
    and `input.toggle_pads`.
    """
    if slot < 0 or slot >= MAX_PADS or slot >= len(input.pads):
        return
    if not snap.connected:
        if input.pads[slot].connected:
            input.pads[slot].connected = False
            input.pads[slot].vendor_id = UInt16(0)
            input.pads[slot].sony_layout = False
            input.pads[slot].clear()
        return
    var dz_l = input.deadzone_left
    var dz_r = input.deadzone_right
    ref pad = input.pads[slot]
    pad.connected = True
    var vid = snap.vendor_id if snap.vendor_id != UInt16(0) else infer_gamepad_vendor_id(snap.product_name)
    pad.vendor_id = vid
    pad.sony_layout = (vid == VENDOR_ID_SONY)
    pad.apply_event_with(2, PAD_AXIS_LEFT_X, _gc_clamp_axis(snap.left_x), input.pad_map, input.toggle_pads, dz_l, dz_r)
    pad.apply_event_with(2, PAD_AXIS_LEFT_Y, _gc_clamp_axis(-snap.left_y), input.pad_map, input.toggle_pads, dz_l, dz_r)
    pad.apply_event_with(2, PAD_AXIS_RIGHT_X, _gc_clamp_axis(snap.right_x), input.pad_map, input.toggle_pads, dz_l, dz_r)
    pad.apply_event_with(2, PAD_AXIS_RIGHT_Y, _gc_clamp_axis(-snap.right_y), input.pad_map, input.toggle_pads, dz_l, dz_r)
    pad.apply_event_with(2, PAD_AXIS_LT, _gc_clamp_trigger(snap.left_trigger), input.pad_map, input.toggle_pads, dz_l, dz_r)
    pad.apply_event_with(2, PAD_AXIS_RT, _gc_clamp_trigger(snap.right_trigger), input.pad_map, input.toggle_pads, dz_l, dz_r)
    pad.apply_event_with(2, PAD_AXIS_DPAD_X, _gc_clamp_axis(snap.dpad_x), input.pad_map, input.toggle_pads, dz_l, dz_r)
    pad.apply_event_with(2, PAD_AXIS_DPAD_Y, _gc_clamp_axis(-snap.dpad_y), input.pad_map, input.toggle_pads, dz_l, dz_r)
    pad.set_mapped(PAD_A, snap.button_a, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_B, snap.button_b, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_X, snap.button_x, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_Y, snap.button_y, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_LB, snap.left_shoulder, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_RB, snap.right_shoulder, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_START, snap.button_menu, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_BACK, snap.button_options, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_GUIDE, snap.button_home, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_LEFT_STICK, snap.left_thumbstick_btn, input.pad_map, input.toggle_pads)
    pad.set_mapped(PAD_RIGHT_STICK, snap.right_thumbstick_btn, input.pad_map, input.toggle_pads)


struct AppleGameControllerHub(Movable):
    """Pure-Mojo Apple `GameController.framework` (`GCController` / `GCExtendedGamepad`) &
    `CoreHaptics.framework` (`CHHapticEngine`) dual-motor rumble hub for macOS & iOS (#035)."""
    var objc_lib: Int
    var gc_lib: Int
    var ch_lib: Int
    var fn_get_class: Int
    var fn_sel_reg: Int
    var fn_msg_send: Int
    var initialized: Bool
    var connected_count: Int
    var slot_connected: Array[Bool, MAX_PADS]
    var slot_vendor_ids: Array[UInt16, MAX_PADS]
    var slot_product_names: List[String]
    var slot_player_indices: Array[Int, MAX_PADS]
    var rumble_low: Array[Float32, MAX_PADS]
    var rumble_high: Array[Float32, MAX_PADS]
    var rumble_duration_ms: Array[Int, MAX_PADS]
    var rumble_dispatch_count: Int
    var slot_engines: Array[UInt64, MAX_PADS]
    var haptic_engines_left: Array[UInt64, MAX_PADS]
    var haptic_engines_right: Array[UInt64, MAX_PADS]
    var haptic_players_left: Array[UInt64, MAX_PADS]
    var haptic_players_right: Array[UInt64, MAX_PADS]
    var slot_engine_active: Array[Bool, MAX_PADS]
    var slot_rumble_dispatch_count: Array[Int, MAX_PADS]
    var slot_engine_teardown_count: Int
    var player_release_count: Int
    var _owns_dl_handles: Bool

    def __init__(out self):
        self.objc_lib = 0
        self.gc_lib = 0
        self.ch_lib = 0
        self.fn_get_class = 0
        self.fn_sel_reg = 0
        self.fn_msg_send = 0
        self.initialized = False
        self.connected_count = 0
        self.slot_connected = Array[Bool, MAX_PADS](fill=False)
        self.slot_vendor_ids = Array[UInt16, MAX_PADS](fill=UInt16(0))
        self.slot_product_names = List[String](capacity=MAX_PADS)
        for _ in range(MAX_PADS):
            self.slot_product_names.append(String())
        self.slot_player_indices = Array[Int, MAX_PADS](fill=-1)
        self.rumble_low = Array[Float32, MAX_PADS](fill=Float32(0.0))
        self.rumble_high = Array[Float32, MAX_PADS](fill=Float32(0.0))
        self.rumble_duration_ms = Array[Int, MAX_PADS](fill=0)
        self.rumble_dispatch_count = 0
        self.slot_engines = Array[UInt64, MAX_PADS](fill=UInt64(0))
        self.haptic_engines_left = Array[UInt64, MAX_PADS](fill=UInt64(0))
        self.haptic_engines_right = Array[UInt64, MAX_PADS](fill=UInt64(0))
        self.haptic_players_left = Array[UInt64, MAX_PADS](fill=UInt64(0))
        self.haptic_players_right = Array[UInt64, MAX_PADS](fill=UInt64(0))
        self.slot_engine_active = Array[Bool, MAX_PADS](fill=False)
        self.slot_rumble_dispatch_count = Array[Int, MAX_PADS](fill=0)
        self.slot_engine_teardown_count = 0
        self.player_release_count = 0
        self._owns_dl_handles = False

    def __moveinit__(out self, deinit existing: Self):
        self.objc_lib = existing.objc_lib
        self.gc_lib = existing.gc_lib
        self.ch_lib = existing.ch_lib
        self.fn_get_class = existing.fn_get_class
        self.fn_sel_reg = existing.fn_sel_reg
        self.fn_msg_send = existing.fn_msg_send
        self.initialized = existing.initialized
        self.connected_count = existing.connected_count
        self.slot_connected = existing.slot_connected
        self.slot_vendor_ids = existing.slot_vendor_ids
        self.slot_product_names = existing.slot_product_names^
        self.slot_player_indices = existing.slot_player_indices
        self.rumble_low = existing.rumble_low
        self.rumble_high = existing.rumble_high
        self.rumble_duration_ms = existing.rumble_duration_ms
        self.rumble_dispatch_count = existing.rumble_dispatch_count
        self.slot_engines = existing.slot_engines
        self.haptic_engines_left = existing.haptic_engines_left
        self.haptic_engines_right = existing.haptic_engines_right
        self.haptic_players_left = existing.haptic_players_left
        self.haptic_players_right = existing.haptic_players_right
        self.slot_engine_active = existing.slot_engine_active
        self.slot_rumble_dispatch_count = existing.slot_rumble_dispatch_count
        self.slot_engine_teardown_count = existing.slot_engine_teardown_count
        self.player_release_count = existing.player_release_count
        self._owns_dl_handles = existing._owns_dl_handles
        existing.objc_lib = 0
        existing.gc_lib = 0
        existing.ch_lib = 0
        existing.initialized = False
        existing._owns_dl_handles = False
        existing.slot_engines = Array[UInt64, MAX_PADS](fill=UInt64(0))
        existing.haptic_engines_left = Array[UInt64, MAX_PADS](fill=UInt64(0))
        existing.haptic_engines_right = Array[UInt64, MAX_PADS](fill=UInt64(0))
        existing.haptic_players_left = Array[UInt64, MAX_PADS](fill=UInt64(0))
        existing.haptic_players_right = Array[UInt64, MAX_PADS](fill=UInt64(0))
        existing.slot_engine_active = Array[Bool, MAX_PADS](fill=False)

    def __deinit__(deinit self):
        self.shutdown()

    def _cls(self, name: String) -> UInt64:
        if self.fn_get_class == 0:
            return UInt64(0)
        var owned = name
        var fn_p = self.fn_get_class
        comptime GetClsFn = def(Int) thin abi("C") -> UInt64
        var c = Pointer(to=fn_p).unsafe_bitcast[GetClsFn]()[unsafe_offset=0](
            Int(owned.as_c_string_span().ptr())
        )
        _ = owned.byte_length()
        return c

    def _sel(self, name: String) -> UInt64:
        if self.fn_sel_reg == 0:
            return UInt64(0)
        var owned = name
        var fn_p = self.fn_sel_reg
        comptime SelFn = def(Int) thin abi("C") -> UInt64
        var s = Pointer(to=fn_p).unsafe_bitcast[SelFn]()[unsafe_offset=0](
            Int(owned.as_c_string_span().ptr())
        )
        _ = owned.byte_length()
        return s

    def _msg0(self, obj: UInt64, sel_name: String) -> UInt64:
        if obj == 0 or self.fn_msg_send == 0:
            return UInt64(0)
        var sel = self._sel(sel_name)
        var fn_p = self.fn_msg_send
        comptime Msg0 = def(UInt64, UInt64) thin abi("C") -> UInt64
        return Pointer(to=fn_p).unsafe_bitcast[Msg0]()[unsafe_offset=0](obj, sel)

    def _msg0_f32(self, obj: UInt64, sel_name: String) -> Float32:
        if obj == 0 or self.fn_msg_send == 0:
            return Float32(0.0)
        var sel = self._sel(sel_name)
        var fn_p = self.fn_msg_send
        comptime MsgF32 = def(UInt64, UInt64) thin abi("C") -> Float32
        return Pointer(to=fn_p).unsafe_bitcast[MsgF32]()[unsafe_offset=0](obj, sel)

    def _msg1_u64(self, obj: UInt64, sel_name: String, arg0: UInt64) -> UInt64:
        if obj == 0 or self.fn_msg_send == 0:
            return UInt64(0)
        var sel = self._sel(sel_name)
        var fn_p = self.fn_msg_send
        comptime Msg1 = def(UInt64, UInt64, UInt64) thin abi("C") -> UInt64
        return Pointer(to=fn_p).unsafe_bitcast[Msg1]()[unsafe_offset=0](obj, sel, arg0)

    def _msg1_int(self, obj: UInt64, sel_name: String, arg0: Int) -> UInt64:
        if obj == 0 or self.fn_msg_send == 0:
            return UInt64(0)
        var sel = self._sel(sel_name)
        var fn_p = self.fn_msg_send
        comptime Msg1I = def(UInt64, UInt64, Int) thin abi("C") -> UInt64
        return Pointer(to=fn_p).unsafe_bitcast[Msg1I]()[unsafe_offset=0](obj, sel, arg0)

    def _nsstring(self, text: String) -> UInt64:
        var cls = self._cls("NSString")
        if cls == 0 or self.fn_msg_send == 0:
            return UInt64(0)
        var sel = self._sel("stringWithUTF8String:")
        var owned = text
        var fn_p = self.fn_msg_send
        comptime MsgPtr = def(UInt64, UInt64, Int) thin abi("C") -> UInt64
        var ns = Pointer(to=fn_p).unsafe_bitcast[MsgPtr]()[unsafe_offset=0](
            cls, sel, Int(owned.as_c_string_span().ptr())
        )
        _ = owned.byte_length()
        return ns

    def _load_darwin_frameworks(mut self) -> Bool:
        if self.initialized:
            return True
        self.objc_lib = dl_open("/usr/lib/libobjc.A.dylib")
        self.gc_lib = dl_open("/System/Library/Frameworks/GameController.framework/GameController")
        self.ch_lib = dl_open("/System/Library/Frameworks/CoreHaptics.framework/CoreHaptics")
        self._owns_dl_handles = True
        if self.objc_lib == 0 or self.gc_lib == 0:
            self.shutdown()
            return False
        self.fn_get_class = dl_sym(self.objc_lib, "objc_getClass")
        self.fn_sel_reg = dl_sym(self.objc_lib, "sel_registerName")
        self.fn_msg_send = dl_sym(self.objc_lib, "objc_msgSend")
        if self.fn_get_class == 0 or self.fn_sel_reg == 0 or self.fn_msg_send == 0:
            self.shutdown()
            return False
        self.initialized = True
        return True

    def initialize(mut self) -> Bool:
        """Loads `GameController.framework` & `CoreHaptics.framework` via `dl_open` on macOS/iOS."""
        comptime if CompilationTarget.is_macos():
            return self._load_darwin_frameworks()
        elif not CompilationTarget.is_linux():
            if current_target_os() == TARGET_OS_IOS:
                return self._load_darwin_frameworks()
            return False
        else:
            return False

    def _read_button_pressed(self, gamepad: UInt64, sel_name: String) -> Bool:
        var btn = self._msg0(gamepad, sel_name)
        if btn == 0:
            return False
        return (self._msg0(btn, "isPressed") & UInt64(0xFF)) != UInt64(0)

    def _read_axis_value(self, axis_obj: UInt64) -> Float32:
        if axis_obj == 0:
            return Float32(0.0)
        return self._msg0_f32(axis_obj, "value")

    def _nsstring_to_utf8(self, ns_str: UInt64) -> String:
        if ns_str == 0 or self.fn_msg_send == 0:
            return String()
        var ptr = Int(self._msg0(ns_str, "UTF8String"))
        if ptr == 0:
            return String()
        var bytes = List[UInt8]()
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=ptr)
        for i in range(512):
            var b = p[unsafe_offset=i]
            if b == 0:
                break
            bytes.append(b)
        return String(unsafe_from_utf8=bytes) if len(bytes) > 0 else String()

    def set_slot_metadata(
        mut self,
        slot: Int,
        connected: Bool,
        vendor_id: UInt16 = UInt16(0),
        product_name: String = "",
        player_index: Int = -1,
    ):
        """Records multi-slot controller metadata (`vendor_id`, `product_name`, `player_index`, #035)."""
        if slot < 0 or slot >= MAX_PADS:
            return
        while len(self.slot_product_names) < MAX_PADS:
            self.slot_product_names.append(String())
        if not connected:
            self.slot_connected[slot] = False
            self.slot_vendor_ids[slot] = UInt16(0)
            self.slot_product_names[slot] = String()
            self.slot_player_indices[slot] = -1
            self.rumble_low[slot] = Float32(0.0)
            self.rumble_high[slot] = Float32(0.0)
            self.rumble_duration_ms[slot] = 0
            self.stop_and_release_slot_engine(slot)
        else:
            var eff_vid = vendor_id if vendor_id != UInt16(0) else infer_gamepad_vendor_id(product_name)
            self.slot_connected[slot] = True
            self.slot_vendor_ids[slot] = eff_vid
            self.slot_product_names[slot] = product_name
            self.slot_player_indices[slot] = player_index if player_index >= 0 else slot
        var cnt = 0
        for i in range(MAX_PADS):
            if self.slot_connected[i]:
                cnt += 1
        self.connected_count = cnt

    def slot_vendor_id(self, slot: Int = 0) -> UInt16:
        if slot < 0 or slot >= MAX_PADS:
            return UInt16(0)
        return self.slot_vendor_ids[slot]

    def slot_product_name(self, slot: Int = 0) -> String:
        if slot < 0 or slot >= len(self.slot_product_names):
            return String()
        return self.slot_product_names[slot]

    def apply_snapshot(
        mut self,
        snap: AppleGamepadSnapshot,
        mut input: InputState,
        slot: Int = 0,
        player_index: Int = -1,
    ):
        """Applies `snap` into `input.pads[slot]` and updates hub multi-slot metadata (#035)."""
        var vid = snap.vendor_id if snap.vendor_id != UInt16(0) else infer_gamepad_vendor_id(snap.product_name)
        self.set_slot_metadata(slot, snap.connected, vid, snap.product_name, player_index)
        apply_apple_gamepad_snapshot(snap, input, slot)

    def _poll_darwin_controllers(mut self, mut input: InputState) -> Int:
        if not self.initialized or self.fn_msg_send == 0:
            return 0
        var gc_cls = self._cls("GCController")
        if gc_cls == 0:
            return 0
        var arr = self._msg0(gc_cls, "controllers")
        if arr == 0:
            for slot in range(MAX_PADS):
                self.set_slot_metadata(slot, False)
                apply_apple_gamepad_snapshot(AppleGamepadSnapshot(), input, slot)
            return 0
        var count = min(MAX_PADS, max(0, Int(self._msg0(arr, "count"))))
        for slot in range(MAX_PADS):
            if slot >= count:
                self.set_slot_metadata(slot, False)
                apply_apple_gamepad_snapshot(AppleGamepadSnapshot(), input, slot)
                continue
            var ctrl = self._msg1_int(arr, "objectAtIndex:", slot)
            if ctrl == 0:
                self.set_slot_metadata(slot, False)
                apply_apple_gamepad_snapshot(AppleGamepadSnapshot(), input, slot)
                continue
            var ext = self._msg0(ctrl, "extendedGamepad")
            if ext == 0:
                self.set_slot_metadata(slot, False)
                apply_apple_gamepad_snapshot(AppleGamepadSnapshot(), input, slot)
                continue
            var snap = AppleGamepadSnapshot()
            snap.connected = True
            var vendor_name = self._nsstring_to_utf8(self._msg0(ctrl, "vendorName"))
            var prod_cat = self._nsstring_to_utf8(self._msg0(ctrl, "productCategory"))
            snap.product_name = vendor_name if vendor_name.byte_length() > 0 else prod_cat
            snap.vendor_id = infer_gamepad_vendor_id(snap.product_name)
            if snap.vendor_id == UInt16(0) and prod_cat.byte_length() > 0:
                snap.vendor_id = infer_gamepad_vendor_id(prod_cat)
            var p_idx = Int(Int64(self._msg0(ctrl, "playerIndex")))
            var ls = self._msg0(ext, "leftThumbstick")
            if ls != 0:
                snap.left_x = self._read_axis_value(self._msg0(ls, "xAxis"))
                snap.left_y = self._read_axis_value(self._msg0(ls, "yAxis"))
            var rs = self._msg0(ext, "rightThumbstick")
            if rs != 0:
                snap.right_x = self._read_axis_value(self._msg0(rs, "xAxis"))
                snap.right_y = self._read_axis_value(self._msg0(rs, "yAxis"))
            var dpad = self._msg0(ext, "dpad")
            if dpad != 0:
                snap.dpad_x = self._read_axis_value(self._msg0(dpad, "xAxis"))
                snap.dpad_y = self._read_axis_value(self._msg0(dpad, "yAxis"))
            snap.left_trigger = self._read_axis_value(self._msg0(ext, "leftTrigger"))
            snap.right_trigger = self._read_axis_value(self._msg0(ext, "rightTrigger"))
            snap.button_a = self._read_button_pressed(ext, "buttonA")
            snap.button_b = self._read_button_pressed(ext, "buttonB")
            snap.button_x = self._read_button_pressed(ext, "buttonX")
            snap.button_y = self._read_button_pressed(ext, "buttonY")
            snap.left_shoulder = self._read_button_pressed(ext, "leftShoulder")
            snap.right_shoulder = self._read_button_pressed(ext, "rightShoulder")
            snap.button_menu = self._read_button_pressed(ext, "buttonMenu")
            snap.button_options = self._read_button_pressed(ext, "buttonOptions")
            snap.button_home = self._read_button_pressed(ext, "buttonHome")
            snap.left_thumbstick_btn = self._read_button_pressed(ext, "leftThumbstickButton")
            snap.right_thumbstick_btn = self._read_button_pressed(ext, "rightThumbstickButton")
            self.apply_snapshot(snap, input, slot, p_idx)
        return self.connected_count

    def poll(mut self, mut input: InputState) -> Int:
        """Polls connected Apple `GCController` instances into `InputState.pads` (#035)."""
        comptime if CompilationTarget.is_macos():
            return self._poll_darwin_controllers(input)
        elif not CompilationTarget.is_linux():
            if current_target_os() == TARGET_OS_IOS:
                return self._poll_darwin_controllers(input)
            return 0
        else:
            _ = input.uses_legacy_jsdev()
            return 0

    def _release_ch_player(mut self, player: UInt64):
        """Stops and releases a previously stored `CHHapticPatternPlayer` Objective-C object (#035)."""
        if player == 0 or self.fn_msg_send == 0:
            return
        var fn_p = self.fn_msg_send
        var err_slot = UInt64(0)
        var sel_stop = self._sel("stopAtTime:error:")
        if sel_stop != 0:
            comptime StopAtFn = def(UInt64, UInt64, Float64, Int) thin abi("C") -> UInt8
            _ = Pointer(to=fn_p).unsafe_bitcast[StopAtFn]()[unsafe_offset=0](
                player, sel_stop, Float64(0.0), Int(Pointer(to=err_slot))
            )
        var sel_release = self._sel("release")
        if sel_release != 0:
            comptime Msg0Fn = def(UInt64, UInt64) thin abi("C") -> UInt64
            _ = Pointer(to=fn_p).unsafe_bitcast[Msg0Fn]()[unsafe_offset=0](player, sel_release)
        self.player_release_count += 1

    def _play_ch_motor(
        mut self,
        engine: UInt64,
        intensity: Float32,
        sharpness: Float32,
        duration_s: Float64,
        slot: Int = -1,
        is_right: Bool = False,
    ):
        if engine == 0 or self.fn_msg_send == 0 or self.ch_lib == 0:
            return
        if slot >= 0 and slot < MAX_PADS:
            var prev_player = self.haptic_players_right[slot] if is_right else self.haptic_players_left[slot]
            if prev_player != 0:
                self._release_ch_player(prev_player)
                if is_right:
                    self.haptic_players_right[slot] = UInt64(0)
                else:
                    self.haptic_players_left[slot] = UInt64(0)
        if intensity <= Float32(1e-4) or duration_s <= Float64(0.0):
            return
        var param_cls = self._cls("CHHapticEventParameter")
        var ev_cls = self._cls("CHHapticEvent")
        var pat_cls = self._cls("CHHapticPattern")
        var arr_cls = self._cls("NSArray")
        if param_cls == 0 or ev_cls == 0 or pat_cls == 0 or arr_cls == 0:
            return
        var id_int = self._nsstring("CHHapticEventParameterIDHapticIntensity")
        var id_shp = self._nsstring("CHHapticEventParameterIDHapticSharpness")
        var ev_type = self._nsstring("CHHapticEventTypeHapticContinuous")
        if id_int == 0 or id_shp == 0 or ev_type == 0:
            return
        var fn_p = self.fn_msg_send
        comptime InitParamFn = def(UInt64, UInt64, UInt64, Float32) thin abi("C") -> UInt64
        comptime InitEventFn = def(UInt64, UInt64, UInt64, UInt64, Float64, Float64) thin abi("C") -> UInt64
        comptime InitPatFn = def(UInt64, UInt64, UInt64, UInt64, Int) thin abi("C") -> UInt64
        comptime Arr2Fn = def(UInt64, UInt64, Int, Int) thin abi("C") -> UInt64
        comptime StartAtFn = def(UInt64, UInt64, Float64, Int) thin abi("C") -> UInt8

        var sel_init_param = self._sel("initWithParameterID:value:")
        var p_int = Pointer(to=fn_p).unsafe_bitcast[InitParamFn]()[unsafe_offset=0](
            self._msg0(param_cls, "alloc"), sel_init_param, id_int, intensity
        )
        var p_shp = Pointer(to=fn_p).unsafe_bitcast[InitParamFn]()[unsafe_offset=0](
            self._msg0(param_cls, "alloc"), sel_init_param, id_shp, sharpness
        )
        var p_pair = Array[UInt64, 2](fill=UInt64(0))
        p_pair[0] = p_int
        p_pair[1] = p_shp
        var sel_arr = self._sel("arrayWithObjects:count:")
        var params_arr = Pointer(to=fn_p).unsafe_bitcast[Arr2Fn]()[unsafe_offset=0](
            arr_cls, sel_arr, Int(Pointer(to=p_pair)), 2
        )
        _ = p_pair[0]
        var sel_init_ev = self._sel("initWithEventType:parameters:relativeTime:duration:")
        var ev = Pointer(to=fn_p).unsafe_bitcast[InitEventFn]()[unsafe_offset=0](
            self._msg0(ev_cls, "alloc"), sel_init_ev, ev_type, params_arr, Float64(0.0), duration_s
        )
        var ev_one = Array[UInt64, 1](fill=ev)
        var evs_arr = Pointer(to=fn_p).unsafe_bitcast[Arr2Fn]()[unsafe_offset=0](
            arr_cls, sel_arr, Int(Pointer(to=ev_one)), 1
        )
        _ = ev_one[0]
        var err_slot = UInt64(0)
        var sel_init_pat = self._sel("initWithEvents:parameters:error:")
        var pat = Pointer(to=fn_p).unsafe_bitcast[InitPatFn]()[unsafe_offset=0](
            self._msg0(pat_cls, "alloc"), sel_init_pat, evs_arr, UInt64(0), Int(Pointer(to=err_slot))
        )
        if pat != 0:
            var sel_mk = self._sel("makePlayerWithPattern:error:")
            comptime MkPlayerFn = def(UInt64, UInt64, UInt64, Int) thin abi("C") -> UInt64
            var player = Pointer(to=fn_p).unsafe_bitcast[MkPlayerFn]()[unsafe_offset=0](
                engine, sel_mk, pat, Int(Pointer(to=err_slot))
            )
            if player != 0:
                _ = self._msg0(player, "retain")
                var sel_start = self._sel("startAtTime:error:")
                _ = Pointer(to=fn_p).unsafe_bitcast[StartAtFn]()[unsafe_offset=0](
                    player, sel_start, Float64(0.0), Int(Pointer(to=err_slot))
                )
                if slot >= 0 and slot < MAX_PADS:
                    if is_right:
                        self.haptic_players_right[slot] = player
                    else:
                        self.haptic_players_left[slot] = player
                else:
                    self._release_ch_player(player)
            _ = self._msg0(pat, "release")
        if ev != 0:
            _ = self._msg0(ev, "release")
        if p_int != 0:
            _ = self._msg0(p_int, "release")
        if p_shp != 0:
            _ = self._msg0(p_shp, "release")

    def slot_engine(self, slot: Int = 0) -> UInt64:
        """Returns the per-slot `CHHapticEngine` handle (`slot_engines[slot]`, #035)."""
        if slot < 0 or slot >= MAX_PADS:
            return UInt64(0)
        return self.slot_engines[slot]

    def stop_and_release_slot_engine(mut self, slot: Int):
        """Cleanly stops & releases the per-slot `CHHapticPatternPlayer` and `CHHapticEngine`
        handles (`slot_engines[slot]`, left/right locality engines) on disconnect or zero-stop (#035)."""
        if slot < 0 or slot >= MAX_PADS:
            return
        var pl_l = self.haptic_players_left[slot]
        var pl_r = self.haptic_players_right[slot]
        if pl_l != 0:
            self._release_ch_player(pl_l)
            self.haptic_players_left[slot] = UInt64(0)
        if pl_r != 0 and pl_r != pl_l:
            self._release_ch_player(pl_r)
        self.haptic_players_right[slot] = UInt64(0)
        var primary = self.slot_engines[slot]
        var left = self.haptic_engines_left[slot]
        var right = self.haptic_engines_right[slot]
        var had_any = (primary != 0) or (left != 0) or (right != 0) or self.slot_engine_active[slot]
        if self.fn_msg_send != 0:
            if primary != 0:
                _ = self._msg1_u64(primary, "stopWithCompletionHandler:", UInt64(0))
                _ = self._msg0(primary, "release")
            if left != 0 and left != primary:
                _ = self._msg1_u64(left, "stopWithCompletionHandler:", UInt64(0))
                _ = self._msg0(left, "release")
            if right != 0 and right != primary and right != left:
                _ = self._msg1_u64(right, "stopWithCompletionHandler:", UInt64(0))
                _ = self._msg0(right, "release")
        self.slot_engines[slot] = UInt64(0)
        self.haptic_engines_left[slot] = UInt64(0)
        self.haptic_engines_right[slot] = UInt64(0)
        self.slot_engine_active[slot] = False
        if had_any:
            self.slot_engine_teardown_count += 1

    def _dispatch_darwin_rumble(mut self, slot: Int, low: Float32, high: Float32, duration_ms: Int):
        if not self.initialized or self.fn_msg_send == 0 or self.ch_lib == 0:
            return
        if duration_ms <= 0 or (low <= Float32(1e-4) and high <= Float32(1e-4)):
            self.stop_and_release_slot_engine(slot)
            return
        var gc_cls = self._cls("GCController")
        if gc_cls == 0:
            return
        var arr = self._msg0(gc_cls, "controllers")
        if arr == 0:
            return
        var count = Int(self._msg0(arr, "count"))
        if slot < 0 or slot >= count:
            return
        var ctrl = self._msg1_int(arr, "objectAtIndex:", slot)
        if ctrl == 0:
            return
        var haptics = self._msg0(ctrl, "haptics")
        if haptics == 0:
            return
        var err_slot = UInt64(0)
        if self.slot_engines[slot] == 0:
            var loc_l = self._nsstring("GCHapticsLocalityLeftHandle")
            var eng_l = self._msg1_u64(haptics, "createEngineWithLocality:", loc_l)
            if eng_l == 0:
                var loc_def = self._nsstring("GCHapticsLocalityDefault")
                eng_l = self._msg1_u64(haptics, "createEngineWithLocality:", loc_def)
            if eng_l != 0:
                _ = self._msg1_int(eng_l, "startAndReturnError:", Int(Pointer(to=err_slot)))
                self.slot_engines[slot] = eng_l
                self.haptic_engines_left[slot] = eng_l
        elif self.haptic_engines_left[slot] == 0:
            self.haptic_engines_left[slot] = self.slot_engines[slot]
        if self.haptic_engines_right[slot] == 0:
            var loc_r = self._nsstring("GCHapticsLocalityRightHandle")
            var eng_r = self._msg1_u64(haptics, "createEngineWithLocality:", loc_r)
            if eng_r != 0:
                _ = self._msg1_int(eng_r, "startAndReturnError:", Int(Pointer(to=err_slot)))
                self.haptic_engines_right[slot] = eng_r
                if self.slot_engines[slot] == 0:
                    self.slot_engines[slot] = eng_r
        var dur_s = Float64(duration_ms) / Float64(1000.0)
        var left_eng = self.haptic_engines_left[slot] if self.haptic_engines_left[slot] != 0 else self.slot_engines[slot]
        if left_eng != 0:
            self._play_ch_motor(left_eng, low, Float32(0.2), dur_s, slot=slot, is_right=False)
        if self.haptic_engines_right[slot] != 0:
            self._play_ch_motor(self.haptic_engines_right[slot], high, Float32(0.85), dur_s, slot=slot, is_right=True)
        elif left_eng != 0 and high > low:
            self._play_ch_motor(left_eng, high, Float32(0.85), dur_s, slot=slot, is_right=True)

    def set_rumble(
        mut self,
        low: Float32,
        high: Float32,
        duration_ms: Int = 150,
        slot: Int = 0,
    ) -> Bool:
        """Sets per-slot dual-motor haptic rumble (`low` heavy motor, `high` light motor) for `slot`
        via `GCController.haptics` / `CHHapticEngine` (`slot_engines[slot]`), with clean stop/teardown
        on zero duration or zero intensity (#035)."""
        if slot < 0 or slot >= MAX_PADS:
            return False
        var c_low = max(Float32(0.0), min(Float32(1.0), low)) if isfinite(low) else Float32(0.0)
        var c_high = max(Float32(0.0), min(Float32(1.0), high)) if isfinite(high) else Float32(0.0)
        var c_dur = max(0, min(5000, duration_ms))
        self.rumble_low[slot] = c_low
        self.rumble_high[slot] = c_high
        self.rumble_duration_ms[slot] = c_dur
        self.rumble_dispatch_count += 1
        self.slot_rumble_dispatch_count[slot] += 1
        if c_dur <= 0 or (c_low <= Float32(1e-4) and c_high <= Float32(1e-4)):
            self.stop_and_release_slot_engine(slot)
            return True
        self.slot_engine_active[slot] = True
        comptime if CompilationTarget.is_macos():
            self._dispatch_darwin_rumble(slot, c_low, c_high, c_dur)
        elif not CompilationTarget.is_linux():
            if current_target_os() == TARGET_OS_IOS:
                self._dispatch_darwin_rumble(slot, c_low, c_high, c_dur)
        else:
            if self.initialized and self.fn_msg_send != 0 and self.ch_lib != 0:
                self._dispatch_darwin_rumble(slot, c_low, c_high, c_dur)
        return True

    def shutdown(mut self):
        for slot in range(MAX_PADS):
            self.stop_and_release_slot_engine(slot)
        if self._owns_dl_handles:
            if self.ch_lib != 0:
                _ = dl_close(self.ch_lib)
            if self.gc_lib != 0:
                _ = dl_close(self.gc_lib)
            if self.objc_lib != 0:
                _ = dl_close(self.objc_lib)
        self.ch_lib = 0
        self.gc_lib = 0
        self.objc_lib = 0
        self._owns_dl_handles = False
        self.fn_get_class = 0
        self.fn_sel_reg = 0
        self.fn_msg_send = 0
        self.initialized = False
        self.connected_count = 0


struct CocoaWindow(WindowBackend):
    """Pure-Mojo macOS Cocoa `WindowBackend` (`libobjc.A.dylib` + AppKit + `CAMetalLayer`)."""
    var ns_app: UInt64
    var ns_window: UInt64
    var ns_view: UInt64
    var ca_metal_layer: UInt64
    var width: Int
    var height: Int
    var backing_scale: Float32
    var close_requested: Bool
    var focused: Bool
    var fullscreen: Bool
    var pointer_locked: Bool
    var window_title: String
    var clipboard_text: String
    var clipboard_owned: Bool
    var gpu_swapchain: UInt64
    var objc_lib: Int
    var appkit_lib: Int
    var quartz_lib: Int
    var coregraphics_lib: Int
    var corefoundation_lib: Int
    var fn_get_class: Int
    var fn_sel_reg: Int
    var fn_msg_send: Int
    var fn_msg_send_stret: Int
    # Cached CoreFoundation / CoreGraphics symbols for zero-dl_sym per-frame `present_argb`
    var fn_cf_data_create: Int
    var fn_cf_release: Int
    var fn_cg_prov_create: Int
    var fn_cg_colorspace_rgb: Int
    var fn_cg_image_create: Int
    var fn_cg_prov_release: Int
    var fn_cg_colorspace_release: Int
    var fn_cg_image_release: Int
    var pending_text_utf8: String
    var pending_dropped_files: List[String]
    var active_flag: Bool
    # v6 Retina CAMetalLayer sync + NSWindowDelegate + Mobile/Desktop lifecycle state
    var ns_delegate: UInt64
    var delegate_state_ptr: Int
    var miniaturized: Bool
    var metal_contents_scale: Float32
    var metal_drawable_width: Int
    var metal_drawable_height: Int
    var metal_sync_count: Int
    var lifecycle_queue: List[LifecycleEvent]
    var vkb_visible: Bool
    var safe_insets: SafeAreaInsets
    var thermal_state: ThermalPowerState
    var last_frame_time_s: Float64
    var game_controllers: AppleGameControllerHub
    # NSTextInputClient IME state & NSCursor shape
    var ime_active: Bool
    var ime_caret_rect: CocoaRect
    var ime_marked_text: String
    var ime_marked_cursor: Int
    var ime_marked_sel_len: Int
    var ime_state_ptr: Int
    var ns_view_ime_registered: Bool
    var cursor_shape: Int

    def __init__(out self):
        self.ns_app = 0
        self.ns_window = 0
        self.ns_view = 0
        self.ca_metal_layer = 0
        self.width = 1280
        self.height = 720
        self.backing_scale = 1.0
        self.close_requested = False
        self.focused = True
        self.fullscreen = False
        self.pointer_locked = False
        self.window_title = "FLINT ENGINE"
        self.clipboard_text = ""
        self.clipboard_owned = False
        self.gpu_swapchain = 0
        self.objc_lib = 0
        self.appkit_lib = 0
        self.quartz_lib = 0
        self.coregraphics_lib = 0
        self.corefoundation_lib = 0
        self.fn_get_class = 0
        self.fn_sel_reg = 0
        self.fn_msg_send = 0
        self.fn_msg_send_stret = 0
        self.fn_cf_data_create = 0
        self.fn_cf_release = 0
        self.fn_cg_prov_create = 0
        self.fn_cg_colorspace_rgb = 0
        self.fn_cg_image_create = 0
        self.fn_cg_prov_release = 0
        self.fn_cg_colorspace_release = 0
        self.fn_cg_image_release = 0
        self.pending_text_utf8 = ""
        self.pending_dropped_files = List[String]()
        self.active_flag = False
        self.ns_delegate = 0
        self.delegate_state_ptr = 0
        self.miniaturized = False
        self.metal_contents_scale = 1.0
        self.metal_drawable_width = 1280
        self.metal_drawable_height = 720
        self.metal_sync_count = 0
        self.lifecycle_queue = List[LifecycleEvent]()
        self.vkb_visible = False
        self.safe_insets = SafeAreaInsets()
        self.thermal_state = ThermalPowerState()
        self.last_frame_time_s = 0.0
        self.game_controllers = AppleGameControllerHub()
        self.ime_active = False
        self.ime_caret_rect = CocoaRect(0.0, 0.0, 1.0, 16.0)
        self.ime_marked_text = ""
        self.ime_marked_cursor = 0
        self.ime_marked_sel_len = 0
        self.ime_state_ptr = 0
        self.ns_view_ime_registered = False
        self.cursor_shape = 1

    def __moveinit__(out self, deinit existing: Self):
        self.ns_app = existing.ns_app
        self.ns_window = existing.ns_window
        self.ns_view = existing.ns_view
        self.ca_metal_layer = existing.ca_metal_layer
        self.width = existing.width
        self.height = existing.height
        self.backing_scale = existing.backing_scale
        self.close_requested = existing.close_requested
        self.focused = existing.focused
        self.fullscreen = existing.fullscreen
        self.pointer_locked = existing.pointer_locked
        self.window_title = existing.window_title^
        self.clipboard_text = existing.clipboard_text^
        self.clipboard_owned = existing.clipboard_owned
        self.gpu_swapchain = existing.gpu_swapchain
        self.objc_lib = existing.objc_lib
        self.appkit_lib = existing.appkit_lib
        self.quartz_lib = existing.quartz_lib
        self.coregraphics_lib = existing.coregraphics_lib
        self.corefoundation_lib = existing.corefoundation_lib
        self.fn_get_class = existing.fn_get_class
        self.fn_sel_reg = existing.fn_sel_reg
        self.fn_msg_send = existing.fn_msg_send
        self.fn_msg_send_stret = existing.fn_msg_send_stret
        self.fn_cf_data_create = existing.fn_cf_data_create
        self.fn_cf_release = existing.fn_cf_release
        self.fn_cg_prov_create = existing.fn_cg_prov_create
        self.fn_cg_colorspace_rgb = existing.fn_cg_colorspace_rgb
        self.fn_cg_image_create = existing.fn_cg_image_create
        self.fn_cg_prov_release = existing.fn_cg_prov_release
        self.fn_cg_colorspace_release = existing.fn_cg_colorspace_release
        self.fn_cg_image_release = existing.fn_cg_image_release
        self.pending_text_utf8 = existing.pending_text_utf8^
        self.pending_dropped_files = existing.pending_dropped_files^
        self.active_flag = existing.active_flag
        self.ns_delegate = existing.ns_delegate
        self.delegate_state_ptr = existing.delegate_state_ptr
        self.miniaturized = existing.miniaturized
        self.metal_contents_scale = existing.metal_contents_scale
        self.metal_drawable_width = existing.metal_drawable_width
        self.metal_drawable_height = existing.metal_drawable_height
        self.metal_sync_count = existing.metal_sync_count
        self.lifecycle_queue = existing.lifecycle_queue^
        self.vkb_visible = existing.vkb_visible
        self.safe_insets = existing.safe_insets
        self.thermal_state = existing.thermal_state
        self.last_frame_time_s = existing.last_frame_time_s
        self.game_controllers = existing.game_controllers^
        self.ime_active = existing.ime_active
        self.ime_caret_rect = existing.ime_caret_rect
        self.ime_marked_text = existing.ime_marked_text^
        self.ime_marked_cursor = existing.ime_marked_cursor
        self.ime_marked_sel_len = existing.ime_marked_sel_len
        self.ime_state_ptr = existing.ime_state_ptr
        self.ns_view_ime_registered = existing.ns_view_ime_registered
        self.cursor_shape = existing.cursor_shape
        existing.ns_app = 0
        existing.ns_window = 0
        existing.ns_view = 0
        existing.ca_metal_layer = 0
        existing.gpu_swapchain = 0
        existing.objc_lib = 0
        existing.appkit_lib = 0
        existing.quartz_lib = 0
        existing.coregraphics_lib = 0
        existing.corefoundation_lib = 0
        existing.fn_get_class = 0
        existing.fn_sel_reg = 0
        existing.fn_msg_send = 0
        existing.fn_msg_send_stret = 0
        existing.fn_cf_data_create = 0
        existing.fn_cf_release = 0
        existing.fn_cg_prov_create = 0
        existing.fn_cg_colorspace_rgb = 0
        existing.fn_cg_image_create = 0
        existing.fn_cg_prov_release = 0
        existing.fn_cg_colorspace_release = 0
        existing.fn_cg_image_release = 0
        existing.active_flag = False
        existing.ns_delegate = 0
        existing.delegate_state_ptr = 0
        existing.ime_state_ptr = 0
        existing.ns_view_ime_registered = False

    def __deinit__(deinit self):
        self.shutdown()

    def active(self) -> Bool:
        return self.active_flag and self.ns_window != 0

    def _objc_cls(self, name: String) -> UInt64:
        if self.fn_get_class == 0:
            return 0
        var fn_p = self.fn_get_class
        var owned = name
        comptime GetClsFn = def(Int) thin abi("C") -> UInt64
        var c = Pointer(to=fn_p).unsafe_bitcast[GetClsFn]()[unsafe_offset=0](
            Int(owned.as_c_string_span().ptr())
        )
        _ = owned.byte_length()
        return c

    def _objc_sel(self, name: String) -> UInt64:
        if self.fn_sel_reg == 0:
            return 0
        var fn_p = self.fn_sel_reg
        var owned = name
        comptime SelFn = def(Int) thin abi("C") -> UInt64
        var s = Pointer(to=fn_p).unsafe_bitcast[SelFn]()[unsafe_offset=0](
            Int(owned.as_c_string_span().ptr())
        )
        _ = owned.byte_length()
        return s

    def _msg0(self, obj: UInt64, sel_name: String) -> UInt64:
        if obj == 0 or self.fn_msg_send == 0:
            return 0
        var sel = self._objc_sel(sel_name)
        var fn_p = self.fn_msg_send
        comptime Msg0 = def(UInt64, UInt64) thin abi("C") -> UInt64
        return Pointer(to=fn_p).unsafe_bitcast[Msg0]()[unsafe_offset=0](obj, sel)

    def _msg1(self, obj: UInt64, sel_name: String, arg0: UInt64) -> UInt64:
        if obj == 0 or self.fn_msg_send == 0:
            return 0
        var sel = self._objc_sel(sel_name)
        var fn_p = self.fn_msg_send
        comptime Msg1 = def(UInt64, UInt64, UInt64) thin abi("C") -> UInt64
        return Pointer(to=fn_p).unsafe_bitcast[Msg1]()[unsafe_offset=0](obj, sel, arg0)

    def _msg0_f64(self, obj: UInt64, sel_name: String) -> Float64:
        if obj == 0 or self.fn_msg_send == 0:
            return 0.0
        var sel = self._objc_sel(sel_name)
        var fn_p = self.fn_msg_send
        comptime MsgF64 = def(UInt64, UInt64) thin abi("C") -> Float64
        return Pointer(to=fn_p).unsafe_bitcast[MsgF64]()[unsafe_offset=0](obj, sel)

    def _msg0_rect(self, obj: UInt64, sel_name: String) -> CocoaRect:
        if obj == 0 or self.fn_msg_send == 0:
            return CocoaRect()
        var sel = self._objc_sel(sel_name)
        comptime if CompilationTarget.is_x86():
            if self.fn_msg_send_stret != 0:
                var fn_s = self.fn_msg_send_stret
                var out_rect = CocoaRect()
                comptime MsgStret = def(Int, UInt64, UInt64) thin abi("C") -> None
                Pointer(to=fn_s).unsafe_bitcast[MsgStret]()[unsafe_offset=0](
                    Int(Pointer(to=out_rect)), obj, sel
                )
                return out_rect
        var fn_p = self.fn_msg_send
        comptime MsgRect = def(UInt64, UInt64) thin abi("C") -> CocoaRect
        return Pointer(to=fn_p).unsafe_bitcast[MsgRect]()[unsafe_offset=0](obj, sel)

    def _nsstring(self, text: String) -> UInt64:
        var cls = self._objc_cls("NSString")
        if cls == 0 or self.fn_msg_send == 0:
            return 0
        var sel = self._objc_sel("stringWithUTF8String:")
        var owned = text
        var fn_p = self.fn_msg_send
        comptime MsgPtr = def(UInt64, UInt64, Int) thin abi("C") -> UInt64
        var ns = Pointer(to=fn_p).unsafe_bitcast[MsgPtr]()[unsafe_offset=0](
            cls, sel, Int(owned.as_c_string_span().ptr())
        )
        _ = owned.byte_length()
        return ns

    def _nsstring_to_utf8(self, ns_str: UInt64) -> String:
        if ns_str == 0:
            return String()
        var ptr = Int(self._msg0(ns_str, "UTF8String"))
        if ptr == 0:
            return String()
        var bytes = List[UInt8]()
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=ptr)
        var i = 0
        while True:
            var b = p[unsafe_offset=i]
            if b == 0:
                break
            bytes.append(b)
            i += 1
        return String(unsafe_from_utf8=bytes) if len(bytes) > 0 else String()

    def initialize(mut self, width: Int, height: Int) -> Bool:
        var title = self.window_title
        return self.initialize(width, height, title)

    def initialize(mut self, width: Int, height: Int, title: String) -> Bool:
        self.shutdown()
        self.width = max(1, width)
        self.height = max(1, height)
        self.window_title = title
        comptime if CompilationTarget.is_macos():
            self.objc_lib = dl_open("/usr/lib/libobjc.A.dylib")
            self.appkit_lib = dl_open("/System/Library/Frameworks/AppKit.framework/AppKit")
            self.quartz_lib = dl_open("/System/Library/Frameworks/QuartzCore.framework/QuartzCore")
            self.coregraphics_lib = dl_open(
                "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
            )
            self.corefoundation_lib = dl_open(
                "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
            )
            if self.objc_lib == 0 or self.appkit_lib == 0 or self.quartz_lib == 0:
                self.shutdown()
                return False
            self.fn_get_class = dl_sym(self.objc_lib, "objc_getClass")
            self.fn_sel_reg = dl_sym(self.objc_lib, "sel_registerName")
            self.fn_msg_send = dl_sym(self.objc_lib, "objc_msgSend")
            self.fn_msg_send_stret = dl_sym(self.objc_lib, "objc_msgSend_stret")
            if self.corefoundation_lib != 0:
                self.fn_cf_data_create = dl_sym(self.corefoundation_lib, "CFDataCreate")
                self.fn_cf_release = dl_sym(self.corefoundation_lib, "CFRelease")
            if self.coregraphics_lib != 0:
                self.fn_cg_prov_create = dl_sym(self.coregraphics_lib, "CGDataProviderCreateWithCFData")
                self.fn_cg_colorspace_rgb = dl_sym(self.coregraphics_lib, "CGColorSpaceCreateDeviceRGB")
                self.fn_cg_image_create = dl_sym(self.coregraphics_lib, "CGImageCreate")
                self.fn_cg_prov_release = dl_sym(self.coregraphics_lib, "CGDataProviderRelease")
                self.fn_cg_colorspace_release = dl_sym(self.coregraphics_lib, "CGColorSpaceRelease")
                self.fn_cg_image_release = dl_sym(self.coregraphics_lib, "CGImageRelease")
            if self.fn_get_class == 0 or self.fn_sel_reg == 0 or self.fn_msg_send == 0:
                self.shutdown()
                return False

            var cls_app = self._objc_cls("NSApplication")
            self.ns_app = self._msg0(cls_app, "sharedApplication")
            if self.ns_app == 0:
                self.shutdown()
                return False
            _ = self._msg1(self.ns_app, "setActivationPolicy:", 0)
            _ = self._msg0(self.ns_app, "finishLaunching")

            var cls_win = self._objc_cls("NSWindow")
            var win_alloc = self._msg0(cls_win, "alloc")
            var rect = CocoaRect(0.0, 0.0, Float64(self.width), Float64(self.height))
            var sel_init = self._objc_sel("initWithContentRect:styleMask:backing:defer:")
            var fn_p = self.fn_msg_send
            comptime InitWinFn = def(
                UInt64, UInt64, CocoaRect, UInt64, UInt64, UInt8
            ) thin abi("C") -> UInt64
            self.ns_window = Pointer(to=fn_p).unsafe_bitcast[InitWinFn]()[unsafe_offset=0](
                win_alloc,
                sel_init,
                rect,
                NS_WINDOW_STYLE_DEFAULT,
                NS_BACKING_STORE_BUFFERED,
                0,
            )
            if self.ns_window == 0:
                self.shutdown()
                return False

            var ns_title = self._nsstring(title)
            if ns_title != 0:
                _ = self._msg1(self.ns_window, "setTitle:", ns_title)
            _ = self._msg1(self.ns_window, "setReleasedWhenClosed:", 0)

            self._install_ime_content_view()
            if self.ns_view == 0:
                self.ns_view = self._msg0(self.ns_window, "contentView")
            var cls_layer = self._objc_cls("CAMetalLayer")
            self.ca_metal_layer = self._msg0(cls_layer, "layer")
            if self.ns_view != 0 and self.ca_metal_layer != 0:
                _ = self._msg1(self.ns_view, "setWantsLayer:", 1)
                _ = self._msg1(self.ns_view, "setLayer:", self.ca_metal_layer)

            var scale = self._msg0_f64(self.ns_window, "backingScaleFactor")
            if scale >= 1.0:
                self.backing_scale = Float32(scale)
            _ = self.sync_metal_layer_retina()
            self._install_window_delegate()
            # Register NSDraggingDestination file-URL drops on NSWindow
            var cls_arr = self._objc_cls("NSArray")
            var uti_file = self._nsstring("public.file-url")
            if cls_arr != 0 and uti_file != 0:
                var types_arr = self._msg1(cls_arr, "arrayWithObject:", uti_file)
                if types_arr != 0:
                    _ = self._msg1(self.ns_window, "registerForDraggedTypes:", types_arr)
            _ = self.game_controllers.initialize()
            _ = self._msg1(self.ns_window, "makeKeyAndOrderFront:", 0)
            _ = self._msg1(self.ns_app, "activateIgnoringOtherApps:", 1)
            self.active_flag = True
            return True
        else:
            return False

    def _push_lifecycle(mut self, kind: Int, w: Int = 0, h: Int = 0, reason: Int = 0):
        self.lifecycle_queue.append(LifecycleEvent(kind, 0, w, h, reason))

    def sync_metal_layer_retina(mut self) -> Tuple[Float32, Int, Int]:
        """Synchronizes `CAMetalLayer.contentsScale` and `CAMetalLayer.drawableSize` to Retina `backingScaleFactor`."""
        var s = max(Float32(1.0), self.backing_scale)
        var dw = max(1, Int(Float32(max(1, self.width)) * s + Float32(0.5)))
        var dh = max(1, Int(Float32(max(1, self.height)) * s + Float32(0.5)))
        var changed = (
            s != self.metal_contents_scale
            or dw != self.metal_drawable_width
            or dh != self.metal_drawable_height
            or self.metal_sync_count == 0
        )
        self.metal_contents_scale = s
        self.metal_drawable_width = dw
        self.metal_drawable_height = dh
        if changed:
            self.metal_sync_count += 1
        comptime if CompilationTarget.is_macos():
            if self.ca_metal_layer != 0 and self.fn_msg_send != 0 and changed:
                var fn_p = self.fn_msg_send
                var sel_scale = self._objc_sel("setContentsScale:")
                comptime SetF64Fn = def(UInt64, UInt64, Float64) thin abi("C") -> None
                Pointer(to=fn_p).unsafe_bitcast[SetF64Fn]()[unsafe_offset=0](
                    self.ca_metal_layer, sel_scale, Float64(s)
                )
                var sel_size = self._objc_sel("setDrawableSize:")
                var sz = CocoaSize(Float64(dw), Float64(dh))
                comptime SetSizeFn = def(UInt64, UInt64, CocoaSize) thin abi("C") -> None
                Pointer(to=fn_p).unsafe_bitcast[SetSizeFn]()[unsafe_offset=0](
                    self.ca_metal_layer, sel_size, sz
                )
        return (s, dw, dh)

    def _install_window_delegate(mut self):
        """Registers a Pure-Mojo `FlintNSWindowDelegate` ObjC class & attaches it to `self.ns_window`."""
        comptime if CompilationTarget.is_macos():
            if self.objc_lib == 0 or self.ns_window == 0:
                return
            self.delegate_state_ptr = external_call["calloc", Int](Int(1), Int(_MACOS_DELEGATE_STATE_BYTES))
            if self.delegate_state_ptr == 0:
                return
            Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 4)[unsafe_offset=0].store[
                ordering=Ordering.RELEASE
            ](Int32(-1))
            Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 12)[unsafe_offset=0].store[
                ordering=Ordering.RELEASE
            ](Int32(-1))
            # Cache `objc_msgSend` and `retain`/`release` selectors for safe callback object retention
            Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 32)[unsafe_offset=0] = self.fn_msg_send
            Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 40)[unsafe_offset=0] = self._objc_sel("retain")
            Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 48)[unsafe_offset=0] = self._objc_sel("release")
            var cls_del = self._objc_cls("FlintNSWindowDelegate")
            if cls_del == 0:
                var fn_alloc_cls = dl_sym(self.objc_lib, "objc_allocateClassPair")
                var fn_add_m = dl_sym(self.objc_lib, "class_addMethod")
                var fn_reg_cls = dl_sym(self.objc_lib, "objc_registerClassPair")
                var cls_ns_obj = self._objc_cls("NSObject")
                if fn_alloc_cls != 0 and fn_add_m != 0 and fn_reg_cls != 0 and cls_ns_obj != 0:
                    comptime AllocClsFn = def(UInt64, Int, Int) thin abi("C") -> UInt64
                    comptime AddMethodFn = def(UInt64, UInt64, Int, Int) thin abi("C") -> UInt8
                    comptime RegClsFn = def(UInt64) thin abi("C") -> None
                    var cname = String("FlintNSWindowDelegate")
                    cls_del = Pointer(to=fn_alloc_cls).unsafe_bitcast[AllocClsFn]()[unsafe_offset=0](
                        cls_ns_obj, Int(cname.as_c_string_span().ptr()), 0
                    )
                    _ = cname.byte_length()
                    if cls_del != 0:
                        comptime ShouldCloseFn = def(UInt64, UInt64, UInt64) thin abi("C") -> UInt8
                        comptime NotifyFn = def(UInt64, UInt64, UInt64) thin abi("C") -> None
                        var f_close: ShouldCloseFn = _cocoa_del_should_close
                        var f_resize: NotifyFn = _cocoa_del_did_resize
                        var f_bkey: NotifyFn = _cocoa_del_did_become_key
                        var f_rkey: NotifyFn = _cocoa_del_did_resign_key
                        var f_mini: NotifyFn = _cocoa_del_did_miniaturize
                        var f_demini: NotifyFn = _cocoa_del_did_deminiaturize
                        var f_backing: NotifyFn = _cocoa_del_change_backing
                        comptime DragEnterFn = def(UInt64, UInt64, UInt64) thin abi("C") -> UInt64
                        comptime DragPerformFn = def(UInt64, UInt64, UInt64) thin abi("C") -> UInt8
                        var f_drag_enter: DragEnterFn = _cocoa_del_dragging_entered
                        var f_drag_perform: DragPerformFn = _cocoa_del_perform_drag_operation
                        var sig_bool = String("B@:@")
                        var sig_void = String("v@:@")
                        var sig_u64 = String("Q@:@")
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_del, self._objc_sel("windowShouldClose:"), Pointer(to=f_close).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_bool.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_del, self._objc_sel("windowDidResize:"), Pointer(to=f_resize).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_void.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_del, self._objc_sel("windowDidBecomeKey:"), Pointer(to=f_bkey).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_void.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_del, self._objc_sel("windowDidResignKey:"), Pointer(to=f_rkey).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_void.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_del, self._objc_sel("windowDidMiniaturize:"), Pointer(to=f_mini).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_void.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_del, self._objc_sel("windowDidDeminiaturize:"), Pointer(to=f_demini).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_void.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_del, self._objc_sel("windowDidChangeBackingProperties:"), Pointer(to=f_backing).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_void.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_del, self._objc_sel("draggingEntered:"), Pointer(to=f_drag_enter).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_u64.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_del, self._objc_sel("performDragOperation:"), Pointer(to=f_drag_perform).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_bool.as_c_string_span().ptr())
                        )
                        _ = sig_bool.byte_length()
                        _ = sig_void.byte_length()
                        _ = sig_u64.byte_length()
                        Pointer(to=fn_reg_cls).unsafe_bitcast[RegClsFn]()[unsafe_offset=0](cls_del)
            if cls_del != 0:
                self.ns_delegate = self._msg0(self._msg0(cls_del, "alloc"), "init")
                if self.ns_delegate != 0:
                    _ = _cocoa_cache_objc_get_assoc(self.objc_lib)
                    var fn_set_assoc = dl_sym(self.objc_lib, "objc_setAssociatedObject")
                    if fn_set_assoc != 0:
                        comptime SetAssocFn = def(UInt64, Int, Int, Int) thin abi("C") -> None
                        Pointer(to=fn_set_assoc).unsafe_bitcast[SetAssocFn]()[unsafe_offset=0](
                            self.ns_delegate, 0x464C4E54, self.delegate_state_ptr, _OBJC_ASSOCIATION_ASSIGN
                        )
                    _ = self._msg1(self.ns_window, "setDelegate:", self.ns_delegate)

    def ensure_ime_state_bridge(mut self) -> Int:
        """Allocates (once) and returns the heap-pinned 640-byte `NSTextInputClient` state block."""
        if self.ime_state_ptr == 0:
            self.ime_state_ptr = external_call["calloc", Int](Int(1), Int(_MACOS_IME_STATE_BYTES))
            if self.ime_state_ptr != 0:
                Pointer[UInt64, origin=MutAnyOrigin](
                    unsafe_from_address=self.ime_state_ptr + _IME_OFF_MARKED_LOC
                )[unsafe_offset=0] = NS_NOT_FOUND
        if self.ime_state_ptr != 0:
            Pointer[Int, origin=MutAnyOrigin](
                unsafe_from_address=self.ime_state_ptr + _IME_OFF_FN_MSG_SEND
            )[unsafe_offset=0] = self.fn_msg_send
            Pointer[Int, origin=MutAnyOrigin](
                unsafe_from_address=self.ime_state_ptr + _IME_OFF_FN_SEL_REG
            )[unsafe_offset=0] = self.fn_sel_reg
            Pointer[Int, origin=MutAnyOrigin](
                unsafe_from_address=self.ime_state_ptr + _IME_OFF_FN_GET_CLS
            )[unsafe_offset=0] = self.fn_get_class
        return self.ime_state_ptr

    def _install_ime_content_view(mut self):
        """Registers a Pure-Mojo `FlintNSView` subclass of `NSView` implementing `NSTextInputClient`
        (`hasMarkedText`, `markedRange`, `selectedRange`, `firstRectForCharacterRange:actualRange:`,
        `setMarkedText:selectedRange:replacementRange:`, `insertText:replacementRange:`, `unmarkText`)
        via `class_addMethod` and installs it as the window's `contentView` & first responder."""
        comptime if CompilationTarget.is_macos():
            if self.objc_lib == 0 or self.ns_window == 0 or self.fn_msg_send == 0:
                return
            var st = self.ensure_ime_state_bridge()
            if st == 0:
                return
            var cls_view = self._objc_cls("FlintNSView")
            if cls_view == 0:
                var fn_alloc_cls = dl_sym(self.objc_lib, "objc_allocateClassPair")
                var fn_add_m = dl_sym(self.objc_lib, "class_addMethod")
                var fn_reg_cls = dl_sym(self.objc_lib, "objc_registerClassPair")
                var fn_get_proto = dl_sym(self.objc_lib, "objc_getProtocol")
                var fn_add_proto = dl_sym(self.objc_lib, "class_addProtocol")
                var cls_ns_view = self._objc_cls("NSView")
                if fn_alloc_cls != 0 and fn_add_m != 0 and fn_reg_cls != 0 and cls_ns_view != 0:
                    comptime AllocClsFn = def(UInt64, Int, Int) thin abi("C") -> UInt64
                    comptime AddMethodFn = def(UInt64, UInt64, Int, Int) thin abi("C") -> UInt8
                    comptime RegClsFn = def(UInt64) thin abi("C") -> None
                    var vname = String("FlintNSView")
                    cls_view = Pointer(to=fn_alloc_cls).unsafe_bitcast[AllocClsFn]()[unsafe_offset=0](
                        cls_ns_view, Int(vname.as_c_string_span().ptr()), 0
                    )
                    _ = vname.byte_length()
                    if cls_view != 0:
                        comptime Bool0Fn = def(UInt64, UInt64) thin abi("C") -> UInt8
                        comptime Range0Fn = def(UInt64, UInt64) thin abi("C") -> CocoaRange
                        comptime FirstRectFn = def(UInt64, UInt64, CocoaRange, Int) thin abi("C") -> CocoaRect
                        comptime SetMarkedFn = def(UInt64, UInt64, UInt64, CocoaRange, CocoaRange) thin abi("C") -> None
                        comptime InsertTxtFn = def(UInt64, UInt64, UInt64, CocoaRange) thin abi("C") -> None
                        comptime Void0Fn = def(UInt64, UInt64) thin abi("C") -> None
                        comptime DoCmdFn = def(UInt64, UInt64, UInt64) thin abi("C") -> None
                        comptime ValidAttrFn = def(UInt64, UInt64) thin abi("C") -> UInt64
                        comptime AttrSubFn = def(UInt64, UInt64, CocoaRange, Int) thin abi("C") -> UInt64
                        comptime CharIdxFn = def(UInt64, UInt64, CocoaPoint) thin abi("C") -> UInt64

                        var f_acc: Bool0Fn = _cocoa_ime_accepts_first_responder
                        var f_has: Bool0Fn = _cocoa_ime_has_marked_text
                        var f_mrange: Range0Fn = _cocoa_ime_marked_range
                        var f_srange: Range0Fn = _cocoa_ime_selected_range
                        var f_frect: FirstRectFn = _cocoa_ime_first_rect_for_character_range
                        var f_setm: SetMarkedFn = _cocoa_ime_set_marked_text
                        var f_ins: InsertTxtFn = _cocoa_ime_insert_text
                        var f_unm: Void0Fn = _cocoa_ime_unmark_text
                        var f_cmd: DoCmdFn = _cocoa_ime_do_command_by_selector
                        var f_kdn: DoCmdFn = _cocoa_ime_key_down
                        var f_val: ValidAttrFn = _cocoa_ime_valid_attributes
                        var f_asub: AttrSubFn = _cocoa_ime_attributed_substring
                        var f_cidx: CharIdxFn = _cocoa_ime_char_index_for_point

                        var sig_bool0 = String("B@:")
                        var sig_range0 = String("{_NSRange=QQ}@:")
                        var sig_frect = String("{CGRect={CGPoint=dd}{CGSize=dd}}@:{_NSRange=QQ}^{_NSRange=QQ}")
                        var sig_setm = String("v@:@{_NSRange=QQ}{_NSRange=QQ}")
                        var sig_ins = String("v@:@{_NSRange=QQ}")
                        var sig_void0 = String("v@:")
                        var sig_cmd = String("v@::")
                        var sig_kdn = String("v@:@")
                        var sig_id0 = String("@@:")
                        var sig_asub = String("@@:{_NSRange=QQ}^{_NSRange=QQ}")
                        var sig_cidx = String("Q@:{CGPoint=dd}")

                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("acceptsFirstResponder"), Pointer(to=f_acc).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_bool0.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("keyDown:"), Pointer(to=f_kdn).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_kdn.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("hasMarkedText"), Pointer(to=f_has).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_bool0.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("markedRange"), Pointer(to=f_mrange).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_range0.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("selectedRange"), Pointer(to=f_srange).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_range0.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("firstRectForCharacterRange:actualRange:"), Pointer(to=f_frect).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_frect.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("setMarkedText:selectedRange:replacementRange:"), Pointer(to=f_setm).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_setm.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("insertText:replacementRange:"), Pointer(to=f_ins).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_ins.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("unmarkText"), Pointer(to=f_unm).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_void0.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("doCommandBySelector:"), Pointer(to=f_cmd).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_cmd.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("validAttributesForMarkedText"), Pointer(to=f_val).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_id0.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("attributedSubstringForProposedRange:actualRange:"), Pointer(to=f_asub).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_asub.as_c_string_span().ptr())
                        )
                        _ = Pointer(to=fn_add_m).unsafe_bitcast[AddMethodFn]()[unsafe_offset=0](
                            cls_view, self._objc_sel("characterIndexForPoint:"), Pointer(to=f_cidx).unsafe_bitcast[Int]()[unsafe_offset=0], Int(sig_cidx.as_c_string_span().ptr())
                        )
                        _ = sig_bool0.byte_length()
                        _ = sig_range0.byte_length()
                        _ = sig_frect.byte_length()
                        _ = sig_setm.byte_length()
                        _ = sig_ins.byte_length()
                        _ = sig_void0.byte_length()
                        _ = sig_cmd.byte_length()
                        _ = sig_kdn.byte_length()
                        _ = sig_id0.byte_length()
                        _ = sig_asub.byte_length()
                        _ = sig_cidx.byte_length()
                        if fn_get_proto != 0 and fn_add_proto != 0:
                            comptime GetProtoFn = def(Int) thin abi("C") -> UInt64
                            comptime AddProtoFn = def(UInt64, UInt64) thin abi("C") -> UInt8
                            var pname = String("NSTextInputClient")
                            var proto = Pointer(to=fn_get_proto).unsafe_bitcast[GetProtoFn]()[unsafe_offset=0](
                                Int(pname.as_c_string_span().ptr())
                            )
                            _ = pname.byte_length()
                            if proto != 0:
                                _ = Pointer(to=fn_add_proto).unsafe_bitcast[AddProtoFn]()[unsafe_offset=0](cls_view, proto)
                        Pointer(to=fn_reg_cls).unsafe_bitcast[RegClsFn]()[unsafe_offset=0](cls_view)
            if cls_view != 0:
                var v_alloc = self._msg0(cls_view, "alloc")
                var rect = CocoaRect(0.0, 0.0, Float64(self.width), Float64(self.height))
                var sel_init_f = self._objc_sel("initWithFrame:")
                var fn_p = self.fn_msg_send
                comptime InitViewFn = def(UInt64, UInt64, CocoaRect) thin abi("C") -> UInt64
                var view = Pointer(to=fn_p).unsafe_bitcast[InitViewFn]()[unsafe_offset=0](
                    v_alloc, sel_init_f, rect
                )
                if view != 0:
                    _ = _cocoa_cache_objc_get_assoc(self.objc_lib)
                    var fn_set_assoc = dl_sym(self.objc_lib, "objc_setAssociatedObject")
                    if fn_set_assoc != 0:
                        comptime SetAssocFn = def(UInt64, Int, Int, Int) thin abi("C") -> None
                        Pointer(to=fn_set_assoc).unsafe_bitcast[SetAssocFn]()[unsafe_offset=0](
                            view, _MACOS_IME_ASSOC_KEY, st, _OBJC_ASSOCIATION_ASSIGN
                        )
                    _ = self._msg1(self.ns_window, "setContentView:", view)
                    _ = self._msg1(self.ns_window, "makeFirstResponder:", view)
                    self.ns_view = view
                    self.ns_view_ime_registered = True

    def handle_delegate_event(
        mut self, event_kind: Int, new_w: Int = 0, new_h: Int = 0, new_scale: Float32 = 0.0
    ):
        """Processes an `NSWindowDelegate` callback event (resize/focus/close/miniaturize/backing-scale)."""
        if event_kind == MACOS_DELEGATE_WILL_CLOSE:
            self.close_requested = True
            self._push_lifecycle(LIFECYCLE_TERMINATE, self.width, self.height, MACOS_DELEGATE_WILL_CLOSE)
        elif event_kind == MACOS_DELEGATE_DID_RESIZE:
            if new_w > 0 and new_h > 0:
                self.width = new_w
                self.height = new_h
            _ = self.sync_metal_layer_retina()
            self._push_lifecycle(
                LIFECYCLE_SURFACE_RESTORED,
                self.metal_drawable_width,
                self.metal_drawable_height,
                MACOS_DELEGATE_DID_RESIZE,
            )
        elif event_kind == MACOS_DELEGATE_CHANGE_BACKING:
            if new_scale >= Float32(1.0):
                self.backing_scale = new_scale
            _ = self.sync_metal_layer_retina()
            self._push_lifecycle(
                LIFECYCLE_SURFACE_RESTORED,
                self.metal_drawable_width,
                self.metal_drawable_height,
                MACOS_DELEGATE_CHANGE_BACKING,
            )
        elif event_kind == MACOS_DELEGATE_DID_BECOME_KEY:
            self.focused = True
            self._push_lifecycle(LIFECYCLE_RESUME, self.width, self.height, MACOS_DELEGATE_DID_BECOME_KEY)
        elif event_kind == MACOS_DELEGATE_DID_RESIGN_KEY:
            self.focused = False
            if self.pointer_locked:
                self.set_pointer_lock(False)
            self._push_lifecycle(LIFECYCLE_PAUSE, self.width, self.height, MACOS_DELEGATE_DID_RESIGN_KEY)
        elif event_kind == MACOS_DELEGATE_DID_MINIATURIZE:
            self.miniaturized = True
            self.focused = False
            if self.pointer_locked:
                self.set_pointer_lock(False)
            self._push_lifecycle(LIFECYCLE_PAUSE, self.width, self.height, MACOS_DELEGATE_DID_MINIATURIZE)
            self._push_lifecycle(LIFECYCLE_SURFACE_LOST, 0, 0, MACOS_DELEGATE_DID_MINIATURIZE)
        elif event_kind == MACOS_DELEGATE_DID_DEMINIATURIZE:
            self.miniaturized = False
            _ = self.sync_metal_layer_retina()
            self._push_lifecycle(LIFECYCLE_RESUME, self.width, self.height, MACOS_DELEGATE_DID_DEMINIATURIZE)
            self._push_lifecycle(
                LIFECYCLE_SURFACE_RESTORED,
                self.metal_drawable_width,
                self.metal_drawable_height,
                MACOS_DELEGATE_DID_DEMINIATURIZE,
            )

    def set_pointer_lock(mut self, locked: Bool):
        self.pointer_locked = locked
        comptime if CompilationTarget.is_macos():
            if self.coregraphics_lib != 0:
                var fn_assoc = dl_sym(self.coregraphics_lib, "CGAssociateMouseAndMouseCursorPosition")
                if fn_assoc != 0:
                    comptime AssocFn = def(UInt32) thin abi("C") -> Int32
                    _ = Pointer(to=fn_assoc).unsafe_bitcast[AssocFn]()[unsafe_offset=0](UInt32(0) if locked else UInt32(1))
                var fn_vis = dl_sym(self.coregraphics_lib, "CGDisplayHideCursor" if locked else "CGDisplayShowCursor")
                if fn_vis != 0:
                    comptime CurVisFn = def(UInt32) thin abi("C") -> Int32
                    _ = Pointer(to=fn_vis).unsafe_bitcast[CurVisFn]()[unsafe_offset=0](0)

    def set_text_input(
        mut self,
        wanted: Bool,
        x: Float32 = 0.0,
        y: Float32 = 0.0,
        w: Float32 = 1.0,
        h: Float32 = 16.0,
    ):
        """Updates `NSTextInputClient` active focus & caret rect (AppKit bottom-left origin)."""
        self.ime_active = wanted
        if wanted:
            var cw = max(Float64(1.0), Float64(w))
            var ch = max(Float64(1.0), Float64(h))
            var appkit_y = Float64(cocoa_flip_y(Float64(y) + ch, self.height))
            self.ime_caret_rect = CocoaRect(Float64(x), appkit_y, cw, ch)
        else:
            self.ime_marked_text = ""
            self.ime_marked_cursor = 0
            self.ime_marked_sel_len = 0
        if self.ime_state_ptr != 0:
            Pointer[Int32, origin=MutAnyOrigin](
                unsafe_from_address=self.ime_state_ptr + _IME_OFF_ACTIVE
            )[unsafe_offset=0] = Int32(1 if wanted else 0)
            var screen_rect = self.ime_caret_rect
            comptime if CompilationTarget.is_macos():
                if wanted and self.ns_window != 0 and self.fn_msg_send != 0:
                    var sel_conv = self._objc_sel("convertRectToScreen:")
                    if sel_conv != 0:
                        comptime if CompilationTarget.is_x86():
                            if self.fn_msg_send_stret != 0:
                                var fn_s = self.fn_msg_send_stret
                                var out_rect = CocoaRect()
                                comptime ConvRectStretFn = def(Int, UInt64, UInt64, CocoaRect) thin abi("C") -> None
                                Pointer(to=fn_s).unsafe_bitcast[ConvRectStretFn]()[unsafe_offset=0](
                                    Int(Pointer(to=out_rect)), self.ns_window, sel_conv, self.ime_caret_rect
                                )
                                screen_rect = out_rect
                        else:
                            var fn_p = self.fn_msg_send
                            comptime ConvRectFn = def(UInt64, UInt64, CocoaRect) thin abi("C") -> CocoaRect
                            screen_rect = Pointer(to=fn_p).unsafe_bitcast[ConvRectFn]()[unsafe_offset=0](
                                self.ns_window, sel_conv, self.ime_caret_rect
                            )
            Pointer[Float64, origin=MutAnyOrigin](unsafe_from_address=self.ime_state_ptr + _IME_OFF_CARET_X)[unsafe_offset=0] = screen_rect.x
            Pointer[Float64, origin=MutAnyOrigin](unsafe_from_address=self.ime_state_ptr + _IME_OFF_CARET_Y)[unsafe_offset=0] = screen_rect.y
            Pointer[Float64, origin=MutAnyOrigin](unsafe_from_address=self.ime_state_ptr + _IME_OFF_CARET_W)[unsafe_offset=0] = screen_rect.width
            Pointer[Float64, origin=MutAnyOrigin](unsafe_from_address=self.ime_state_ptr + _IME_OFF_CARET_H)[unsafe_offset=0] = screen_rect.height
            if not wanted:
                Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=self.ime_state_ptr + _IME_OFF_HAS_MARKED)[unsafe_offset=0] = Int32(0)
                Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=self.ime_state_ptr + _IME_OFF_MARKED_LOC)[unsafe_offset=0] = NS_NOT_FOUND
                Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=self.ime_state_ptr + _IME_OFF_MARKED_LEN)[unsafe_offset=0] = UInt64(0)

    def drain_ime_bridge(mut self, mut input: InputState) -> Bool:
        """Drains pending `NSTextInputClient` ObjC callbacks (`setMarkedText`, `insertText`,
        `unmarkText`) from `self.ime_state_ptr` directly into `apply_marked_text` / `apply_insert_text`
        / `unmark_text`."""
        var st = self.ime_state_ptr
        if st == 0:
            return False
        var handled = False
        var marked_p = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_MARKED_DIRTY)
        if marked_p[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]() != Int32(0):
            marked_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(0))
            var mtxt = _cocoa_ime_read_utf8_buf(st, _IME_OFF_MARKED_BUF, _IME_OFF_MARKED_UTF8_LEN)
            var sel_r = macos_ime_state_selected_range(st)
            var scalar_sel = macos_utf16_range_to_scalar(mtxt, sel_r.location, sel_r.length)
            self.apply_marked_text(mtxt, scalar_sel[0], scalar_sel[1], input)
            handled = True
        var ins_p = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_INSERT_DIRTY)
        if ins_p[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]() != Int32(0):
            ins_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(0))
            var itxt = _cocoa_ime_read_utf8_buf(st, _IME_OFF_INSERT_BUF, _IME_OFF_INSERT_UTF8_LEN)
            self.apply_insert_text(itxt, input)
            handled = True
        var unm_p = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=st + _IME_OFF_UNMARK_DIRTY)
        if unm_p[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]() != Int32(0):
            unm_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(0))
            self.unmark_text(input)
            handled = True
        return handled

    def first_rect_for_character_range(self) -> CocoaRect:
        """`NSTextInputClient firstRectForCharacterRange:actualRange:` caret rect hook."""
        return self.ime_caret_rect

    def apply_marked_text(
        mut self, text: String, cursor_cp: Int, sel_len: Int, mut input: InputState
    ):
        """`NSTextInputClient setMarkedText:selectedRange:replacementRange:` preedit hook."""
        self.ime_marked_text = text
        self.ime_marked_cursor = cursor_cp
        self.ime_marked_sel_len = sel_len
        if text.byte_length() > 0:
            input.set_ime_preedit(text, cursor_cp, sel_len)
        else:
            input.clear_ime_preedit()

    def apply_insert_text(mut self, text: String, mut input: InputState):
        """`NSTextInputClient insertText:replacementRange:` commit hook."""
        self.ime_marked_text = ""
        self.ime_marked_cursor = 0
        self.ime_marked_sel_len = 0
        if text.byte_length() > 0:
            input.commit_ime_preedit(text)
        else:
            input.clear_ime_preedit()

    def unmark_text(mut self, mut input: InputState):
        """`NSTextInputClient unmarkText` hook."""
        self.ime_marked_text = ""
        self.ime_marked_cursor = 0
        self.ime_marked_sel_len = 0
        input.clear_ime_preedit()

    def push_dropped_file(mut self, path: String, mut input: InputState):
        """Queues a file dropped via `NSDraggingDestination` into both window & `InputState`."""
        if path.byte_length() > 0:
            self.pending_dropped_files.append(path)
            input.push_dropped_file(path)

    def set_cursor_shape(mut self, shape: Int) -> Bool:
        """Applies a platform cursor shape via AppKit `NSCursor`."""
        var eff = shape if shape > 0 else 1
        self.cursor_shape = eff
        comptime if CompilationTarget.is_macos():
            if self.active() and self.fn_msg_send != 0:
                var cls_cur = self._objc_cls("NSCursor")
                if cls_cur != 0:
                    var sel_name = macos_cursor_shape_selector(eff)
                    var cur = self._msg0(cls_cur, sel_name)
                    if cur != 0:
                        _ = self._msg0(cur, "set")
                        return True
        return False

    def process_cocoa_event(
        mut self,
        event_type: Int,
        keycode: Int,
        modifiers: UInt64,
        x: Float64,
        y: Float64,
        dx: Float64,
        dy: Float64,
        wheel_y: Float64,
        chars_utf8: String,
        mut input: InputState,
        wheel_x: Float64 = 0.0,
    ):
        """Translates an AppKit `NSEvent` into `CocoaWindow` and `InputState` updates."""
        if event_type == NS_EVENT_LEFT_MOUSE_DOWN:
            input.set_mouse(0, True)
        elif event_type == NS_EVENT_LEFT_MOUSE_UP:
            input.set_mouse(0, False)
        elif event_type == NS_EVENT_RIGHT_MOUSE_DOWN:
            input.set_mouse(1, True)
        elif event_type == NS_EVENT_RIGHT_MOUSE_UP:
            input.set_mouse(1, False)
        elif event_type == NS_EVENT_OTHER_MOUSE_DOWN:
            input.set_mouse(2, True)
        elif event_type == NS_EVENT_OTHER_MOUSE_UP:
            input.set_mouse(2, False)
        elif (
            event_type == NS_EVENT_MOUSE_MOVED
            or event_type == NS_EVENT_LEFT_MOUSE_DRAGGED
            or event_type == NS_EVENT_RIGHT_MOUSE_DRAGGED
            or event_type == NS_EVENT_OTHER_MOUSE_DRAGGED
        ):
            if self.pointer_locked:
                input.add_mouse_delta(Float32(dx), Float32(dy))
            else:
                input.move_mouse(Float32(x), cocoa_flip_y(y, self.height))
        elif event_type == NS_EVENT_SCROLL_WHEEL:
            input.wheel += Float32(wheel_y)
            input.wheel_x += Float32(wheel_x)
        elif event_type == NS_EVENT_KEY_DOWN:
            var fk = cocoa_keycode_to_flint_key(keycode)
            if fk >= 0:
                input.set_key(fk, True)
            var filtered = _filter_cocoa_text_utf8(chars_utf8)
            if filtered.byte_length() > 0:
                input.push_text_utf8(filtered)
        elif event_type == NS_EVENT_KEY_UP:
            var fk = cocoa_keycode_to_flint_key(keycode)
            if fk >= 0:
                input.set_key(fk, False)
        elif event_type == NS_EVENT_FLAGS_CHANGED:
            var has_shift = (modifiers & NS_MOD_SHIFT) != 0
            var lshift = (modifiers & NX_DEVICELSHIFTKEYMASK) != 0
            var rshift = (modifiers & NX_DEVICERSHIFTKEYMASK) != 0
            if has_shift and not lshift and not rshift:
                if keycode == 60:
                    rshift = True
                else:
                    lshift = True
            input.set_key(340, lshift)
            input.set_key(344, rshift)

            var has_ctrl = (modifiers & NS_MOD_CONTROL) != 0
            var lctrl = (modifiers & NX_DEVICELCTLKEYMASK) != 0
            var rctrl = (modifiers & NX_DEVICERCTLKEYMASK) != 0
            if has_ctrl and not lctrl and not rctrl:
                if keycode == 62:
                    rctrl = True
                else:
                    lctrl = True
            input.set_key(341, lctrl)
            input.set_key(345, rctrl)

            var has_opt = (modifiers & NS_MOD_OPTION) != 0
            var lopt = (modifiers & NX_DEVICELALTKEYMASK) != 0
            var ropt = (modifiers & NX_DEVICERALTKEYMASK) != 0
            if has_opt and not lopt and not ropt:
                if keycode == 61:
                    ropt = True
                else:
                    lopt = True
            input.set_key(342, lopt)
            input.set_key(346, ropt)

            var has_cmd = (modifiers & NS_MOD_COMMAND) != 0
            var lcmd = (modifiers & NX_DEVICELCMDKEYMASK) != 0
            var rcmd = (modifiers & NX_DEVICERCMDKEYMASK) != 0
            if has_cmd and not lcmd and not rcmd:
                if keycode == 54:
                    rcmd = True
                else:
                    lcmd = True
            input.set_key(343, lcmd)
            input.set_key(347, rcmd)

            input.set_key(280, (modifiers & NS_MOD_CAPS_LOCK) != 0)

    def poll_events(mut self, mut input: InputState):
        comptime if CompilationTarget.is_macos():
            if not self.active() or self.ns_app == 0 or self.fn_msg_send == 0:
                return
            var cls_pool = self._objc_cls("NSAutoreleasePool")
            var pool = self._msg0(self._msg0(cls_pool, "alloc"), "init")
            var mode = self._nsstring("kCFRunLoopDefaultMode")
            var sel_next = self._objc_sel("nextEventMatchingMask:untilDate:inMode:dequeue:")
            var fn_p = self.fn_msg_send
            comptime NextEventFn = def(
                UInt64, UInt64, UInt64, UInt64, UInt64, UInt8
            ) thin abi("C") -> UInt64
            comptime LocFn = def(UInt64, UInt64) thin abi("C") -> CocoaPoint

            # Query current contentView bounds & backingScaleFactor and sync CAMetalLayer Retina size
            if self.ns_view != 0:
                var frame = self._msg0_rect(self.ns_view, "bounds")
                if frame.width >= 1.0 and frame.height >= 1.0:
                    self.width = Int(frame.width)
                    self.height = Int(frame.height)
            var scale = self._msg0_f64(self.ns_window, "backingScaleFactor")
            if scale >= 1.0:
                self.backing_scale = Float32(scale)
            _ = self.sync_metal_layer_retina()

            # Drain NSWindowDelegate atomic callbacks (resize, focus, miniaturize, close, backing scale)
            if self.delegate_state_ptr != 0:
                var close_p = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 0)
                var close_v = close_p[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
                if close_v != 0:
                    close_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(0))
                    self.handle_delegate_event(MACOS_DELEGATE_WILL_CLOSE)
                var focus_p = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 4)
                var focus_v = focus_p[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
                if focus_v == 1:
                    focus_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(-1))
                    self.handle_delegate_event(MACOS_DELEGATE_DID_BECOME_KEY)
                elif focus_v == 0:
                    focus_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(-1))
                    self.handle_delegate_event(MACOS_DELEGATE_DID_RESIGN_KEY)
                var resize_p = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 8)
                var resize_v = resize_p[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
                if resize_v != 0:
                    resize_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(0))
                    self.handle_delegate_event(MACOS_DELEGATE_DID_RESIZE, self.width, self.height)
                var mini_p = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 12)
                var mini_v = mini_p[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
                if mini_v == 1:
                    mini_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(-1))
                    self.handle_delegate_event(MACOS_DELEGATE_DID_MINIATURIZE)
                elif mini_v == 0:
                    mini_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(-1))
                    self.handle_delegate_event(MACOS_DELEGATE_DID_DEMINIATURIZE)
                var backing_p = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 16)
                var backing_v = backing_p[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
                if backing_v != 0:
                    backing_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(0))
                    self.handle_delegate_event(MACOS_DELEGATE_CHANGE_BACKING, self.width, self.height, self.backing_scale)
                var drop_p = Pointer[Atomic[Int32], origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 20)
                if drop_p[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]() != 0:
                    drop_p[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int32(0))
                    var drag_sender = Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 24)[unsafe_offset=0]
                    Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=self.delegate_state_ptr + 24)[unsafe_offset=0] = 0
                    if drag_sender != 0:
                        var pb = self._msg0(drag_sender, "draggingPasteboard")
                        var uti_file = self._nsstring("public.file-url")
                        if pb != 0 and uti_file != 0:
                            var url_str = self._msg1(pb, "stringForType:", uti_file)
                            var raw_url = self._nsstring_to_utf8(url_str)
                            if raw_url.byte_length() > 0:
                                var cls_url = self._objc_cls("NSURL")
                                var ns_u = self._msg1(cls_url, "URLWithString:", url_str) if cls_url != 0 else 0
                                var fpath = self._nsstring_to_utf8(self._msg0(ns_u, "path")) if ns_u != 0 else raw_url
                                if fpath.byte_length() > 0:
                                    self.push_dropped_file(fpath, input)
                        _ = self._msg0(drag_sender, "release")
            # Only treat non-visible as closed if the window is NOT miniaturized in the Dock.
            if self._msg0(self.ns_window, "isVisible") == 0 and self._msg0(self.ns_window, "isMiniaturized") == 0:
                self.handle_delegate_event(MACOS_DELEGATE_WILL_CLOSE)

            for _ in range(256):
                var ev = Pointer(to=fn_p).unsafe_bitcast[NextEventFn]()[unsafe_offset=0](
                    self.ns_app, sel_next, 0xFFFFFFFFFFFFFFFF, 0, mode, 1
                )
                if ev == 0:
                    break
                var ev_type = Int(self._msg0(ev, "type"))
                var keycode = Int(self._msg0(ev, "keyCode") & 0xFFFF)
                var mods = self._msg0(ev, "modifierFlags")
                var sel_loc = self._objc_sel("locationInWindow")
                var pt = Pointer(to=fn_p).unsafe_bitcast[LocFn]()[unsafe_offset=0](ev, sel_loc)
                var dx = Float64(0.0)
                var dy = Float64(0.0)
                var wheel_x = Float64(0.0)
                var wheel_y = Float64(0.0)
                var chars = String()
                var ime_consumed = False
                if (
                    ev_type == NS_EVENT_MOUSE_MOVED
                    or ev_type == NS_EVENT_LEFT_MOUSE_DRAGGED
                    or ev_type == NS_EVENT_RIGHT_MOUSE_DRAGGED
                    or ev_type == NS_EVENT_OTHER_MOUSE_DRAGGED
                ):
                    dx = self._msg0_f64(ev, "deltaX")
                    dy = self._msg0_f64(ev, "deltaY")
                elif ev_type == NS_EVENT_SCROLL_WHEEL:
                    wheel_x = self._msg0_f64(ev, "scrollingDeltaX")
                    wheel_y = self._msg0_f64(ev, "scrollingDeltaY")
                elif ev_type == NS_EVENT_KEY_DOWN:
                    if self.ime_active and self.ns_view != 0 and self.ns_view_ime_registered and (mods & NS_MOD_COMMAND) == 0:
                        var cls_arr_ev = self._objc_cls("NSArray")
                        if cls_arr_ev != 0:
                            var ev_arr = self._msg1(cls_arr_ev, "arrayWithObject:", ev)
                            if ev_arr != 0:
                                _ = self._msg1(self.ns_view, "interpretKeyEvents:", ev_arr)
                        ime_consumed = self.drain_ime_bridge(input)
                    else:
                        chars = self._nsstring_to_utf8(self._msg0(ev, "characters"))
                if not ime_consumed:
                    self.process_cocoa_event(
                        ev_type, keycode, mods, pt.x, pt.y, dx, dy, wheel_y, chars, input, wheel_x
                    )
                    _ = self.drain_ime_bridge(input)
                if not ime_consumed or (mods & NS_MOD_COMMAND) != 0:
                    _ = self._msg1(self.ns_app, "sendEvent:", ev)
            _ = self._msg0(self.ns_app, "updateWindows")
            _ = self.game_controllers.poll(input)
            if pool != 0:
                _ = self._msg0(pool, "drain")
        else:
            _ = input.uses_legacy_jsdev()

    def wait_events(mut self, timeout_ms: Int) -> Bool:
        """Waits up to `timeout_ms` for an AppKit `NSEvent` without dequeuing it (returns True if an event arrived)."""
        var clamped_ms = max(0, timeout_ms)
        comptime if CompilationTarget.is_macos():
            if not self.active() or self.ns_app == 0 or self.fn_msg_send == 0:
                if clamped_ms > 0:
                    os_sleep_ms(clamped_ms)
                return False
            var cls_pool = self._objc_cls("NSAutoreleasePool")
            var pool = self._msg0(self._msg0(cls_pool, "alloc"), "init")
            var cls_date = self._objc_cls("NSDate")
            var until_date = UInt64(0)
            if cls_date != 0 and clamped_ms > 0:
                var sel_date = self._objc_sel("dateWithTimeIntervalSinceNow:")
                var fn_p = self.fn_msg_send
                comptime DateFn = def(UInt64, UInt64, Float64) thin abi("C") -> UInt64
                until_date = Pointer(to=fn_p).unsafe_bitcast[DateFn]()[unsafe_offset=0](
                    cls_date, sel_date, Float64(clamped_ms) / Float64(1000.0)
                )
            var mode = self._nsstring("kCFRunLoopDefaultMode")
            var sel_next = self._objc_sel("nextEventMatchingMask:untilDate:inMode:dequeue:")
            var fn_p2 = self.fn_msg_send
            comptime NextEventFn = def(
                UInt64, UInt64, UInt64, UInt64, UInt64, UInt8
            ) thin abi("C") -> UInt64
            var ev = Pointer(to=fn_p2).unsafe_bitcast[NextEventFn]()[unsafe_offset=0](
                self.ns_app, sel_next, 0xFFFFFFFFFFFFFFFF, until_date, mode, 0
            )
            if pool != 0:
                _ = self._msg0(pool, "drain")
            return ev != 0
        else:
            if clamped_ms > 0:
                os_sleep_ms(min(clamped_ms, 100))
            return False

    def wait_for_frame(mut self, max_wait_ms: Int = 17):
        """Paces non-swapchain Cocoa frames to ~60 Hz (capped by `max_wait_ms`) using monotonic clock."""
        var now = get_time()
        var target_dt = Float64(max(1, max_wait_ms)) / Float64(1000.0)
        if self.last_frame_time_s > 0.0:
            var rem_s = (self.last_frame_time_s + target_dt) - now
            if rem_s > 0.001:
                var sleep_ms = min(max(1, max_wait_ms), Int(rem_s * Float64(1000.0)))
                os_sleep_ms(sleep_ms)
                now = get_time()
        self.last_frame_time_s = now

    def has_cached_present_symbols(self) -> Bool:
        """Returns True when all required CoreFoundation/CoreGraphics `present_argb` symbols are cached."""
        return (
            self.fn_cf_data_create != 0
            and self.fn_cf_release != 0
            and self.fn_cg_prov_create != 0
            and self.fn_cg_colorspace_rgb != 0
            and self.fn_cg_image_create != 0
        )

    def present_argb(mut self, pixels: List[UInt32], width: Int, height: Int):
        comptime if CompilationTarget.is_macos():
            if (
                not self.active()
                or self.coregraphics_lib == 0
                or self.corefoundation_lib == 0
                or self.ca_metal_layer == 0
                or width <= 0
                or height <= 0
                or len(pixels) < width * height
            ):
                return
            var fn_cf_data = self.fn_cf_data_create
            var fn_cf_rel = self.fn_cf_release
            var fn_prov = self.fn_cg_prov_create
            var fn_cs = self.fn_cg_colorspace_rgb
            var fn_img = self.fn_cg_image_create
            var fn_rel_prov = self.fn_cg_prov_release
            var fn_rel_cs = self.fn_cg_colorspace_release
            var fn_rel_img = self.fn_cg_image_release
            if fn_cf_data == 0 or fn_cf_rel == 0 or fn_prov == 0 or fn_cs == 0 or fn_img == 0:
                return
            comptime CfDataFn = def(Int, Int, Int) thin abi("C") -> UInt64
            comptime ProvFn = def(UInt64) thin abi("C") -> UInt64
            comptime CsFn = def() thin abi("C") -> UInt64
            comptime ImgFn = def(
                Int, Int, Int, Int, Int, UInt64, UInt32, UInt64, Int, UInt8, Int32
            ) thin abi("C") -> UInt64
            comptime RelFn = def(UInt64) thin abi("C") -> None

            var byte_size = width * height * 4
            var cf_data = Pointer(to=fn_cf_data).unsafe_bitcast[CfDataFn]()[unsafe_offset=0](
                0, Int(pixels.unsafe_ptr()), byte_size
            )
            _ = len(pixels)
            if cf_data == 0:
                return
            var prov = Pointer(to=fn_prov).unsafe_bitcast[ProvFn]()[unsafe_offset=0](cf_data)
            Pointer(to=fn_cf_rel).unsafe_bitcast[RelFn]()[unsafe_offset=0](cf_data)
            if prov == 0:
                return
            var cs = Pointer(to=fn_cs).unsafe_bitcast[CsFn]()[unsafe_offset=0]()
            var img = Pointer(to=fn_img).unsafe_bitcast[ImgFn]()[unsafe_offset=0](
                width, height, 8, 32, width * 4, cs, CG_BITMAP_ARGB32_LE, prov, 0, 0, 0
            )
            if img != 0:
                _ = self._msg1(self.ca_metal_layer, "setContents:", img)
                if fn_rel_img != 0:
                    Pointer(to=fn_rel_img).unsafe_bitcast[RelFn]()[unsafe_offset=0](img)
            if fn_rel_prov != 0:
                Pointer(to=fn_rel_prov).unsafe_bitcast[RelFn]()[unsafe_offset=0](prov)
            if cs != 0 and fn_rel_cs != 0:
                Pointer(to=fn_rel_cs).unsafe_bitcast[RelFn]()[unsafe_offset=0](cs)
        else:
            pass

    def resize(mut self, width: Int, height: Int):
        """Resizes the Cocoa window content area and synchronizes `CAMetalLayer` drawable size (#031)."""
        var w = max(1, width)
        var h = max(1, height)
        if w == self.width and h == self.height and self.metal_sync_count > 0:
            return
        self.width = w
        self.height = h
        comptime if CompilationTarget.is_macos():
            if self.active() and self.ns_window != 0 and self.fn_msg_send != 0:
                var fn_p = self.fn_msg_send
                var sel_sz = self._objc_sel("setContentSize:")
                var sz = CocoaSize(Float64(w), Float64(h))
                comptime SetSizeFn = def(UInt64, UInt64, CocoaSize) thin abi("C") -> None
                Pointer(to=fn_p).unsafe_bitcast[SetSizeFn]()[unsafe_offset=0](
                    self.ns_window, sel_sz, sz
                )
        _ = self.sync_metal_layer_retina()

    def toggle_fullscreen(mut self):
        self.fullscreen = not self.fullscreen
        comptime if CompilationTarget.is_macos():
            if self.active():
                _ = self._msg1(self.ns_window, "toggleFullScreen:", 0)
        _ = self.sync_metal_layer_retina()

    def should_close(self) -> Bool:
        return self.close_requested

    def framebuffer_size(self) -> Tuple[Int, Int]:
        var s = self.content_scale()
        return (
            max(1, Int(Float32(self.width) * s + Float32(0.5))),
            max(1, Int(Float32(self.height) * s + Float32(0.5))),
        )

    def content_scale(self) -> Float32:
        return max(Float32(1.0), self.backing_scale)

    def clipboard_set(mut self, text: String):
        self.clipboard_text = text
        self.clipboard_owned = True
        comptime if CompilationTarget.is_macos():
            if self.fn_msg_send == 0:
                return
            var cls_pb = self._objc_cls("NSPasteboard")
            var pb = self._msg0(cls_pb, "generalPasteboard")
            if pb == 0:
                return
            _ = self._msg0(pb, "clearContents")
            var ns_txt = self._nsstring(text)
            var ns_type = self._nsstring("public.utf8-plain-text")
            if ns_txt != 0 and ns_type != 0:
                var sel = self._objc_sel("setString:forType:")
                var fn_p = self.fn_msg_send
                comptime SetStrFn = def(UInt64, UInt64, UInt64, UInt64) thin abi("C") -> UInt8
                _ = Pointer(to=fn_p).unsafe_bitcast[SetStrFn]()[unsafe_offset=0](
                    pb, sel, ns_txt, ns_type
                )

    def clipboard_get(mut self) -> String:
        comptime if CompilationTarget.is_macos():
            if self.fn_msg_send != 0:
                var cls_pool = self._objc_cls("NSAutoreleasePool")
                var pool = self._msg0(self._msg0(cls_pool, "alloc"), "init")
                var cls_pb = self._objc_cls("NSPasteboard")
                var pb = self._msg0(cls_pb, "generalPasteboard")
                var out = String()
                var read_ok = False
                if pb != 0:
                    var ns_type = self._nsstring("public.utf8-plain-text")
                    if ns_type != 0:
                        var ns_str = self._msg1(pb, "stringForType:", ns_type)
                        out = self._nsstring_to_utf8(ns_str)
                        read_ok = True
                if pool != 0:
                    _ = self._msg0(pool, "drain")
                if read_ok:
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
        var fb = self.framebuffer_size()
        var sw = width if width > 0 else fb[0]
        var sh = height if height > 0 else fb[1]
        var sc = vk.attach_macos_surface(
            self.ca_metal_layer,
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

    def set_gamepad_rumble(
        mut self,
        low: Float32,
        high: Float32,
        duration_ms: Int = 150,
        slot: Int = 0,
    ) -> Bool:
        """Dispatches per-slot dual-motor rumble to an Apple `GCController` via `CoreHaptics` (#035)."""
        return self.game_controllers.set_rumble(low, high, duration_ms, slot)

    def stop_gamepad_rumble(mut self, slot: Int = 0):
        """Cleanly stops & tears down the per-slot `CHHapticEngine` handle for `slot` (#035)."""
        self.game_controllers.stop_and_release_slot_engine(slot)

    def gamepad_haptic_engine(self, slot: Int = 0) -> UInt64:
        """Returns the active per-slot `CHHapticEngine` handle (`slot_engines[slot]`, #035)."""
        return self.game_controllers.slot_engine(slot)

    def gamepad_vendor_id(self, slot: Int = 0) -> UInt16:
        """Returns the USB vendor ID for the controller in `slot` (#035)."""
        return self.game_controllers.slot_vendor_id(slot)

    def gamepad_product_name(self, slot: Int = 0) -> String:
        """Returns the product/vendor name for the controller in `slot` (#035)."""
        return self.game_controllers.slot_product_name(slot)

    def shutdown(mut self):
        self.game_controllers.shutdown()
        comptime if CompilationTarget.is_macos():
            if self.delegate_state_ptr != 0 and self.fn_msg_send != 0:
                var pending_sender = Pointer[UInt64, origin=MutAnyOrigin](
                    unsafe_from_address=self.delegate_state_ptr + 24
                )[unsafe_offset=0]
                if pending_sender != 0:
                    Pointer[UInt64, origin=MutAnyOrigin](
                        unsafe_from_address=self.delegate_state_ptr + 24
                    )[unsafe_offset=0] = 0
                    _ = self._msg0(pending_sender, "release")
            var fn_set_assoc = dl_sym(self.objc_lib, "objc_setAssociatedObject") if self.objc_lib != 0 else 0
            if fn_set_assoc != 0:
                comptime SetAssocFn = def(UInt64, Int, Int, Int) thin abi("C") -> None
                if self.ns_view != 0:
                    Pointer(to=fn_set_assoc).unsafe_bitcast[SetAssocFn]()[unsafe_offset=0](
                        self.ns_view, _MACOS_IME_ASSOC_KEY, 0, _OBJC_ASSOCIATION_ASSIGN
                    )
                if self.ns_delegate != 0:
                    Pointer(to=fn_set_assoc).unsafe_bitcast[SetAssocFn]()[unsafe_offset=0](
                        self.ns_delegate, 0x464C4E54, 0, _OBJC_ASSOCIATION_ASSIGN
                    )
            if self.ns_window != 0 and self.fn_msg_send != 0:
                _ = self._msg1(self.ns_window, "makeFirstResponder:", 0)
                _ = self._msg1(self.ns_window, "setContentView:", 0)
                if self.ns_delegate != 0:
                    _ = self._msg1(self.ns_window, "setDelegate:", 0)
                    _ = self._msg0(self.ns_delegate, "release")
                if self.ns_view != 0 and self.ns_view_ime_registered:
                    _ = self._msg0(self.ns_view, "release")
                _ = self._msg0(self.ns_window, "close")
                _ = self._msg0(self.ns_window, "release")
            elif self.fn_msg_send != 0:
                if self.ns_delegate != 0:
                    _ = self._msg0(self.ns_delegate, "release")
                if self.ns_view != 0 and self.ns_view_ime_registered:
                    _ = self._msg0(self.ns_view, "release")
            _ = dl_close(self.corefoundation_lib)
            _ = dl_close(self.coregraphics_lib)
            _ = dl_close(self.quartz_lib)
            _ = dl_close(self.appkit_lib)
            _ = dl_close(self.objc_lib)
        if self.delegate_state_ptr != 0:
            external_call["free", NoneType](self.delegate_state_ptr)
            self.delegate_state_ptr = 0
        if self.ime_state_ptr != 0:
            external_call["free", NoneType](self.ime_state_ptr)
            self.ime_state_ptr = 0
        self.ns_view_ime_registered = False
        self.ns_app = 0
        self.ns_window = 0
        self.ns_view = 0
        self.ca_metal_layer = 0
        self.ns_delegate = 0
        self.gpu_swapchain = 0
        self.objc_lib = 0
        self.appkit_lib = 0
        self.quartz_lib = 0
        self.coregraphics_lib = 0
        self.corefoundation_lib = 0
        self.fn_get_class = 0
        self.fn_sel_reg = 0
        self.fn_msg_send = 0
        self.fn_msg_send_stret = 0
        self.fn_cf_data_create = 0
        self.fn_cf_release = 0
        self.fn_cg_prov_create = 0
        self.fn_cg_colorspace_rgb = 0
        self.fn_cg_image_create = 0
        self.fn_cg_prov_release = 0
        self.fn_cg_colorspace_release = 0
        self.fn_cg_image_release = 0
        self.active_flag = False
        self.close_requested = False
        self.backing_scale = 1.0
        self.metal_contents_scale = 1.0
        self.metal_drawable_width = 0
        self.metal_drawable_height = 0
        self.metal_sync_count = 0
        self.miniaturized = False
        self.lifecycle_queue.clear()
        self.vkb_visible = False
        self.fullscreen = False
        self.focused = True
        self.pointer_locked = False
        self.pending_text_utf8 = ""
        self.pending_dropped_files = List[String]()


comptime MacOsWindow = CocoaWindow
