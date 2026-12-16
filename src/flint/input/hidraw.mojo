"""Pure-Mojo Linux `/dev/hidraw*` HID Controller Driver & GameControllerDB Parser (`flint.input.hidraw`).

Zero C/C++ wrapper libraries (no SDL, hidapi, or libudev):
  - Talks directly to Linux `/dev/hidraw*` via `openat`, `ioctl` (`HIDIOCGRAWINFO`, `HIDIOCGRAWNAME`),
    non-blocking `read`, and `write`.
  - Embedded `GameControllerDB`-compatible mapping parser (`parse_gamecontrollerdb_line`,
    `format_sdl_guid`, `GameControllerDb`) supporting standard `<guid>,<name>,key:val,...` rows.
  - Decodes Sony DualSense (USB `0x01` / BT `0x31`) 6-DOF IMU + 2-finger capacitive touchpad reports
    and Nintendo Switch Pro (`0x30`) 6-DOF IMU reports directly into `PadState.imu` and
    `PadState.left_trackpad` / `PadState.right_trackpad`.
  - Packs and writes DualSense adaptive trigger feedback & haptic output reports (`0x02` USB /
    `0x31` BT) driven by `HapticBus.slot_trigger_l` / `slot_trigger_r` and `PadState.trigger_*_force`.
"""
from std.collections import List
from std.ffi import external_call
from std.math import isfinite, max, min
from std.sys.info import CompilationTarget
from flint.app.engine_app import Resource
from flint.ecs.world import comp_hash64
from flint.input.evdev import EvdevHub
from flint.platform.input import (
    InputState,
    MAX_PADS,
    PAD_A,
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
    PadState,
)
from flint.platform.os import close_fd, last_errno, list_directory, open_path_fd

# Linux hidraw ioctls (`include/uapi/linux/hidraw.h`, same on x86_64 & aarch64).
comptime HIDIOCGRAWINFO: UInt64 = 0x80084803       # _IOR('H', 0x03, struct hidraw_devinfo[8])
comptime HIDIOCGRAWNAME_128: UInt64 = 0x80804804  # _IOC(_IOC_READ, 'H', 0x04, 128)
comptime _O_RDWR_NONBLOCK_CLOEXEC: Int32 = 2 | 2048 | 524288
comptime _O_RDONLY_NONBLOCK_CLOEXEC: Int32 = 0 | 2048 | 524288
comptime _EAGAIN_ERR: Int32 = 11
comptime _ENODEV_ERR: Int32 = 19

# USB / Bluetooth controller vendor & product IDs.
comptime VID_SONY: UInt16 = 0x054C
comptime PID_DUALSHOCK4_V1: UInt16 = 0x05C4
comptime PID_DUALSHOCK4_V2: UInt16 = 0x09CC
comptime PID_DUALSENSE: UInt16 = 0x0CE6
comptime PID_DUALSENSE_EDGE: UInt16 = 0x0DF2
comptime VID_NINTENDO: UInt16 = 0x057E
comptime PID_SWITCH_PRO: UInt16 = 0x2009
comptime VID_MICROSOFT: UInt16 = 0x045E
comptime PID_XBOX_SERIES: UInt16 = 0x0B12
comptime VID_VALVE: UInt16 = 0x28DE
comptime PID_STEAM_DECK: UInt16 = 0x1205

# Hidraw device protocol families.
comptime HID_PROTO_UNKNOWN: Int = 0
comptime HID_PROTO_DUALSENSE: Int = 1
comptime HID_PROTO_DUALSHOCK4: Int = 2
comptime HID_PROTO_SWITCH_PRO: Int = 3
comptime HID_PROTO_GENERIC: Int = 4

# DualSense adaptive trigger effect firmware modes (USB 0x02 / BT 0x31).
comptime DS_TRIG_MODE_OFF: UInt8 = 0x00
comptime DS_TRIG_MODE_CONTINUOUS: UInt8 = 0x01
comptime DS_TRIG_MODE_SECTION: UInt8 = 0x02
comptime DS_TRIG_MODE_VIBRATION: UInt8 = 0x06
comptime DS_TRIG_MODE_SLOPE_FEEDBACK: UInt8 = 0x21
comptime DS_TRIG_MODE_BOW: UInt8 = 0x22
comptime DS_TRIG_MODE_GALLOP: UInt8 = 0x23

# DualSense `valid_flag1` LED / Lightbar control bits.
comptime DS_FLAG1_MUTE_LED: UInt8 = 0x01
comptime DS_FLAG1_LIGHTBAR: UInt8 = 0x04
comptime DS_FLAG1_PLAYER_LEDS: UInt8 = 0x10

# Cross-OS HID output report framing targets.
comptime HID_TRANSPORT_LINUX_HIDRAW: Int = 0
comptime HID_TRANSPORT_WIN32_HID: Int = 1
comptime HID_TRANSPORT_MACOS_IOHID: Int = 2

# Sensor physical scale constants.
comptime _DUALSENSE_GYRO_RAD_PER_LSB: Float32 = 0.0010652644  # ~2000 deg/s full scale -> rad/s
comptime _DUALSENSE_ACCEL_MPS2_PER_LSB: Float32 = 0.0011971   # 8192 LSB/g -> m/s^2
comptime _SWITCH_GYRO_RAD_PER_LSB: Float32 = 0.0012217305     # ~0.07 deg/s per LSB -> rad/s
comptime _SWITCH_ACCEL_MPS2_PER_LSB: Float32 = 0.0023942      # 4096 LSB/g -> m/s^2
comptime _DUALSENSE_TOUCHPAD_W: Float32 = 1920.0
comptime _DUALSENSE_TOUCHPAD_H: Float32 = 1080.0


@always_inline
def _read_i16_le(buf: List[UInt8], off: Int) -> Int16:
    var u = UInt16(buf[off]) | (UInt16(buf[off + 1]) << UInt16(8))
    return Int16(u)


@always_inline
def _read_u16_le(buf: List[UInt8], off: Int) -> UInt16:
    return UInt16(buf[off]) | (UInt16(buf[off + 1]) << UInt16(8))


@always_inline
def _hex_byte(b: UInt8) -> String:
    var lut = "0123456789abcdef"
    var hi = Int((b >> UInt8(4)) & UInt8(0x0F))
    var lo = Int(b & UInt8(0x0F))
    return String(lut[byte=hi]) + String(lut[byte=lo])


def format_sdl_guid(bustype: UInt16, vendor: UInt16, product: UInt16, version: UInt16) -> String:
    """Formats a 32-character lowercase hex SDL/GameControllerDB GUID from Linux input IDs."""
    var b = List[UInt8](length=16, fill=0)
    b[0] = UInt8(bustype & UInt16(0xFF))
    b[1] = UInt8((bustype >> UInt16(8)) & UInt16(0xFF))
    b[4] = UInt8(vendor & UInt16(0xFF))
    b[5] = UInt8((vendor >> UInt16(8)) & UInt16(0xFF))
    b[8] = UInt8(product & UInt16(0xFF))
    b[9] = UInt8((product >> UInt16(8)) & UInt16(0xFF))
    b[12] = UInt8(version & UInt16(0xFF))
    b[13] = UInt8((version >> UInt16(8)) & UInt16(0xFF))
    var out = String()
    for i in range(16):
        out += _hex_byte(b[i])
    return out^


def _parse_int_suffix(s: String, start: Int) -> Int:
    var b = s.as_bytes()
    var n = len(b)
    if start < 0 or start >= n:
        return -1
    var val = 0
    var seen = False
    for i in range(start, n):
        var c = Int(b[i])
        if c >= 48 and c <= 57:
            val = val * 10 + (c - 48)
            seen = True
        else:
            break
    return val if seen else -1


def _strip_ascii(s: String) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (b[lo] == 32 or b[lo] == 9 or b[lo] == 10 or b[lo] == 13):
        lo += 1
    while hi > lo and (b[hi - 1] == 32 or b[hi - 1] == 9 or b[hi - 1] == 10 or b[hi - 1] == 13):
        hi -= 1
    return String(s[byte=lo:hi])


struct GameControllerDbEntry(Copyable, Movable):
    """Parsed row from a `GameControllerDB`-compatible controller mapping string."""
    var valid: Bool
    var guid: String
    var name: String
    var platform: String
    var vendor_id: UInt16
    var product_id: UInt16
    var is_sony: Bool
    var has_imu: Bool
    var has_touchpad: Bool
    var has_adaptive_triggers: Bool
    var button_map: List[Int]   # indexed by PAD_A..PAD_RIGHT_STICK -> raw button index (-1 if unset)
    var axis_lx: Int
    var axis_ly: Int
    var axis_rx: Int
    var axis_ry: Int
    var axis_lt: Int
    var axis_rt: Int

    def __init__(out self):
        self.valid = False
        self.guid = ""
        self.name = ""
        self.platform = "Linux"
        self.vendor_id = 0
        self.product_id = 0
        self.is_sony = False
        self.has_imu = False
        self.has_touchpad = False
        self.has_adaptive_triggers = False
        self.button_map = List[Int](length=16, fill=-1)
        self.axis_lx = 0
        self.axis_ly = 1
        self.axis_rx = 3
        self.axis_ry = 4
        self.axis_lt = 2
        self.axis_rt = 5


def _hex_nibble(c: UInt8) -> Int:
    if c >= 48 and c <= 57:
        return Int(c - 48)
    if c >= 97 and c <= 102:
        return Int(c - 97) + 10
    if c >= 65 and c <= 70:
        return Int(c - 65) + 10
    return -1


def _guid_u16_le(guid: String, byte_index: Int) -> UInt16:
    var b = guid.as_bytes()
    var off = byte_index * 2
    if off + 3 >= len(b):
        return UInt16(0)
    var b0 = (_hex_nibble(b[off]) << 4) | _hex_nibble(b[off + 1])
    var b1 = (_hex_nibble(b[off + 2]) << 4) | _hex_nibble(b[off + 3])
    if b0 < 0 or b1 < 0:
        return UInt16(0)
    return UInt16(b0) | (UInt16(b1) << UInt16(8))


def parse_gamecontrollerdb_line(line: String) -> GameControllerDbEntry:
    """Parses one comma-separated `GameControllerDB` mapping line (`guid,name,a:b0,leftx:a0,...`)."""
    var entry = GameControllerDbEntry()
    var trimmed = _strip_ascii(line)
    if trimmed.byte_length() == 0 or trimmed.startswith("#"):
        return entry^
    var parts = trimmed.split(",")
    if len(parts) < 3:
        return entry^
    var guid = _strip_ascii(String(parts[0])).lower()
    var name = _strip_ascii(String(parts[1]))
    if guid.byte_length() != 32 or name.byte_length() == 0:
        return entry^
    entry.valid = True
    entry.guid = guid
    entry.name = name
    entry.vendor_id = _guid_u16_le(guid, 4)
    entry.product_id = _guid_u16_le(guid, 8)
    entry.is_sony = entry.vendor_id == VID_SONY
    entry.has_imu = (
        entry.vendor_id == VID_SONY
        or (entry.vendor_id == VID_NINTENDO and entry.product_id == PID_SWITCH_PRO)
    )
    entry.has_touchpad = entry.vendor_id == VID_SONY or (
        entry.vendor_id == VID_VALVE and entry.product_id == PID_STEAM_DECK
    )
    entry.has_adaptive_triggers = entry.vendor_id == VID_SONY and (
        entry.product_id == PID_DUALSENSE or entry.product_id == PID_DUALSENSE_EDGE
    )

    for i in range(2, len(parts)):
        var tok = _strip_ascii(String(parts[i]))
        if tok.byte_length() == 0:
            continue
        var colon = tok.find(":")
        if colon <= 0 or colon + 1 >= tok.byte_length():
            continue
        var key = String(tok[byte=0:colon])
        var val = String(tok[byte=colon + 1:])
        if key == "platform":
            entry.platform = val
            continue
        var first = val.as_bytes()[0]
        var num = _parse_int_suffix(val, 1)
        if first == 98:  # 'b' -> button index
            if key == "a":
                entry.button_map[PAD_A] = num
            elif key == "b":
                entry.button_map[PAD_B] = num
            elif key == "x":
                entry.button_map[PAD_X] = num
            elif key == "y":
                entry.button_map[PAD_Y] = num
            elif key == "leftshoulder":
                entry.button_map[PAD_LB] = num
            elif key == "rightshoulder":
                entry.button_map[PAD_RB] = num
            elif key == "back":
                entry.button_map[PAD_BACK] = num
            elif key == "start":
                entry.button_map[PAD_START] = num
            elif key == "guide":
                entry.button_map[PAD_GUIDE] = num
            elif key == "leftstick":
                entry.button_map[PAD_LEFT_STICK] = num
            elif key == "rightstick":
                entry.button_map[PAD_RIGHT_STICK] = num
        elif first == 97 or first == 43 or first == 45:  # 'a' or '+a'/'-a' -> axis index
            var ax_start = 1 if first == 97 else 2
            var ax = _parse_int_suffix(val, ax_start)
            if ax >= 0:
                if key == "leftx":
                    entry.axis_lx = ax
                elif key == "lefty":
                    entry.axis_ly = ax
                elif key == "rightx":
                    entry.axis_rx = ax
                elif key == "righty":
                    entry.axis_ry = ax
                elif key == "lefttrigger":
                    entry.axis_lt = ax
                elif key == "righttrigger":
                    entry.axis_rt = ax
    return entry^


def _make_builtin_mapping(
    bustype: UInt16,
    vid: UInt16,
    pid: UInt16,
    ver: UInt16,
    name: String,
    a: Int,
    b: Int,
    x: Int,
    y: Int,
    lb: Int,
    rb: Int,
    back: Int,
    start: Int,
    guide: Int,
    ls: Int,
    rs: Int,
    lx: Int,
    ly: Int,
    rx: Int,
    ry: Int,
    lt: Int,
    rt: Int,
) -> String:
    var g = format_sdl_guid(bustype, vid, pid, ver)
    var s = g + "," + name
    s += ",a:b" + String(a) + ",b:b" + String(b) + ",x:b" + String(x) + ",y:b" + String(y)
    s += ",leftshoulder:b" + String(lb) + ",rightshoulder:b" + String(rb)
    s += ",back:b" + String(back) + ",start:b" + String(start) + ",guide:b" + String(guide)
    s += ",leftstick:b" + String(ls) + ",rightstick:b" + String(rs)
    s += ",leftx:a" + String(lx) + ",lefty:a" + String(ly)
    s += ",rightx:a" + String(rx) + ",righty:a" + String(ry)
    s += ",lefttrigger:a" + String(lt) + ",righttrigger:a" + String(rt)
    s += ",platform:Linux,"
    return s^


struct GameControllerDb(Copyable, Movable):
    """In-memory controller mapping database seeded with built-in HID profiles and extensible via text."""
    var entries: List[GameControllerDbEntry]

    def __init__(out self):
        self.entries = List[GameControllerDbEntry]()
        self._register_defaults()

    def _register_defaults(mut self):
        # USB (0x0003) & Bluetooth (0x0005) standard Linux HID controller profiles.
        _ = self.add_line(
            _make_builtin_mapping(
                0x0003, VID_SONY, PID_DUALSENSE, 0x0111, "Sony DualSense",
                0, 1, 3, 2, 4, 5, 8, 9, 10, 11, 12, 0, 1, 3, 4, 2, 5,
            )
        )
        _ = self.add_line(
            _make_builtin_mapping(
                0x0005, VID_SONY, PID_DUALSENSE, 0x0111, "Sony DualSense BT",
                0, 1, 3, 2, 4, 5, 8, 9, 10, 11, 12, 0, 1, 3, 4, 2, 5,
            )
        )
        _ = self.add_line(
            _make_builtin_mapping(
                0x0003, VID_SONY, PID_DUALSENSE_EDGE, 0x0111, "Sony DualSense Edge",
                0, 1, 3, 2, 4, 5, 8, 9, 10, 11, 12, 0, 1, 3, 4, 2, 5,
            )
        )
        _ = self.add_line(
            _make_builtin_mapping(
                0x0003, VID_SONY, PID_DUALSHOCK4_V2, 0x0111, "Sony DualShock 4",
                0, 1, 3, 2, 4, 5, 8, 9, 10, 11, 12, 0, 1, 3, 4, 2, 5,
            )
        )
        _ = self.add_line(
            _make_builtin_mapping(
                0x0003, VID_NINTENDO, PID_SWITCH_PRO, 0x0111, "Nintendo Switch Pro",
                1, 0, 2, 3, 4, 5, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5,
            )
        )
        _ = self.add_line(
            _make_builtin_mapping(
                0x0003, VID_MICROSOFT, PID_XBOX_SERIES, 0x0500, "Xbox Series Controller",
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 3, 4, 2, 5,
            )
        )
        _ = self.add_line(
            _make_builtin_mapping(
                0x0003, VID_VALVE, PID_STEAM_DECK, 0x0111, "Valve Steam Deck",
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 3, 4, 2, 5,
            )
        )

    def add_line(mut self, line: String) -> Bool:
        var parsed = parse_gamecontrollerdb_line(line)
        if not parsed.valid:
            return False
        for i in range(len(self.entries)):
            if self.entries[i].guid == parsed.guid:
                self.entries[i] = parsed^
                return True
        self.entries.append(parsed^)
        return True

    def load_text(mut self, text: String) -> Int:
        """Parses newline-delimited `GameControllerDB` rows and returns how many were added."""
        var added = 0
        for raw_line in text.split("\n"):
            if self.add_line(String(raw_line)):
                added += 1
        return added

    def lookup_guid(self, guid: String) -> GameControllerDbEntry:
        var needle = guid.lower()
        for i in range(len(self.entries)):
            if self.entries[i].guid == needle:
                return self.entries[i].copy()
        return GameControllerDbEntry()

    def lookup_vid_pid(self, vendor_id: UInt16, product_id: UInt16) -> GameControllerDbEntry:
        for i in range(len(self.entries)):
            if self.entries[i].vendor_id == vendor_id and self.entries[i].product_id == product_id:
                return self.entries[i].copy()
        return GameControllerDbEntry()


def classify_hid_protocol(vendor_id: UInt16, product_id: UInt16) -> Int:
    if vendor_id == VID_SONY:
        if product_id == PID_DUALSENSE or product_id == PID_DUALSENSE_EDGE:
            return HID_PROTO_DUALSENSE
        if product_id == PID_DUALSHOCK4_V1 or product_id == PID_DUALSHOCK4_V2:
            return HID_PROTO_DUALSHOCK4
    if vendor_id == VID_NINTENDO and product_id == PID_SWITCH_PRO:
        return HID_PROTO_SWITCH_PRO
    return HID_PROTO_GENERIC


def parse_dualsense_input_report(
    report: List[UInt8],
    mut pad: PadState,
    timestamp_ns: Int64 = 0,
) -> Bool:
    """Parses a Sony DualSense USB (`0x01`, 64B) or Bluetooth (`0x31`, 78B) HID input report,
    updating `pad.imu` (6-DOF gyro + accel) and `pad.left_trackpad` / `pad.right_trackpad`."""
    if len(report) < 42:
        return False
    var rid = report[0]
    var base: Int
    if rid == UInt8(0x01):
        base = 1
    elif rid == UInt8(0x31):
        if len(report) < 43:
            return False
        base = 2
    else:
        return False

    # DualSense payload offsets relative to `base`:
    #   button2 (touchpad click bit 1) at base + 9
    #   gyro x/y/z (i16 LE) at base + 15, 17, 19
    #   accel x/y/z (i16 LE) at base + 21, 23, 25
    #   touch point 0 (4 bytes: id/active + 12-bit X + 12-bit Y) at base + 32
    #   touch point 1 (4 bytes) at base + 36
    if base + 40 > len(report):
        return False
    var gx = Float32(_read_i16_le(report, base + 15)) * _DUALSENSE_GYRO_RAD_PER_LSB
    var gy = Float32(_read_i16_le(report, base + 17)) * _DUALSENSE_GYRO_RAD_PER_LSB
    var gz = Float32(_read_i16_le(report, base + 19)) * _DUALSENSE_GYRO_RAD_PER_LSB
    var ax = Float32(_read_i16_le(report, base + 21)) * _DUALSENSE_ACCEL_MPS2_PER_LSB
    var ay = Float32(_read_i16_le(report, base + 23)) * _DUALSENSE_ACCEL_MPS2_PER_LSB
    var az = Float32(_read_i16_le(report, base + 25)) * _DUALSENSE_ACCEL_MPS2_PER_LSB
    pad.set_imu(gx, gy, gz, ax, ay, az, timestamp_ns)

    var pad_clicked = (Int(report[base + 9]) & 0x02) != 0
    # Finger 0 -> left_trackpad (active when bit 7 of contact byte == 0)
    var t0_active = (Int(report[base + 32]) & 0x80) == 0
    var t0_x_raw = Int(report[base + 33]) | ((Int(report[base + 34]) & 0x0F) << 8)
    var t0_y_raw = (Int(report[base + 34]) >> 4) | (Int(report[base + 35]) << 4)
    var t0_nx = max(Float32(-1.0), min(Float32(1.0), (Float32(t0_x_raw) / _DUALSENSE_TOUCHPAD_W) * Float32(2.0) - Float32(1.0)))
    var t0_ny = max(Float32(-1.0), min(Float32(1.0), (Float32(t0_y_raw) / _DUALSENSE_TOUCHPAD_H) * Float32(2.0) - Float32(1.0)))
    pad.set_trackpad(False, t0_nx, t0_ny, t0_active, pad_clicked, Float32(1.0) if t0_active else Float32(0.0))

    # Finger 1 -> right_trackpad
    var t1_active = (Int(report[base + 36]) & 0x80) == 0
    var t1_x_raw = Int(report[base + 37]) | ((Int(report[base + 38]) & 0x0F) << 8)
    var t1_y_raw = (Int(report[base + 38]) >> 4) | (Int(report[base + 39]) << 4)
    var t1_nx = max(Float32(-1.0), min(Float32(1.0), (Float32(t1_x_raw) / _DUALSENSE_TOUCHPAD_W) * Float32(2.0) - Float32(1.0)))
    var t1_ny = max(Float32(-1.0), min(Float32(1.0), (Float32(t1_y_raw) / _DUALSENSE_TOUCHPAD_H) * Float32(2.0) - Float32(1.0)))
    pad.set_trackpad(True, t1_nx, t1_ny, t1_active, pad_clicked, Float32(1.0) if t1_active else Float32(0.0))
    return True


def parse_switch_pro_input_report(
    report: List[UInt8],
    mut pad: PadState,
    timestamp_ns: Int64 = 0,
) -> Bool:
    """Parses a Nintendo Switch Pro standard full HID report (`0x30`, >=25B) into `pad.imu`."""
    if len(report) < 25 or report[0] != UInt8(0x30):
        return False
    # First 6-DOF IMU frame sits at bytes 13..24: accel x/y/z (i16 LE), gyro x/y/z (i16 LE).
    var ax = Float32(_read_i16_le(report, 13)) * _SWITCH_ACCEL_MPS2_PER_LSB
    var ay = Float32(_read_i16_le(report, 15)) * _SWITCH_ACCEL_MPS2_PER_LSB
    var az = Float32(_read_i16_le(report, 17)) * _SWITCH_ACCEL_MPS2_PER_LSB
    var gx = Float32(_read_i16_le(report, 19)) * _SWITCH_GYRO_RAD_PER_LSB
    var gy = Float32(_read_i16_le(report, 21)) * _SWITCH_GYRO_RAD_PER_LSB
    var gz = Float32(_read_i16_le(report, 23)) * _SWITCH_GYRO_RAD_PER_LSB
    pad.set_imu(gx, gy, gz, ax, ay, az, timestamp_ns)
    return True


def dualsense_bt_crc32(report: List[UInt8], length: Int = 74) -> UInt32:
    """Computes the exact IEEE 802.3 CRC-32 (`0xEDB88320`) with the `0xA2` HIDP DATA|OUTPUT
    seed prefix over `report[0:length]` (bytes `0..73` of DualSense Bluetooth report `0x31`)."""
    var crc = UInt32(0xFFFFFFFF)
    crc ^= UInt32(0xA2)
    for _ in range(8):
        if (crc & UInt32(1)) != UInt32(0):
            crc = (crc >> UInt32(1)) ^ UInt32(0xEDB88320)
        else:
            crc >>= UInt32(1)
    var n = min(len(report), max(0, length))
    for i in range(n):
        crc ^= UInt32(report[i])
        for _ in range(8):
            if (crc & UInt32(1)) != UInt32(0):
                crc = (crc >> UInt32(1)) ^ UInt32(0xEDB88320)
            else:
                crc >>= UInt32(1)
    return crc ^ UInt32(0xFFFFFFFF)


def verify_dualsense_bt_crc32(report: List[UInt8]) -> Bool:
    """Verifies the IEEE 802.3 `0xA2`-seeded CRC-32 trailer on a 78-byte DualSense BT `0x31` report."""
    if len(report) < 78 or report[0] != UInt8(0x31):
        return False
    var expected = dualsense_bt_crc32(report, 74)
    var got = (
        UInt32(report[74])
        | (UInt32(report[75]) << UInt32(8))
        | (UInt32(report[76]) << UInt32(16))
        | (UInt32(report[77]) << UInt32(24))
    )
    return got == expected


@fieldwise_init
struct DualSenseTriggerEffect(Copyable, ImplicitlyCopyable, Movable):
    """Full DualSense adaptive trigger effect descriptor (`OFF`, `CONTINUOUS`, `SECTION`,
    `VIBRATION`, `SLOPE_FEEDBACK`, `BOW`, `GALLOP`)."""
    var mode: UInt8
    var start_pos: Float32
    var end_pos: Float32
    var force: Float32
    var end_force: Float32
    var frequency_hz: Float32
    var first_foot: Float32
    var second_foot: Float32

    def __init__(out self):
        self.mode = DS_TRIG_MODE_OFF
        self.start_pos = 0.0
        self.end_pos = 1.0
        self.force = 0.0
        self.end_force = 0.0
        self.frequency_hz = 0.0
        self.first_foot = 0.0
        self.second_foot = 0.0

    @staticmethod
    def off() -> Self:
        return Self()

    @staticmethod
    def continuous(start_pos: Float32, force: Float32) -> Self:
        return Self(DS_TRIG_MODE_CONTINUOUS, start_pos, 1.0, force, force, 0.0, 0.0, 0.0)

    @staticmethod
    def section(start_pos: Float32, end_pos: Float32, force: Float32) -> Self:
        return Self(DS_TRIG_MODE_SECTION, start_pos, end_pos, force, force, 0.0, 0.0, 0.0)

    @staticmethod
    def vibration(start_pos: Float32, amplitude: Float32, frequency_hz: Float32) -> Self:
        return Self(DS_TRIG_MODE_VIBRATION, start_pos, 1.0, amplitude, amplitude, frequency_hz, 0.0, 0.0)

    @staticmethod
    def slope_feedback(
        start_pos: Float32, end_pos: Float32, start_force: Float32, end_force: Float32
    ) -> Self:
        return Self(DS_TRIG_MODE_SLOPE_FEEDBACK, start_pos, end_pos, start_force, end_force, 0.0, 0.0, 0.0)

    @staticmethod
    def bow(start_pos: Float32, end_pos: Float32, force: Float32, snap_force: Float32) -> Self:
        return Self(DS_TRIG_MODE_BOW, start_pos, end_pos, force, snap_force, 0.0, 0.0, 0.0)

    @staticmethod
    def gallop(
        start_pos: Float32,
        end_pos: Float32,
        first_foot: Float32,
        second_foot: Float32,
        frequency_hz: Float32,
    ) -> Self:
        return Self(DS_TRIG_MODE_GALLOP, start_pos, end_pos, 1.0, 1.0, frequency_hz, first_foot, second_foot)


@fieldwise_init
struct DualSenseLedConfig(Copyable, ImplicitlyCopyable, Movable):
    """DualSense lightbar RGB, 5-LED player indicator bitmask, brightness, and mic mute LED config."""
    var enable_lightbar: Bool
    var r: UInt8
    var g: UInt8
    var b: UInt8
    var enable_player_leds: Bool
    var player_led_mask: UInt8
    var lightbar_brightness: UInt8
    var enable_mute_led: Bool
    var mute_led_mode: UInt8

    def __init__(out self):
        self.enable_lightbar = False
        self.r = 0
        self.g = 0
        self.b = 0
        self.enable_player_leds = False
        self.player_led_mask = 0
        self.lightbar_brightness = 0
        self.enable_mute_led = False
        self.mute_led_mode = 0

    @staticmethod
    def rgb(
        r: UInt8,
        g: UInt8,
        b: UInt8,
        player_led_mask: UInt8 = 0,
        enable_player_leds: Bool = False,
        brightness: UInt8 = 0,
    ) -> Self:
        return Self(True, r, g, b, enable_player_leds, player_led_mask & UInt8(0x1F), min(UInt8(2), brightness), False, 0)

    @staticmethod
    def player_led_pattern(player_index: Int) -> UInt8:
        """Canonical 5-LED DualSense player slot bitmask (0->P1 center, 1->P2, 2->P3, 3->P4)."""
        if player_index == 0:
            return UInt8(0x04)
        if player_index == 1:
            return UInt8(0x0A)
        if player_index == 2:
            return UInt8(0x15)
        if player_index == 3:
            return UInt8(0x1B)
        return UInt8(0x1F)


@always_inline
def _ds_clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v)) if isfinite(v) else Float32(0.0)


@always_inline
def _ds_u8_pos(v: Float32) -> UInt8:
    return UInt8(max(0, min(255, Int(_ds_clamp01(v) * Float32(255.0) + Float32(0.5)))))


@always_inline
def _ds_zone9(v: Float32) -> Int:
    return max(0, min(9, Int(_ds_clamp01(v) * Float32(9.0) + Float32(0.5))))


@always_inline
def _ds_strength7(v: Float32) -> Int:
    return max(0, min(7, Int(_ds_clamp01(v) * Float32(7.0) + Float32(0.5))))


def _encode_dualsense_trigger_block(mut pkt: List[UInt8], off: Int, fx: DualSenseTriggerEffect):
    """Encodes a 11-byte DualSense adaptive trigger effect payload at `pkt[off..off+10]`."""
    for i in range(11):
        pkt[off + i] = UInt8(0)
    pkt[off + 0] = fx.mode
    if fx.mode == DS_TRIG_MODE_OFF:
        return
    if fx.mode == DS_TRIG_MODE_CONTINUOUS:
        var f = _ds_clamp01(fx.force)
        if f <= Float32(0.01):
            pkt[off + 0] = DS_TRIG_MODE_OFF
            return
        pkt[off + 1] = _ds_u8_pos(fx.start_pos)
        pkt[off + 2] = UInt8(max(1, min(255, Int(f * Float32(255.0) + Float32(0.5)))))
    elif fx.mode == DS_TRIG_MODE_SECTION:
        var s = _ds_clamp01(fx.start_pos)
        var e = max(s, _ds_clamp01(fx.end_pos))
        pkt[off + 1] = _ds_u8_pos(s)
        pkt[off + 2] = _ds_u8_pos(e)
        pkt[off + 3] = UInt8(max(1, min(255, Int(_ds_clamp01(fx.force) * Float32(255.0) + Float32(0.5)))))
    elif fx.mode == DS_TRIG_MODE_VIBRATION:
        var freq = max(Float32(1.0), min(Float32(255.0), fx.frequency_hz if isfinite(fx.frequency_hz) else Float32(20.0)))
        pkt[off + 1] = UInt8(Int(freq + Float32(0.5)))
        pkt[off + 2] = UInt8(max(1, min(255, Int(_ds_clamp01(fx.force) * Float32(255.0) + Float32(0.5)))))
        pkt[off + 3] = _ds_u8_pos(fx.start_pos)
    elif fx.mode == DS_TRIG_MODE_SLOPE_FEEDBACK:
        var z0 = _ds_zone9(fx.start_pos)
        var z1 = max(z0, _ds_zone9(fx.end_pos))
        var mask = UInt16(0)
        var packed_forces = UInt32(0)
        var span = max(1, z1 - z0)
        var f0 = _ds_clamp01(fx.force)
        var f1 = _ds_clamp01(fx.end_force)
        for z in range(z0, z1 + 1):
            mask |= UInt16(1) << UInt16(z)
            var t = Float32(z - z0) / Float32(span) if z1 > z0 else Float32(0.0)
            var s3 = UInt32(max(1, _ds_strength7(f0 + (f1 - f0) * t)))
            packed_forces |= (s3 & UInt32(0x7)) << UInt32(z * 3)
        pkt[off + 1] = UInt8(mask & UInt16(0xFF))
        pkt[off + 2] = UInt8((mask >> UInt16(8)) & UInt16(0x03))
        pkt[off + 3] = UInt8(packed_forces & UInt32(0xFF))
        pkt[off + 4] = UInt8((packed_forces >> UInt32(8)) & UInt32(0xFF))
        pkt[off + 5] = UInt8((packed_forces >> UInt32(16)) & UInt32(0xFF))
        pkt[off + 6] = UInt8((packed_forces >> UInt32(24)) & UInt32(0xFF))
    elif fx.mode == DS_TRIG_MODE_BOW:
        var z0 = min(8, _ds_zone9(fx.start_pos))
        var z1 = min(9, max(z0 + 1, _ds_zone9(fx.end_pos)))
        var mask = (UInt16(1) << UInt16(z0)) | (UInt16(1) << UInt16(z1))
        var f3 = max(1, _ds_strength7(fx.force))
        var snap3 = max(1, _ds_strength7(fx.end_force))
        pkt[off + 1] = UInt8(mask & UInt16(0xFF))
        pkt[off + 2] = UInt8((mask >> UInt16(8)) & UInt16(0x03))
        pkt[off + 3] = UInt8((f3 & 0x07) | ((snap3 & 0x07) << 3))
    elif fx.mode == DS_TRIG_MODE_GALLOP:
        var z0 = min(8, _ds_zone9(fx.start_pos))
        var z1 = min(9, max(z0 + 1, _ds_zone9(fx.end_pos)))
        var mask = (UInt16(1) << UInt16(z0)) | (UInt16(1) << UInt16(z1))
        var foot1 = max(0, min(7, Int(_ds_clamp01(fx.first_foot) * Float32(7.0) + Float32(0.5))))
        var foot2 = max(foot1, min(7, Int(_ds_clamp01(fx.second_foot) * Float32(7.0) + Float32(0.5))))
        var freq = max(Float32(1.0), min(Float32(255.0), fx.frequency_hz if isfinite(fx.frequency_hz) else Float32(10.0)))
        pkt[off + 1] = UInt8(mask & UInt16(0xFF))
        pkt[off + 2] = UInt8((mask >> UInt16(8)) & UInt16(0x03))
        pkt[off + 3] = UInt8((foot1 & 0x07) | ((foot2 & 0x07) << 3))
        pkt[off + 4] = UInt8(Int(freq + Float32(0.5)))


def pack_dualsense_adaptive_triggers_report(
    left_trigger: DualSenseTriggerEffect,
    right_trigger: DualSenseTriggerEffect,
    weak_rumble: Float32 = 0.0,
    strong_rumble: Float32 = 0.0,
    leds: DualSenseLedConfig = DualSenseLedConfig(),
    bluetooth: Bool = False,
) -> List[UInt8]:
    """Packs a full DualSense HID output report (`0x02` USB 48B or `0x31` BT 78B with IEEE 802.3
    `0xA2`-seeded CRC-32 trailer) supporting all 7 adaptive trigger modes (`OFF`, `CONTINUOUS`,
    `SECTION`, `VIBRATION`, `SLOPE_FEEDBACK`, `BOW`, `GALLOP`), dual rumble motors, lightbar RGB,
    5-LED player indicators, and mic mute LED."""
    var wr = _ds_clamp01(weak_rumble)
    var sr = _ds_clamp01(strong_rumble)

    var total = 78 if bluetooth else 48
    var pkt = List[UInt8](length=total, fill=0)
    var base: Int
    if bluetooth:
        pkt[0] = UInt8(0x31)
        pkt[1] = UInt8(0x02)  # BT seq/tag
        base = 2
    else:
        pkt[0] = UInt8(0x02)
        base = 1

    # valid_flag0: bit0=compatible rumble, bit1=haptics, bit2=R2 trigger effect, bit3=L2 trigger effect
    pkt[base + 0] = UInt8(0x0F)
    var flag1 = UInt8(0x00)
    if leds.enable_mute_led:
        flag1 |= DS_FLAG1_MUTE_LED
        pkt[base + 8] = min(UInt8(2), leds.mute_led_mode)
    if leds.enable_lightbar:
        flag1 |= DS_FLAG1_LIGHTBAR
        pkt[base + 38] = UInt8(0x03)
        pkt[base + 41] = UInt8(0x02)
        pkt[base + 42] = min(UInt8(2), leds.lightbar_brightness)
        pkt[base + 44] = leds.r
        pkt[base + 45] = leds.g
        pkt[base + 46] = leds.b
    if leds.enable_player_leds:
        flag1 |= DS_FLAG1_PLAYER_LEDS
        pkt[base + 43] = leds.player_led_mask & UInt8(0x3F)
    pkt[base + 1] = flag1

    pkt[base + 2] = UInt8(Int(wr * Float32(255.0) + Float32(0.5)))  # right (weak/high-freq) motor
    pkt[base + 3] = UInt8(Int(sr * Float32(255.0) + Float32(0.5)))  # left (strong/low-freq) motor

    # R2 adaptive trigger block at base + 10 (11 bytes), L2 at base + 21 (11 bytes)
    _encode_dualsense_trigger_block(pkt, base + 10, right_trigger)
    _encode_dualsense_trigger_block(pkt, base + 21, left_trigger)

    if bluetooth:
        var crc = dualsense_bt_crc32(pkt, 74)
        pkt[74] = UInt8(crc & UInt32(0xFF))
        pkt[75] = UInt8((crc >> UInt32(8)) & UInt32(0xFF))
        pkt[76] = UInt8((crc >> UInt32(16)) & UInt32(0xFF))
        pkt[77] = UInt8((crc >> UInt32(24)) & UInt32(0xFF))
    return pkt^


def pack_dualsense_adaptive_triggers_report(
    left_force: Float32,
    right_force: Float32,
    weak_rumble: Float32 = 0.0,
    strong_rumble: Float32 = 0.0,
    bluetooth: Bool = False,
) -> List[UInt8]:
    """Convenience continuous-resistance DualSense HID output report packer (`0x02` USB 48B or
    `0x31` BT 78B with IEEE 802.3 `0xA2`-seeded CRC-32 trailer)."""
    var lf = _ds_clamp01(left_force)
    var rf = _ds_clamp01(right_force)
    var l_fx = DualSenseTriggerEffect.continuous(Float32(16.0 / 255.0), lf) if lf > Float32(0.01) else DualSenseTriggerEffect.off()
    var r_fx = DualSenseTriggerEffect.continuous(Float32(16.0 / 255.0), rf) if rf > Float32(0.01) else DualSenseTriggerEffect.off()
    return pack_dualsense_adaptive_triggers_report(l_fx, r_fx, weak_rumble, strong_rumble, DualSenseLedConfig(), bluetooth)


def frame_dualsense_hid_report(
    report: List[UInt8],
    transport: Int = HID_TRANSPORT_LINUX_HIDRAW,
    bluetooth: Bool = False,
) -> List[UInt8]:
    """Normalizes and frames a DualSense HID output report for Linux `hidraw` (`write`),
    Windows `hid.dll` (`WriteFile` / `HidD_SetOutputReport`), or macOS `IOHIDManager`
    (`IOHIDDeviceSetReport`), shifting the 47-byte common payload cleanly between USB (`0x02`,
    offset 1) and Bluetooth (`0x31`, offset 2) framing and recomputing BT CRC-32."""
    _ = transport
    var target_len = 78 if bluetooth else 48
    var out = List[UInt8](length=target_len, fill=0)
    var is_src_bt = len(report) > 0 and report[0] == UInt8(0x31)
    var src_base = 2 if is_src_bt else 1
    var dst_base = 2 if bluetooth else 1
    if bluetooth:
        out[0] = UInt8(0x31)
        out[1] = report[1] if (is_src_bt and len(report) > 1 and report[1] != UInt8(0x00)) else UInt8(0x02)
    else:
        out[0] = UInt8(0x02)
    var max_src = max(0, len(report) - src_base)
    var max_dst = (74 if bluetooth else 48) - dst_base
    var copy_len = min(47, min(max_src, max_dst))
    for i in range(copy_len):
        out[dst_base + i] = report[src_base + i]
    if bluetooth:
        var crc = dualsense_bt_crc32(out, 74)
        out[74] = UInt8(crc & UInt32(0xFF))
        out[75] = UInt8((crc >> UInt32(8)) & UInt32(0xFF))
        out[76] = UInt8((crc >> UInt32(16)) & UInt32(0xFF))
        out[77] = UInt8((crc >> UInt32(24)) & UInt32(0xFF))
    return out^


struct HidrawDevice(Movable):
    """Single Linux `/dev/hidrawN` controller endpoint paired to a `PadState` slot."""
    var fd: Int
    var writable: Bool
    var connected: Bool
    var path: String
    var name: String
    var bustype: UInt16
    var vendor_id: UInt16
    var product_id: UInt16
    var protocol: Int
    var is_bluetooth: Bool
    var pad_slot: Int
    var last_sent_tl: Float32
    var last_sent_tr: Float32
    var last_sent_weak: Float32
    var last_sent_strong: Float32
    var reports_received: Int
    var reports_sent: Int

    def __init__(out self):
        self.fd = -1
        self.writable = False
        self.connected = False
        self.path = ""
        self.name = ""
        self.bustype = 0
        self.vendor_id = 0
        self.product_id = 0
        self.protocol = HID_PROTO_UNKNOWN
        self.is_bluetooth = False
        self.pad_slot = -1
        self.last_sent_tl = -1.0
        self.last_sent_tr = -1.0
        self.last_sent_weak = -1.0
        self.last_sent_strong = -1.0
        self.reports_received = 0
        self.reports_sent = 0

    def __moveinit__(out self, deinit existing: Self):
        self.fd = existing.fd
        self.writable = existing.writable
        self.connected = existing.connected
        self.path = existing.path^
        self.name = existing.name^
        self.bustype = existing.bustype
        self.vendor_id = existing.vendor_id
        self.product_id = existing.product_id
        self.protocol = existing.protocol
        self.is_bluetooth = existing.is_bluetooth
        self.pad_slot = existing.pad_slot
        self.last_sent_tl = existing.last_sent_tl
        self.last_sent_tr = existing.last_sent_tr
        self.last_sent_weak = existing.last_sent_weak
        self.last_sent_strong = existing.last_sent_strong
        self.reports_received = existing.reports_received
        self.reports_sent = existing.reports_sent
        existing.fd = -1
        existing.connected = False

    def __deinit__(deinit self):
        self.close()

    def close(mut self):
        if self.fd >= 0:
            close_fd(self.fd)
            self.fd = -1
        self.writable = False
        self.connected = False
        self.path = ""
        self.pad_slot = -1

    def open_device(mut self, dev_path: String, db: GameControllerDb, pad_slot: Int = 0) -> Bool:
        """Opens `/dev/hidrawN`, probes `HIDIOCGRAWINFO` + `HIDIOCGRAWNAME`, and checks `GameControllerDb`."""
        self.close()
        comptime if not CompilationTarget.is_linux():
            _ = dev_path
            _ = db
            _ = pad_slot
            return False
        else:
            var p = dev_path
            var fd = open_path_fd(p, _O_RDWR_NONBLOCK_CLOEXEC)
            var rw = True
            if fd < 0:
                fd = open_path_fd(p, _O_RDONLY_NONBLOCK_CLOEXEC)
                rw = False
            if fd < 0:
                return False
            var info = List[UInt8](length=8, fill=0)
            if external_call["ioctl", Int32](Int32(fd), HIDIOCGRAWINFO, info.unsafe_ptr()) < 0:
                close_fd(fd)
                return False
            var bustype = UInt16(_read_u16_le(info, 0))
            var vid = _read_u16_le(info, 4)
            var pid = _read_u16_le(info, 6)
            var proto = classify_hid_protocol(vid, pid)
            var db_hit = db.lookup_vid_pid(vid, pid)
            if proto == HID_PROTO_GENERIC and not db_hit.valid:
                close_fd(fd)
                return False
            var name_buf = List[UInt8](length=128, fill=0)
            _ = external_call["ioctl", Int32](Int32(fd), HIDIOCGRAWNAME_128, name_buf.unsafe_ptr())
            var nb = List[UInt8]()
            for c in name_buf:
                if c == 0:
                    break
                nb.append(c)
            self.fd = fd
            self.writable = rw
            self.connected = True
            self.path = dev_path
            self.name = String(unsafe_from_utf8=nb)
            self.bustype = bustype
            self.vendor_id = vid
            self.product_id = pid
            self.protocol = proto
            self.is_bluetooth = bustype == UInt16(0x0005)
            self.pad_slot = max(0, min(MAX_PADS - 1, pad_slot))
            return True

    def feed_report(mut self, report: List[UInt8], mut pad: PadState, timestamp_ns: Int64 = 0) -> Bool:
        """Dispatches one raw HID input report into `pad` according to `self.protocol`."""
        var ok = False
        if self.protocol == HID_PROTO_DUALSENSE:
            ok = parse_dualsense_input_report(report, pad, timestamp_ns)
        elif self.protocol == HID_PROTO_SWITCH_PRO:
            ok = parse_switch_pro_input_report(report, pad, timestamp_ns)
        if ok:
            self.reports_received += 1
        return ok

    def poll(mut self, mut input: InputState) -> Int:
        if self.fd < 0 or not self.connected or self.pad_slot < 0 or self.pad_slot >= len(input.pads):
            return 0
        if self.vendor_id != UInt16(0):
            input.pads[self.pad_slot].vendor_id = self.vendor_id
            if self.vendor_id == UInt16(0x054C):
                input.pads[self.pad_slot].sony_layout = True
        comptime if not CompilationTarget.is_linux():
            return 0
        else:
            var buf = List[UInt8](length=128, fill=0)
            var count = 0
            for _ in range(16):
                var n = Int(external_call["read", Int64](Int32(self.fd), buf.unsafe_ptr(), Int64(128)))
                if n <= 0:
                    if n < 0:
                        var err = last_errno()
                        if err == _ENODEV_ERR:
                            self.close()
                    break
                var rep = List[UInt8](capacity=n)
                for i in range(n):
                    rep.append(buf[i])
                if self.feed_report(rep, input.pads[self.pad_slot]):
                    count += 1
            return count

    def apply_adaptive_triggers(
        mut self,
        left_force: Float32,
        right_force: Float32,
        weak_rumble: Float32 = 0.0,
        strong_rumble: Float32 = 0.0,
    ) -> Bool:
        """Writes DualSense adaptive trigger resistance + rumble report to `/dev/hidrawN` when changed."""
        if self.protocol != HID_PROTO_DUALSENSE:
            return False
        var pkt = pack_dualsense_adaptive_triggers_report(
            left_force, right_force, weak_rumble, strong_rumble, self.is_bluetooth
        )
        self.last_sent_tl = left_force
        self.last_sent_tr = right_force
        self.last_sent_weak = weak_rumble
        self.last_sent_strong = strong_rumble
        if self.fd < 0 or not self.writable:
            return False
        comptime if not CompilationTarget.is_linux():
            return False
        else:
            var written = Int(external_call["write", Int64](Int32(self.fd), pkt.unsafe_ptr(), Int64(len(pkt))))
            if written == len(pkt):
                self.reports_sent += 1
                return True
            return False


def pair_slot_for_device(
    bustype: UInt16,
    vendor_id: UInt16,
    product_id: UInt16,
    hub: EvdevHub,
    used_slots: List[Bool],
) -> Int:
    """Finds the best matching connected `EvdevHub` gamepad slot for a `/dev/hidraw*` device
    by exact `(bustype, vendor_id, product_id)` match first, then `(vendor_id, product_id)`."""
    var n = min(len(hub.pads), len(used_slots))
    for slot in range(n):
        if used_slots[slot] or not hub.pads[slot].connected:
            continue
        if (
            hub.pads[slot].bustype == bustype
            and hub.pads[slot].vendor_id == vendor_id
            and hub.pads[slot].product_id == product_id
        ):
            return slot
    for slot in range(n):
        if used_slots[slot] or not hub.pads[slot].connected:
            continue
        if hub.pads[slot].vendor_id == vendor_id and hub.pads[slot].product_id == product_id:
            return slot
    return -1


def evdev_device_signature(hub: EvdevHub) -> UInt64:
    """Computes a deterministic FNV-1a fingerprint of connected `EvdevHub` device count,
    slot IDs `(bustype, vendor_id, product_id)`, and `synced_gen` hotplug generations."""
    var h = UInt64(0xCBF29CE484222325)
    var conn_count = UInt64(0)
    for slot in range(len(hub.pads)):
        ref p = hub.pads[slot]
        if p.connected:
            conn_count += 1
        var word = (
            (UInt64(1) if p.connected else UInt64(0))
            | (UInt64(p.bustype) << UInt64(1))
            | (UInt64(p.vendor_id) << UInt64(17))
            | (UInt64(p.product_id) << UInt64(33))
        )
        h = (h ^ word) * UInt64(0x100000001B3)
        if slot < len(hub.synced_gen):
            h = (h ^ hub.synced_gen[slot]) * UInt64(0x100000001B3)
    h = (h ^ (conn_count | (UInt64(len(hub.companion_nodes)) << UInt64(16)))) * UInt64(0x100000001B3)
    return h


struct HidrawHub(Movable):
    """Manages `/dev/hidraw*` IMU, touchpad, and adaptive-trigger feedback paired with `InputState`."""
    var db: GameControllerDb
    var devices: List[HidrawDevice]
    var scanned_once: Bool
    var last_evdev_signature: UInt64
    var rescan_interval_ticks: Int
    var ticks_since_scan: Int
    var scan_count: Int
    var pair_count: Int
    var flush_count: Int

    def __init__(out self, rescan_interval_ticks: Int = 120):
        self.db = GameControllerDb()
        self.devices = List[HidrawDevice]()
        self.scanned_once = False
        self.last_evdev_signature = 0
        self.rescan_interval_ticks = max(1, rescan_interval_ticks)
        self.ticks_since_scan = 0
        self.scan_count = 0
        self.pair_count = 0
        self.flush_count = 0

    def __moveinit__(out self, deinit existing: Self):
        self.db = existing.db^
        self.devices = existing.devices^
        self.scanned_once = existing.scanned_once
        self.last_evdev_signature = existing.last_evdev_signature
        self.rescan_interval_ticks = existing.rescan_interval_ticks
        self.ticks_since_scan = existing.ticks_since_scan
        self.scan_count = existing.scan_count
        self.pair_count = existing.pair_count
        self.flush_count = existing.flush_count

    def prune_disconnected(mut self) -> Int:
        """Removes closed/disconnected `HidrawDevice` entries so hotplugged slots stay clean."""
        var kept = List[HidrawDevice](capacity=len(self.devices))
        var removed = 0
        for i in range(len(self.devices)):
            if self.devices[i].connected:
                var dev = HidrawDevice()
                swap(dev, self.devices[i])
                kept.append(dev^)
            else:
                removed += 1
        self.devices = kept^
        return removed

    def pair_with_evdev_hub(mut self, hub: EvdevHub) -> Int:
        """Pairs connected `/dev/hidraw*` devices to live `EvdevHub` gamepad slots by
        `(bustype, vendor_id, product_id)` so IMU, touchpad, and adaptive-trigger I/O align
        with the exact evdev slot. Returns number of paired devices."""
        var used_slots = List[Bool](length=MAX_PADS, fill=False)
        var paired = 0
        for i in range(len(self.devices)):
            if not self.devices[i].connected:
                continue
            var slot = pair_slot_for_device(
                self.devices[i].bustype,
                self.devices[i].vendor_id,
                self.devices[i].product_id,
                hub,
                used_slots,
            )
            if slot >= 0 and slot < MAX_PADS:
                self.devices[i].pad_slot = slot
                used_slots[slot] = True
                paired += 1
        self.pair_count += 1
        return paired

    def scan_devices(mut self) -> Int:
        self.scanned_once = True
        self.ticks_since_scan = 0
        self.scan_count += 1
        comptime if not CompilationTarget.is_linux():
            return 0
        else:
            var entries = list_directory("/dev")
            var opened = 0
            for name in entries:
                if not name.startswith("hidraw"):
                    continue
                var full = "/dev/" + name
                var already = False
                for i in range(len(self.devices)):
                    if self.devices[i].connected and self.devices[i].path == full:
                        already = True
                        break
                if already:
                    continue
                var dev = HidrawDevice()
                var slot = min(MAX_PADS - 1, len(self.devices))
                if dev.open_device(full, self.db, slot):
                    self.devices.append(dev^)
                    opened += 1
            return opened

    def sync_hotplug_and_pair(mut self, hub: EvdevHub) -> Int:
        """Periodically rescans `/dev/hidraw*` and rescans immediately when `EvdevHub` device count
        or hotplug generation changes, then pairs devices to evdev slots BEFORE any rumble/LED flush."""
        var sig = evdev_device_signature(hub)
        var changed = (not self.scanned_once) or (sig != self.last_evdev_signature)
        self.ticks_since_scan += 1
        var periodic_due = self.ticks_since_scan >= self.rescan_interval_ticks
        if changed or periodic_due:
            _ = self.prune_disconnected()
            _ = self.scan_devices()
            self.last_evdev_signature = sig
        return self.pair_with_evdev_hub(hub)

    def sync_hotplug_standalone(mut self) -> Int:
        """Periodic hotplug rescan when running without an `EvdevHubResource`."""
        self.ticks_since_scan += 1
        if (not self.scanned_once) or (self.ticks_since_scan >= self.rescan_interval_ticks):
            _ = self.prune_disconnected()
            return self.scan_devices()
        return 0

    def poll_inputs(mut self, mut input: InputState) -> Int:
        """Polls connected `hidraw` devices for IMU/touchpad reports and syncs vendor metadata."""
        if not self.scanned_once:
            _ = self.scan_devices()
        var total = 0
        for i in range(len(self.devices)):
            if not self.devices[i].connected:
                continue
            total += self.devices[i].poll(input)
            var slot = self.devices[i].pad_slot
            if slot >= 0 and slot < MAX_PADS:
                if self.devices[i].vendor_id != UInt16(0):
                    input.pads[slot].vendor_id = self.devices[i].vendor_id
                    if self.devices[i].vendor_id == UInt16(0x054C):
                        input.pads[slot].sony_layout = True
        return total

    def flush_haptics(mut self, mut input: InputState) -> Int:
        """Flushes DualSense adaptive-trigger resistance and rumble/LED output reports AFTER pairing
        and `InputState.tick_haptics` have updated `HapticBus`."""
        var flushed = 0
        for i in range(len(self.devices)):
            if not self.devices[i].connected:
                continue
            var slot = self.devices[i].pad_slot
            if slot < 0 or slot >= MAX_PADS:
                continue
            var tl = max(input.haptic_bus.slot_trigger_l[slot], input.pads[slot].trigger_l_force)
            var tr = max(input.haptic_bus.slot_trigger_r[slot], input.pads[slot].trigger_r_force)
            var wk = input.haptic_bus.slot_weak[slot]
            var st = input.haptic_bus.slot_strong[slot]
            if (
                tl != self.devices[i].last_sent_tl
                or tr != self.devices[i].last_sent_tr
                or wk != self.devices[i].last_sent_weak
                or st != self.devices[i].last_sent_strong
            ):
                _ = self.devices[i].apply_adaptive_triggers(tl, tr, wk, st)
                flushed += 1
        self.flush_count += 1
        return flushed

    def poll_and_apply_haptics(mut self, mut input: InputState) -> Int:
        """Polls all connected `hidraw` devices for IMU/touchpad reports and dispatches
        `HapticBus.slot_trigger_l`/`slot_trigger_r` adaptive trigger feedback."""
        var total = self.poll_inputs(input)
        _ = self.flush_haptics(input)
        return total

    def close(mut self):
        for i in range(len(self.devices)):
            self.devices[i].close()
        self.devices.clear()
        self.scanned_once = False
        self.last_evdev_signature = 0
        self.ticks_since_scan = 0


struct HidrawHubResource(Resource, Movable):
    """RAII ECS `Resource` wrapping `HidrawHub` for live DualSense/Switch Pro IMU, touchpad,
    and adaptive-trigger I/O paired with `EvdevHubResource`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.input.HidrawHubResource")
    var hub: HidrawHub
    var enabled: Bool

    def __init__(out self, enabled: Bool = False):
        self.hub = HidrawHub()
        self.enabled = enabled

    def __deinit__(deinit self):
        self.hub.close()
