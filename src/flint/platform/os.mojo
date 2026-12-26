"""Cross-platform native operating-system services and target ABI layouts for Flint Engine.

Only system calls and the C ABI exported by the host C runtime are touched here.
No third-party compatibility library is linked into the game.
"""
from std.ffi import external_call, _Global
from std.math import isfinite
from std.sys import inlined_assembly
from std.sys.defines import is_defined
from std.sys.info import CompilationTarget
from std.time import monotonic
from flint.platform.dynlib import dl_close, dl_open, dl_sym

comptime _IS_WINDOWS: Bool = (not CompilationTarget.is_linux()) and (not CompilationTarget.is_macos())

# Cached Win32 DLL proc slots (loaded once per process via `_WIN32_OS_PROCS_GLOBAL`, zero per-call dl_open/dl_close).
comptime _W32_SLOT_COUNT: Int = 56
comptime _W32_K32: Int = 0
comptime _W32_SYNCH: Int = 1
comptime _W32_GET_PID: Int = 2
comptime _W32_SWITCH_THREAD: Int = 3
comptime _W32_GET_TID: Int = 4
comptime _W32_SET_CTRL_HANDLER: Int = 5
comptime _W32_CREATE_FILE_W: Int = 6
comptime _W32_READ_FILE: Int = 7
comptime _W32_WRITE_FILE: Int = 8
comptime _W32_SET_FILE_PTR_EX: Int = 9
comptime _W32_CLOSE_HANDLE: Int = 10
comptime _W32_CREATE_DIR_W: Int = 11
comptime _W32_MOVE_FILE_EX_W: Int = 12
comptime _W32_DELETE_FILE_W: Int = 13
comptime _W32_FLUSH_FILE_BUFFERS: Int = 14
comptime _W32_GET_FILE_ATTR_W: Int = 15
comptime _W32_GET_FILE_ATTR_A: Int = 16
comptime _W32_GET_FILE_ATTR_EX_W: Int = 17
comptime _W32_GET_FULL_PATH_W: Int = 18
comptime _W32_GET_FILE_SIZE_EX: Int = 19
comptime _W32_FIND_FIRST_W: Int = 20
comptime _W32_FIND_NEXT_W: Int = 21
comptime _W32_FIND_CLOSE: Int = 22
comptime _W32_GET_LAST_ERROR: Int = 23
comptime _W32_SLEEP: Int = 24
comptime _W32_CREATE_THREAD: Int = 25
comptime _W32_WAIT_SINGLE: Int = 26
comptime _W32_VIRTUAL_ALLOC: Int = 27
comptime _W32_VIRTUAL_FREE: Int = 28
comptime _W32_WAIT_ON_ADDR: Int = 29
comptime _W32_WAKE_ADDR_SINGLE: Int = 30
comptime _W32_WAKE_ADDR_ALL: Int = 31
comptime _W32_TLS_ALLOC: Int = 32
comptime _W32_TLS_FREE: Int = 33
comptime _W32_TLS_GET: Int = 34
comptime _W32_TLS_SET: Int = 35
comptime _W32_CREATE_FILE_MAP_W: Int = 36
comptime _W32_MAP_VIEW_OF_FILE: Int = 37
comptime _W32_UNMAP_VIEW_OF_FILE: Int = 38
comptime _W32_CREATE_PROCESS_W: Int = 39
comptime _W32_CREATE_PIPE: Int = 40
comptime _W32_SET_HANDLE_INFO: Int = 41
comptime _W32_GET_EXIT_CODE_PROCESS: Int = 42
comptime _W32_TERMINATE_PROCESS: Int = 43
comptime _W32_PEEK_NAMED_PIPE: Int = 44
comptime _W32_CREATE_JOB_OBJECT_W: Int = 45
comptime _W32_SET_INFO_JOB_OBJECT: Int = 46
comptime _W32_ASSIGN_PROCESS_TO_JOB: Int = 47
comptime _W32_TERMINATE_JOB_OBJECT: Int = 48
comptime _W32_RESUME_THREAD: Int = 49
comptime _W32_GET_FINAL_PATH_W: Int = 50
comptime _W32_GET_MODULE_FILENAME_W: Int = 51


def _init_win32_os_procs() -> Int:
    var tbl = external_call["calloc", Int](Int(_W32_SLOT_COUNT), Int(8))
    if tbl == 0:
        return 0
    comptime if _IS_WINDOWS:
        var p = Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=tbl)
        var k32 = dl_open("kernel32.dll")
        p[unsafe_offset=_W32_K32] = k32
        if k32 != 0:
            p[unsafe_offset=_W32_GET_PID] = dl_sym(k32, "GetCurrentProcessId")
            p[unsafe_offset=_W32_SWITCH_THREAD] = dl_sym(k32, "SwitchToThread")
            p[unsafe_offset=_W32_GET_TID] = dl_sym(k32, "GetCurrentThreadId")
            p[unsafe_offset=_W32_SET_CTRL_HANDLER] = dl_sym(k32, "SetConsoleCtrlHandler")
            p[unsafe_offset=_W32_CREATE_FILE_W] = dl_sym(k32, "CreateFileW")
            p[unsafe_offset=_W32_READ_FILE] = dl_sym(k32, "ReadFile")
            p[unsafe_offset=_W32_WRITE_FILE] = dl_sym(k32, "WriteFile")
            p[unsafe_offset=_W32_SET_FILE_PTR_EX] = dl_sym(k32, "SetFilePointerEx")
            p[unsafe_offset=_W32_CLOSE_HANDLE] = dl_sym(k32, "CloseHandle")
            p[unsafe_offset=_W32_CREATE_DIR_W] = dl_sym(k32, "CreateDirectoryW")
            p[unsafe_offset=_W32_MOVE_FILE_EX_W] = dl_sym(k32, "MoveFileExW")
            p[unsafe_offset=_W32_DELETE_FILE_W] = dl_sym(k32, "DeleteFileW")
            p[unsafe_offset=_W32_FLUSH_FILE_BUFFERS] = dl_sym(k32, "FlushFileBuffers")
            p[unsafe_offset=_W32_GET_FILE_ATTR_W] = dl_sym(k32, "GetFileAttributesW")
            p[unsafe_offset=_W32_GET_FILE_ATTR_A] = dl_sym(k32, "GetFileAttributesA")
            p[unsafe_offset=_W32_GET_FILE_ATTR_EX_W] = dl_sym(k32, "GetFileAttributesExW")
            p[unsafe_offset=_W32_GET_FULL_PATH_W] = dl_sym(k32, "GetFullPathNameW")
            p[unsafe_offset=_W32_GET_FILE_SIZE_EX] = dl_sym(k32, "GetFileSizeEx")
            p[unsafe_offset=_W32_FIND_FIRST_W] = dl_sym(k32, "FindFirstFileW")
            p[unsafe_offset=_W32_FIND_NEXT_W] = dl_sym(k32, "FindNextFileW")
            p[unsafe_offset=_W32_FIND_CLOSE] = dl_sym(k32, "FindClose")
            p[unsafe_offset=_W32_GET_LAST_ERROR] = dl_sym(k32, "GetLastError")
            p[unsafe_offset=_W32_SLEEP] = dl_sym(k32, "Sleep")
            p[unsafe_offset=_W32_CREATE_THREAD] = dl_sym(k32, "CreateThread")
            p[unsafe_offset=_W32_WAIT_SINGLE] = dl_sym(k32, "WaitForSingleObject")
            p[unsafe_offset=_W32_VIRTUAL_ALLOC] = dl_sym(k32, "VirtualAlloc")
            p[unsafe_offset=_W32_VIRTUAL_FREE] = dl_sym(k32, "VirtualFree")
            p[unsafe_offset=_W32_TLS_ALLOC] = dl_sym(k32, "TlsAlloc")
            p[unsafe_offset=_W32_TLS_FREE] = dl_sym(k32, "TlsFree")
            p[unsafe_offset=_W32_TLS_GET] = dl_sym(k32, "TlsGetValue")
            p[unsafe_offset=_W32_TLS_SET] = dl_sym(k32, "TlsSetValue")
            p[unsafe_offset=_W32_CREATE_FILE_MAP_W] = dl_sym(k32, "CreateFileMappingW")
            p[unsafe_offset=_W32_MAP_VIEW_OF_FILE] = dl_sym(k32, "MapViewOfFile")
            p[unsafe_offset=_W32_UNMAP_VIEW_OF_FILE] = dl_sym(k32, "UnmapViewOfFile")
            p[unsafe_offset=_W32_CREATE_PROCESS_W] = dl_sym(k32, "CreateProcessW")
            p[unsafe_offset=_W32_CREATE_PIPE] = dl_sym(k32, "CreatePipe")
            p[unsafe_offset=_W32_SET_HANDLE_INFO] = dl_sym(k32, "SetHandleInformation")
            p[unsafe_offset=_W32_GET_EXIT_CODE_PROCESS] = dl_sym(k32, "GetExitCodeProcess")
            p[unsafe_offset=_W32_TERMINATE_PROCESS] = dl_sym(k32, "TerminateProcess")
            p[unsafe_offset=_W32_PEEK_NAMED_PIPE] = dl_sym(k32, "PeekNamedPipe")
            p[unsafe_offset=_W32_CREATE_JOB_OBJECT_W] = dl_sym(k32, "CreateJobObjectW")
            p[unsafe_offset=_W32_SET_INFO_JOB_OBJECT] = dl_sym(k32, "SetInformationJobObject")
            p[unsafe_offset=_W32_ASSIGN_PROCESS_TO_JOB] = dl_sym(k32, "AssignProcessToJobObject")
            p[unsafe_offset=_W32_TERMINATE_JOB_OBJECT] = dl_sym(k32, "TerminateJobObject")
            p[unsafe_offset=_W32_RESUME_THREAD] = dl_sym(k32, "ResumeThread")
            p[unsafe_offset=_W32_GET_FINAL_PATH_W] = dl_sym(k32, "GetFinalPathNameByHandleW")
            p[unsafe_offset=_W32_GET_MODULE_FILENAME_W] = dl_sym(k32, "GetModuleFileNameW")
        var synch = dl_open("API-MS-Win-Core-Synch-l1-2-0.dll")
        if synch == 0:
            synch = dl_open("kernelbase.dll")
        p[unsafe_offset=_W32_SYNCH] = synch
        if synch != 0:
            p[unsafe_offset=_W32_WAIT_ON_ADDR] = dl_sym(synch, "WaitOnAddress")
            p[unsafe_offset=_W32_WAKE_ADDR_SINGLE] = dl_sym(synch, "WakeByAddressSingle")
            p[unsafe_offset=_W32_WAKE_ADDR_ALL] = dl_sym(synch, "WakeByAddressAll")
    return tbl


comptime _WIN32_OS_PROCS_GLOBAL = _Global["FLINT_WIN32_OS_PROCS", _init_win32_os_procs]


@always_inline
def _win32_proc(slot: Int) -> Int:
    """Returns a process-cached Win32 DLL proc pointer without per-call `dl_open`/`dl_close`."""
    try:
        var tbl = _WIN32_OS_PROCS_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
        if tbl == 0:
            return 0
        return Pointer[Int, origin=ImmutAnyOrigin](unsafe_from_address=tbl)[unsafe_offset=slot]
    except:
        return 0

# Explicit target OS and architecture identifiers (desktop + mobile + web).
comptime TARGET_OS_LINUX: Int = 1
comptime TARGET_OS_WINDOWS: Int = 2
comptime TARGET_OS_MACOS: Int = 3
comptime TARGET_OS_ANDROID: Int = 4
comptime TARGET_OS_IOS: Int = 5

comptime TARGET_ARCH_X86_64: Int = 1
comptime TARGET_ARCH_AARCH64: Int = 2
comptime TARGET_ARCH_WASM32: Int = 3

# Thread-local errno symbol conventions across C runtimes.
comptime ERRNO_SYM_GLIBC: Int = 0    # __errno_location (Linux glibc/musl)
comptime ERRNO_SYM_BIONIC: Int = 1   # __errno (Android Bionic)
comptime ERRNO_SYM_DARWIN: Int = 2   # __error (macOS / iOS Darwin)
comptime ERRNO_SYM_WIN32: Int = 3    # _errno / GetLastError (Windows UCRT)

# Vulkan WSI surface structure types for mobile contracts.
comptime VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR: UInt32 = 1000008000
comptime VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT: UInt32 = 1000217000


@fieldwise_init
struct TargetOsAbiLayout(Copyable, ImplicitlyCopyable, Movable):
    """Per-(OS, Arch) C-runtime ABI layout constants replacing hardcoded Linux x86-64 assumptions."""
    var os_id: Int
    var arch_id: Int
    var stat_bytes: Int
    var stat_mode_offset: Int
    var stat_size_offset: Int
    var stat_mtime_sec_offset: Int
    var stat_mtime_nsec_offset: Int
    var dirent_name_offset: Int
    var o_directory_flag: Int32
    var o_cloexec_flag: Int32
    var errno_symbol_id: Int
    var supports_fork_exec: Bool
    var sandboxed_fs: Bool


def detect_bionic_runtime() -> Bool:
    """Detects an Android Bionic libc runtime (`ANDROID_ROOT` or `libc.so::__errno` + `libandroid.so`)."""
    comptime if is_defined["__ANDROID__"]() or is_defined["FLINT_TARGET_ANDROID"]():
        return True
    elif CompilationTarget.is_linux():
        if env_now("ANDROID_ROOT").byte_length() > 0 or env_now("ANDROID_DATA").byte_length() > 0:
            return True
        var lib_android = dl_open("libandroid.so")
        if lib_android != 0:
            _ = dl_close(lib_android)
            return True
        return False
    else:
        return False


def current_target_os() -> Int:
    """Returns the active target OS, detecting compile-time and runtime Android/Bionic and iOS targets."""
    comptime if is_defined["__ANDROID__"]() or is_defined["FLINT_TARGET_ANDROID"]():
        return TARGET_OS_ANDROID
    elif is_defined["TARGET_OS_IPHONE"]() or is_defined["FLINT_TARGET_IOS"]():
        return TARGET_OS_IOS
    else:
        var override = env_now("FLINT_TARGET_OS")
        if override == "android":
            return TARGET_OS_ANDROID
        if override == "ios":
            return TARGET_OS_IOS
        comptime if CompilationTarget.is_macos():
            if env_now("SIMULATOR_DEVICE_NAME").byte_length() > 0 or env_now("IPHONEOS_DEPLOYMENT_TARGET").byte_length() > 0:
                return TARGET_OS_IOS
            return TARGET_OS_MACOS
        elif CompilationTarget.is_linux():
            if detect_bionic_runtime():
                return TARGET_OS_ANDROID
            return TARGET_OS_LINUX
        else:
            return TARGET_OS_WINDOWS


def current_target_arch() -> Int:
    comptime if CompilationTarget.is_x86():
        return TARGET_ARCH_X86_64
    else:
        return TARGET_ARCH_AARCH64


def target_os_name(os_id: Int) -> String:
    if os_id == TARGET_OS_LINUX:
        return "linux"
    if os_id == TARGET_OS_WINDOWS:
        return "windows"
    if os_id == TARGET_OS_MACOS:
        return "macos"
    if os_id == TARGET_OS_ANDROID:
        return "android"
    if os_id == TARGET_OS_IOS:
        return "ios"
    return "unknown"


def target_arch_name(arch_id: Int) -> String:
    if arch_id == TARGET_ARCH_X86_64:
        return "x86_64"
    if arch_id == TARGET_ARCH_AARCH64:
        return "aarch64"
    if arch_id == TARGET_ARCH_WASM32:
        return "wasm32"
    return "unknown"


def target_os_abi_layout(os_id: Int, arch_id: Int) -> TargetOsAbiLayout:
    """Returns exact `struct stat`, `struct dirent`, `O_DIRECTORY`, `errno`, and sandbox flags for `(os_id, arch_id)`."""
    if os_id == TARGET_OS_LINUX:
        if arch_id == TARGET_ARCH_X86_64:
            return TargetOsAbiLayout(
                TARGET_OS_LINUX, TARGET_ARCH_X86_64,
                144, 24, 48, 88, 96, 19,
                Int32(0x10000), Int32(0x80000), ERRNO_SYM_GLIBC, True, False,
            )
        return TargetOsAbiLayout(
            TARGET_OS_LINUX, TARGET_ARCH_AARCH64,
            128, 16, 48, 88, 96, 19,
            Int32(0x4000), Int32(0x80000), ERRNO_SYM_GLIBC, True, False,
        )
    if os_id == TARGET_OS_ANDROID:
        # Android Bionic (64-bit LP64): struct stat matches Linux asm-generic/stat.h on aarch64 and x86_64.
        if arch_id == TARGET_ARCH_X86_64:
            return TargetOsAbiLayout(
                TARGET_OS_ANDROID, TARGET_ARCH_X86_64,
                144, 24, 48, 88, 96, 19,
                Int32(0x10000), Int32(0x80000), ERRNO_SYM_BIONIC, False, True,
            )
        return TargetOsAbiLayout(
            TARGET_OS_ANDROID, TARGET_ARCH_AARCH64,
            128, 16, 48, 88, 96, 19,
            Int32(0x4000), Int32(0x80000), ERRNO_SYM_BIONIC, False, True,
        )
    if os_id == TARGET_OS_MACOS or os_id == TARGET_OS_IOS:
        # Darwin 64-bit `struct stat` (stat64): st_mode at 4 (u16), st_mtimespec at 48/56, st_size at 96; dirent d_name at 21.
        var sandboxed = os_id == TARGET_OS_IOS
        return TargetOsAbiLayout(
            os_id, arch_id,
            144, 4, 96, 48, 56, 21,
            Int32(0x100000), Int32(0x1000000), ERRNO_SYM_DARWIN, not sandboxed, sandboxed,
        )
    # Windows UCRT / Win64
    return TargetOsAbiLayout(
        TARGET_OS_WINDOWS, arch_id,
        48, 6, 24, 32, 0, 0,
        Int32(0), Int32(0), ERRNO_SYM_WIN32, False, False,
    )


def current_os_abi_layout() -> TargetOsAbiLayout:
    return target_os_abi_layout(current_target_os(), current_target_arch())


def _os_put32(mut buf: List[UInt8], off: Int, val: UInt32):
    buf[off] = UInt8(val & 0xFF)
    buf[off + 1] = UInt8((val >> 8) & 0xFF)
    buf[off + 2] = UInt8((val >> 16) & 0xFF)
    buf[off + 3] = UInt8((val >> 24) & 0xFF)


def _os_put64(mut buf: List[UInt8], off: Int, val: UInt64):
    for i in range(8):
        buf[off + i] = UInt8((val >> UInt64(i * 8)) & 0xFF)


struct AndroidPlatformContract(Copyable, Movable):
    """Pure-Mojo Android Bionic/JNI/`ANativeActivity`/`AAssetManager`/`VK_KHR_android_surface` contract."""
    var api_level: Int
    var java_vm_ptr: UInt64
    var native_activity_ptr: UInt64
    var native_window_ptr: UInt64
    var asset_manager_ptr: UInt64
    var internal_data_path: String
    var external_data_path: String
    var obb_path: String
    var vulkan_surface_extension: String

    def __init__(out self):
        self.api_level = 33
        self.java_vm_ptr = 0
        self.native_activity_ptr = 0
        self.native_window_ptr = 0
        self.asset_manager_ptr = 0
        self.internal_data_path = "/data/user/0/com.flint.app/files"
        self.external_data_path = "/storage/emulated/0/Android/data/com.flint.app/files"
        self.obb_path = ""
        self.vulkan_surface_extension = "VK_KHR_android_surface"

    def validate_surface_ready(self) -> Bool:
        return self.native_window_ptr != 0 and self.api_level >= 24

    def pack_android_surface_create_info(self) -> List[UInt8]:
        """Packs 32-byte `VkAndroidSurfaceCreateInfoKHR` (sType=1000008000, pNext=0, flags=0, window)."""
        var buf = List[UInt8](length=32, fill=0)
        _os_put32(buf, 0, VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR)
        _os_put64(buf, 8, 0)
        _os_put32(buf, 16, 0)
        _os_put64(buf, 24, self.native_window_ptr)
        return buf^


struct IosPlatformContract(Copyable, Movable):
    """Pure-Mojo iOS Darwin/UIKit/`CAMetalLayer`/MoltenVK (`VK_EXT_metal_surface`) platform contract."""
    var ios_major_version: Int
    var ui_window_ptr: UInt64
    var ui_view_ptr: UInt64
    var ca_metal_layer_ptr: UInt64
    var backing_scale: Float32
    var bundle_assets_path: String
    var documents_save_path: String
    var caches_path: String
    var vulkan_surface_extension: String

    def __init__(out self):
        self.ios_major_version = 16
        self.ui_window_ptr = 0
        self.ui_view_ptr = 0
        self.ca_metal_layer_ptr = 0
        self.backing_scale = 3.0
        self.bundle_assets_path = "/var/containers/Bundle/Application/Flint.app/assets"
        self.documents_save_path = "/var/mobile/Containers/Data/Application/Documents"
        self.caches_path = "/var/mobile/Containers/Data/Application/Library/Caches"
        self.vulkan_surface_extension = "VK_EXT_metal_surface"

    def validate_surface_ready(self) -> Bool:
        return self.ca_metal_layer_ptr != 0 and self.ios_major_version >= 13

    def pack_metal_surface_create_info(self) -> List[UInt8]:
        """Packs 32-byte `VkMetalSurfaceCreateInfoEXT` (sType=1000217000, pNext=0, flags=0, pLayer)."""
        var buf = List[UInt8](length=32, fill=0)
        _os_put32(buf, 0, VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT)
        _os_put64(buf, 8, 0)
        _os_put32(buf, 16, 0)
        _os_put64(buf, 24, self.ca_metal_layer_ptr)
        return buf^


def sanitize_app_id(app_id: String) -> String:
    """Reduces an app/game identifier to `[A-Za-z0-9._-]` preventing path traversal."""
    var clean = List[UInt8]()
    for b in app_id.as_bytes():
        if (
            (b >= 48 and b <= 57)
            or (b >= 65 and b <= 90)
            or (b >= 97 and b <= 122)
            or b == 45
            or b == 95
            or (b == 46 and len(clean) > 0 and clean[len(clean) - 1] != 46)
        ):
            clean.append(b)
    return String(unsafe_from_utf8=clean) if len(clean) > 0 else String("default")


def sandboxed_save_directory(os_id: Int, app_id: String, sandbox_root: String = "") -> String:
    """Computes the platform-canonical sandboxed save path for desktop and mobile targets."""
    var clean_id = sanitize_app_id(app_id)
    if sandbox_root.byte_length() > 0:
        return sandbox_root + "/" + clean_id + "/saves"
    if os_id == TARGET_OS_ANDROID:
        return "/data/user/0/" + clean_id + "/files/saves"
    if os_id == TARGET_OS_IOS:
        return "Documents/" + clean_id + "/saves"
    if os_id == TARGET_OS_MACOS:
        var home = env_value("HOME")
        var base = home if home.byte_length() > 0 else String("/Users/Shared")
        return base + "/Library/Application Support/Flint/" + clean_id
    if os_id == TARGET_OS_WINDOWS:
        var appdata = env_value("APPDATA")
        var base = appdata if appdata.byte_length() > 0 else String("C:/Users/Public/AppData/Roaming")
        return base + "/Flint/" + clean_id
    return player_save_directory_for(clean_id)


def sandboxed_asset_directory(os_id: Int, app_id: String, bundle_root: String = "") -> String:
    """Computes the read-only packaged asset root for desktop and mobile targets."""
    var clean_id = sanitize_app_id(app_id)
    if bundle_root.byte_length() > 0:
        return bundle_root + "/assets"
    if os_id == TARGET_OS_ANDROID:
        return "asset://" + clean_id + "/assets"
    if os_id == TARGET_OS_IOS:
        return clean_id + ".app/assets"
    if os_id == TARGET_OS_MACOS:
        return clean_id + ".app/Contents/Resources/assets"
    if os_id == TARGET_OS_WINDOWS:
        return "./assets"
    return "./assets"


def get_time() -> Float64:
    return Float64(monotonic()) / 1000000000.0


def unix_time_sec() -> Int:
    """Wall-clock seconds since the Unix epoch (time(2)); for persisted timestamps such as frecency."""
    return Int(external_call["time", Int64](Int(0)))


def env_value(name: String) -> String:
    return env_now(name)


def env_now(name: String) -> String:
    """`env_value`, but as the environment is now (getenv(3)), changes made
    in this process with setenv included: for switches a test flips."""
    var owned = name
    var address = external_call["getenv", Int](owned.as_c_string_span())
    if address == 0:
        return ""
    var bytes = List[UInt8]()
    var at = address
    while True:
        var byte = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=at)[unsafe_offset=0]
        if byte == 0:
            break
        bytes.append(byte)
        at += 1
    return String(unsafe_from_utf8=bytes)


def env_flag(name: String) -> Bool:
    var text = env_value(name)
    return text.byte_length() > 0 and text != "0" and text != "false" and text != "FALSE"


def _utf16le_to_utf8(units: List[UInt16], start_idx: Int = 0, max_units: Int = -1) -> String:
    """Decodes null-terminated UTF-16LE code units (from Win32 `*W` APIs) starting at `start_idx` into UTF-8."""
    var total = len(units)
    if start_idx < 0 or start_idx >= total:
        return String()
    var limit = total if max_units < 0 else min(total, start_idx + max_units)
    var out = List[UInt8](capacity=max(1, limit - start_idx))
    var i = start_idx
    while i < limit:
        var u0 = UInt32(units[i])
        if u0 == 0:
            break
        var cp = u0
        if u0 >= 0xD800 and u0 <= 0xDBFF and i + 1 < limit:
            var u1 = UInt32(units[i + 1])
            if u1 >= 0xDC00 and u1 <= 0xDFFF:
                cp = 0x10000 + (((u0 - 0xD800) << 10) | (u1 - 0xDC00))
                i += 1
        if cp < 0x80:
            out.append(UInt8(cp))
        elif cp < 0x800:
            out.append(UInt8(0xC0 | (cp >> 6)))
            out.append(UInt8(0x80 | (cp & 0x3F)))
        elif cp < 0x10000:
            out.append(UInt8(0xE0 | (cp >> 12)))
            out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
            out.append(UInt8(0x80 | (cp & 0x3F)))
        else:
            out.append(UInt8(0xF0 | (cp >> 18)))
            out.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
            out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
            out.append(UInt8(0x80 | (cp & 0x3F)))
        i += 1
    return String(unsafe_from_utf8=out)


def _current_process_id() -> Int:
    comptime if _IS_WINDOWS:
        var fn_pid = _win32_proc(_W32_GET_PID)
        if fn_pid == 0:
            return 0
        comptime GetPidFn = def() thin abi("C") -> UInt32
        return Int(Pointer(to=fn_pid).unsafe_bitcast[GetPidFn]()[unsafe_offset=0]())
    else:
        return Int(external_call["getpid", Int32]())


def os_yield_thread():
    """Yields the current thread's time slice (Win32 `SwitchToThread` vs POSIX `sched_yield`)."""
    comptime if _IS_WINDOWS:
        var fn_sw = _win32_proc(_W32_SWITCH_THREAD)
        if fn_sw != 0:
            comptime SwitchFn = def() thin abi("C") -> Int32
            _ = Pointer(to=fn_sw).unsafe_bitcast[SwitchFn]()[unsafe_offset=0]()
    else:
        _ = external_call["sched_yield", Int32]()


def os_current_thread_id() -> UInt64:
    """Returns a stable OS thread identifier (Win32 `GetCurrentThreadId` vs Darwin/Linux thread ID)."""
    comptime if _IS_WINDOWS:
        var fn_tid = _win32_proc(_W32_GET_TID)
        if fn_tid == 0:
            return UInt64(0)
        comptime GetTidFn = def() thin abi("C") -> UInt32
        return UInt64(Pointer(to=fn_tid).unsafe_bitcast[GetTidFn]()[unsafe_offset=0]())
    elif CompilationTarget.is_macos():
        var tid = UInt64(0)
        _ = external_call["pthread_threadid_np", Int32](Int(0), Pointer(to=tid))
        return tid
    else:
        return UInt64(external_call["pthread_self", Int]())


@always_inline
def set_signal_action(signal: Int32, action: Int, previous: Int = 0) -> Int32:
    comptime if _IS_WINDOWS:
        _ = signal
        _ = action
        _ = previous
        return Int32(0)
    else:
        return external_call["sigaction", Int32](
            signal, Pointer[UInt8, MutAnyOrigin](unsafe_from_address=action),
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=previous),
        )


comptime QuitSignalHandler = def(Int32) abi("C") thin -> None
comptime _SA_RESTART: Int = 0x10000000
comptime _SA_RESETHAND: Int = 0x80000000
comptime _SIGACTION_WORDS: Int = 19  # glibc struct sigaction: 152 bytes; sa_flags at byte 136


def _quit_signal_handler(signal: Int32) abi("C"):
    """Does nothing, which is trivially async-signal-safe. The work is in its flags: SA_RESETHAND puts
    the signal back to SIG_DFL as it is delivered, and `quit_signal_received()` sees that change."""
    pass


def _win32_ctrl_handler(ctrl_type: UInt32) abi("C") -> Int32:
    _ = ctrl_type
    return Int32(0)


def _quit_signals() -> List[Int32]:
    var out = List[Int32](capacity=3)
    out.append(Int32(2))   # SIGINT
    out.append(Int32(15))  # SIGTERM
    out.append(Int32(1))   # SIGHUP (the terminal closed)
    return out^


def install_quit_signal_handlers() -> Bool:
    """SIGINT, SIGTERM and SIGHUP become a quit request instead of killing the process: poll
    `quit_signal_received()` once a frame and shut down normally (save, remove sockets, ...).
    On Windows registers a Win32 `SetConsoleCtrlHandler` callback instead of POSIX `sigaction`."""
    comptime if _IS_WINDOWS:
        var fn_ctrl = _win32_proc(_W32_SET_CTRL_HANDLER)
        if fn_ctrl == 0:
            return False
        comptime WinCtrlFn = def(UInt32) abi("C") thin -> Int32
        comptime SetCtrlFn = def(WinCtrlFn, Int32) thin abi("C") -> Int32
        return Pointer(to=fn_ctrl).unsafe_bitcast[SetCtrlFn]()[unsafe_offset=0](
            _win32_ctrl_handler, Int32(1)
        ) != Int32(0)
    else:
        var action = List[Int](length=_SIGACTION_WORDS, fill=0)
        Pointer[QuitSignalHandler, origin=MutAnyOrigin](unsafe_from_address=Int(action.unsafe_ptr()))[unsafe_offset=0] = _quit_signal_handler
        action[17] = _SA_RESTART | _SA_RESETHAND
        var ok = True
        var signals = _quit_signals()
        for sig in signals:
            if set_signal_action(sig, Int(action.unsafe_ptr()), 0) != 0:
                ok = False
        _ = action^
        return ok


def quit_signal_received() -> Int:
    """The quit signal (2, 15 or 1) delivered since `install_quit_signal_handlers()`, or 0. One
    `sigaction` query per signal; a handler someone else installed meanwhile is not a delivery."""
    comptime if _IS_WINDOWS:
        return 0
    else:
        var current = List[Int](length=_SIGACTION_WORDS, fill=0)
        var signals = _quit_signals()
        for sig in signals:
            current[0] = -1
            if set_signal_action(sig, 0, Int(current.unsafe_ptr())) == 0 and current[0] == 0:
                _ = current^
                return Int(sig)
        _ = current^
        return 0


# Numeric values consumed by open(2) differ between Darwin and Linux.
comptime _POSIX_O_CREAT: Int32 = 0x200 if CompilationTarget.is_macos() else 64
comptime _POSIX_O_TRUNC: Int32 = 0x400 if CompilationTarget.is_macos() else 512
comptime _POSIX_O_APPEND: Int32 = 8 if CompilationTarget.is_macos() else 1024
comptime _POSIX_O_EXCL: Int32 = 0x800 if CompilationTarget.is_macos() else 128
comptime _POSIX_AT_FDCWD: Int32 = -2 if CompilationTarget.is_macos() else -100


def open_path_fd(var path: String, flags: Int32, mode: Int32 = 0) -> Int:
    comptime if _IS_WINDOWS:
        var write_mode = (Int(flags) & (1 | 2 | 64 | 512)) != 0
        var h = os_win32_create_file_w(path, write_mode=write_mode)
        if h == UInt64(0):
            return -1
        var crt_flags = Int32(0x8000)  # _O_BINARY
        if not write_mode:
            crt_flags |= Int32(0)  # _O_RDONLY
        var fd = Int(external_call["_open_osfhandle", Int32](Int(h), crt_flags))
        if fd < 0:
            _ = os_win32_close_handle(h)
        return fd
    elif CompilationTarget.is_macos():
        # Apple arm64 passes the optional mode on the stack.
        return Int(external_call["open", Int32, num_fixed_args=2](path.as_c_string_span(), flags, mode))
    else:
        # openat(AT_FDCWD) also coexists with stdlib's variadic declaration of open.
        return Int(external_call["openat", Int32](Int32(-100), path.as_c_string_span(), flags, mode))


def open_read(path: String) -> Int:
    return open_path_fd(path, Int32(0))


def os_open_read(path: String) -> Int:
    """Cross-OS read-only file open (`CreateFileW` + `_open_osfhandle` on Windows, `openat` on POSIX)."""
    return open_read(path)


def os_pread(fd: Int, dst_ptr: Int, count: Int, offset: Int) -> Int:
    """Cross-OS positional read of up to `count` bytes from `fd` at byte `offset` into `dst_ptr`.
    Returns bytes read (`>= 0`), or `-1` on error."""
    if fd < 0 or dst_ptr == 0 or count < 0 or offset < 0:
        return -1
    if count == 0:
        return 0
    comptime if _IS_WINDOWS:
        var h_raw = external_call["_get_osfhandle", Int](Int32(fd))
        if h_raw == -1 or h_raw == 0:
            return -1
        var h = UInt64(h_raw)
        var fn_read = _win32_proc(_W32_READ_FILE)
        if fn_read == 0:
            return -1
        comptime ReadFileFn = def(UInt64, Int, UInt32, Int, Int) thin abi("C") -> Int32
        var done = 0
        while done < count:
            var chunk = min(count - done, 0x40000000)
            var got = UInt32(0)
            # Win64 OVERLAPPED (32 bytes): Offset @ +16, OffsetHigh @ +20, hEvent @ +24
            var ov = List[UInt8](length=32, fill=0)
            var cur_off = UInt64(offset + done)
            _os_put32(ov, 16, UInt32(cur_off & 0xFFFFFFFF))
            _os_put32(ov, 20, UInt32((cur_off >> 32) & 0xFFFFFFFF))
            var ok = Pointer(to=fn_read).unsafe_bitcast[ReadFileFn]()[unsafe_offset=0](
                h, dst_ptr + done, UInt32(chunk), Int(Pointer(to=got)), Int(ov.unsafe_ptr())
            ) != Int32(0)
            _ = ov^
            if not ok:
                return done if done > 0 else -1
            if got == UInt32(0):
                break
            done += Int(got)
        return done
    else:
        var done = 0
        while done < count:
            var got = Int(
                external_call["pread", Int64](
                    Int32(fd), dst_ptr + done, Int64(count - done), Int64(offset + done)
                )
            )
            if got < 0 and last_errno() == EINTR:
                continue
            if got < 0:
                return done if done > 0 else -1
            if got == 0:
                break
            done += got
        return done


def open_write(path: String) -> Int:
    return open_path_fd(path, Int32(1) | _POSIX_O_CREAT | _POSIX_O_TRUNC, 438)


def append_bytes(path: String, mut data: List[UInt8]) -> Bool:
    """Appends to a file, creating it if needed (O_WRONLY | O_CREAT | O_APPEND)."""
    comptime if _IS_WINDOWS:
        var fn_create = _win32_proc(_W32_CREATE_FILE_W)
        var fn_write = _win32_proc(_W32_WRITE_FILE)
        var fn_seek = _win32_proc(_W32_SET_FILE_PTR_EX)
        var fn_close = _win32_proc(_W32_CLOSE_HANDLE)
        var ok = False
        if fn_create != 0 and fn_write != 0 and fn_close != 0:
            var wpath = _utf8_to_utf16le_z(path)
            comptime CreateFileWFn = def(Int, UInt32, UInt32, Int, UInt32, UInt32, UInt64) thin abi("C") -> UInt64
            # OPEN_ALWAYS = 4
            var h = Pointer(to=fn_create).unsafe_bitcast[CreateFileWFn]()[unsafe_offset=0](
                Int(wpath.unsafe_ptr()), _WIN32_GENERIC_WRITE, _WIN32_FILE_SHARE_READ, 0, UInt32(4), _WIN32_FILE_ATTRIBUTE_NORMAL, UInt64(0)
            )
            _ = wpath^
            if h != UInt64(0) and h != _WIN32_INVALID_HANDLE_VALUE:
                if fn_seek != 0:
                    var new_pos = Int64(0)
                    comptime SeekFn = def(UInt64, Int64, Int, UInt32) thin abi("C") -> Int32
                    _ = Pointer(to=fn_seek).unsafe_bitcast[SeekFn]()[unsafe_offset=0](h, Int64(0), Int(Pointer(to=new_pos)), UInt32(2))
                ok = True
                var offset = 0
                comptime WriteFileFn = def(UInt64, Int, UInt32, Int, Int) thin abi("C") -> Int32
                while offset < len(data):
                    var written = UInt32(0)
                    var chunk = UInt32(min(len(data) - offset, 0x3FFFFFFF))
                    var wrc = Pointer(to=fn_write).unsafe_bitcast[WriteFileFn]()[unsafe_offset=0](
                        h, Int(data.unsafe_ptr().unsafe_offset(offset)), chunk, Int(Pointer(to=written)), 0
                    )
                    if wrc == Int32(0) or written == UInt32(0):
                        ok = False
                        break
                    offset += Int(written)
                comptime CloseFn = def(UInt64) thin abi("C") -> Int32
                _ = Pointer(to=fn_close).unsafe_bitcast[CloseFn]()[unsafe_offset=0](h)
        return ok
    else:
        var fd = open_path_fd(path, Int32(1) | _POSIX_O_CREAT | _POSIX_O_APPEND, 438)
        if fd < 0:
            return False
        var offset = 0
        while offset < len(data):
            var count = Int(external_call["write", Int64](Int32(fd), data.unsafe_ptr().unsafe_offset(offset), Int64(len(data) - offset)))
            if count <= 0:
                close_fd(fd)
                return False
            offset += count
        close_fd(fd)
        return True


def make_dirs(path: String) -> Bool:
    if path.byte_length() == 0:
        return False
    comptime if _IS_WINDOWS:
        var fn_mkdir = _win32_proc(_W32_CREATE_DIR_W)
        var fn_err = _win32_proc(_W32_GET_LAST_ERROR)
        if fn_mkdir == 0:
            return False
        comptime CreateDirWFn = def(Int, Int) thin abi("C") -> Int32
        comptime GetErrFn = def() thin abi("C") -> UInt32
        var ok = True
        for end in range(1, path.byte_length() + 1):
            if end < path.byte_length() and path.as_bytes()[end] != 47 and path.as_bytes()[end] != 92:
                continue
            var prefix = List[UInt8]()
            for index in range(end):
                prefix.append(path.as_bytes()[index])
            var owned = String(unsafe_from_utf8=prefix)
            if owned == "/" or owned == "\\" or (owned.byte_length() == 2 and owned.as_bytes()[1] == 58):
                continue
            var wpath = _utf8_to_utf16le_z(owned)
            var rc = Pointer(to=fn_mkdir).unsafe_bitcast[CreateDirWFn]()[unsafe_offset=0](Int(wpath.unsafe_ptr()), 0)
            _ = wpath^
            if rc == Int32(0):
                var err = Pointer(to=fn_err).unsafe_bitcast[GetErrFn]()[unsafe_offset=0]() if fn_err != 0 else UInt32(0)
                if err != UInt32(183):  # ERROR_ALREADY_EXISTS
                    ok = False
                    break
        return ok
    else:
        for end in range(1, path.byte_length() + 1):
            if end < path.byte_length() and path.as_bytes()[end] != 47:
                continue
            var prefix = List[UInt8]()
            for index in range(end):
                prefix.append(path.as_bytes()[index])
            var owned = String(unsafe_from_utf8=prefix)
            if owned == "/":
                continue
            var result = external_call["mkdirat", Int32](_POSIX_AT_FDCWD, owned.as_c_string_span(), Int32(511))
            if result != 0:
                if Int(last_errno()) != 17:  # EEXIST
                    return False
        return True


def rename_file(source: String, destination: String) -> Bool:
    comptime if _IS_WINDOWS:
        var fn_move = _win32_proc(_W32_MOVE_FILE_EX_W)
        if fn_move == 0:
            return False
        var wsrc = _utf8_to_utf16le_z(source)
        var wdst = _utf8_to_utf16le_z(destination)
        comptime MoveFileExWFn = def(Int, Int, UInt32) thin abi("C") -> Int32
        # MOVEFILE_REPLACE_EXISTING (0x1) | MOVEFILE_WRITE_THROUGH (0x8)
        var ok = Pointer(to=fn_move).unsafe_bitcast[MoveFileExWFn]()[unsafe_offset=0](
            Int(wsrc.unsafe_ptr()), Int(wdst.unsafe_ptr()), UInt32(0x9)
        ) != Int32(0)
        _ = wsrc^
        _ = wdst^
        return ok
    else:
        var old_path = source
        var new_path = destination
        return external_call["rename", Int32](old_path.as_c_string_span(), new_path.as_c_string_span()) == 0


comptime DURABLE_OK: Int = 0
comptime FAULT_NONE: Int = 0        # write_file_durable fault injection, for tests
comptime FAULT_SHORT_WRITE: Int = 1 # the temporary file is cut off and left behind, as a crash mid-write
comptime FAULT_BEFORE_RENAME: Int = 2  # written and synced, then "the power fails" before the rename


def remove_file(path: String) -> Bool:
    comptime if _IS_WINDOWS:
        var fn_del = _win32_proc(_W32_DELETE_FILE_W)
        if fn_del == 0:
            return False
        var wpath = _utf8_to_utf16le_z(path)
        comptime DeleteFileWFn = def(Int) thin abi("C") -> Int32
        var ok = Pointer(to=fn_del).unsafe_bitcast[DeleteFileWFn]()[unsafe_offset=0](Int(wpath.unsafe_ptr())) != Int32(0)
        _ = wpath^
        return ok
    else:
        var owned = path
        return external_call["unlink", Int32](owned.as_c_string_span()) == 0


def fsync_path(path: String, directory: Bool) -> Bool:
    """fsync(2) on a file or (O_DIRECTORY) a directory, so its entries are on disk."""
    comptime if _IS_WINDOWS:
        if directory:
            return True  # NTFS MoveFileExW(MOVEFILE_WRITE_THROUGH) commits directory metadata atomically
        var h = os_win32_create_file_w(path, write_mode=False)
        if h == UInt64(0):
            return False
        var fn_flush = _win32_proc(_W32_FLUSH_FILE_BUFFERS)
        var ok = False
        if fn_flush != 0:
            comptime FlushFn = def(UInt64) thin abi("C") -> Int32
            ok = Pointer(to=fn_flush).unsafe_bitcast[FlushFn]()[unsafe_offset=0](h) != Int32(0)
        _ = os_win32_close_handle(h)
        return ok
    else:
        var abi = current_os_abi_layout()
        var flags = abi.o_directory_flag if directory else Int32(0)  # O_RDONLY | O_DIRECTORY
        var fd = open_path_fd(path, flags)
        if fd < 0:
            return False
        var ok = external_call["fsync", Int32](Int32(fd)) == 0
        close_fd(fd)
        return ok


def parent_directory(path: String) -> String:
    var bytes = path.as_bytes()
    var cut = -1
    for index in range(len(bytes)):
        if bytes[index] == 47 or bytes[index] == 92:
            cut = index
    if cut < 0:
        return "."
    if cut == 0:
        return "/"
    return String(path[byte=0:cut])


def executable_path() -> String:
    """Returns the absolute filesystem path to the currently running executable, or `""` on failure.

    Uses `_NSGetExecutablePath` on macOS, `GetModuleFileNameW` on Windows, and
    `readlink("/proc/self/exe")` on Linux (#108).
    """
    comptime if CompilationTarget.is_macos():
        var buf = List[UInt8](length=4096, fill=0)
        var sz = UInt32(len(buf))
        var rc = external_call["_NSGetExecutablePath", Int32](buf.unsafe_ptr(), Pointer(to=sz))
        if rc != 0 and Int(sz) > len(buf) and Int(sz) <= 65536:
            buf = List[UInt8](length=Int(sz) + 1, fill=0)
            sz = UInt32(len(buf))
            rc = external_call["_NSGetExecutablePath", Int32](buf.unsafe_ptr(), Pointer(to=sz))
        if rc != 0:
            return String("")
        var out = List[UInt8]()
        for i in range(len(buf)):
            if buf[i] == 0:
                break
            out.append(buf[i])
        return String(unsafe_from_utf8=out)
    elif CompilationTarget.is_linux():
        var cap = 4096
        while cap <= 32768:
            var buf = List[UInt8](length=cap, fill=0)
            var link = String("/proc/self/exe")
            var n = Int(external_call["readlink", Int64](link.as_c_string_span(), buf.unsafe_ptr(), Int64(cap)))
            if n <= 0:
                return String("")
            if n < cap:
                var out = List[UInt8](capacity=n)
                for i in range(n):
                    out.append(buf[i])
                return String(unsafe_from_utf8=out)
            cap *= 2
        return String("")
    else:
        var fn_mod = _win32_proc(_W32_GET_MODULE_FILENAME_W)
        if fn_mod == 0:
            return String("")
        comptime GetModFn = def(UInt64, Int, UInt32) thin abi("C") -> UInt32
        var cap = 4096
        while cap <= 32768:
            var wbuf = List[UInt16](length=cap, fill=UInt16(0))
            var got = Int(
                Pointer(to=fn_mod).unsafe_bitcast[GetModFn]()[unsafe_offset=0](
                    UInt64(0), Int(wbuf.unsafe_ptr()), UInt32(cap)
                )
            )
            if got <= 0:
                return String("")
            if got < cap:
                return _utf16le_to_utf8(wbuf, 0, got)
            cap *= 2
        return String("")


def executable_dir() -> String:
    """Returns the directory containing the currently running executable, or `""` on failure (#108)."""
    var exe = executable_path()
    if exe.byte_length() == 0:
        return String("")
    var dir = parent_directory(exe)
    if dir == ".":
        return String("")
    return dir


def file_mode(path: String) -> Int:
    """Permission bits (`st_mode & 0o7777`) of `path` from stat(2), following symlinks,
    or -1 when it is missing."""
    comptime if _IS_WINDOWS:
        var fn_attr = _win32_proc(_W32_GET_FILE_ATTR_W)
        if fn_attr == 0:
            return -1
        var wpath = _utf8_to_utf16le_z(path)
        comptime GetAttrWFn = def(Int) thin abi("C") -> UInt32
        var attrs = Pointer(to=fn_attr).unsafe_bitcast[GetAttrWFn]()[unsafe_offset=0](Int(wpath.unsafe_ptr()))
        _ = wpath^
        if attrs == UInt32(0xFFFFFFFF):
            return -1
        # FILE_ATTRIBUTE_READONLY = 0x1
        return 0o444 if (attrs & UInt32(0x1)) != 0 else 0o644
    else:
        var abi = current_os_abi_layout()
        var owned = path
        var buf = List[UInt8](length=256, fill=0)
        if external_call["stat", Int32](owned.as_c_string_span(), buf.unsafe_ptr()) != 0:
            return -1
        var mode: UInt32
        comptime if CompilationTarget.is_macos():
            mode = UInt32(
                Pointer[UInt16, ImmutAnyOrigin](
                    unsafe_from_address=Int(buf.unsafe_ptr()) + abi.stat_mode_offset
                )[unsafe_offset=0]
            )
        else:
            mode = Pointer[UInt32, ImmutAnyOrigin](
                unsafe_from_address=Int(buf.unsafe_ptr()) + abi.stat_mode_offset
            )[unsafe_offset=0]
        _ = len(buf)
        return Int(mode & 0o7777)


def write_synced(
    path: String, mut data: List[UInt8], fault: Int = FAULT_NONE, sync: Bool = True, mode: Int = -1
) -> Bool:
    """Writes a whole file and fsyncs it: its bytes are on disk on return.
    `fault` stops part way, for tests (FAULT_*); `sync` False skips the fsync
    (scratch files nobody needs after a power cut: a replay's saves). `mode` >= 0
    fchmods the file to those permission bits before the fsync (best effort: a file we
    do not own keeps the creation mode); otherwise a new file gets 0666 & ~umask."""
    comptime if _IS_WINDOWS:
        _ = mode
        var h = os_win32_create_file_w(path, write_mode=True)
        if h == UInt64(0):
            return False
        var fn_write = _win32_proc(_W32_WRITE_FILE)
        var fn_flush = _win32_proc(_W32_FLUSH_FILE_BUFFERS)
        var end = len(data) // 2 if fault == FAULT_SHORT_WRITE else len(data)
        var ok = fn_write != 0
        var offset = 0
        if ok:
            comptime WriteFileFn = def(UInt64, Int, UInt32, Int, Int) thin abi("C") -> Int32
            while offset < end:
                var written = UInt32(0)
                var chunk = UInt32(min(end - offset, 0x3FFFFFFF))
                var wrc = Pointer(to=fn_write).unsafe_bitcast[WriteFileFn]()[unsafe_offset=0](
                    h, Int(data.unsafe_ptr().unsafe_offset(offset)), chunk, Int(Pointer(to=written)), 0
                )
                if wrc == Int32(0) or written == UInt32(0):
                    ok = False
                    break
                offset += Int(written)
        if fault == FAULT_SHORT_WRITE:
            _ = os_win32_close_handle(h)
            return False
        if ok and sync and fn_flush != 0:
            comptime FlushFn = def(UInt64) thin abi("C") -> Int32
            ok = Pointer(to=fn_flush).unsafe_bitcast[FlushFn]()[unsafe_offset=0](h) != Int32(0)
        var closed = os_win32_close_handle(h)
        var final_ok = ok and closed and fault != FAULT_BEFORE_RENAME
        if not final_ok and fault == FAULT_NONE:
            _ = remove_file(path)
        return final_ok
    else:
        var fd = open_write(path)
        if fd < 0:
            return False
        if mode >= 0:
            _ = external_call["fchmod", Int32](Int32(fd), UInt32(mode & 0o7777))
        var ok = _write_synced_fd(fd, data, fault, sync)
        if not ok and fault == FAULT_NONE:
            _ = remove_file(path)
        return ok


def _write_synced_fd(fd: Int, mut data: List[UInt8], fault: Int, sync: Bool) -> Bool:
    comptime if _IS_WINDOWS:
        _ = fd
        _ = data
        _ = fault
        _ = sync
        return False
    else:
        var end = len(data) // 2 if fault == FAULT_SHORT_WRITE else len(data)
        var offset = 0
        while offset < end:
            var count = Int(external_call["write", Int64](Int32(fd), data.unsafe_ptr().unsafe_offset(offset), Int64(end - offset)))
            if count < 0 and last_errno() == EINTR:
                continue
            if count <= 0:
                close_fd(fd)
                return False
            offset += count
        if fault == FAULT_SHORT_WRITE:
            close_fd(fd)  # left behind cut off, as a crash mid-write would
            return False
        var synced = not sync or external_call["fsync", Int32](Int32(fd)) == 0
        var closed = external_call["close", Int32](Int32(fd)) == 0
        return synced and closed and fault != FAULT_BEFORE_RENAME


def durable_rename(source: String, destination: String, sync: Bool = True) -> Bool:
    """rename(2), then fsync the directory: the rename is only durable once
    the directory is. Source and destination share a directory."""
    if not rename_file(source, destination):
        _ = remove_file(source)
        return False
    return not sync or fsync_path(parent_directory(destination), True)


def write_file_durable(
    path: String, mut data: List[UInt8], fault: Int = FAULT_NONE, sync: Bool = True
) -> Bool:
    """Replaces `path` with `data` so that after a crash or power loss at any
    moment the file is either the old one or the new one, never a mix: write a
    private O_EXCL staging file in the same directory and fsync it, rename it over
    `path`, fsync the directory (`sync` False skips the fsyncs for rebuildable caches).
    The replacement keeps the existing file's permission bits (an executable script
    stays executable); a new file gets the usual 0666 & ~umask (0644 under umask 022)."""
    var prefix = parent_directory(path) + "/.flint-write-" + String(_current_process_id()) + "-"
    comptime if _IS_WINDOWS:
        var stage = prefix + "0.tmp"
        if not write_synced(stage, data, fault, sync):
            if fault != FAULT_SHORT_WRITE:
                _ = remove_file(stage)
            return False
        return durable_rename(stage, path, sync)
    else:
        var existing_mode = file_mode(path)
        var exists = existing_mode >= 0
        var mode = Int32(existing_mode) if exists else Int32(0o666)
        var attempt = 0
        while True:
            var stage = prefix + String(attempt) + ".tmp"
            var fd = open_path_fd(stage, Int32(1) | _POSIX_O_CREAT | _POSIX_O_EXCL, mode)  # O_WRONLY | O_CREAT | O_EXCL
            if fd >= 0:
                # O_CREAT applies the umask; restore the exact bits of the file being replaced.
                if exists and external_call["fchmod", Int32](Int32(fd), UInt32(existing_mode)) != 0:
                    close_fd(fd)
                    _ = remove_file(stage)
                    return False
                if not _write_synced_fd(fd, data, fault, sync):
                    _ = remove_file(stage)
                    return False
                return durable_rename(stage, path, sync)
            if last_errno() != 17:  # EEXIST means another writer owns this staging file
                return False
            attempt += 1


def player_save_directory() -> String:
    """FLINT_SAVE_DIR, then $XDG_DATA_HOME/flint, then ~/.local/share/flint."""
    var chosen = env_value("FLINT_SAVE_DIR")
    if chosen.byte_length() > 0:
        return chosen
    var data_home = env_value("XDG_DATA_HOME")
    if data_home.byte_length() > 0:
        return data_home + "/flint"
    return env_value("HOME") + "/.local/share/flint"


def player_save_directory_for(game_id: String) -> String:
    """`player_save_directory()/<game_id>`: each game gets its own folder (games used to share one).
    The id is reduced to `[A-Za-z0-9._-]`; an empty or unusable id becomes `default`."""
    var clean = List[UInt8]()
    for b in game_id.as_bytes():
        if (b >= 48 and b <= 57) or (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 45 or b == 95 or (b == 46 and len(clean) > 0):
            clean.append(b)
    var name = String(unsafe_from_utf8=clean) if len(clean) > 0 else String("default")
    return player_save_directory() + "/" + name


def close_inherited_fds():
    """Close descriptors above stderr in a forked child before exec."""
    comptime if CompilationTarget.is_linux():
        if external_call["close_range", Int32](UInt32(3), UInt32(0xFFFFFFFF), UInt32(0)) == Int32(0):
            return
    comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
        var limit = external_call["getdtablesize", Int32]()
        for fd in range(3, Int(limit)):
            _ = external_call["close", Int32](Int32(fd))


def close_fd(fd: Int):
    if fd >= 0:
        comptime if _IS_WINDOWS:
            _ = external_call["_close", Int32](Int32(fd))
        else:
            _ = external_call["close", Int32](Int32(fd))


comptime _WIN32_STARTF_USESTDHANDLES: UInt32 = 0x00000100
comptime _WIN32_HANDLE_FLAG_INHERIT: UInt32 = 0x00000001
comptime _WIN32_CREATE_SUSPENDED: UInt32 = 0x00000004
comptime _WIN32_CREATE_NO_WINDOW: UInt32 = 0x08000000
comptime _WIN32_INFINITE: UInt32 = 0xFFFFFFFF
comptime _WIN32_WAIT_OBJECT_0: UInt32 = 0x00000000
comptime _WIN32_STILL_ACTIVE: UInt32 = 259
comptime _WIN32_JOB_EXTENDED_LIMIT_INFO: Int32 = 9
comptime _WIN32_JOB_LIMIT_KILL_ON_CLOSE: UInt32 = 0x00002000
comptime _WIN32_FILE_FLAG_BACKUP_SEMANTICS: UInt32 = 0x02000000
comptime _WIN32_FILE_SHARE_ALL: UInt32 = 0x00000007


def win32_quote_cmdline_arg(arg: String) -> String:
    """Quotes one argument according to Win32 `CommandLineToArgvW` backslash & quote rules (#030)."""
    var b = arg.as_bytes()
    var n = len(b)
    if n == 0:
        return String('""')
    var needs_quote = False
    for i in range(n):
        var c = b[i]
        if c == 32 or c == 9 or c == 10 or c == 11 or c == 34:  # space, tab, nl, vt, '"'
            needs_quote = True
            break
    if not needs_quote:
        return arg
    var out = List[UInt8](capacity=n + 8)
    out.append(34)  # '"'
    var backslashes = 0
    for i in range(n):
        var c = b[i]
        if c == 92:  # '\\'
            backslashes += 1
        elif c == 34:  # '"'
            for _ in range(backslashes * 2 + 1):
                out.append(92)
            out.append(34)
            backslashes = 0
        else:
            for _ in range(backslashes):
                out.append(92)
            backslashes = 0
            out.append(c)
    for _ in range(backslashes * 2):
        out.append(92)
    out.append(34)
    return String(unsafe_from_utf8=out)


def win32_build_cmdline(args: List[String]) -> String:
    """Builds a properly escaped Win32 `CreateProcessW` command line from `args` (#030)."""
    var out = String()
    for i in range(len(args)):
        if i > 0:
            out += " "
        out += win32_quote_cmdline_arg(args[i])
    return out^


def _win32_make_inheritable_sa() -> List[UInt8]:
    """Builds a 24-byte x64 `SECURITY_ATTRIBUTES` (`nLength=24`, `lpSecurityDescriptor=0`, `bInheritHandle=1`)."""
    var sa = List[UInt8](length=24, fill=0)
    sa[0] = 24
    sa[16] = 1
    return sa^


def _win32_create_pipe_pair(parent_reads: Bool) -> Tuple[Bool, UInt64, UInt64]:
    """Creates an anonymous Win32 pipe via `CreatePipe`, marking the parent end non-inheritable."""
    comptime if _IS_WINDOWS:
        var fn_pipe = _win32_proc(_W32_CREATE_PIPE)
        var fn_set_info = _win32_proc(_W32_SET_HANDLE_INFO)
        if fn_pipe == 0:
            return (False, UInt64(0), UInt64(0))
        var sa = _win32_make_inheritable_sa()
        var h_read = UInt64(0)
        var h_write = UInt64(0)
        comptime CreatePipeFn = def(Int, Int, Int, UInt32) thin abi("C") -> Int32
        var ok = Pointer(to=fn_pipe).unsafe_bitcast[CreatePipeFn]()[unsafe_offset=0](
            Int(Pointer(to=h_read)), Int(Pointer(to=h_write)), Int(sa.unsafe_ptr()), UInt32(0)
        )
        _ = len(sa)
        if ok == Int32(0):
            return (False, UInt64(0), UInt64(0))
        if fn_set_info != 0:
            comptime SetInfoFn = def(UInt64, UInt32, UInt32) thin abi("C") -> Int32
            var parent_h = h_read if parent_reads else h_write
            _ = Pointer(to=fn_set_info).unsafe_bitcast[SetInfoFn]()[unsafe_offset=0](
                parent_h, _WIN32_HANDLE_FLAG_INHERIT, UInt32(0)
            )
        return (True, h_read, h_write)
    else:
        _ = parent_reads
        return (False, UInt64(0), UInt64(0))


def _win32_open_inheritable_file(path: String, write_mode: Bool) -> UInt64:
    comptime if _IS_WINDOWS:
        var fn_create = _win32_proc(_W32_CREATE_FILE_W)
        if fn_create == 0:
            return UInt64(0)
        var sa = _win32_make_inheritable_sa()
        var wpath = _utf8_to_utf16le_z(path)
        var access = _WIN32_GENERIC_WRITE if write_mode else _WIN32_GENERIC_READ
        var disp = _WIN32_CREATE_ALWAYS if write_mode else _WIN32_OPEN_EXISTING
        comptime CreateFileWFn = def(Int, UInt32, UInt32, Int, UInt32, UInt32, UInt64) thin abi("C") -> UInt64
        var h = Pointer(to=fn_create).unsafe_bitcast[CreateFileWFn]()[unsafe_offset=0](
            Int(wpath.unsafe_ptr()),
            access,
            _WIN32_FILE_SHARE_ALL,
            Int(sa.unsafe_ptr()),
            disp,
            _WIN32_FILE_ATTRIBUTE_NORMAL,
            UInt64(0),
        )
        _ = wpath^
        _ = len(sa)
        if h == _WIN32_INVALID_HANDLE_VALUE:
            return UInt64(0)
        return h
    else:
        _ = path
        _ = write_mode
        return UInt64(0)


def _win32_spawn_process_w(
    args: List[String],
    cwd: String,
    h_stdin: UInt64,
    h_stdout: UInt64,
    h_stderr: UInt64,
    creation_flags: UInt32 = _WIN32_CREATE_NO_WINDOW,
) -> Tuple[Bool, UInt64, UInt64, UInt32]:
    """Spawns a Win32 subprocess via `CreateProcessW` with explicit std handle redirection.
    Returns `(ok, hProcess, hThread, dwProcessId)`."""
    comptime if _IS_WINDOWS:
        var fn_cp = _win32_proc(_W32_CREATE_PROCESS_W)
        if fn_cp == 0 or len(args) == 0:
            return (False, UInt64(0), UInt64(0), UInt32(0))
        var cmdline = win32_build_cmdline(args)
        var wcmd = _utf8_to_utf16le_z(cmdline)
        var wcwd = _utf8_to_utf16le_z(cwd) if cwd.byte_length() > 0 else List[UInt16]()
        var cwd_ptr = Int(wcwd.unsafe_ptr()) if len(wcwd) > 0 else 0
        # x64 STARTUPINFOW is 104 bytes: cb@0 (u32=104), dwFlags@60 (u32), hStdInput@80, hStdOutput@88, hStdError@96
        var si = List[UInt8](length=104, fill=0)
        si[0] = 104
        var use_handles = (h_stdin != 0) or (h_stdout != 0) or (h_stderr != 0)
        if use_handles:
            Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(si.unsafe_ptr()) + 60)[unsafe_offset=0] = _WIN32_STARTF_USESTDHANDLES
            Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(si.unsafe_ptr()) + 80)[unsafe_offset=0] = h_stdin
            Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(si.unsafe_ptr()) + 88)[unsafe_offset=0] = h_stdout
            Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(si.unsafe_ptr()) + 96)[unsafe_offset=0] = h_stderr
        # x64 PROCESS_INFORMATION is 24 bytes: hProcess@0 (u64), hThread@8 (u64), dwProcessId@16 (u32), dwThreadId@20 (u32)
        var pi = List[UInt8](length=24, fill=0)
        comptime CreateProcWFn = def(Int, Int, Int, Int, Int32, UInt32, Int, Int, Int, Int) thin abi("C") -> Int32
        var ok = Pointer(to=fn_cp).unsafe_bitcast[CreateProcWFn]()[unsafe_offset=0](
            0,
            Int(wcmd.unsafe_ptr()),
            0,
            0,
            Int32(1) if use_handles else Int32(0),
            creation_flags,
            0,
            cwd_ptr,
            Int(si.unsafe_ptr()),
            Int(pi.unsafe_ptr()),
        )
        _ = wcmd^
        _ = wcwd^
        _ = len(si)
        if ok == Int32(0):
            _ = len(pi)
            return (False, UInt64(0), UInt64(0), UInt32(0))
        var h_proc = Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=Int(pi.unsafe_ptr()))[unsafe_offset=0]
        var h_thr = Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=Int(pi.unsafe_ptr()) + 8)[unsafe_offset=0]
        var pid = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=Int(pi.unsafe_ptr()) + 16)[unsafe_offset=0]
        _ = len(pi)
        return (True, h_proc, h_thr, pid)
    else:
        _ = args
        _ = cwd
        _ = h_stdin
        _ = h_stdout
        _ = h_stderr
        _ = creation_flags
        return (False, UInt64(0), UInt64(0), UInt32(0))


def _os_hex_u64(v: UInt64) -> String:
    var digits = StaticString("0123456789abcdef").as_bytes()
    var out = List[UInt8](capacity=16)
    for i in range(16):
        var nib = Int((v >> UInt64(60 - 4 * i)) & UInt64(0xF))
        out.append(digits[nib])
    return String(unsafe_from_utf8=out)


def _os_splitmix64(x: UInt64) -> UInt64:
    var z = x + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


def make_secure_temp_path(prefix: String = "flint_tmp", suffix: String = ".out") -> String:
    """Builds an unpredictable temporary file path (128-bit CSPRNG/monotonic nonce) preferring
    user-private `$XDG_RUNTIME_DIR`, then `$TMPDIR`, then `/tmp`."""
    var base_dir = String("/tmp")
    comptime if _IS_WINDOWS:
        var td = env_now("TEMP")
        if td.byte_length() == 0:
            td = env_now("TMP")
        if td.byte_length() > 0:
            base_dir = td
    else:
        var xdg = env_now("XDG_RUNTIME_DIR")
        if xdg.byte_length() > 0:
            base_dir = xdg
        else:
            var td = env_now("TMPDIR")
            if td.byte_length() > 0:
                base_dir = td
    var r0 = UInt64(0)
    var r1 = UInt64(0)
    var got_rand = False
    comptime if CompilationTarget.is_linux():
        var rbuf = List[UInt8](length=16, fill=0)
        var gn = external_call["getrandom", Int](Int(rbuf.unsafe_ptr()), Int(16), UInt32(0))
        if gn == 16:
            for i in range(8):
                r0 |= UInt64(rbuf[i]) << UInt64(i * 8)
                r1 |= UInt64(rbuf[8 + i]) << UInt64(i * 8)
            got_rand = True
    elif CompilationTarget.is_macos():
        var rbuf = List[UInt8](length=16, fill=0)
        external_call["arc4random_buf", NoneType](rbuf.unsafe_ptr(), Int64(16))
        for i in range(8):
            r0 |= UInt64(rbuf[i]) << UInt64(i * 8)
            r1 |= UInt64(rbuf[8 + i]) << UInt64(i * 8)
        got_rand = True
    var pid = _current_process_id()
    var now = UInt64(monotonic())
    if not got_rand:
        r0 = _os_splitmix64(now ^ (UInt64(pid) << 32))
        r1 = _os_splitmix64(r0 ^ UInt64(0xA5A5F0F012345678))
    else:
        r0 ^= _os_splitmix64(now)
    var sep = "\\" if _IS_WINDOWS else "/"
    var clean_dir = base_dir
    if clean_dir.endswith("/") or clean_dir.endswith("\\"):
        sep = ""
    return clean_dir + sep + prefix + "_" + String(pid) + "_" + _os_hex_u64(r0) + _os_hex_u64(r1) + suffix


def _posix_open_exclusive_nofollow_mode600(path: String) -> Int32:
    """Opens a new file strictly with `O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW` (`0600`).
    Returns fd >= 0 on success or -1 if the path already exists, is a symlink, or cannot be created."""
    comptime if _IS_WINDOWS:
        _ = path
        return Int32(-1)
    else:
        var pbuf = List[UInt8](capacity=path.byte_length() + 1)
        for b in path.as_bytes():
            pbuf.append(b)
        pbuf.append(0)
        comptime if CompilationTarget.is_macos():
            # Darwin: O_WRONLY(1) | O_CREAT(0x200) | O_EXCL(0x800) | O_NOFOLLOW(0x100)
            comptime _FLAGS_MAC: Int32 = 1 | 0x200 | 0x800 | 0x100
            var fd = external_call["open", Int32, num_fixed_args=2](pbuf.unsafe_ptr(), _FLAGS_MAC, Int32(0o600))
            _ = len(pbuf)
            return fd
        else:
            # Linux: O_WRONLY(1) | O_CREAT(0x40) | O_EXCL(0x80) | O_NOFOLLOW(0x20000 on x86_64, 0x10000 on aarch64)
            comptime _O_NOFOLLOW_LINUX: Int32 = 0x20000 if CompilationTarget.is_x86() else 0x10000
            comptime _FLAGS_LINUX: Int32 = 1 | 64 | 128 | _O_NOFOLLOW_LINUX
            var fd = external_call["openat", Int32](Int32(-100), pbuf.unsafe_ptr(), _FLAGS_LINUX, Int32(0o600))
            _ = len(pbuf)
            return fd


def run_process_stdout_to_file(
    args: List[String],
    cwd: String = "",
    out_path: String = "",
    redirect_stderr: Bool = False,
) -> Int32:
    """Executes `args[0]` capturing stdout into a freshly-created `out_path` opened with
    `O_CREAT | O_EXCL | O_NOFOLLOW` (`0600`), keeping stderr separated to `/dev/null` (`NUL`)
    unless `redirect_stderr=True`. Returns exit code (0..255), 128+sig, or -1 on error."""
    if len(args) == 0 or args[0].byte_length() == 0:
        return Int32(-1)
    comptime if _IS_WINDOWS:
        var h_in = _win32_open_inheritable_file("NUL", write_mode=False)
        var h_out = (
            _win32_open_inheritable_file(out_path, write_mode=True)
            if out_path.byte_length() > 0
            else UInt64(0)
        )
        if h_out == UInt64(0):
            h_out = _win32_open_inheritable_file("NUL", write_mode=True)
        var h_err = h_out if redirect_stderr else _win32_open_inheritable_file("NUL", write_mode=True)
        var sp = _win32_spawn_process_w(args, cwd, h_in, h_out, h_err)
        _ = os_win32_close_handle(h_in)
        if not redirect_stderr:
            _ = os_win32_close_handle(h_err)
        _ = os_win32_close_handle(h_out)
        if not sp[0]:
            return Int32(-1)
        var h_proc = sp[1]
        var h_thr = sp[2]
        _ = os_win32_close_handle(h_thr)
        var fn_wait = _win32_proc(_W32_WAIT_SINGLE)
        var fn_exit = _win32_proc(_W32_GET_EXIT_CODE_PROCESS)
        var rc = Int32(-1)
        if fn_wait != 0:
            comptime WaitSingleFn = def(UInt64, UInt32) thin abi("C") -> UInt32
            _ = Pointer(to=fn_wait).unsafe_bitcast[WaitSingleFn]()[unsafe_offset=0](h_proc, _WIN32_INFINITE)
        if fn_exit != 0:
            var code = UInt32(0)
            comptime GetExitFn = def(UInt64, Int) thin abi("C") -> Int32
            if Pointer(to=fn_exit).unsafe_bitcast[GetExitFn]()[unsafe_offset=0](
                h_proc, Int(Pointer(to=code))
            ) != Int32(0):
                rc = Int32(code & UInt32(0xFF))
        _ = os_win32_close_handle(h_proc)
        return rc
    else:
        var out_fd = Int32(-1)
        if out_path.byte_length() > 0:
            out_fd = _posix_open_exclusive_nofollow_mode600(out_path)
            if out_fd < Int32(0):
                return Int32(-1)

        var arg_buf = List[UInt8]()
        var offsets = List[Int](capacity=len(args))
        for i in range(len(args)):
            offsets.append(len(arg_buf))
            var sb = args[i].as_bytes()
            for j in range(len(sb)):
                arg_buf.append(sb[j])
            arg_buf.append(0)

        var base_addr = Int(arg_buf.unsafe_ptr())
        var ptrs = List[Int](capacity=len(args) + 1)
        for i in range(len(args)):
            ptrs.append(base_addr + offsets[i])
        ptrs.append(0)

        var cwd_buf = List[UInt8]()
        if cwd.byte_length() > 0:
            var cb = cwd.as_bytes()
            for i in range(len(cb)):
                cwd_buf.append(cb[i])
            cwd_buf.append(0)

        var devnull_buf = List[UInt8](capacity=10)
        var dn = String("/dev/null")
        for b in dn.as_bytes():
            devnull_buf.append(b)
        devnull_buf.append(0)

        var status_buf = List[Int32](length=1, fill=0)
        var pid = external_call["fork", Int32]()
        if pid == Int32(0):
            if len(cwd_buf) > 0:
                if external_call["chdir", Int32](cwd_buf.unsafe_ptr()) != Int32(0):
                    external_call["_exit", NoneType](Int32(126))
            var in_fd = external_call["openat", Int32](Int32(-100), devnull_buf.unsafe_ptr(), Int32(0), Int32(0))
            if in_fd >= Int32(0):
                _ = external_call["dup2", Int32](in_fd, Int32(0))
                if in_fd > Int32(2):
                    _ = external_call["close", Int32](in_fd)
            var null_w_fd = external_call["openat", Int32](Int32(-100), devnull_buf.unsafe_ptr(), Int32(1), Int32(0))
            var eff_out = out_fd if out_fd >= Int32(0) else null_w_fd
            if eff_out >= Int32(0):
                _ = external_call["dup2", Int32](eff_out, Int32(1))
            if redirect_stderr and eff_out >= Int32(0):
                _ = external_call["dup2", Int32](eff_out, Int32(2))
            elif null_w_fd >= Int32(0):
                _ = external_call["dup2", Int32](null_w_fd, Int32(2))
            if out_fd > Int32(2):
                _ = external_call["close", Int32](out_fd)
            if null_w_fd > Int32(2):
                _ = external_call["close", Int32](null_w_fd)
            close_inherited_fds()
            _ = external_call["execv", Int32](arg_buf.unsafe_ptr(), ptrs.unsafe_ptr())
            external_call["_exit", NoneType](Int32(127))

        if out_fd >= Int32(0):
            _ = external_call["close", Int32](out_fd)

        if pid < Int32(0):
            _ = len(arg_buf)
            _ = len(offsets)
            _ = len(ptrs)
            _ = len(cwd_buf)
            _ = len(devnull_buf)
            _ = len(status_buf)
            return Int32(-1)

        while True:
            var w = external_call["waitpid", Int32](pid, status_buf.unsafe_ptr(), Int32(0))
            if w == pid:
                break
            if w < Int32(0) and last_errno() == EINTR:
                continue
            _ = len(arg_buf)
            _ = len(offsets)
            _ = len(ptrs)
            _ = len(cwd_buf)
            _ = len(devnull_buf)
            _ = len(status_buf)
            return Int32(-1)

        var st = status_buf[0]
        _ = len(arg_buf)
        _ = len(offsets)
        _ = len(ptrs)
        _ = len(cwd_buf)
        _ = len(devnull_buf)
        _ = len(status_buf)
        var sig = st & Int32(0x7F)
        if sig == Int32(0):
            return (st >> Int32(8)) & Int32(0xFF)
        return Int32(128) + sig


def run_process_redirected(
    args: List[String],
    cwd: String = "",
    log_path: String = "",
    redirect_stderr: Bool = True,
) -> Int32:
    """Executes `args[0]` via Win32 `CreateProcessW` on Windows or POSIX `fork`/`execv` on Linux/macOS,
    optionally changing to `cwd`, redirecting stdin to `NUL`/`/dev/null` and stdout/stderr to `log_path`,
    and waiting synchronously. Returns exit code (0..255), 128+sig on POSIX signal, or -1 on error (#030)."""
    if len(args) == 0 or args[0].byte_length() == 0:
        return Int32(-1)
    comptime if _IS_WINDOWS:
        var h_in = _win32_open_inheritable_file("NUL", write_mode=False)
        var h_out = (
            _win32_open_inheritable_file(log_path, write_mode=True)
            if log_path.byte_length() > 0
            else UInt64(0)
        )
        if h_out == UInt64(0):
            h_out = _win32_open_inheritable_file("NUL", write_mode=True)
        var h_err = h_out if redirect_stderr else _win32_open_inheritable_file("NUL", write_mode=True)
        var sp = _win32_spawn_process_w(args, cwd, h_in, h_out, h_err)
        _ = os_win32_close_handle(h_in)
        if not redirect_stderr:
            _ = os_win32_close_handle(h_err)
        _ = os_win32_close_handle(h_out)
        if not sp[0]:
            return Int32(-1)
        var h_proc = sp[1]
        var h_thr = sp[2]
        _ = os_win32_close_handle(h_thr)
        var fn_wait = _win32_proc(_W32_WAIT_SINGLE)
        var fn_exit = _win32_proc(_W32_GET_EXIT_CODE_PROCESS)
        var rc = Int32(-1)
        if fn_wait != 0:
            comptime WaitSingleFn = def(UInt64, UInt32) thin abi("C") -> UInt32
            _ = Pointer(to=fn_wait).unsafe_bitcast[WaitSingleFn]()[unsafe_offset=0](h_proc, _WIN32_INFINITE)
        if fn_exit != 0:
            var code = UInt32(0)
            comptime GetExitFn = def(UInt64, Int) thin abi("C") -> Int32
            if Pointer(to=fn_exit).unsafe_bitcast[GetExitFn]()[unsafe_offset=0](
                h_proc, Int(Pointer(to=code))
            ) != Int32(0):
                rc = Int32(code & UInt32(0xFF))
        _ = os_win32_close_handle(h_proc)
        return rc
    else:
        var arg_buf = List[UInt8]()
        var offsets = List[Int](capacity=len(args))
        for i in range(len(args)):
            offsets.append(len(arg_buf))
            var sb = args[i].as_bytes()
            for j in range(len(sb)):
                arg_buf.append(sb[j])
            arg_buf.append(0)

        var base_addr = Int(arg_buf.unsafe_ptr())
        var ptrs = List[Int](capacity=len(args) + 1)
        for i in range(len(args)):
            ptrs.append(base_addr + offsets[i])
        ptrs.append(0)

        var cwd_buf = List[UInt8]()
        if cwd.byte_length() > 0:
            var cb = cwd.as_bytes()
            for i in range(len(cb)):
                cwd_buf.append(cb[i])
            cwd_buf.append(0)

        var log_buf = List[UInt8]()
        if log_path.byte_length() > 0:
            var lb = log_path.as_bytes()
            for i in range(len(lb)):
                log_buf.append(lb[i])
            log_buf.append(0)

        var devnull_buf = List[UInt8](capacity=10)
        var dn = String("/dev/null")
        var dnb = dn.as_bytes()
        for i in range(len(dnb)):
            devnull_buf.append(dnb[i])
        devnull_buf.append(0)

        var status_buf = List[Int32](length=1, fill=0)
        var pid = external_call["fork", Int32]()
        if pid == Int32(0):
            if len(cwd_buf) > 0:
                if external_call["chdir", Int32](cwd_buf.unsafe_ptr()) != Int32(0):
                    external_call["_exit", NoneType](Int32(126))
            var in_fd = external_call["openat", Int32](Int32(-100), devnull_buf.unsafe_ptr(), Int32(0), Int32(0))
            if in_fd >= Int32(0):
                _ = external_call["dup2", Int32](in_fd, Int32(0))
                if in_fd > Int32(2):
                    _ = external_call["close", Int32](in_fd)
            var out_fd = Int32(-1)
            if len(log_buf) > 0:
                out_fd = external_call["openat", Int32](
                    Int32(-100), log_buf.unsafe_ptr(), Int32(1 | 64 | 512), Int32(420)
                )
            if out_fd < Int32(0):
                out_fd = external_call["openat", Int32](Int32(-100), devnull_buf.unsafe_ptr(), Int32(1), Int32(0))
            if out_fd >= Int32(0):
                _ = external_call["dup2", Int32](out_fd, Int32(1))
                if redirect_stderr:
                    _ = external_call["dup2", Int32](out_fd, Int32(2))
                else:
                    var err_null = external_call["openat", Int32](Int32(-100), devnull_buf.unsafe_ptr(), Int32(1), Int32(0))
                    if err_null >= Int32(0):
                        _ = external_call["dup2", Int32](err_null, Int32(2))
                        if err_null > Int32(2):
                            _ = external_call["close", Int32](err_null)
                if out_fd > Int32(2):
                    _ = external_call["close", Int32](out_fd)
            close_inherited_fds()
            _ = external_call["execv", Int32](arg_buf.unsafe_ptr(), ptrs.unsafe_ptr())
            external_call["_exit", NoneType](Int32(127))

        if pid < Int32(0):
            _ = len(arg_buf)
            _ = len(offsets)
            _ = len(ptrs)
            _ = len(cwd_buf)
            _ = len(log_buf)
            _ = len(devnull_buf)
            _ = len(status_buf)
            return Int32(-1)

        while True:
            var w = external_call["waitpid", Int32](pid, status_buf.unsafe_ptr(), Int32(0))
            if w == pid:
                break
            if w < Int32(0) and last_errno() == EINTR:
                continue
            _ = len(arg_buf)
            _ = len(offsets)
            _ = len(ptrs)
            _ = len(cwd_buf)
            _ = len(log_buf)
            _ = len(devnull_buf)
            _ = len(status_buf)
            return Int32(-1)

        var st = status_buf[0]
        _ = len(arg_buf)
        _ = len(offsets)
        _ = len(ptrs)
        _ = len(cwd_buf)
        _ = len(log_buf)
        _ = len(devnull_buf)
        _ = len(status_buf)
        var sig = st & Int32(0x7F)
        if sig == Int32(0):
            return (st >> Int32(8)) & Int32(0xFF)
        return Int32(128) + sig


struct OsPipeProcess(Movable):
    """Cross-platform piped subprocess (Win32 `CreatePipe`+`CreateProcessW` / POSIX `pipe`+`fork`+`execvp`, #030)."""
    var running: Bool
    var pid: Int32
    var exit_code: Int32
    var stdin_fd: Int32
    var stdout_fd: Int32
    var win_proc_handle: UInt64
    var win_stdin_handle: UInt64
    var win_stdout_handle: UInt64

    def __init__(out self):
        self.running = False
        self.pid = Int32(-1)
        self.exit_code = Int32(-1)
        self.stdin_fd = Int32(-1)
        self.stdout_fd = Int32(-1)
        self.win_proc_handle = UInt64(0)
        self.win_stdin_handle = UInt64(0)
        self.win_stdout_handle = UInt64(0)

    def __deinit__(deinit self):
        self.close()

    def spawn(mut self, args: List[String], cwd: String = "") -> Bool:
        self.close()
        if len(args) == 0 or args[0].byte_length() == 0:
            return False
        comptime if _IS_WINDOWS:
            var p_in = _win32_create_pipe_pair(parent_reads=False)
            if not p_in[0]:
                return False
            var p_out = _win32_create_pipe_pair(parent_reads=True)
            if not p_out[0]:
                _ = os_win32_close_handle(p_in[1])
                _ = os_win32_close_handle(p_in[2])
                return False
            var sp = _win32_spawn_process_w(args, cwd, p_in[1], p_out[2], p_out[2])
            _ = os_win32_close_handle(p_in[1])
            _ = os_win32_close_handle(p_out[2])
            if not sp[0]:
                _ = os_win32_close_handle(p_in[2])
                _ = os_win32_close_handle(p_out[1])
                return False
            _ = os_win32_close_handle(sp[2])
            self.win_proc_handle = sp[1]
            self.win_stdin_handle = p_in[2]
            self.win_stdout_handle = p_out[1]
            self.pid = Int32(sp[3])
            self.running = True
            self.exit_code = Int32(-1)
            return True
        else:
            var in_fds = List[Int32](length=2, fill=Int32(-1))
            var out_fds = List[Int32](length=2, fill=Int32(-1))
            if external_call["pipe", Int32](in_fds.unsafe_ptr()) != Int32(0):
                return False
            if external_call["pipe", Int32](out_fds.unsafe_ptr()) != Int32(0):
                _ = external_call["close", Int32](in_fds[0])
                _ = external_call["close", Int32](in_fds[1])
                return False
            var arg_buf = List[UInt8]()
            var offsets = List[Int](capacity=len(args))
            for i in range(len(args)):
                offsets.append(len(arg_buf))
                for b in args[i].as_bytes():
                    arg_buf.append(b)
                arg_buf.append(0)
            var base_addr = Int(arg_buf.unsafe_ptr())
            var ptrs = List[Int](capacity=len(args) + 1)
            for i in range(len(args)):
                ptrs.append(base_addr + offsets[i])
            ptrs.append(0)
            var cwd_buf = List[UInt8]()
            if cwd.byte_length() > 0:
                for b in cwd.as_bytes():
                    cwd_buf.append(b)
                cwd_buf.append(0)
            var pid = external_call["fork", Int32]()
            if pid == Int32(0):
                if len(cwd_buf) > 0:
                    if external_call["chdir", Int32](cwd_buf.unsafe_ptr()) != Int32(0):
                        external_call["_exit", NoneType](Int32(126))
                _ = external_call["dup2", Int32](in_fds[0], Int32(0))
                _ = external_call["dup2", Int32](out_fds[1], Int32(1))
                _ = external_call["dup2", Int32](out_fds[1], Int32(2))
                _ = external_call["close", Int32](in_fds[0])
                _ = external_call["close", Int32](in_fds[1])
                _ = external_call["close", Int32](out_fds[0])
                _ = external_call["close", Int32](out_fds[1])
                _ = external_call["execvp", Int32](arg_buf.unsafe_ptr(), ptrs.unsafe_ptr())
                external_call["_exit", NoneType](Int32(127))
            _ = len(arg_buf)
            _ = len(offsets)
            _ = len(ptrs)
            _ = len(cwd_buf)
            _ = external_call["close", Int32](in_fds[0])
            _ = external_call["close", Int32](out_fds[1])
            if pid < Int32(0):
                _ = external_call["close", Int32](in_fds[1])
                _ = external_call["close", Int32](out_fds[0])
                return False
            # Set stdout read end non-blocking for polling
            comptime _F_GETFL: Int32 = 3
            comptime _F_SETFL: Int32 = 4
            comptime _O_NONBLOCK: Int32 = 0x0004 if CompilationTarget.is_macos() else 0x0800
            var fl = external_call["fcntl", Int32](out_fds[0], _F_GETFL, Int32(0))
            if fl >= Int32(0):
                _ = external_call["fcntl", Int32](out_fds[0], _F_SETFL, fl | _O_NONBLOCK)
            self.pid = pid
            self.stdin_fd = in_fds[1]
            self.stdout_fd = out_fds[0]
            self.running = True
            self.exit_code = Int32(-1)
            return True

    def write_stdin(mut self, data: Span[UInt8, _]) -> Int:
        if len(data) == 0:
            return 0
        comptime if _IS_WINDOWS:
            if self.win_stdin_handle == UInt64(0):
                return -1
            var fn_wf = _win32_proc(_W32_WRITE_FILE)
            if fn_wf == 0:
                return -1
            var written = UInt32(0)
            comptime WriteFileFn = def(UInt64, Int, UInt32, Int, Int) thin abi("C") -> Int32
            if Pointer(to=fn_wf).unsafe_bitcast[WriteFileFn]()[unsafe_offset=0](
                self.win_stdin_handle, Int(data.unsafe_ptr()), UInt32(len(data)), Int(Pointer(to=written)), 0
            ) == Int32(0):
                return -1
            return Int(written)
        else:
            if self.stdin_fd < Int32(0):
                return -1
            return Int(external_call["write", Int](self.stdin_fd, data.unsafe_ptr(), Int(len(data))))

    def close_stdin(mut self):
        comptime if _IS_WINDOWS:
            if self.win_stdin_handle != UInt64(0):
                _ = os_win32_close_handle(self.win_stdin_handle)
                self.win_stdin_handle = UInt64(0)
        else:
            if self.stdin_fd >= Int32(0):
                _ = external_call["close", Int32](self.stdin_fd)
                self.stdin_fd = Int32(-1)

    def read_stdout_nonblocking(mut self, max_bytes: Int = 4096) -> List[UInt8]:
        var cap = max(1, min(max_bytes, 65536))
        comptime if _IS_WINDOWS:
            if self.win_stdout_handle == UInt64(0):
                return List[UInt8]()
            var fn_peek = _win32_proc(_W32_PEEK_NAMED_PIPE)
            var fn_rf = _win32_proc(_W32_READ_FILE)
            if fn_peek == 0 or fn_rf == 0:
                return List[UInt8]()
            var avail = UInt32(0)
            comptime PeekFn = def(UInt64, Int, UInt32, Int, Int, Int) thin abi("C") -> Int32
            if Pointer(to=fn_peek).unsafe_bitcast[PeekFn]()[unsafe_offset=0](
                self.win_stdout_handle, 0, UInt32(0), 0, Int(Pointer(to=avail)), 0
            ) == Int32(0) or avail == UInt32(0):
                return List[UInt8]()
            var want = min(cap, Int(avail))
            var buf = List[UInt8](length=want, fill=0)
            var got = UInt32(0)
            comptime ReadFileFn = def(UInt64, Int, UInt32, Int, Int) thin abi("C") -> Int32
            if Pointer(to=fn_rf).unsafe_bitcast[ReadFileFn]()[unsafe_offset=0](
                self.win_stdout_handle, Int(buf.unsafe_ptr()), UInt32(want), Int(Pointer(to=got)), 0
            ) == Int32(0):
                return List[UInt8]()
            buf.resize(Int(got), 0)
            return buf^
        else:
            if self.stdout_fd < Int32(0):
                return List[UInt8]()
            var buf = List[UInt8](length=cap, fill=0)
            var n = Int(external_call["read", Int](self.stdout_fd, buf.unsafe_ptr(), Int(cap)))
            if n <= 0:
                return List[UInt8]()
            buf.resize(n, 0)
            return buf^

    def poll_exit(mut self) -> Tuple[Bool, Int32]:
        if not self.running:
            return (True, self.exit_code)
        comptime if _IS_WINDOWS:
            if self.win_proc_handle == UInt64(0):
                self.running = False
                return (True, self.exit_code)
            var fn_wait = _win32_proc(_W32_WAIT_SINGLE)
            var fn_exit = _win32_proc(_W32_GET_EXIT_CODE_PROCESS)
            if fn_wait == 0:
                return (False, Int32(-1))
            comptime WaitSingleFn = def(UInt64, UInt32) thin abi("C") -> UInt32
            var w = Pointer(to=fn_wait).unsafe_bitcast[WaitSingleFn]()[unsafe_offset=0](
                self.win_proc_handle, UInt32(0)
            )
            if w != _WIN32_WAIT_OBJECT_0:
                return (False, Int32(-1))
            var code = UInt32(0)
            if fn_exit != 0:
                comptime GetExitFn = def(UInt64, Int) thin abi("C") -> Int32
                _ = Pointer(to=fn_exit).unsafe_bitcast[GetExitFn]()[unsafe_offset=0](
                    self.win_proc_handle, Int(Pointer(to=code))
                )
            self.exit_code = Int32(code & UInt32(0xFF))
            self.running = False
            return (True, self.exit_code)
        else:
            if self.pid <= Int32(0):
                self.running = False
                return (True, self.exit_code)
            var status = Int32(0)
            var w = external_call["waitpid", Int32](self.pid, Pointer(to=status), Int32(1))  # WNOHANG=1
            if w == Int32(0):
                return (False, Int32(-1))
            if w == self.pid:
                var sig = status & Int32(0x7F)
                self.exit_code = ((status >> Int32(8)) & Int32(0xFF)) if sig == Int32(0) else (Int32(128) + sig)
                self.running = False
                return (True, self.exit_code)
            self.running = False
            return (True, self.exit_code)

    def kill(mut self):
        comptime if _IS_WINDOWS:
            if self.running and self.win_proc_handle != UInt64(0):
                var fn_term = _win32_proc(_W32_TERMINATE_PROCESS)
                if fn_term != 0:
                    comptime TermFn = def(UInt64, UInt32) thin abi("C") -> Int32
                    _ = Pointer(to=fn_term).unsafe_bitcast[TermFn]()[unsafe_offset=0](self.win_proc_handle, UInt32(137))
                self.running = False
                self.exit_code = Int32(137)
        else:
            if self.running and self.pid > Int32(0):
                _ = external_call["kill", Int32](self.pid, Int32(9))
                var status = Int32(0)
                _ = external_call["waitpid", Int32](self.pid, Pointer(to=status), Int32(0))
                self.running = False
                self.exit_code = Int32(137)

    def close(mut self):
        self.kill()
        self.close_stdin()
        comptime if _IS_WINDOWS:
            if self.win_stdout_handle != UInt64(0):
                _ = os_win32_close_handle(self.win_stdout_handle)
                self.win_stdout_handle = UInt64(0)
            if self.win_proc_handle != UInt64(0):
                _ = os_win32_close_handle(self.win_proc_handle)
                self.win_proc_handle = UInt64(0)
        else:
            if self.stdout_fd >= Int32(0):
                _ = external_call["close", Int32](self.stdout_fd)
                self.stdout_fd = Int32(-1)
        self.pid = Int32(-1)
        self.running = False


struct OsBackgroundJob(Movable):
    """Cross-platform cancellable background job (Win32 Job Objects with `KILL_ON_JOB_CLOSE` /
    POSIX process group `setpgid` + `kill(-pgid)`, #030)."""
    var running: Bool
    var pid: Int32
    var exit_code: Int32
    var win_proc_handle: UInt64
    var win_job_handle: UInt64

    def __init__(out self):
        self.running = False
        self.pid = Int32(-1)
        self.exit_code = Int32(-1)
        self.win_proc_handle = UInt64(0)
        self.win_job_handle = UInt64(0)

    def __deinit__(deinit self):
        self.cancel()

    def start(mut self, args: List[String], cwd: String = "", log_path: String = "") -> Bool:
        self.cancel()
        if len(args) == 0 or args[0].byte_length() == 0:
            return False
        comptime if _IS_WINDOWS:
            var fn_job = _win32_proc(_W32_CREATE_JOB_OBJECT_W)
            var fn_set_job = _win32_proc(_W32_SET_INFO_JOB_OBJECT)
            var fn_assign = _win32_proc(_W32_ASSIGN_PROCESS_TO_JOB)
            var fn_resume = _win32_proc(_W32_RESUME_THREAD)
            var h_job = UInt64(0)
            if fn_job != 0:
                comptime CreateJobFn = def(Int, Int) thin abi("C") -> UInt64
                h_job = Pointer(to=fn_job).unsafe_bitcast[CreateJobFn]()[unsafe_offset=0](0, 0)
                if h_job != UInt64(0) and fn_set_job != 0:
                    # x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION is 144 bytes; BasicLimitInformation.LimitFlags @ offset 16
                    var info = List[UInt8](length=144, fill=0)
                    Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(info.unsafe_ptr()) + 16)[unsafe_offset=0] = _WIN32_JOB_LIMIT_KILL_ON_CLOSE
                    comptime SetJobFn = def(UInt64, Int32, Int, UInt32) thin abi("C") -> Int32
                    _ = Pointer(to=fn_set_job).unsafe_bitcast[SetJobFn]()[unsafe_offset=0](
                        h_job, _WIN32_JOB_EXTENDED_LIMIT_INFO, Int(info.unsafe_ptr()), UInt32(144)
                    )
                    _ = len(info)
            var h_in = _win32_open_inheritable_file("NUL", write_mode=False)
            var h_out = (
                _win32_open_inheritable_file(log_path, write_mode=True)
                if log_path.byte_length() > 0
                else UInt64(0)
            )
            if h_out == UInt64(0):
                h_out = _win32_open_inheritable_file("NUL", write_mode=True)
            var flags = _WIN32_CREATE_NO_WINDOW | (_WIN32_CREATE_SUSPENDED if h_job != UInt64(0) else UInt32(0))
            var sp = _win32_spawn_process_w(args, cwd, h_in, h_out, h_out, flags)
            _ = os_win32_close_handle(h_in)
            _ = os_win32_close_handle(h_out)
            if not sp[0]:
                if h_job != UInt64(0):
                    _ = os_win32_close_handle(h_job)
                return False
            if h_job != UInt64(0):
                if fn_assign != 0:
                    comptime AssignFn = def(UInt64, UInt64) thin abi("C") -> Int32
                    _ = Pointer(to=fn_assign).unsafe_bitcast[AssignFn]()[unsafe_offset=0](h_job, sp[1])
                if fn_resume != 0:
                    comptime ResumeFn = def(UInt64) thin abi("C") -> UInt32
                    _ = Pointer(to=fn_resume).unsafe_bitcast[ResumeFn]()[unsafe_offset=0](sp[2])
            _ = os_win32_close_handle(sp[2])
            self.win_proc_handle = sp[1]
            self.win_job_handle = h_job
            self.pid = Int32(sp[3])
            self.running = True
            self.exit_code = Int32(-1)
            return True
        else:
            var arg_buf = List[UInt8]()
            var offsets = List[Int](capacity=len(args))
            for i in range(len(args)):
                offsets.append(len(arg_buf))
                for b in args[i].as_bytes():
                    arg_buf.append(b)
                arg_buf.append(0)
            var base_addr = Int(arg_buf.unsafe_ptr())
            var ptrs = List[Int](capacity=len(args) + 1)
            for i in range(len(args)):
                ptrs.append(base_addr + offsets[i])
            ptrs.append(0)
            var cwd_buf = List[UInt8]()
            if cwd.byte_length() > 0:
                for b in cwd.as_bytes():
                    cwd_buf.append(b)
                cwd_buf.append(0)
            var log_buf = List[UInt8]()
            if log_path.byte_length() > 0:
                for b in log_path.as_bytes():
                    log_buf.append(b)
                log_buf.append(0)
            var devnull = String("/dev/null")
            var pid = external_call["fork", Int32]()
            if pid == Int32(0):
                _ = external_call["setpgid", Int32](Int32(0), Int32(0))
                if len(cwd_buf) > 0:
                    if external_call["chdir", Int32](cwd_buf.unsafe_ptr()) != Int32(0):
                        external_call["_exit", NoneType](Int32(126))
                var in_fd = external_call["openat", Int32](Int32(-100), devnull.as_c_string_span(), Int32(0), Int32(0))
                if in_fd >= Int32(0):
                    _ = external_call["dup2", Int32](in_fd, Int32(0))
                    if in_fd > Int32(2):
                        _ = external_call["close", Int32](in_fd)
                var out_fd = Int32(-1)
                if len(log_buf) > 0:
                    out_fd = external_call["openat", Int32](
                        Int32(-100), log_buf.unsafe_ptr(), Int32(1 | 64 | 512), Int32(420)
                    )
                if out_fd < Int32(0):
                    out_fd = external_call["openat", Int32](Int32(-100), devnull.as_c_string_span(), Int32(1), Int32(0))
                if out_fd >= Int32(0):
                    _ = external_call["dup2", Int32](out_fd, Int32(1))
                    _ = external_call["dup2", Int32](out_fd, Int32(2))
                    if out_fd > Int32(2):
                        _ = external_call["close", Int32](out_fd)
                _ = external_call["execvp", Int32](arg_buf.unsafe_ptr(), ptrs.unsafe_ptr())
                external_call["_exit", NoneType](Int32(127))
            _ = len(arg_buf)
            _ = len(offsets)
            _ = len(ptrs)
            _ = len(cwd_buf)
            _ = len(log_buf)
            if pid < Int32(0):
                return False
            self.pid = pid
            self.running = True
            self.exit_code = Int32(-1)
            return True

    def poll_exit(mut self) -> Tuple[Bool, Int32]:
        if not self.running:
            return (True, self.exit_code)
        comptime if _IS_WINDOWS:
            if self.win_proc_handle == UInt64(0):
                self.running = False
                return (True, self.exit_code)
            var fn_wait = _win32_proc(_W32_WAIT_SINGLE)
            var fn_exit = _win32_proc(_W32_GET_EXIT_CODE_PROCESS)
            if fn_wait == 0:
                return (False, Int32(-1))
            comptime WaitSingleFn = def(UInt64, UInt32) thin abi("C") -> UInt32
            if Pointer(to=fn_wait).unsafe_bitcast[WaitSingleFn]()[unsafe_offset=0](
                self.win_proc_handle, UInt32(0)
            ) != _WIN32_WAIT_OBJECT_0:
                return (False, Int32(-1))
            var code = UInt32(0)
            if fn_exit != 0:
                comptime GetExitFn = def(UInt64, Int) thin abi("C") -> Int32
                _ = Pointer(to=fn_exit).unsafe_bitcast[GetExitFn]()[unsafe_offset=0](
                    self.win_proc_handle, Int(Pointer(to=code))
                )
            self.exit_code = Int32(code & UInt32(0xFF))
            self.running = False
            return (True, self.exit_code)
        else:
            if self.pid <= Int32(0):
                self.running = False
                return (True, self.exit_code)
            var status = Int32(0)
            var w = external_call["waitpid", Int32](self.pid, Pointer(to=status), Int32(1))
            if w == Int32(0):
                return (False, Int32(-1))
            if w == self.pid:
                var sig = status & Int32(0x7F)
                self.exit_code = ((status >> Int32(8)) & Int32(0xFF)) if sig == Int32(0) else (Int32(128) + sig)
                self.running = False
                return (True, self.exit_code)
            self.running = False
            return (True, self.exit_code)

    def cancel(mut self):
        comptime if _IS_WINDOWS:
            if self.win_job_handle != UInt64(0):
                var fn_tjob = _win32_proc(_W32_TERMINATE_JOB_OBJECT)
                if self.running and fn_tjob != 0:
                    comptime TermJobFn = def(UInt64, UInt32) thin abi("C") -> Int32
                    _ = Pointer(to=fn_tjob).unsafe_bitcast[TermJobFn]()[unsafe_offset=0](self.win_job_handle, UInt32(137))
                _ = os_win32_close_handle(self.win_job_handle)
                self.win_job_handle = UInt64(0)
            elif self.running and self.win_proc_handle != UInt64(0):
                var fn_term = _win32_proc(_W32_TERMINATE_PROCESS)
                if fn_term != 0:
                    comptime TermFn = def(UInt64, UInt32) thin abi("C") -> Int32
                    _ = Pointer(to=fn_term).unsafe_bitcast[TermFn]()[unsafe_offset=0](self.win_proc_handle, UInt32(137))
            if self.win_proc_handle != UInt64(0):
                _ = os_win32_close_handle(self.win_proc_handle)
                self.win_proc_handle = UInt64(0)
        else:
            if self.running and self.pid > Int32(0):
                _ = external_call["kill", Int32](-self.pid, Int32(9))
                var status = Int32(0)
                _ = external_call["waitpid", Int32](self.pid, Pointer(to=status), Int32(0))
        self.running = False
        self.pid = Int32(-1)


def _fstat_regular_size(fd: Int) -> Int:
    """Returns regular-file byte size via `fstat(2)` (or Win32 `_get_osfhandle` + `GetFileSizeEx`), or -1 if non-regular / invalid."""
    if fd < 0:
        return -1
    comptime if _IS_WINDOWS:
        var handle = external_call["_get_osfhandle", UInt64](Int32(fd))
        if handle == UInt64(0) or handle == _WIN32_INVALID_HANDLE_VALUE:
            return -1
        var fn_gfs = _win32_proc(_W32_GET_FILE_SIZE_EX)
        if fn_gfs == 0:
            return -1
        var li_size = Int64(0)
        comptime GetFileSizeExFn = def(UInt64, Int) thin abi("C") -> Int32
        if Pointer(to=fn_gfs).unsafe_bitcast[GetFileSizeExFn]()[unsafe_offset=0](handle, Int(Pointer(to=li_size))) != Int32(0):
            if li_size >= Int64(0) and li_size < Int64(0x7FFFFFFFFFFFFFFF):
                return Int(li_size)
        return -1
    else:
        var abi = current_os_abi_layout()
        comptime S_IFMT: UInt32 = 0o170000
        comptime S_IFREG: UInt32 = 0o100000
        var buf = List[UInt8](length=256, fill=0)
        if external_call["fstat", Int32](Int32(fd), buf.unsafe_ptr()) != 0:
            return -1
        var mode: UInt32
        comptime if CompilationTarget.is_macos():
            mode = UInt32(
                Pointer[UInt16, ImmutAnyOrigin](
                    unsafe_from_address=Int(buf.unsafe_ptr()) + abi.stat_mode_offset
                )[unsafe_offset=0]
            )
        else:
            mode = Pointer[UInt32, ImmutAnyOrigin](
                unsafe_from_address=Int(buf.unsafe_ptr()) + abi.stat_mode_offset
            )[unsafe_offset=0]
        if (mode & S_IFMT) != S_IFREG:
            _ = len(buf)
            return -1
        var size = Int(
            Pointer[Int64, origin=ImmutAnyOrigin](
                unsafe_from_address=Int(buf.unsafe_ptr()) + abi.stat_size_offset
            )[unsafe_offset=0]
        )
        _ = len(buf)
        if size < 0 or size >= Int(0x7FFFFFFFFFFFFFFF):
            return -1
        return size


def file_size(path: String) -> Int:
    comptime if _IS_WINDOWS:
        var h = os_win32_create_file_w(path, False)
        if h == UInt64(0):
            return -1
        var fn_gfs = _win32_proc(_W32_GET_FILE_SIZE_EX)
        var size = -1
        if fn_gfs != 0:
            var li_size = Int64(0)
            comptime GetFileSizeExFn = def(UInt64, Int) thin abi("C") -> Int32
            if Pointer(to=fn_gfs).unsafe_bitcast[GetFileSizeExFn]()[unsafe_offset=0](h, Int(Pointer(to=li_size))) != Int32(0):
                if li_size >= Int64(0) and li_size < Int64(0x7FFFFFFFFFFFFFFF):
                    size = Int(li_size)
        _ = os_win32_close_handle(h)
        return size
    else:
        var fd = open_read(path)
        if fd < 0:
            return -1
        var size = _fstat_regular_size(fd)
        close_fd(fd)
        return size


comptime EINTR: Int32 = 4


def _stat_read_mode(buf: List[UInt8], abi: TargetOsAbiLayout) -> UInt32:
    """Reads `st_mode` from a `stat`/`lstat` buffer using `abi.stat_mode_offset` and target width."""
    comptime if CompilationTarget.is_macos():
        return UInt32(
            Pointer[UInt16, ImmutAnyOrigin](
                unsafe_from_address=Int(buf.unsafe_ptr()) + abi.stat_mode_offset
            )[unsafe_offset=0]
        )
    elif _IS_WINDOWS:
        return UInt32(
            Pointer[UInt16, ImmutAnyOrigin](
                unsafe_from_address=Int(buf.unsafe_ptr()) + abi.stat_mode_offset
            )[unsafe_offset=0]
        )
    else:
        return Pointer[UInt32, ImmutAnyOrigin](
            unsafe_from_address=Int(buf.unsafe_ptr()) + abi.stat_mode_offset
        )[unsafe_offset=0]


def is_symlink(path: String) -> Bool:
    """Returns True if `path` is a symbolic link (`lstat` `S_IFMT == S_IFLNK`), ABI-safe via `current_os_abi_layout()`."""
    if path.byte_length() == 0:
        return False
    comptime if _IS_WINDOWS:
        var fn_attr = _win32_proc(_W32_GET_FILE_ATTR_A)
        if fn_attr == 0:
            return False
        comptime GetAttrFn = def(Int) thin abi("C") -> UInt32
        var owned = path
        var attrs = Pointer(to=fn_attr).unsafe_bitcast[GetAttrFn]()[unsafe_offset=0](
            Int(owned.as_c_string_span().ptr())
        )
        # INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF; FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
        return attrs != UInt32(0xFFFFFFFF) and (attrs & UInt32(0x0400)) != 0
    else:
        var abi = current_os_abi_layout()
        comptime S_IFMT: UInt32 = 0o170000
        comptime S_IFLNK: UInt32 = 0o120000
        var owned = path
        var buf = List[UInt8](length=256, fill=0)
        if external_call["lstat", Int32](owned.as_c_string_span(), buf.unsafe_ptr()) != 0:
            return False
        var mode = _stat_read_mode(buf, abi)
        _ = len(buf)
        return (mode & S_IFMT) == S_IFLNK


def is_directory(path: String, follow_symlinks: Bool = False) -> Bool:
    """Returns True if `path` is a directory (`S_IFMT == S_IFDIR`), ABI-safe via `current_os_abi_layout()`.
    By default uses `lstat` (symlink-safe: returns False for symlinks to avoid traversal cycles)."""
    if path.byte_length() == 0:
        return False
    var clean = path
    while clean.byte_length() > 1 and clean.as_bytes()[clean.byte_length() - 1] == 47:
        var trimmed = String(clean[byte=0 : clean.byte_length() - 1])
        clean = trimmed^
    comptime if _IS_WINDOWS:
        var fn_attr = _win32_proc(_W32_GET_FILE_ATTR_A)
        if fn_attr == 0:
            return False
        comptime GetAttrFn = def(Int) thin abi("C") -> UInt32
        var attrs = Pointer(to=fn_attr).unsafe_bitcast[GetAttrFn]()[unsafe_offset=0](
            Int(clean.as_c_string_span().ptr())
        )
        # FILE_ATTRIBUTE_DIRECTORY = 0x10; FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
        if attrs != UInt32(0xFFFFFFFF) and (attrs & UInt32(0x10)) != 0:
            return follow_symlinks or (attrs & UInt32(0x0400)) == 0
        return False
    else:
        var abi = current_os_abi_layout()
        comptime S_IFMT: UInt32 = 0o170000
        comptime S_IFDIR: UInt32 = 0o040000
        var buf = List[UInt8](length=256, fill=0)
        var rc = (
            external_call["stat", Int32](clean.as_c_string_span(), buf.unsafe_ptr())
            if follow_symlinks
            else external_call["lstat", Int32](clean.as_c_string_span(), buf.unsafe_ptr())
        )
        if rc != 0:
            return False
        var mode = _stat_read_mode(buf, abi)
        _ = len(buf)
        return (mode & S_IFMT) == S_IFDIR


def _win32_strip_extended_prefix(path: String) -> String:
    """Strips `\\\\?\\UNC\\` (converting to `\\\\`) or `\\\\?\\` extended path prefixes."""
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + String(path[byte=8:])
    if path.startswith("\\\\?\\"):
        return String(path[byte=4:])
    return path


def real_path(path: String) -> Tuple[Bool, String]:
    """Resolves `path` via `realpath(3)` (or Win32 `GetFinalPathNameByHandleW` / `GetFullPathNameW`
    resolving symlinks and NTFS junctions; requires `path` to exist). Returns `(ok, resolved)`."""
    if path.byte_length() == 0:
        return (False, String())
    comptime if _IS_WINDOWS:
        var fn_create = _win32_proc(_W32_CREATE_FILE_W)
        var fn_final = _win32_proc(_W32_GET_FINAL_PATH_W)
        var wpath = _utf8_to_utf16le_z(path)
        if fn_create != 0 and fn_final != 0:
            comptime CreateFileWFn = def(Int, UInt32, UInt32, Int, UInt32, UInt32, UInt64) thin abi("C") -> UInt64
            var h = Pointer(to=fn_create).unsafe_bitcast[CreateFileWFn]()[unsafe_offset=0](
                Int(wpath.unsafe_ptr()),
                UInt32(0),  # metadata-only access works for both files and directories
                _WIN32_FILE_SHARE_ALL,
                0,
                _WIN32_OPEN_EXISTING,
                _WIN32_FILE_FLAG_BACKUP_SEMANTICS,
                UInt64(0),
            )
            if h != UInt64(0) and h != _WIN32_INVALID_HANDLE_VALUE:
                var fbuf = List[UInt16](length=4096, fill=UInt16(0))
                comptime GetFinalWFn = def(UInt64, Int, UInt32, UInt32) thin abi("C") -> UInt32
                var fn_chars = Pointer(to=fn_final).unsafe_bitcast[GetFinalWFn]()[unsafe_offset=0](
                    h, Int(fbuf.unsafe_ptr()), UInt32(4096), UInt32(0)
                )
                _ = os_win32_close_handle(h)
                if fn_chars > UInt32(0) and fn_chars < UInt32(4096):
                    var resolved = _win32_strip_extended_prefix(_utf16le_to_utf8(fbuf, 0, Int(fn_chars)))
                    _ = wpath^
                    _ = fbuf^
                    return (True, resolved^)
                _ = fbuf^
        var fn_attr = _win32_proc(_W32_GET_FILE_ATTR_W)
        var fn_full = _win32_proc(_W32_GET_FULL_PATH_W)
        if fn_attr == 0 or fn_full == 0:
            _ = wpath^
            return (False, String())
        comptime GetAttrWFn = def(Int) thin abi("C") -> UInt32
        var attrs = Pointer(to=fn_attr).unsafe_bitcast[GetAttrWFn]()[unsafe_offset=0](Int(wpath.unsafe_ptr()))
        if attrs == UInt32(0xFFFFFFFF):
            _ = wpath^
            return (False, String())
        var wbuf = List[UInt16](length=4096, fill=UInt16(0))
        comptime GetFullPathWFn = def(Int, UInt32, Int, Int) thin abi("C") -> UInt32
        var n_chars = Pointer(to=fn_full).unsafe_bitcast[GetFullPathWFn]()[unsafe_offset=0](
            Int(wpath.unsafe_ptr()), UInt32(4096), Int(wbuf.unsafe_ptr()), 0
        )
        _ = wpath^
        if n_chars == UInt32(0) or n_chars >= UInt32(4096):
            return (False, String())
        var resolved_str = _win32_strip_extended_prefix(_utf16le_to_utf8(wbuf, 0, Int(n_chars)))
        _ = wbuf^
        return (True, resolved_str^)
    else:
        var owned = path
        var resolved = List[UInt8](length=4096, fill=0)
        var got = external_call["realpath", Int](owned.as_c_string_span(), resolved.unsafe_ptr())
        if got == 0:
            return (False, String())
        var out = List[UInt8]()
        var p = resolved.unsafe_ptr()
        for i in range(4096):
            var b = p[unsafe_offset=i]
            if b == 0:
                break
            out.append(b)
        _ = len(resolved)
        return (True, String(unsafe_from_utf8=out))


def win32_is_reserved_device_name(segment: String) -> Bool:
    """Returns True if `segment` matches a reserved Win32 DOS device name (`CON`, `PRN`, `AUX`,
    `NUL`, `COM1`..`COM9`, `LPT1`..`LPT9`, with or without extension/trailing spaces/dots) (#030)."""
    var s = String(segment.strip())
    var b = s.as_bytes()
    var end = len(b)
    while end > 0 and (b[end - 1] == 46 or b[end - 1] == 32):  # '.' or ' '
        end -= 1
    if end == 0:
        return False
    # Strip extension (e.g. "NUL.txt" is still reserved on Win32!)
    var dot = -1
    for i in range(end):
        if b[i] == 46:
            dot = i
            break
    var stem_end = dot if dot >= 0 else end
    var stem_bytes = List[UInt8](capacity=stem_end)
    for i in range(stem_end):
        var c = b[i]
        if c >= 97 and c <= 122:
            c -= 32
        stem_bytes.append(c)
    var stem = String(unsafe_from_utf8=stem_bytes)
    if stem == "CON" or stem == "PRN" or stem == "AUX" or stem == "NUL":
        return True
    if stem.byte_length() == 4:
        var sb = stem.as_bytes()
        var d = sb[3]
        if d >= 49 and d <= 57:  # '1'..'9'
            if stem.startswith("COM") or stem.startswith("LPT"):
                return True
    return False


def win32_normalize_canonical_path(path: String) -> Tuple[Bool, String]:
    """Canonicalizes a Win32 path (stripping `\\\\?\\`, normalizing `/` -> `\\`, collapsing `.` and
    `..`, rejecting NUL bytes, NTFS Alternate Data Streams `:stream`, and reserved Win32 device names).
    Returns `(ok, canonical_path)` (#030)."""
    var raw = _win32_strip_extended_prefix(path)
    var rb = raw.as_bytes()
    if len(rb) == 0:
        return (False, String())
    for i in range(len(rb)):
        if rb[i] == 0:
            return (False, String())

    # Reject UNC / device namespace paths (\\server\share or \\.\...)
    if (
        len(rb) >= 2
        and (rb[0] == 92 or rb[0] == 47)
        and (rb[1] == 92 or rb[1] == 47)
    ):
        return (False, String())

    var prefix = String()
    var start = 0
    if len(rb) >= 2 and rb[1] == 58:  # drive letter e.g. C:
        var drv = rb[0]
        if drv >= 97 and drv <= 122:
            drv -= 32
        if drv < 65 or drv > 90:
            return (False, String())
        var db = List[UInt8](capacity=3)
        db.append(drv)
        db.append(58)  # ':'
        db.append(92)  # '\'
        prefix = String(unsafe_from_utf8=db)
        start = 2
        while start < len(rb) and (rb[start] == 92 or rb[start] == 47):
            start += 1
    elif rb[0] == 92 or rb[0] == 47:
        prefix = "\\"
        while start < len(rb) and (rb[start] == 92 or rb[start] == 47):
            start += 1

    var parts = List[String]()
    var cur = List[UInt8]()
    for i in range(start, len(rb) + 1):
        var is_sep = (i == len(rb)) or rb[i] == 92 or rb[i] == 47
        if not is_sep:
            if rb[i] == 58:  # ':' outside drive prefix -> NTFS ADS or invalid drive
                return (False, String())
            cur.append(rb[i])
            continue
        if len(cur) > 0:
            var seg = String(unsafe_from_utf8=cur)
            cur.clear()
            if seg == ".":
                continue
            if seg == "..":
                if len(parts) == 0:
                    return (False, String())
                _ = parts.pop()
                continue
            if win32_is_reserved_device_name(seg):
                return (False, String())
            parts.append(seg^)

    var out = prefix
    for i in range(len(parts)):
        if i > 0:
            out += "\\"
        out += parts[i]
    return (True, out^)


def win32_resolve_confined_path(root: String, candidate: String) -> Tuple[Bool, String]:
    """Fail-closed Win32 confined-path canonicalization (`safe_fs` parity, #030).

    Resolves `candidate` (relative to `root` or absolute) into a canonical Win32 path and verifies
    case-insensitively that it stays strictly at or beneath `root`, rejecting `..` escapes,
    NTFS Alternate Data Streams, reserved DOS device names, UNC paths, and drive switches.
    """
    var rn = win32_normalize_canonical_path(root)
    if not rn[0] or rn[1].byte_length() == 0:
        return (False, String())
    var canon_root = rn[1]
    var cb = candidate.as_bytes()
    if len(cb) == 0:
        return (True, canon_root^)
    for i in range(len(cb)):
        if cb[i] == 0:
            return (False, String())
    var is_abs = (
        (len(cb) >= 2 and cb[1] == 58)
        or (cb[0] == 92 or cb[0] == 47)
    )
    var joined = candidate if is_abs else (
        (canon_root + candidate) if canon_root.endswith("\\") else (canon_root + "\\" + candidate)
    )
    var cn = win32_normalize_canonical_path(joined)
    if not cn[0]:
        return (False, String())
    var canon_target = cn[1]
    var r_low = canon_root.lower()
    var t_low = canon_target.lower()
    if t_low == r_low:
        return (True, canon_target^)
    var r_prefix = r_low if r_low.endswith("\\") else (r_low + "\\")
    if not t_low.startswith(r_prefix):
        return (False, String())
    return (True, canon_target^)


def os_resolve_confined_path(root: String, candidate: String) -> Tuple[Bool, String]:
    """Cross-platform confined-path canonicalization (`win32_resolve_confined_path` on Windows,
    `real_path`-backed confinement on POSIX, #030)."""
    comptime if _IS_WINDOWS:
        var rr = real_path(root)
        var eff_root = rr[1] if rr[0] else root
        var conf = win32_resolve_confined_path(eff_root, candidate)
        if not conf[0]:
            return (False, String())
        var rt = real_path(conf[1])
        if rt[0]:
            return win32_resolve_confined_path(eff_root, rt[1])
        return conf^
    else:
        var rr = real_path(root)
        if not rr[0]:
            return (False, String())
        var canon_root = rr[1]
        var joined = candidate if candidate.startswith("/") else (canon_root + "/" + candidate)
        var rt = real_path(joined)
        if not rt[0]:
            return (False, String())
        var canon_target = rt[1]
        if canon_target == canon_root:
            return (True, canon_target^)
        var prefix = canon_root if canon_root.endswith("/") else (canon_root + "/")
        if not canon_target.startswith(prefix):
            return (False, String())
        return (True, canon_target^)


def file_stamp(path: String) -> Tuple[Int, Int]:
    """A file's size and modification time in nanoseconds, from stat(2) (or Win32 `GetFileAttributesExW`), or
    (-1, 0) if it is missing. Uses `current_os_abi_layout()` offsets."""
    comptime if _IS_WINDOWS:
        var fn_attr_ex = _win32_proc(_W32_GET_FILE_ATTR_EX_W)
        if fn_attr_ex == 0:
            return (-1, 0)
        var wpath = _utf8_to_utf16le_z(path)
        var data = List[UInt32](length=9, fill=UInt32(0))  # WIN32_FILE_ATTRIBUTE_DATA (36 bytes)
        comptime GetAttrExWFn = def(Int, Int32, Int) thin abi("C") -> Int32
        var ok = Pointer(to=fn_attr_ex).unsafe_bitcast[GetAttrExWFn]()[unsafe_offset=0](
            Int(wpath.unsafe_ptr()), Int32(0), Int(data.unsafe_ptr())
        ) != Int32(0)
        _ = wpath^
        if not ok:
            return (-1, 0)
        # ftLastWriteTime at DWORD indices 5 (low) & 6 (high); size at 7 (high) & 8 (low)
        var ft_ticks = UInt64(data[5]) | (UInt64(data[6]) << UInt64(32))
        var unix_100ns = Int64(ft_ticks) - Int64(116444736000000000)
        var mtime_ns = Int(unix_100ns * Int64(100)) if unix_100ns > Int64(0) else 0
        var size = Int((UInt64(data[7]) << UInt64(32)) | UInt64(data[8]))
        _ = data^
        return (size, mtime_ns)
    else:
        var abi = current_os_abi_layout()
        var owned = path
        var buffer = List[UInt8](length=256, fill=0)
        if external_call["stat", Int32](owned.as_c_string_span(), buffer.unsafe_ptr()) != 0:
            return (-1, 0)
        var base = Int(buffer.unsafe_ptr())
        var size = Int(Pointer[Int64, origin=ImmutAnyOrigin](unsafe_from_address=base + abi.stat_size_offset)[unsafe_offset=0])
        var mtime_sec = Int(Pointer[Int64, origin=ImmutAnyOrigin](unsafe_from_address=base + abi.stat_mtime_sec_offset)[unsafe_offset=0])
        var mtime_nsec = Int(Pointer[Int64, origin=ImmutAnyOrigin](unsafe_from_address=base + abi.stat_mtime_nsec_offset)[unsafe_offset=0]) if abi.stat_mtime_nsec_offset > 0 else 0
        var mtime = mtime_sec * 1000000000 + mtime_nsec
        _ = buffer^
        return (size, mtime)


def list_directory(path: String) -> List[String]:
    """The names in a directory (not . or ..), sorted bytewise so every run
    sees the same order; empty if it cannot be read. Uses Win32 `FindFirstFileW`/`FindNextFileW`
    on Windows or POSIX `opendir`/`readdir` with `current_os_abi_layout().dirent_name_offset`."""
    var names = List[String]()
    comptime if _IS_WINDOWS:
        var fn_first = _win32_proc(_W32_FIND_FIRST_W)
        var fn_next = _win32_proc(_W32_FIND_NEXT_W)
        var fn_close = _win32_proc(_W32_FIND_CLOSE)
        if fn_first == 0 or fn_next == 0 or fn_close == 0:
            return names^
        var pattern = path
        if pattern.byte_length() > 0:
            var last = pattern.as_bytes()[pattern.byte_length() - 1]
            if last != 47 and last != 92:
                pattern += "\\*"
            else:
                pattern += "*"
        else:
            pattern = String("*")
        var wpat = _utf8_to_utf16le_z(pattern)
        # WIN32_FIND_DATAW is 592 bytes (296 UInt16 units); cFileName starts at byte 44 (UInt16 index 22), max 260 WCHARs.
        var find_data = List[UInt16](length=296, fill=UInt16(0))
        comptime FindFirstWFn = def(Int, Int) thin abi("C") -> UInt64
        comptime FindNextWFn = def(UInt64, Int) thin abi("C") -> Int32
        comptime FindCloseFn = def(UInt64) thin abi("C") -> Int32
        var handle = Pointer(to=fn_first).unsafe_bitcast[FindFirstWFn]()[unsafe_offset=0](
            Int(wpat.unsafe_ptr()), Int(find_data.unsafe_ptr())
        )
        _ = wpat^
        if handle != _WIN32_INVALID_HANDLE_VALUE and handle != UInt64(0):
            while True:
                var name = _utf16le_to_utf8(find_data, 22, 260)
                if name != "." and name != ".." and name.byte_length() > 0:
                    names.append(name^)
                if Pointer(to=fn_next).unsafe_bitcast[FindNextWFn]()[unsafe_offset=0](
                    handle, Int(find_data.unsafe_ptr())
                ) == Int32(0):
                    break
            _ = Pointer(to=fn_close).unsafe_bitcast[FindCloseFn]()[unsafe_offset=0](handle)
        _ = find_data^
    else:
        var abi = current_os_abi_layout()
        var owned = path
        var directory = external_call["opendir", Int](owned.as_c_string_span())
        if directory == 0:
            return names^
        var dir_ptr = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=directory)
        while True:
            var entry = external_call["readdir", Int](dir_ptr)
            if entry == 0:
                break
            var bytes = List[UInt8]()
            var at = entry + abi.dirent_name_offset
            while True:
                var byte = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=at)[unsafe_offset=0]
                if byte == 0:
                    break
                bytes.append(byte)
                at += 1
            var name = String(unsafe_from_utf8=bytes)
            if name != "." and name != "..":
                names.append(name)
        _ = external_call["closedir", Int32](dir_ptr)
    for i in range(1, len(names)):
        var j = i
        while j > 0 and names[j] < names[j - 1]:
            var t = names[j]
            names[j] = names[j - 1]
            names[j - 1] = t
            j -= 1
    return names^


struct OsDirStream(Movable):
    """Cross-OS directory enumeration handle eliminating direct POSIX `opendir`/`readdir` calls."""
    var valid: Bool
    var entries: List[String]
    var cursor: Int

    def __init__(out self):
        self.valid = False
        self.entries = List[String]()
        self.cursor = 0

    def __init__(out self, valid: Bool, var entries: List[String]):
        self.valid = valid
        self.entries = entries^
        self.cursor = 0

    def __moveinit__(out self, deinit existing: Self):
        self.valid = existing.valid
        self.entries = existing.entries^
        self.cursor = existing.cursor
        existing.valid = False
        existing.cursor = 0

    def is_open(self) -> Bool:
        return self.valid

    def remaining(self) -> Int:
        return max(0, len(self.entries) - self.cursor) if self.valid else 0

    def next_name(mut self) -> Tuple[Bool, String]:
        if not self.valid or self.cursor >= len(self.entries):
            return (False, String())
        var name = self.entries[self.cursor]
        self.cursor += 1
        return (True, name)

    def close(mut self):
        self.valid = False
        self.entries.clear()
        self.cursor = 0


def os_opendir(path: String) -> OsDirStream:
    """Cross-OS directory open returning a sorted `OsDirStream` (`FindFirstFileW` on Win32, `opendir` on POSIX)."""
    if path.byte_length() == 0 or not is_directory(path, follow_symlinks=True):
        return OsDirStream()
    var entries = list_directory(path)
    return OsDirStream(True, entries^)


def read_at(path: String, offset: Int, count: Int) -> List[UInt8]:
    """`count` bytes from `offset` with pread(2) (or Win32 `CreateFileW` + `SetFilePointerEx` + `ReadFile`),
    or an empty list if the file is shorter or unreadable."""
    if count <= 0 or offset < 0:
        return List[UInt8]()
    comptime if _IS_WINDOWS:
        var h = os_win32_create_file_w(path, False)
        if h == UInt64(0):
            return List[UInt8]()
        var fn_seek = _win32_proc(_W32_SET_FILE_PTR_EX)
        var fn_read = _win32_proc(_W32_READ_FILE)
        if fn_seek == 0 or fn_read == 0:
            _ = os_win32_close_handle(h)
            return List[UInt8]()
        comptime SeekFn = def(UInt64, Int64, Int, UInt32) thin abi("C") -> Int32
        comptime ReadFileFn = def(UInt64, Int, UInt32, Int, Int) thin abi("C") -> Int32
        if Pointer(to=fn_seek).unsafe_bitcast[SeekFn]()[unsafe_offset=0](h, Int64(offset), 0, UInt32(0)) == Int32(0):
            _ = os_win32_close_handle(h)
            return List[UInt8]()
        var data = List[UInt8](capacity=count)
        data.resize(unsafe_uninit_length=count)
        var done = 0
        while done < count:
            var chunk = min(count - done, 0x40000000)
            var got = UInt32(0)
            var ok = Pointer(to=fn_read).unsafe_bitcast[ReadFileFn]()[unsafe_offset=0](
                h, Int(data.unsafe_ptr().unsafe_offset(done)), UInt32(chunk), Int(Pointer(to=got)), 0
            ) != Int32(0)
            if not ok or got == UInt32(0):
                _ = os_win32_close_handle(h)
                return List[UInt8]()
            done += Int(got)
        _ = os_win32_close_handle(h)
        return data^
    else:
        var fd = open_read(path)
        if fd < 0:
            return List[UInt8]()
        var data = List[UInt8](capacity=count)
        data.resize(unsafe_uninit_length=count)
        var done = 0
        while done < count:
            var got = Int(external_call["pread", Int64](Int32(fd), Int(data.unsafe_ptr().unsafe_offset(done)), Int64(count - done), Int64(offset + done)))
            if got < 0 and last_errno() == EINTR:
                continue
            if got <= 0:
                close_fd(fd)
                return List[UInt8]()
            done += got
        close_fd(fd)
        return data^


def libc_errno() -> Int32:
    """Read the calling thread's C errno immediately, using the target libc ABI."""
    comptime if CompilationTarget.is_macos():
        return external_call["__error", Pointer[Int32, origin=MutAnyOrigin]]()[unsafe_offset=0]
    elif is_defined["__ANDROID__"]() or is_defined["FLINT_TARGET_ANDROID"]():
        return external_call["__errno", Pointer[Int32, origin=MutAnyOrigin]]()[unsafe_offset=0]
    elif CompilationTarget.is_linux():
        return external_call["__errno_location", Pointer[Int32, origin=MutAnyOrigin]]()[unsafe_offset=0]
    else:
        return external_call["_errno", Pointer[Int32, origin=MutAnyOrigin]]()[unsafe_offset=0]


def last_errno() -> Int32:
    """This thread's errno across Linux glibc, Android Bionic, macOS/iOS Darwin, and Windows UCRT."""
    comptime if CompilationTarget.is_macos():
        return libc_errno()
    elif CompilationTarget.is_linux():
        var saved_errno = libc_errno()
        var abi = current_os_abi_layout()
        if abi.errno_symbol_id == ERRNO_SYM_BIONIC:
            var libc = dl_open("libc.so")
            if libc != 0:
                var fn_err = dl_sym(libc, "__errno")
                if fn_err != 0:
                    comptime BionicErrnoFn = def() thin abi("C") -> Int
                    var ptr = Pointer(to=fn_err).unsafe_bitcast[BionicErrnoFn]()[unsafe_offset=0]()
                    _ = dl_close(libc)
                    if ptr != 0:
                        return Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=ptr)[unsafe_offset=0]
                else:
                    _ = dl_close(libc)
            return Int32(0)
        return saved_errno
    else:
        var err = libc_errno()
        if err != Int32(0):
            return err
        return Int32(external_call["GetLastError", UInt32]())


def os_sleep_ms(ms: Int):
    """Cross-platform millisecond sleep (Win32 `kernel32.dll` `Sleep` vs POSIX `nanosleep`)."""
    if ms <= 0:
        return
    comptime if _IS_WINDOWS:
        var fn_sleep = _win32_proc(_W32_SLEEP)
        if fn_sleep != 0:
            comptime SleepFn = def(UInt32) thin abi("C") -> None
            Pointer(to=fn_sleep).unsafe_bitcast[SleepFn]()[unsafe_offset=0](UInt32(ms))
    else:
        var ts = SIMD[DType.int64, 2](Int64(ms // 1000), Int64((ms % 1000) * 1000000))
        _ = external_call["nanosleep", Int32](Pointer(to=ts), Int(0))
        _ = ts[1]


def os_spawn_thread(entry_addr: Int, arg_addr: Int) -> UInt64:
    """Spawns a native OS thread (Win32 `CreateThread` vs POSIX `pthread_create`). Returns handle/tid or 0."""
    if entry_addr == 0:
        return UInt64(0)
    comptime if _IS_WINDOWS:
        var fn_create = _win32_proc(_W32_CREATE_THREAD)
        if fn_create == 0:
            return UInt64(0)
        var tid = UInt32(0)
        comptime CreateThreadFn = def(Int, Int, Int, Int, UInt32, Int) thin abi("C") -> UInt64
        return Pointer(to=fn_create).unsafe_bitcast[CreateThreadFn]()[unsafe_offset=0](
            0, 0, entry_addr, arg_addr, UInt32(0), Int(Pointer(to=tid))
        )
    else:
        comptime ThreadEntryFn = def(Int) thin abi("C") -> Int
        var fn_ptr = Pointer(to=entry_addr).unsafe_bitcast[ThreadEntryFn]()[unsafe_offset=0]
        var tid = Int(0)
        var rc = external_call["pthread_create", Int32](
            Pointer(to=tid), Int(0), fn_ptr, arg_addr
        )
        return UInt64(tid) if rc == Int32(0) else UInt64(0)


def os_join_thread(handle: UInt64) -> Bool:
    """Joins a thread created by `os_spawn_thread` (Win32 `WaitForSingleObject`+`CloseHandle` vs `pthread_join`)."""
    if handle == UInt64(0):
        return False
    comptime if _IS_WINDOWS:
        var fn_wait = _win32_proc(_W32_WAIT_SINGLE)
        var fn_close = _win32_proc(_W32_CLOSE_HANDLE)
        var ok = False
        if fn_wait != 0:
            comptime WaitFn = def(UInt64, UInt32) thin abi("C") -> UInt32
            ok = Pointer(to=fn_wait).unsafe_bitcast[WaitFn]()[unsafe_offset=0](handle, UInt32(0xFFFFFFFF)) == UInt32(0)
        if fn_close != 0:
            comptime CloseFn = def(UInt64) thin abi("C") -> Int32
            _ = Pointer(to=fn_close).unsafe_bitcast[CloseFn]()[unsafe_offset=0](handle)
        return ok
    else:
        return external_call["pthread_join", Int32](Int(handle), Int(0)) == Int32(0)


comptime OS_TLS_INVALID_KEY: UInt64 = UInt64(0xFFFFFFFFFFFFFFFF)


def _os_tls_noop_dtor(_val: Int) abi("C"):
    pass


def os_tls_alloc() -> UInt64:
    """Allocates a thread-local storage key (Win32 `TlsAlloc` vs POSIX `pthread_key_create`).
    Returns `OS_TLS_INVALID_KEY` on failure."""
    comptime if _IS_WINDOWS:
        var fn_alloc = _win32_proc(_W32_TLS_ALLOC)
        if fn_alloc == 0:
            return OS_TLS_INVALID_KEY
        comptime TlsAllocFn = def() thin abi("C") -> UInt32
        var idx = Pointer(to=fn_alloc).unsafe_bitcast[TlsAllocFn]()[unsafe_offset=0]()
        if idx == UInt32(0xFFFFFFFF):  # TLS_OUT_OF_INDEXES
            return OS_TLS_INVALID_KEY
        return UInt64(idx)
    elif CompilationTarget.is_macos():
        var key = UInt64(0)
        var rc = external_call["pthread_key_create", Int32](Pointer(to=key), _os_tls_noop_dtor)
        return key if rc == Int32(0) else OS_TLS_INVALID_KEY
    else:
        var key = UInt32(0)
        var rc = external_call["pthread_key_create", Int32](Pointer(to=key), _os_tls_noop_dtor)
        return UInt64(key) if rc == Int32(0) else OS_TLS_INVALID_KEY


def os_tls_free(key: UInt64) -> Bool:
    """Releases a TLS key allocated by `os_tls_alloc` (Win32 `TlsFree` vs POSIX `pthread_key_delete`)."""
    if key == OS_TLS_INVALID_KEY:
        return False
    comptime if _IS_WINDOWS:
        var fn_free = _win32_proc(_W32_TLS_FREE)
        if fn_free == 0:
            return False
        comptime TlsFreeFn = def(UInt32) thin abi("C") -> Int32
        return Pointer(to=fn_free).unsafe_bitcast[TlsFreeFn]()[unsafe_offset=0](UInt32(key)) != Int32(0)
    elif CompilationTarget.is_macos():
        return external_call["pthread_key_delete", Int32](key) == Int32(0)
    else:
        return external_call["pthread_key_delete", Int32](UInt32(key)) == Int32(0)


def os_tls_get(key: UInt64) -> Int:
    """Reads the current thread's value for `key` (Win32 `TlsGetValue` vs POSIX `pthread_getspecific`)."""
    if key == OS_TLS_INVALID_KEY:
        return 0
    comptime if _IS_WINDOWS:
        var fn_get = _win32_proc(_W32_TLS_GET)
        if fn_get == 0:
            return 0
        comptime TlsGetFn = def(UInt32) thin abi("C") -> Int
        return Pointer(to=fn_get).unsafe_bitcast[TlsGetFn]()[unsafe_offset=0](UInt32(key))
    elif CompilationTarget.is_macos():
        return external_call["pthread_getspecific", Int](key)
    else:
        return external_call["pthread_getspecific", Int](UInt32(key))


def os_tls_set(key: UInt64, value: Int) -> Bool:
    """Writes the current thread's value for `key` (Win32 `TlsSetValue` vs POSIX `pthread_setspecific`)."""
    if key == OS_TLS_INVALID_KEY:
        return False
    comptime if _IS_WINDOWS:
        var fn_set = _win32_proc(_W32_TLS_SET)
        if fn_set == 0:
            return False
        comptime TlsSetFn = def(UInt32, Int) thin abi("C") -> Int32
        return Pointer(to=fn_set).unsafe_bitcast[TlsSetFn]()[unsafe_offset=0](UInt32(key), value) != Int32(0)
    elif CompilationTarget.is_macos():
        return external_call["pthread_setspecific", Int32](key, value) == Int32(0)
    else:
        return external_call["pthread_setspecific", Int32](UInt32(key), value) == Int32(0)


comptime _WIN32_MEM_COMMIT_RESERVE: UInt32 = 0x3000
comptime _WIN32_MEM_RELEASE: UInt32 = 0x8000
comptime _WIN32_PAGE_READONLY: UInt32 = 0x02
comptime _WIN32_PAGE_READWRITE: UInt32 = 0x04
comptime _WIN32_FILE_MAP_WRITE: UInt32 = 0x0002
comptime _WIN32_FILE_MAP_READ: UInt32 = 0x0004
comptime _WIN32_GENERIC_READ: UInt32 = 0x80000000
comptime _WIN32_GENERIC_WRITE: UInt32 = 0x40000000
comptime _WIN32_FILE_SHARE_READ: UInt32 = 0x00000001
comptime _WIN32_OPEN_EXISTING: UInt32 = 3
comptime _WIN32_CREATE_ALWAYS: UInt32 = 2
comptime _WIN32_FILE_ATTRIBUTE_NORMAL: UInt32 = 0x00000080
comptime _WIN32_INVALID_HANDLE_VALUE: UInt64 = UInt64(0xFFFFFFFFFFFFFFFF)


@fieldwise_init
struct OsFileMapping(Copyable, ImplicitlyCopyable, Movable):
    """Cross-OS memory-mapped file handle (`CreateFileMappingW`+`MapViewOfFile` on Win32, `mmap` on POSIX)."""
    var addr: Int
    var size: Int
    var mapping_handle: UInt64
    var file_handle: UInt64

    def __init__(out self):
        self.addr = 0
        self.size = 0
        self.mapping_handle = 0
        self.file_handle = 0

    def valid(self) -> Bool:
        return self.addr != 0 and self.size > 0


def os_mmap_file(path: String, writable: Bool = False) -> OsFileMapping:
    """Memory-maps an existing file across Windows (`CreateFileMappingW`/`MapViewOfFile`) and POSIX (`mmap`)."""
    if path.byte_length() == 0:
        return OsFileMapping()
    comptime if _IS_WINDOWS:
        var fn_create = _win32_proc(_W32_CREATE_FILE_W)
        var fn_gfs = _win32_proc(_W32_GET_FILE_SIZE_EX)
        var fn_cfm = _win32_proc(_W32_CREATE_FILE_MAP_W)
        var fn_map = _win32_proc(_W32_MAP_VIEW_OF_FILE)
        if fn_create == 0 or fn_gfs == 0 or fn_cfm == 0 or fn_map == 0:
            return OsFileMapping()
        var wpath = _utf8_to_utf16le_z(path)
        var access = (_WIN32_GENERIC_READ | _WIN32_GENERIC_WRITE) if writable else _WIN32_GENERIC_READ
        comptime CreateFileWFn = def(Int, UInt32, UInt32, Int, UInt32, UInt32, UInt64) thin abi("C") -> UInt64
        var h_file = Pointer(to=fn_create).unsafe_bitcast[CreateFileWFn]()[unsafe_offset=0](
            Int(wpath.unsafe_ptr()),
            access,
            _WIN32_FILE_SHARE_READ,
            0,
            _WIN32_OPEN_EXISTING,
            _WIN32_FILE_ATTRIBUTE_NORMAL,
            UInt64(0),
        )
        _ = wpath^
        if h_file == UInt64(0) or h_file == _WIN32_INVALID_HANDLE_VALUE:
            return OsFileMapping()
        var li_size = Int64(0)
        comptime GetFileSizeExFn = def(UInt64, Int) thin abi("C") -> Int32
        var ok_sz = Pointer(to=fn_gfs).unsafe_bitcast[GetFileSizeExFn]()[unsafe_offset=0](
            h_file, Int(Pointer(to=li_size))
        ) != Int32(0)
        if not ok_sz or li_size <= Int64(0):
            _ = os_win32_close_handle(h_file)
            return OsFileMapping()
        var fl_protect = _WIN32_PAGE_READWRITE if writable else _WIN32_PAGE_READONLY
        comptime CreateMapFn = def(UInt64, Int, UInt32, UInt32, UInt32, Int) thin abi("C") -> UInt64
        var h_map = Pointer(to=fn_cfm).unsafe_bitcast[CreateMapFn]()[unsafe_offset=0](
            h_file, 0, fl_protect, UInt32(0), UInt32(0), 0
        )
        if h_map == UInt64(0):
            _ = os_win32_close_handle(h_file)
            return OsFileMapping()
        var map_access = _WIN32_FILE_MAP_WRITE if writable else _WIN32_FILE_MAP_READ
        comptime MapViewFn = def(UInt64, UInt32, UInt32, UInt32, Int) thin abi("C") -> Int
        var view = Pointer(to=fn_map).unsafe_bitcast[MapViewFn]()[unsafe_offset=0](
            h_map, map_access, UInt32(0), UInt32(0), 0
        )
        if view == 0:
            _ = os_win32_close_handle(h_map)
            _ = os_win32_close_handle(h_file)
            return OsFileMapping()
        return OsFileMapping(view, Int(li_size), h_map, h_file)
    else:
        var flags = Int32(2) if writable else Int32(0)  # O_RDWR : O_RDONLY
        var fd = open_path_fd(path, flags)
        if fd < 0:
            return OsFileMapping()
        var sz = _fstat_regular_size(fd)
        if sz <= 0:
            close_fd(fd)
            return OsFileMapping()
        var prot = Int32(3) if writable else Int32(1)  # PROT_READ|PROT_WRITE : PROT_READ
        var mflags = Int32(1) if writable else Int32(2)  # MAP_SHARED : MAP_PRIVATE
        var addr = external_call["mmap", Int](Int(0), Int(sz), prot, mflags, Int32(fd), Int(0))
        close_fd(fd)
        if addr == -1 or addr == 0:
            return OsFileMapping()
        return OsFileMapping(addr, sz, UInt64(0), UInt64(0))


def os_munmap_file(mut mapping: OsFileMapping) -> Bool:
    """Unmaps a file mapping returned by `os_mmap_file` and closes any Win32 handles."""
    if mapping.addr == 0 or mapping.size <= 0:
        return False
    var ok = False
    comptime if _IS_WINDOWS:
        var fn_unmap = _win32_proc(_W32_UNMAP_VIEW_OF_FILE)
        if fn_unmap != 0:
            comptime UnmapFn = def(Int) thin abi("C") -> Int32
            ok = Pointer(to=fn_unmap).unsafe_bitcast[UnmapFn]()[unsafe_offset=0](mapping.addr) != Int32(0)
        if mapping.mapping_handle != UInt64(0):
            _ = os_win32_close_handle(mapping.mapping_handle)
        if mapping.file_handle != UInt64(0):
            _ = os_win32_close_handle(mapping.file_handle)
    else:
        ok = external_call["munmap", Int32](mapping.addr, Int(mapping.size)) == Int32(0)
    mapping.addr = 0
    mapping.size = 0
    mapping.mapping_handle = 0
    mapping.file_handle = 0
    return ok


def os_munmap_file(addr: Int, size: Int) -> Bool:
    """Unmaps a file view by raw `(addr, size)` (Win32 `UnmapViewOfFile` vs POSIX `munmap`)."""
    if addr == 0 or size <= 0:
        return False
    comptime if _IS_WINDOWS:
        var fn_unmap = _win32_proc(_W32_UNMAP_VIEW_OF_FILE)
        if fn_unmap == 0:
            return False
        comptime UnmapFn = def(Int) thin abi("C") -> Int32
        return Pointer(to=fn_unmap).unsafe_bitcast[UnmapFn]()[unsafe_offset=0](addr) != Int32(0)
    else:
        return external_call["munmap", Int32](addr, Int(size)) == Int32(0)


def _utf8_to_utf16le_z(s: String) -> List[UInt16]:
    """Encodes a UTF-8 string into null-terminated UTF-16LE code units for Win32 `*W` APIs."""
    var out = List[UInt16](capacity=s.byte_length() + 1)
    var b = s.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        var c0 = UInt32(b[i])
        if c0 < 0x80:
            out.append(UInt16(c0))
            i += 1
        elif (c0 & 0xE0) == 0xC0 and i + 1 < n:
            var cp = ((c0 & 0x1F) << 6) | (UInt32(b[i + 1]) & 0x3F)
            out.append(UInt16(cp))
            i += 2
        elif (c0 & 0xF0) == 0xE0 and i + 2 < n:
            var cp = ((c0 & 0x0F) << 12) | ((UInt32(b[i + 1]) & 0x3F) << 6) | (UInt32(b[i + 2]) & 0x3F)
            out.append(UInt16(cp))
            i += 3
        elif (c0 & 0xF8) == 0xF0 and i + 3 < n:
            var cp = (
                ((c0 & 0x07) << 18)
                | ((UInt32(b[i + 1]) & 0x3F) << 12)
                | ((UInt32(b[i + 2]) & 0x3F) << 6)
                | (UInt32(b[i + 3]) & 0x3F)
            ) - 0x10000
            out.append(UInt16(0xD800 | (cp >> 10)))
            out.append(UInt16(0xDC00 | (cp & 0x3FF)))
            i += 4
        else:
            out.append(UInt16(0xFFFD))
            i += 1
    out.append(UInt16(0))
    return out^


def os_virtual_alloc(size: Int) -> Int:
    """Allocates zeroed virtual memory pages (Win32 `VirtualAlloc` vs POSIX `mmap(MAP_ANON)`)."""
    if size <= 0:
        return 0
    comptime if _IS_WINDOWS:
        var fn_alloc = _win32_proc(_W32_VIRTUAL_ALLOC)
        if fn_alloc == 0:
            return 0
        comptime VirtualAllocFn = def(Int, Int, UInt32, UInt32) thin abi("C") -> Int
        return Pointer(to=fn_alloc).unsafe_bitcast[VirtualAllocFn]()[unsafe_offset=0](
            0, size, _WIN32_MEM_COMMIT_RESERVE, _WIN32_PAGE_READWRITE
        )
    else:
        comptime _MAP_ANON_FLAGS: Int32 = 0x1002 if CompilationTarget.is_macos() else 0x22
        var addr = external_call["mmap", Int](
            Int(0), Int(size), Int32(3), _MAP_ANON_FLAGS, Int32(-1), Int(0)
        )
        if addr == -1 or addr == 0:
            return 0
        return addr


def os_virtual_free(ptr: Int, size: Int) -> Bool:
    """Releases virtual memory allocated by `os_virtual_alloc` (Win32 `VirtualFree` vs POSIX `munmap`)."""
    if ptr == 0:
        return False
    comptime if _IS_WINDOWS:
        var fn_free = _win32_proc(_W32_VIRTUAL_FREE)
        if fn_free == 0:
            return False
        comptime VirtualFreeFn = def(Int, Int, UInt32) thin abi("C") -> Int32
        return Pointer(to=fn_free).unsafe_bitcast[VirtualFreeFn]()[unsafe_offset=0](
            ptr, 0, _WIN32_MEM_RELEASE
        ) != Int32(0)
    else:
        return external_call["munmap", Int32](ptr, Int(max(1, size))) == Int32(0)


def os_wait_on_address(addr: Int, compare_val: UInt32, timeout_ms: Int = -1) -> Bool:
    """Blocks until `*UInt32(addr) != compare_val` or timeout (Win32 `WaitOnAddress` vs Linux `futex` / Darwin sleep)."""
    if addr == 0:
        return False
    comptime if _IS_WINDOWS:
        var fn_wait = _win32_proc(_W32_WAIT_ON_ADDR)
        if fn_wait == 0:
            return False
        var cmp_local = compare_val
        var dw_ms = UInt32(0xFFFFFFFF) if timeout_ms < 0 else UInt32(timeout_ms)
        comptime WaitAddrFn = def(Int, Int, Int, UInt32) thin abi("C") -> Int32
        return Pointer(to=fn_wait).unsafe_bitcast[WaitAddrFn]()[unsafe_offset=0](
            addr, Int(Pointer(to=cmp_local)), 4, dw_ms
        ) != Int32(0)
    elif CompilationTarget.is_linux():
        comptime _SYS_FUTEX_OS: Int = 202 if CompilationTarget.is_x86() else 98
        comptime _FUTEX_WAIT_PRIVATE: Int = 128
        if timeout_ms >= 0:
            var ts = SIMD[DType.int64, 2](Int64(timeout_ms // 1000), Int64((timeout_ms % 1000) * 1000000))
            var rc = external_call["syscall", Int](
                _SYS_FUTEX_OS, addr, _FUTEX_WAIT_PRIVATE, Int(compare_val), Int(Pointer(to=ts)), Int(0), Int(0)
            )
            _ = ts[1]
            return rc == 0
        var rc = external_call["syscall", Int](
            _SYS_FUTEX_OS, addr, _FUTEX_WAIT_PRIVATE, Int(compare_val), Int(0), Int(0), Int(0)
        )
        return rc == 0
    else:
        # macOS/iOS fallback: check value and yield briefly if still equal.
        var cur = Pointer[UInt32, origin=ImmutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0]
        if cur != compare_val:
            return True
        os_sleep_ms(1 if timeout_ms < 0 else min(1, timeout_ms))
        return Pointer[UInt32, origin=ImmutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0] != compare_val


def os_wake_address_single(addr: Int) -> Bool:
    """Wakes one thread blocked in `os_wait_on_address` (Win32 `WakeByAddressSingle` vs Linux `futex` wake)."""
    if addr == 0:
        return False
    comptime if _IS_WINDOWS:
        var fn_wake = _win32_proc(_W32_WAKE_ADDR_SINGLE)
        if fn_wake == 0:
            return False
        comptime WakeAddrFn = def(Int) thin abi("C") -> None
        Pointer(to=fn_wake).unsafe_bitcast[WakeAddrFn]()[unsafe_offset=0](addr)
        return True
    elif CompilationTarget.is_linux():
        comptime _SYS_FUTEX_OS: Int = 202 if CompilationTarget.is_x86() else 98
        comptime _FUTEX_WAKE_PRIVATE: Int = 129
        var rc = external_call["syscall", Int](
            _SYS_FUTEX_OS, addr, _FUTEX_WAKE_PRIVATE, Int(1), Int(0), Int(0), Int(0)
        )
        return rc >= 0
    else:
        return True


def os_wake_address_all(addr: Int) -> Bool:
    """Wakes all threads blocked in `os_wait_on_address` (Win32 `WakeByAddressAll` vs Linux `futex` wake)."""
    if addr == 0:
        return False
    comptime if _IS_WINDOWS:
        var fn_wake = _win32_proc(_W32_WAKE_ADDR_ALL)
        if fn_wake == 0:
            return False
        comptime WakeAddrFn = def(Int) thin abi("C") -> None
        Pointer(to=fn_wake).unsafe_bitcast[WakeAddrFn]()[unsafe_offset=0](addr)
        return True
    elif CompilationTarget.is_linux():
        comptime _SYS_FUTEX_OS: Int = 202 if CompilationTarget.is_x86() else 98
        comptime _FUTEX_WAKE_PRIVATE: Int = 129
        var rc = external_call["syscall", Int](
            _SYS_FUTEX_OS, addr, _FUTEX_WAKE_PRIVATE, Int(0x7FFFFFFF), Int(0), Int(0), Int(0)
        )
        return rc >= 0
    else:
        return True


def os_win32_create_file_w(path: String, write_mode: Bool = False) -> UInt64:
    """Opens a file via Win32 `CreateFileW` (UTF-16LE) on Windows, returning a HANDLE or 0 on error/non-Windows."""
    if path.byte_length() == 0:
        return UInt64(0)
    comptime if _IS_WINDOWS:
        var fn_create = _win32_proc(_W32_CREATE_FILE_W)
        if fn_create == 0:
            return UInt64(0)
        var wpath = _utf8_to_utf16le_z(path)
        var access = _WIN32_GENERIC_WRITE if write_mode else _WIN32_GENERIC_READ
        var disp = _WIN32_CREATE_ALWAYS if write_mode else _WIN32_OPEN_EXISTING
        comptime CreateFileWFn = def(Int, UInt32, UInt32, Int, UInt32, UInt32, UInt64) thin abi("C") -> UInt64
        var h = Pointer(to=fn_create).unsafe_bitcast[CreateFileWFn]()[unsafe_offset=0](
            Int(wpath.unsafe_ptr()),
            access,
            _WIN32_FILE_SHARE_READ,
            0,
            disp,
            _WIN32_FILE_ATTRIBUTE_NORMAL,
            UInt64(0),
        )
        _ = wpath^
        if h == _WIN32_INVALID_HANDLE_VALUE:
            return UInt64(0)
        return h
    else:
        _ = write_mode
        return UInt64(0)


def os_win32_close_handle(handle: UInt64) -> Bool:
    """Closes a Win32 HANDLE via `kernel32.dll::CloseHandle` on Windows."""
    if handle == UInt64(0) or handle == _WIN32_INVALID_HANDLE_VALUE:
        return False
    comptime if _IS_WINDOWS:
        var fn_close = _win32_proc(_W32_CLOSE_HANDLE)
        if fn_close == 0:
            return False
        comptime CloseFn = def(UInt64) thin abi("C") -> Int32
        return Pointer(to=fn_close).unsafe_bitcast[CloseFn]()[unsafe_offset=0](handle) != Int32(0)
    else:
        return False


def read_bytes(path: String) -> List[UInt8]:
    comptime if _IS_WINDOWS:
        var size = file_size(path)
        if size <= 0:
            return List[UInt8]()
        return read_at(path, 0, size)
    else:
        var fd = open_read(path)
        if fd < 0:
            return List[UInt8]()
        var size = _fstat_regular_size(fd)
        if size <= 0:
            close_fd(fd)
            return List[UInt8]()
        var data = List[UInt8](length=size, fill=0)
        var offset = 0
        while offset < size:
            var count = Int(external_call["read", Int64](Int32(fd), data.unsafe_ptr().unsafe_offset(offset), Int64(size - offset)))
            if count < 0 and last_errno() == EINTR:
                continue  # a signal interrupted the read; the file itself is fine
            if count <= 0:
                close_fd(fd)
                return List[UInt8]()
            offset += count
        close_fd(fd)
        return data^


def read_stream(path: String, capacity: Int = 1048576) -> List[UInt8]:
    comptime if _IS_WINDOWS:
        var h = os_win32_create_file_w(path, False)
        if h == UInt64(0):
            return List[UInt8]()
        var fn_read = _win32_proc(_W32_READ_FILE)
        var data = List[UInt8]()
        if fn_read != 0:
            var buffer = List[UInt8](length=4096, fill=0)
            comptime ReadFileFn = def(UInt64, Int, UInt32, Int, Int) thin abi("C") -> Int32
            while len(data) < capacity:
                var wanted = min(len(buffer), capacity - len(data))
                var got = UInt32(0)
                var ok = Pointer(to=fn_read).unsafe_bitcast[ReadFileFn]()[unsafe_offset=0](
                    h, Int(buffer.unsafe_ptr()), UInt32(wanted), Int(Pointer(to=got)), 0
                ) != Int32(0)
                if not ok or got == UInt32(0):
                    break
                for index in range(Int(got)):
                    data.append(buffer[index])
            _ = buffer^
        _ = os_win32_close_handle(h)
        return data^
    else:
        var fd = open_read(path)
        if fd < 0:
            return List[UInt8]()
        var data = List[UInt8]()
        var buffer = List[UInt8](length=4096, fill=0)
        while len(data) < capacity:
            var wanted = min(len(buffer), capacity - len(data))
            var count = Int(external_call["read", Int64](Int32(fd), buffer.unsafe_ptr(), Int64(wanted)))
            if count <= 0:
                break
            for index in range(count):
                data.append(buffer[index])
        close_fd(fd)
        return data^


def write_bytes(path: String, mut data: List[UInt8]) -> Bool:
    comptime if _IS_WINDOWS:
        var h = os_win32_create_file_w(path, True)
        if h == UInt64(0):
            return False
        var fn_write = _win32_proc(_W32_WRITE_FILE)
        var ok = fn_write != 0
        if ok:
            comptime WriteFileFn = def(UInt64, Int, UInt32, Int, Int) thin abi("C") -> Int32
            var offset = 0
            while offset < len(data):
                var chunk = min(len(data) - offset, 0x40000000)
                var written = UInt32(0)
                if Pointer(to=fn_write).unsafe_bitcast[WriteFileFn]()[unsafe_offset=0](
                    h, Int(data.unsafe_ptr().unsafe_offset(offset)), UInt32(chunk), Int(Pointer(to=written)), 0
                ) == Int32(0) or written == UInt32(0):
                    ok = False
                    break
                offset += Int(written)
        _ = os_win32_close_handle(h)
        return ok
    else:
        var fd = open_write(path)
        if fd < 0:
            return False
        var offset = 0
        while offset < len(data):
            var count = Int(external_call["write", Int64](Int32(fd), data.unsafe_ptr().unsafe_offset(offset), Int64(len(data) - offset)))
            if count < 0 and last_errno() == EINTR:
                continue  # a signal interrupted the write; retry the rest
            if count <= 0:
                close_fd(fd)
                return False
            offset += count
        close_fd(fd)
        return True


def write_save(mut path: String, mut data: List[Int32]) -> Bool:
    var bytes = List[UInt8](length=len(data) * 4, fill=0)
    for index in range(len(data)):
        var value = UInt32(data[index])
        bytes[index * 4] = UInt8(value & 255)
        bytes[index * 4 + 1] = UInt8((value >> 8) & 255)
        bytes[index * 4 + 2] = UInt8((value >> 16) & 255)
        bytes[index * 4 + 3] = UInt8((value >> 24) & 255)
    return write_bytes(path, bytes)


def read_save_count(mut path: String) -> Int:
    var size = file_size(path)
    if size < 0:
        return 0
    return size // 4


def read_save(mut path: String, count: Int) -> List[Int32]:
    var bytes = read_bytes(path)
    if count < 0 or len(bytes) < count * 4:
        return List[Int32]()
    var data = List[Int32](length=count, fill=0)
    for index in range(count):
        var offset = index * 4
        var value = UInt32(bytes[offset]) | (UInt32(bytes[offset + 1]) << 8) | (UInt32(bytes[offset + 2]) << 16) | (UInt32(bytes[offset + 3]) << 24)
        data[index] = Int32(value)
    return data^


def process_status_bytes(field: String) -> UInt64:
    """A "Name:  1234 kB" line of /proc/self/status, in bytes; 0 if missing (Linux-only)."""
    comptime if not CompilationTarget.is_linux():
        _ = field
        return UInt64(0)
    else:
        var data = read_stream("/proc/self/status")
        var name = field.as_bytes()
        var length = len(name)
        var index = 0
        while index + length < len(data):
            var matches = index == 0 or data[index - 1] == 10
            if matches:
                for offset in range(length):
                    if data[index + offset] != name[offset]:
                        matches = False
                        break
            if matches and data[index + length] == 58:
                index += length + 1
                var value = UInt64(0)
                while index < len(data) and (data[index] == 32 or data[index] == 9):
                    index += 1
                while index < len(data) and data[index] >= 48 and data[index] <= 57:
                    value = value * 10 + UInt64(data[index] - 48)
                    index += 1
                return value * 1024
            index += 1
        return 0


def process_rss_bytes() -> UInt64:
    return process_status_bytes("VmRSS")


def process_peak_rss_bytes() -> UInt64:
    """The most resident memory this process has had (VmHWM)."""
    return process_status_bytes("VmHWM")


# ==============================================================================
# D3: Non-Blocking POSIX IPv4 UDP Datagram Sockets & Deterministic Lockstep Peer
# ==============================================================================

def _darwin_arm64_fcntl(fd: Int32, cmd: Int32, arg: Int) -> Int32:
    """Calls variadic Darwin `fcntl(fd, cmd, ...)` with 3rd arg on stack per arm64-apple-darwin ABI."""
    comptime if CompilationTarget.is_macos() and not CompilationTarget.is_x86():
        var lib = dl_open("/usr/lib/libSystem.B.dylib")
        if lib == 0:
            return -1
        var fn_addr = dl_sym(lib, "fcntl")
        if fn_addr == 0:
            _ = dl_close(lib)
            return -1
        var res = inlined_assembly[
            "mov x0, $1\nmov x1, $2\nsub sp, sp, #16\nstr $3, [sp]\nblr $4\nadd sp, sp, #16\nmov $0, x0",
            Int64,
            constraints="=&r,r,r,r,r,~{x0},~{x1},~{x2},~{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{lr},~{memory},~{cc}",
            has_side_effect=True,
        ](Int64(fd), Int64(cmd), Int64(arg), fn_addr)
        _ = dl_close(lib)
        return Int32(res)
    else:
        _ = fd
        _ = cmd
        _ = arg
        return -1


comptime _AF_INET: Int32 = 2
comptime _SOCK_DGRAM_NONBLOCK: Int32 = 2 | 2048  # SOCK_DGRAM (2) | SOCK_NONBLOCK (04000)


def _fill_sockaddr_in(mut addr: List[UInt8], ip_a: Int, ip_b: Int, ip_c: Int, ip_d: Int, port: Int):
    for i in range(16):
        addr[i] = 0
    comptime if CompilationTarget.is_macos():
        addr[0] = 16  # sin_len
        addr[1] = UInt8(_AF_INET)
    else:
        addr[0] = UInt8(_AF_INET)
    addr[2] = UInt8((port >> 8) & 255)
    addr[3] = UInt8(port & 255)
    addr[4] = UInt8(ip_a & 255)
    addr[5] = UInt8(ip_b & 255)
    addr[6] = UInt8(ip_c & 255)
    addr[7] = UInt8(ip_d & 255)


def udp_open_nonblocking(bind_port: Int = 0, loopback_only: Bool = False) -> Tuple[Int, Int]:
    """Opens a non-blocking IPv4 UDP socket bound to `bind_port` (`0` = ephemeral).
    Returns `(fd, bound_port)`, or `(-1, 0)` on failure."""
    comptime if _IS_WINDOWS:
        _ = bind_port
        _ = loopback_only
        return (-1, 0)
    else:
        comptime socket_type: Int32 = 2 if CompilationTarget.is_macos() else _SOCK_DGRAM_NONBLOCK
        var fd = Int(external_call["socket", Int32](_AF_INET, socket_type, Int32(0)))
        if fd < 0:
            return (-1, 0)
        comptime if CompilationTarget.is_macos():
            # Set O_NONBLOCK on the newly opened descriptor (Darwin has no SOCK_NONBLOCK).
            var rc: Int32
            comptime if CompilationTarget.is_x86():
                rc = external_call["fcntl", Int32](Int32(fd), Int32(4), Int32(4))
            else:
                rc = _darwin_arm64_fcntl(Int32(fd), 4, 4)
            if rc < 0:
                close_fd(fd)
                return (-1, 0)
        comptime sol_socket: Int32 = 0xffff if CompilationTarget.is_macos() else 1
        comptime so_reuseaddr: Int32 = 4 if CompilationTarget.is_macos() else 2
        var opt_buf = List[Int32](length=1, fill=1)
        _ = external_call["setsockopt", Int32](Int32(fd), sol_socket, so_reuseaddr, opt_buf.unsafe_ptr(), UInt32(4))
        _ = len(opt_buf)
        var addr = List[UInt8](length=16, fill=0)
        if loopback_only:
            _fill_sockaddr_in(addr, 127, 0, 0, 1, bind_port)
        else:
            _fill_sockaddr_in(addr, 0, 0, 0, 0, bind_port)
        var rc = external_call["bind", Int32](Int32(fd), addr.unsafe_ptr(), UInt32(16))
        _ = len(addr)
        if rc < 0:
            close_fd(fd)
            return (-1, 0)
        var name_addr = List[UInt8](length=16, fill=0)
        var addr_len_buf = List[UInt32](length=1, fill=16)
        var grc = external_call["getsockname", Int32](Int32(fd), name_addr.unsafe_ptr(), addr_len_buf.unsafe_ptr())
        _ = len(addr_len_buf)
        var actual_port = bind_port
        if grc == 0:
            actual_port = (Int(name_addr[2]) << 8) | Int(name_addr[3])
        _ = len(name_addr)
        return (fd, actual_port)


def udp_send_ipv4(fd: Int, ip_a: Int, ip_b: Int, ip_c: Int, ip_d: Int, port: Int, payload: List[UInt8]) -> Int:
    """Sends a single non-blocking UDP datagram to `ip_a.ip_b.ip_c.ip_d:port`."""
    if fd < 0 or port <= 0 or len(payload) == 0:
        return -1
    comptime if _IS_WINDOWS:
        _ = ip_a
        _ = ip_b
        _ = ip_c
        _ = ip_d
        return -1
    else:
        var addr = List[UInt8](length=16, fill=0)
        _fill_sockaddr_in(addr, ip_a, ip_b, ip_c, ip_d, port)
        var n_bytes = len(payload)
        var sent = Int(
            external_call["sendto", Int64](
                Int32(fd),
                payload.unsafe_ptr(),
                Int64(n_bytes),
                Int32(0x80000 if CompilationTarget.is_macos() else 0x4000),  # MSG_NOSIGNAL
                addr.unsafe_ptr(),
                UInt32(16),
            )
        )
        _ = len(payload)
        _ = len(addr)
        return sent


def udp_recv_nonblocking(fd: Int, max_bytes: Int = 512) -> List[UInt8]:
    """Polls `fd` for one incoming UDP datagram without blocking; returns empty list on `EAGAIN`."""
    if fd < 0 or max_bytes <= 0:
        return List[UInt8]()
    comptime if _IS_WINDOWS:
        return List[UInt8]()
    else:
        var buf = List[UInt8](length=max_bytes, fill=0)
        var src_addr = List[UInt8](length=16, fill=0)
        var addr_len_buf = List[UInt32](length=1, fill=16)
        var got = Int(
            external_call["recvfrom", Int64](
                Int32(fd),
                buf.unsafe_ptr(),
                Int64(max_bytes),
                Int32(0x80 if CompilationTarget.is_macos() else 0x40),  # MSG_DONTWAIT
                src_addr.unsafe_ptr(),
                addr_len_buf.unsafe_ptr(),
            )
        )
        _ = len(src_addr)
        _ = len(addr_len_buf)
        if got <= 0:
            _ = len(buf)
            return List[UInt8]()
        var out = List[UInt8](capacity=got)
        for i in range(got):
            out.append(buf[i])
        _ = len(buf)
        return out^


comptime LOCKSTEP_MAGIC: UInt32 = 0x50534B4C  # "LKSP"


struct LockstepFrame(Copyable, Movable):
    var tick: Int
    var state_hash: UInt64
    var input_bytes: List[UInt8]

    def __init__(out self, tick: Int = -1, state_hash: UInt64 = 0):
        self.tick = tick
        self.state_hash = state_hash
        self.input_bytes = List[UInt8]()


struct LockstepPeer(Movable):
    """Deterministic 2-player UDP lockstep transport exchanging `(tick, FNV-64 state_hash, input_bytes)`
    frames with automatic per-tick state-hash desynchronization verification."""
    var fd: Int
    var local_port: Int
    var peer_ip_a: Int
    var peer_ip_b: Int
    var peer_ip_c: Int
    var peer_ip_d: Int
    var peer_port: Int
    var packets_sent: Int
    var packets_received: Int
    var desync_detected: Bool
    var desync_tick: Int
    var local_ticks: List[Int]
    var local_hashes: List[UInt64]
    var remote_frames: List[LockstepFrame]

    def __init__(out self):
        self.fd = -1
        self.local_port = 0
        self.peer_ip_a = 127
        self.peer_ip_b = 0
        self.peer_ip_c = 0
        self.peer_ip_d = 1
        self.peer_port = 0
        self.packets_sent = 0
        self.packets_received = 0
        self.desync_detected = False
        self.desync_tick = -1
        self.local_ticks = List[Int]()
        self.local_hashes = List[UInt64]()
        self.remote_frames = List[LockstepFrame]()

    def __moveinit__(out self, deinit existing: Self):
        self.fd = existing.fd
        self.local_port = existing.local_port
        self.peer_ip_a = existing.peer_ip_a
        self.peer_ip_b = existing.peer_ip_b
        self.peer_ip_c = existing.peer_ip_c
        self.peer_ip_d = existing.peer_ip_d
        self.peer_port = existing.peer_port
        self.packets_sent = existing.packets_sent
        self.packets_received = existing.packets_received
        self.desync_detected = existing.desync_detected
        self.desync_tick = existing.desync_tick
        self.local_ticks = existing.local_ticks^
        self.local_hashes = existing.local_hashes^
        self.remote_frames = existing.remote_frames^
        existing.fd = -1
        existing.local_port = 0

    def __deinit__(deinit self):
        self.close()

    def open(mut self, bind_port: Int = 0, loopback_only: Bool = False) -> Bool:
        self.close()
        var res = udp_open_nonblocking(bind_port, loopback_only)
        self.fd = res[0]
        self.local_port = res[1]
        return self.fd >= 0

    def set_peer(mut self, ip_a: Int, ip_b: Int, ip_c: Int, ip_d: Int, port: Int):
        self.peer_ip_a = ip_a
        self.peer_ip_b = ip_b
        self.peer_ip_c = ip_c
        self.peer_ip_d = ip_d
        self.peer_port = port

    def close(mut self):
        if self.fd >= 0:
            close_fd(self.fd)
            self.fd = -1
            self.local_port = 0

    def _verify_tick_hash(mut self, tick: Int, local_h: UInt64, remote_h: UInt64):
        if local_h != 0 and remote_h != 0 and local_h != remote_h:
            self.desync_detected = True
            if self.desync_tick < 0:
                self.desync_tick = tick

    def record_local_hash(mut self, tick: Int, state_hash: UInt64):
        for i in range(len(self.local_ticks)):
            if self.local_ticks[i] == tick:
                self.local_hashes[i] = state_hash
                for r in range(len(self.remote_frames)):
                    if self.remote_frames[r].tick == tick:
                        self._verify_tick_hash(tick, state_hash, self.remote_frames[r].state_hash)
                return
        if len(self.local_ticks) >= 256:
            _ = self.local_ticks.pop(0)
            _ = self.local_hashes.pop(0)
        self.local_ticks.append(tick)
        self.local_hashes.append(state_hash)
        for r in range(len(self.remote_frames)):
            if self.remote_frames[r].tick == tick:
                self._verify_tick_hash(tick, state_hash, self.remote_frames[r].state_hash)

    def send_tick(mut self, tick: Int, state_hash: UInt64, input_bytes: List[UInt8]) -> Bool:
        if self.fd < 0 or self.peer_port <= 0:
            return False
        self.record_local_hash(tick, state_hash)
        var pkt = List[UInt8](capacity=18 + len(input_bytes))
        var m = LOCKSTEP_MAGIC
        for s in range(4):
            pkt.append(UInt8((m >> UInt32(s * 8)) & 255))
        var t32 = UInt32(tick)
        for s in range(4):
            pkt.append(UInt8((t32 >> UInt32(s * 8)) & 255))
        for s in range(8):
            pkt.append(UInt8((state_hash >> UInt64(s * 8)) & 255))
        var ilen = min(240, len(input_bytes))
        pkt.append(UInt8(ilen & 255))
        pkt.append(UInt8((ilen >> 8) & 255))
        for i in range(ilen):
            pkt.append(input_bytes[i])
        var sent = udp_send_ipv4(
            self.fd, self.peer_ip_a, self.peer_ip_b, self.peer_ip_c, self.peer_ip_d, self.peer_port, pkt
        )
        if sent == len(pkt):
            self.packets_sent += 1
            return True
        return False

    def poll_incoming(mut self) -> Int:
        if self.fd < 0:
            return 0
        var count = 0
        for _ in range(32):
            var raw = udp_recv_nonblocking(self.fd, 512)
            if len(raw) < 18:
                break
            var magic = (
                UInt32(raw[0])
                | (UInt32(raw[1]) << 8)
                | (UInt32(raw[2]) << 16)
                | (UInt32(raw[3]) << 24)
            )
            if magic != LOCKSTEP_MAGIC:
                continue
            var tick = Int(
                UInt32(raw[4])
                | (UInt32(raw[5]) << 8)
                | (UInt32(raw[6]) << 16)
                | (UInt32(raw[7]) << 24)
            )
            var r_hash = UInt64(0)
            for s in range(8):
                r_hash |= UInt64(raw[8 + s]) << UInt64(s * 8)
            var ilen = Int(raw[16]) | (Int(raw[17]) << 8)
            if 18 + ilen > len(raw):
                continue
            var frame = LockstepFrame(tick, r_hash)
            frame.input_bytes.reserve(ilen)
            for i in range(ilen):
                frame.input_bytes.append(raw[18 + i])
            self.packets_received += 1
            count += 1
            var replaced = False
            for r in range(len(self.remote_frames)):
                if self.remote_frames[r].tick == tick:
                    self.remote_frames[r] = frame.copy()
                    replaced = True
                    break
            if not replaced:
                if len(self.remote_frames) >= 256:
                    _ = self.remote_frames.pop(0)
                self.remote_frames.append(frame^)
            for l_i in range(len(self.local_ticks)):
                if self.local_ticks[l_i] == tick:
                    self._verify_tick_hash(tick, self.local_hashes[l_i], r_hash)
                    break
        return count

    def try_consume_tick(mut self, tick: Int) -> Tuple[Bool, List[UInt8]]:
        _ = self.poll_incoming()
        for r in range(len(self.remote_frames)):
            if self.remote_frames[r].tick == tick:
                return (True, self.remote_frames[r].input_bytes.copy())
        return (False, List[UInt8]())


# ==============================================================================
# V9 C3: Zero-Dependency Linux Joystick / HOTAS Polling (/dev/input/js0..js3)
# ==============================================================================

comptime JS_EVENT_BUTTON: UInt8 = 0x01
comptime JS_EVENT_AXIS: UInt8 = 0x02
comptime JS_EVENT_INIT: UInt8 = 0x80
comptime GAMEPAD_MAX_AXES: Int = 16
comptime GAMEPAD_MAX_BUTTONS: Int = 32


struct LinuxGamepad(Movable):
    """Legacy joystick packet parser & deadzone/curve shaper; device polling retired in favor of `flint.input.evdev.EvdevHub`."""
    var fd: Int
    var device_index: Int
    var connected: Bool
    var deadzone: Float32
    var curve_power: Float32
    var axes: List[Float32]
    var buttons: List[Bool]
    var prev_buttons: List[Bool]
    var events_processed: Int

    def __init__(out self, deadzone: Float32 = 0.12, curve_power: Float32 = 1.55):
        self.fd = -1
        self.device_index = -1
        self.connected = False
        var safe_dz = deadzone if isfinite(deadzone) else Float32(0.12)
        var safe_cp = curve_power if isfinite(curve_power) else Float32(1.55)
        self.deadzone = max(Float32(0.0), min(Float32(0.65), safe_dz))
        self.curve_power = max(Float32(1.0), min(Float32(3.0), safe_cp))
        self.axes = List[Float32](length=GAMEPAD_MAX_AXES, fill=0.0)
        self.buttons = List[Bool](length=GAMEPAD_MAX_BUTTONS, fill=False)
        self.prev_buttons = List[Bool](length=GAMEPAD_MAX_BUTTONS, fill=False)
        self.events_processed = 0

    def __moveinit__(out self, deinit existing: Self):
        self.fd = existing.fd
        self.device_index = existing.device_index
        self.connected = existing.connected
        self.deadzone = existing.deadzone
        self.curve_power = existing.curve_power
        self.axes = existing.axes^
        self.buttons = existing.buttons^
        self.prev_buttons = existing.prev_buttons^
        self.events_processed = existing.events_processed
        existing.fd = -1
        existing.device_index = -1
        existing.connected = False

    def __deinit__(deinit self):
        self.close()

    def open_first_available(mut self) -> Bool:
        """Legacy joystick device opening is retired; use `EvdevHub` (`/dev/input/event*`)."""
        self.close()
        return False

    def close(mut self):
        if self.fd >= 0:
            close_fd(self.fd)
            self.fd = -1
        self.device_index = -1
        self.connected = False

    def begin_frame(mut self):
        for b in range(GAMEPAD_MAX_BUTTONS):
            self.prev_buttons[b] = self.buttons[b]

    def apply_js_event(mut self, ev_type: UInt8, number: UInt8, raw_value: Int16):
        var kind = ev_type & ~JS_EVENT_INIT
        var idx = Int(number)
        if kind == JS_EVENT_AXIS and idx >= 0 and idx < GAMEPAD_MAX_AXES:
            var norm = Float32(raw_value) / Float32(32767.0)
            self.axes[idx] = max(Float32(-1.0), min(Float32(1.0), norm))
            self.events_processed += 1
        elif kind == JS_EVENT_BUTTON and idx >= 0 and idx < GAMEPAD_MAX_BUTTONS:
            self.buttons[idx] = raw_value != 0
            self.events_processed += 1

    def parse_js_packet(mut self, pkt8: List[UInt8]) -> Bool:
        if len(pkt8) < 8:
            return False
        var raw_u16 = UInt16(pkt8[4]) | (UInt16(pkt8[5]) << 8)
        var raw_i16 = Int16(raw_u16)
        self.apply_js_event(pkt8[6], pkt8[7], raw_i16)
        return True

    def poll(mut self) -> Int:
        self.begin_frame()
        if self.fd < 0:
            return 0
        comptime if _IS_WINDOWS:
            return 0
        else:
            var buf = List[UInt8](length=64, fill=0)
            var got_events = 0
            for _ in range(16):
                var n = Int(external_call["read", Int64](Int32(self.fd), buf.unsafe_ptr(), Int64(64)))
                if n < 8:
                    if n < 0:
                        var err = last_errno()
                        if err != Int32(11) and err != EINTR:  # EAGAIN = 11
                            self.close()
                    break
                var off = 0
                while off + 8 <= n:
                    var raw_u16 = UInt16(buf[off + 4]) | (UInt16(buf[off + 5]) << 8)
                    self.apply_js_event(buf[off + 6], buf[off + 7], Int16(raw_u16))
                    got_events += 1
                    off += 8
            _ = len(buf)
            return got_events

    def axis_curved(self, axis_idx: Int) -> Float32:
        if axis_idx < 0 or axis_idx >= GAMEPAD_MAX_AXES:
            return 0.0
        var v = self.axes[axis_idx]
        var av = abs(v)
        if av <= self.deadzone:
            return 0.0
        var t = min(Float32(1.0), (av - self.deadzone) / max(Float32(0.01), Float32(1.0) - self.deadzone))
        # Fast smooth polynomial blend between linear (p=1) and quadratic/cubic stick precision
        var t2 = t * t
        var blend = max(Float32(0.0), min(Float32(1.0), (self.curve_power - Float32(1.0)) * Float32(0.5)))
        var shaped = t * (Float32(1.0) - blend) + (t2 * (Float32(0.65) + Float32(0.35) * t)) * blend
        return shaped if v >= Float32(0.0) else -shaped

    def button_down(self, btn_idx: Int) -> Bool:
        if btn_idx < 0 or btn_idx >= GAMEPAD_MAX_BUTTONS:
            return False
        return self.buttons[btn_idx]

    def button_pressed(self, btn_idx: Int) -> Bool:
        if btn_idx < 0 or btn_idx >= GAMEPAD_MAX_BUTTONS:
            return False
        return self.buttons[btn_idx] and not self.prev_buttons[btn_idx]


# ==============================================================================
# V9 D1: GGPO-Style 4-Player Deterministic Rollback Netcode (`RollbackPeer`)
# ==============================================================================

comptime ROLLBACK_MAGIC: UInt32 = 0x50424C52  # "RLBP"
comptime MAX_ROLLBACK_PLAYERS: Int = 4
comptime MAX_ROLLBACK_WINDOW: Int = 128


struct RollbackEndpoint(Copyable, Movable, ImplicitlyCopyable):
    var active: Bool
    var ip_a: Int
    var ip_b: Int
    var ip_c: Int
    var ip_d: Int
    var port: Int

    def __init__(out self, ip_a: Int = 127, ip_b: Int = 0, ip_c: Int = 0, ip_d: Int = 1, port: Int = 0, active: Bool = False):
        self.active = active
        self.ip_a = ip_a
        self.ip_b = ip_b
        self.ip_c = ip_c
        self.ip_d = ip_d
        self.port = port


struct RollbackSnapshot(Copyable, Movable):
    var tick: Int
    var state_hash: UInt64
    var state_bytes: List[UInt8]

    def __init__(out self, tick: Int = -1, state_hash: UInt64 = 0):
        self.tick = tick
        self.state_hash = state_hash
        self.state_bytes = List[UInt8]()


struct RollbackInputSlot(Copyable, Movable):
    var tick: Int
    var confirmed: Bool
    var state_hash: UInt64
    var data: List[UInt8]

    def __init__(out self, tick: Int = -1, confirmed: Bool = False, state_hash: UInt64 = 0):
        self.tick = tick
        self.confirmed = confirmed
        self.state_hash = state_hash
        self.data = List[UInt8]()


struct RollbackPeer(Movable):
    """GGPO-style up-to-4-player non-blocking UDP rollback peer:
    - Zero-input-delay local execution using last-confirmed remote input prediction
    - Automatic misprediction detection (`rollback_from_tick >= 0`) when late UDP packets arrive
    - Ring-buffer authoritative state snapshots (`save_snapshot` / `restore_snapshot_at_or_before`)
    - 4-way FNV-64 state-hash desync verification on confirmed ticks."""
    var fd: Int
    var local_port: Int
    var local_slot: Int
    var player_count: Int
    var endpoints: List[RollbackEndpoint]
    var history: List[List[RollbackInputSlot]]
    var last_confirmed_input: List[List[UInt8]]
    var snapshots: List[RollbackSnapshot]
    var packets_sent: Int
    var packets_received: Int
    var rollbacks_triggered: Int
    var rollback_from_tick: Int
    var desync_detected: Bool
    var desync_tick: Int

    def __init__(out self, local_slot: Int = 0, player_count: Int = 2, default_input_len: Int = 12):
        self.fd = -1
        self.local_port = 0
        self.local_slot = max(0, min(MAX_ROLLBACK_PLAYERS - 1, local_slot))
        self.player_count = max(1, min(MAX_ROLLBACK_PLAYERS, player_count))
        self.endpoints = List[RollbackEndpoint]()
        self.history = List[List[RollbackInputSlot]]()
        self.last_confirmed_input = List[List[UInt8]]()
        for _ in range(MAX_ROLLBACK_PLAYERS):
            self.endpoints.append(RollbackEndpoint())
            self.history.append(List[RollbackInputSlot]())
            self.last_confirmed_input.append(List[UInt8](length=max(1, default_input_len), fill=0))
        self.snapshots = List[RollbackSnapshot]()
        self.packets_sent = 0
        self.packets_received = 0
        self.rollbacks_triggered = 0
        self.rollback_from_tick = -1
        self.desync_detected = False
        self.desync_tick = -1

    def __moveinit__(out self, deinit existing: Self):
        self.fd = existing.fd
        self.local_port = existing.local_port
        self.local_slot = existing.local_slot
        self.player_count = existing.player_count
        self.endpoints = existing.endpoints^
        self.history = existing.history^
        self.last_confirmed_input = existing.last_confirmed_input^
        self.snapshots = existing.snapshots^
        self.packets_sent = existing.packets_sent
        self.packets_received = existing.packets_received
        self.rollbacks_triggered = existing.rollbacks_triggered
        self.rollback_from_tick = existing.rollback_from_tick
        self.desync_detected = existing.desync_detected
        self.desync_tick = existing.desync_tick
        existing.fd = -1
        existing.local_port = 0

    def __deinit__(deinit self):
        self.close()

    def open(mut self, bind_port: Int = 0, loopback_only: Bool = False) -> Bool:
        self.close()
        var res = udp_open_nonblocking(bind_port, loopback_only)
        self.fd = res[0]
        self.local_port = res[1]
        return self.fd >= 0

    def close(mut self):
        if self.fd >= 0:
            close_fd(self.fd)
            self.fd = -1
            self.local_port = 0

    def set_remote_endpoint(mut self, slot: Int, ip_a: Int, ip_b: Int, ip_c: Int, ip_d: Int, port: Int):
        if slot < 0 or slot >= MAX_ROLLBACK_PLAYERS or slot == self.local_slot:
            return
        self.endpoints[slot] = RollbackEndpoint(ip_a, ip_b, ip_c, ip_d, port, port > 0)
        if slot >= self.player_count:
            self.player_count = slot + 1

    @staticmethod
    def _inputs_equal(a: List[UInt8], b: List[UInt8]) -> Bool:
        if len(a) != len(b):
            return False
        for i in range(len(a)):
            if a[i] != b[i]:
                return False
        return True

    def _find_slot_entry(self, player: Int, tick: Int) -> Int:
        for i in range(len(self.history[player])):
            if self.history[player][i].tick == tick:
                return i
        return -1

    def _upsert_slot_entry(mut self, player: Int, tick: Int, confirmed: Bool, state_hash: UInt64, data: List[UInt8]):
        var idx = self._find_slot_entry(player, tick)
        if idx >= 0:
            self.history[player][idx].confirmed = confirmed
            if state_hash != 0:
                self.history[player][idx].state_hash = state_hash
            self.history[player][idx].data = data.copy()
            return
        if len(self.history[player]) >= MAX_ROLLBACK_WINDOW * 2:
            _ = self.history[player].pop(0)
        var entry = RollbackInputSlot(tick, confirmed, state_hash)
        entry.data = data.copy()
        self.history[player].append(entry^)

    def _verify_confirmed_hashes(mut self, tick: Int):
        var local_idx = self._find_slot_entry(self.local_slot, tick)
        if local_idx < 0:
            return
        var lh = self.history[self.local_slot][local_idx].state_hash
        if lh == 0:
            return
        for p in range(self.player_count):
            if p == self.local_slot:
                continue
            var r_idx = self._find_slot_entry(p, tick)
            if r_idx >= 0 and self.history[p][r_idx].confirmed:
                var rh = self.history[p][r_idx].state_hash
                if rh != 0 and rh != lh:
                    self.desync_detected = True
                    if self.desync_tick < 0 or tick < self.desync_tick:
                        self.desync_tick = tick

    def save_snapshot(mut self, tick: Int, state_hash: UInt64, state_bytes: List[UInt8]):
        var local_idx = self._find_slot_entry(self.local_slot, tick)
        if local_idx >= 0 and state_hash != 0:
            self.history[self.local_slot][local_idx].state_hash = state_hash
            self._verify_confirmed_hashes(tick)
        for i in range(len(self.snapshots)):
            if self.snapshots[i].tick == tick:
                self.snapshots[i].state_hash = state_hash
                self.snapshots[i].state_bytes = state_bytes.copy()
                return
        if len(self.snapshots) >= MAX_ROLLBACK_WINDOW:
            _ = self.snapshots.pop(0)
        var snap = RollbackSnapshot(tick, state_hash)
        snap.state_bytes = state_bytes.copy()
        self.snapshots.append(snap^)

    def restore_snapshot_at_or_before(self, target_tick: Int) -> Tuple[Int, List[UInt8]]:
        var best_idx = -1
        var best_tick = -1
        for i in range(len(self.snapshots)):
            var st = self.snapshots[i].tick
            if st <= target_tick and st > best_tick:
                best_tick = st
                best_idx = i
        if best_idx >= 0:
            return (best_tick, self.snapshots[best_idx].state_bytes.copy())
        return (-1, List[UInt8]())

    def broadcast_local_input(mut self, tick: Int, state_hash: UInt64, local_input: List[UInt8]) -> Int:
        self._upsert_slot_entry(self.local_slot, tick, True, state_hash, local_input)
        self.last_confirmed_input[self.local_slot] = local_input.copy()
        self._verify_confirmed_hashes(tick)
        if self.fd < 0:
            return 0
        var ilen = min(220, len(local_input))
        var pkt = List[UInt8](capacity=20 + ilen)
        var m = ROLLBACK_MAGIC
        for s in range(4):
            pkt.append(UInt8((m >> UInt32(s * 8)) & 255))
        pkt.append(UInt8(self.local_slot & 255))
        pkt.append(UInt8(ilen & 255))
        pkt.append(0)
        pkt.append(0)
        var t32 = UInt32(tick)
        for s in range(4):
            pkt.append(UInt8((t32 >> UInt32(s * 8)) & 255))
        for s in range(8):
            pkt.append(UInt8((state_hash >> UInt64(s * 8)) & 255))
        for i in range(ilen):
            pkt.append(local_input[i])
        var sent_peers = 0
        for p in range(self.player_count):
            if p == self.local_slot or not self.endpoints[p].active:
                continue
            var ep = self.endpoints[p]
            if udp_send_ipv4(self.fd, ep.ip_a, ep.ip_b, ep.ip_c, ep.ip_d, ep.port, pkt) == len(pkt):
                self.packets_sent += 1
                sent_peers += 1
        return sent_peers

    def poll_incoming(mut self) -> Int:
        if self.fd < 0:
            return 0
        var count = 0
        for _ in range(64):
            var raw = udp_recv_nonblocking(self.fd, 512)
            if len(raw) < 20:
                break
            var magic = (
                UInt32(raw[0])
                | (UInt32(raw[1]) << 8)
                | (UInt32(raw[2]) << 16)
                | (UInt32(raw[3]) << 24)
            )
            if magic != ROLLBACK_MAGIC:
                continue
            var sender = Int(raw[4])
            var ilen = Int(raw[5])
            if sender < 0 or sender >= self.player_count or sender == self.local_slot or 20 + ilen > len(raw):
                continue
            var tick = Int(
                UInt32(raw[8])
                | (UInt32(raw[9]) << 8)
                | (UInt32(raw[10]) << 16)
                | (UInt32(raw[11]) << 24)
            )
            var r_hash = UInt64(0)
            for s in range(8):
                r_hash |= UInt64(raw[12 + s]) << UInt64(s * 8)
            var inp = List[UInt8](capacity=ilen)
            for i in range(ilen):
                inp.append(raw[20 + i])
            self.packets_received += 1
            count += 1
            self.receive_authoritative_input(sender, tick, r_hash, inp)
        return count

    def receive_authoritative_input(mut self, sender: Int, tick: Int, r_hash: UInt64, inp: List[UInt8]):
        if sender < 0 or sender >= self.player_count or sender == self.local_slot:
            return
        var existing_idx = self._find_slot_entry(sender, tick)
        if existing_idx >= 0 and not self.history[sender][existing_idx].confirmed:
            if not Self._inputs_equal(self.history[sender][existing_idx].data, inp):
                if self.rollback_from_tick < 0 or tick < self.rollback_from_tick:
                    self.rollback_from_tick = tick
                self.rollbacks_triggered += 1
        self._upsert_slot_entry(sender, tick, True, r_hash, inp)
        self.last_confirmed_input[sender] = inp.copy()
        self._verify_confirmed_hashes(tick)

    def gather_tick_inputs(mut self, tick: Int) -> List[List[UInt8]]:
        """Returns 1 input byte-vector per active player `[0 .. player_count-1]` for `tick`.
        Remote slots without a confirmed packet for `tick` predict from `last_confirmed_input`."""
        _ = self.poll_incoming()
        var out = List[List[UInt8]]()
        for p in range(self.player_count):
            var idx = self._find_slot_entry(p, tick)
            if idx >= 0:
                out.append(self.history[p][idx].data.copy())
            else:
                var pred = self.last_confirmed_input[p].copy()
                self._upsert_slot_entry(p, tick, p == self.local_slot, 0, pred)
                out.append(pred^)
        return out^

    def consume_rollback_tick(mut self) -> Int:
        var t = self.rollback_from_tick
        self.rollback_from_tick = -1
        return t
