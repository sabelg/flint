"""dlopen/dlsym with the stdlib's own declarations.

A module may hold only one declaration per C symbol. The stdlib declares `dlopen` and
`dlsym` in std.ffi (its DLHandle, also used by std.python), so any code that also links
those (a Python extension built from Flint, for one) fails to build if Flint declares
them with different types. These helpers use exactly the stdlib's shapes and hand back
plain addresses, which is what the rest of Flint stores.
"""
from std.ffi import external_call
from std.sys.info import CompilationTarget

comptime RTLD_LAZY: Int32 = 1
comptime RTLD_NOW: Int32 = 2
comptime RTLD_LOCAL: Int32 = 0
comptime RTLD_GLOBAL: Int32 = 0x100

comptime _IS_WINDOWS: Bool = (not CompilationTarget.is_linux()) and (not CompilationTarget.is_macos())
comptime _Raw = Pointer[NoneType, MutUntrackedOrigin]
comptime _Handle = Optional[_Raw]


def _handle(address: Int) -> _Handle:
    if address == 0:
        return None
    return _Raw(unsafe_from_address=address)


def _address(handle: _Handle) -> Int:
    return Int(handle.value()) if handle else 0


def dl_open(var name: String, flags: Int32 = RTLD_NOW) -> Int:
    """The library's handle, or 0 if it can't be loaded (POSIX `dlopen` / Windows `LoadLibraryA`)."""
    var c_name = name.as_c_string_span()
    comptime if _IS_WINDOWS:
        _ = flags
        return external_call["LoadLibraryA", Int](Int(c_name.ptr()))
    else:
        return _address(external_call["dlopen", _Handle](_handle(Int(c_name.ptr())), flags))


def dl_sym(library: Int, var name: String) -> Int:
    """The symbol's address in `library`, or 0 (POSIX `dlsym` / Windows `GetProcAddress`)."""
    if library == 0:
        return 0
    var c_name = name.as_c_string_span()
    comptime if _IS_WINDOWS:
        return external_call["GetProcAddress", Int](library, Int(c_name.ptr()))
    else:
        return _address(external_call["dlsym", _Handle](_handle(library), c_name))


def dl_close(library: Int) -> Int32:
    """Closes a loaded library handle; returns 0 on success."""
    if library == 0:
        return 0
    comptime if _IS_WINDOWS:
        var ok = external_call["FreeLibrary", Int32](library)
        return Int32(0) if ok != 0 else Int32(-1)
    else:
        return external_call["dlclose", Int32](_handle(library))


def dl_error() -> String:
    """Returns the latest human-readable dynamic loader error, or empty."""
    comptime if _IS_WINDOWS:
        var code = external_call["GetLastError", UInt32]()
        return "Win32 error " + String(Int(code)) if code != 0 else String()
    else:
        var addr = _address(external_call["dlerror", _Handle]())
        if addr == 0:
            return String()
        var bytes = List[UInt8]()
        var at = addr
        while True:
            var b = Pointer[UInt8, origin=ImmutAnyOrigin](unsafe_from_address=at)[unsafe_offset=0]
            if b == 0:
                break
            bytes.append(b)
            at += 1
        return String(unsafe_from_utf8=bytes) if len(bytes) > 0 else String()
