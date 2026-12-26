"""The crash handler: a report, the log tail and the replay up to the crash.

`install_crash_handler` (after `start_log`) catches SIGSEGV, SIGBUS, SIGFPE,
SIGILL, SIGTRAP and SIGABRT on an alternate signal stack (`sigaltstack`), so
even a stack overflow is reported. Worker threads take their own stack with
`install_thread_stack`. On a crash the handler writes, into
`$XDG_STATE_HOME/<app>/crashes/<UTC time>-<pid>/` (default `flint`):

    crash.txt    the signal and faulting address, the reason (for a failed
                 check), build stamp and build id, tick, counters, registers,
                 the raw backtrace, console variables, the last log entries,
                 and the executable mappings for address symbolization
    replay.sdrp  the session's replay: every whole tick, then the input of the
                 tick that crashed with zero checksums

and prints `FLINT_CRASH <folder>` to stderr. Then it restores the default
action and lets the signal kill the process as it would have, core dump
included.

The handler allocates nothing. It uses raw system calls and the anchor's fixed
buffers (core/anchor.mojo); everything it copies (stamp, paths, console
variables, status) was put into the anchor beforehand by ordinary code.
`backtrace` is called once at install so its unwinder is loaded before any
crash.
"""
from std.ffi import external_call
from std.atomic import Atomic
from std.sys.info import CompilationTarget
from flint.core.anchor import (
    A_CHECK_FAILURES, A_CRASHED, A_ENSURE_FAILURES, A_GPU_HANGS, A_HANDLER_INSTALLED, A_HOT_RELOADS,
    A_LOG_DROPPED, A_LOG_FD, A_LOG_HEAD, A_NEXT_STACK, A_REPLAY_ACTIVE, A_REPLAY_BUFFER, A_REPLAY_COMMITTED,
    A_REPLAY_PENDING, A_REPLAY_TICKS, A_TICK, AT_FDCWD, FORMAT_BUFFER, FORMAT_BYTES, IS_X86, O_READ, O_WRONLY_CREATE_APPEND,
    O_WRONLY_CREATE_TRUNC, RawText, SCRATCH_FRAMES, SCRATCH_PATH, SCRATCH_SIGNAL, SCRATCH_PATH2, SCRATCH_READ, STACKS, STACK_BYTES,
    STACK_SLOTS, SYS_CLOSE, SYS_GETPID, SYS_GETTID, SYS_LINKAT, SYS_MKDIRAT, SYS_NANOSLEEP, SYS_OPENAT, SYS_READ, SYS_READLINKAT,
    SYS_TGKILL, SYS_WRITE, T_BUILD_ID, T_CVARS, T_EXE_PATH, T_FLIGHT_RECORDER, T_REASON, T_REPLAY_PATH, T_STAMP, T_STATE_DIR, T_STATUS,
    anchor_add, anchor_base, anchor_ready, atomic_word, c_string, load, set_text, store, sys, text_length, wall_seconds,
    write_utc,
)
from flint.core.build_info import build_stamp
from flint.core.log import LOG_ENTRIES, flush_log, format_entry, start_log
from flint.core.profiler import ProfileTimeline
from flint.platform.os import last_errno, os_sleep_ms, set_signal_action, read_bytes, write_bytes

comptime _CRASH_IS_MACOS: Bool = CompilationTarget.is_macos()
comptime _CRASH_IS_WINDOWS: Bool = (not CompilationTarget.is_linux()) and (not CompilationTarget.is_macos())
comptime CrashHandler = def(Int32, Int, Int) abi("C") thin -> None
comptime WinExceptionFilter = def(Int) abi("C") thin -> Int32
comptime SIGILL: Int = 4
comptime SIGTRAP: Int = 5
comptime SIGABRT: Int = 6
comptime LINUX_SIGBUS: Int = 7
comptime MACOS_SIGBUS: Int = 10
comptime SIGBUS: Int = MACOS_SIGBUS if _CRASH_IS_MACOS else LINUX_SIGBUS
comptime SIGFPE: Int = 8
comptime SIGSEGV: Int = 11
comptime LINUX_SA_SIGINFO: Int = 4
comptime MACOS_SA_SIGINFO: Int = 0x40
comptime SA_SIGINFO: Int = MACOS_SA_SIGINFO if _CRASH_IS_MACOS else LINUX_SA_SIGINFO
comptime LINUX_SA_ONSTACK: Int = 0x08000000
comptime MACOS_SA_ONSTACK: Int = 0x0001
comptime SA_ONSTACK: Int = MACOS_SA_ONSTACK if _CRASH_IS_MACOS else LINUX_SA_ONSTACK
comptime LINUX_SIGACTION_BYTES: Int = 152
comptime MACOS_SIGACTION_BYTES: Int = 16
comptime MACOS_SIGACTION_FLAGS_OFFSET: Int = 12
comptime LINUX_SIGACTION_FLAGS_OFFSET: Int = 136
comptime TAIL_ENTRIES: Int = 64
comptime CHECK_BYTES: Int = 64  # a tick record's checksums (core/replay.mojo: CHECK_SECTIONS * 8)
comptime UCONTEXT_RSP: Int = 160 if IS_X86 else 432
comptime UCONTEXT_RIP: Int = 168 if IS_X86 else 440
comptime UCONTEXT_RBP: Int = 120 if IS_X86 else 416
comptime SIGINFO_CODE_OFFSET: Int = 8
comptime LINUX_SIGINFO_ADDR_OFFSET: Int = 16
comptime MACOS_SIGINFO_ADDR_OFFSET: Int = 24
comptime SIGINFO_ADDR_OFFSET: Int = MACOS_SIGINFO_ADDR_OFFSET if _CRASH_IS_MACOS else LINUX_SIGINFO_ADDR_OFFSET
comptime MACOS_UCONTEXT_MCONTEXT_OFFSET: Int = 48
comptime MACOS_MCONTEXT_FP_OFFSET: Int = 64 if IS_X86 else 248
comptime MACOS_MCONTEXT_SP_OFFSET: Int = 72 if IS_X86 else 264
comptime MACOS_MCONTEXT_PC_OFFSET: Int = 144 if IS_X86 else 272
comptime WIN_EXCEPTION_CONTINUE_SEARCH: Int32 = 0
comptime MINIDUMP_SIGNATURE: UInt32 = 0x504D444D  # "MDMP"
comptime MINIDUMP_VERSION: UInt32 = 0x0000A793
comptime MINIDUMP_STREAM_EXCEPTION: UInt32 = 6
comptime MINIDUMP_STREAM_SYSTEM_INFO: UInt32 = 7
comptime MINIDUMP_STREAM_COMMENT_A: UInt32 = 10
comptime MINIDUMP_EXCEPTION_STREAM_BYTES: UInt32 = 168
comptime MINIDUMP_SYSTEM_INFO_BYTES: UInt32 = 56


def crash_signals() -> List[Int]:
    return [SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGTRAP, SIGABRT]


def write_signal_name(mut out: RawText, signal: Int):
    if signal == SIGSEGV:
        out.text("SIGSEGV")
    elif signal == SIGBUS:
        out.text("SIGBUS")
    elif signal == SIGFPE:
        out.text("SIGFPE")
    elif signal == SIGILL:
        out.text("SIGILL")
    elif signal == SIGTRAP:
        out.text("SIGTRAP")
    elif signal == SIGABRT:
        out.text("SIGABRT")
    else:
        out.text("signal")


def le_word(data: List[UInt8], offset: Int, size: Int) -> Int:
    var value = 0
    for index in range(size):
        value |= Int(data[offset + index]) << (index * 8)
    return value


def hex_digit(value: Int) -> String:
    return chr(48 + value if value < 10 else 87 + value)


def elf_build_id(data: List[UInt8]) -> String:
    """The GNU build id of an ELF file as hex, or empty. Read from its notes."""
    if len(data) < 64 or data[0] != 0x7F or data[1] != 0x45 or data[2] != 0x4C or data[3] != 0x46:
        return String()
    if data[4] != 2 or data[5] != 1:  # Linux ELF64, little-endian
        return String()
    var program = le_word(data, 32, 8)
    var entry_size = le_word(data, 54, 2)
    var count = le_word(data, 56, 2)
    if program < 0 or program > len(data) or entry_size < 56 or count > (len(data) - program) // entry_size:
        return String()
    for header in range(count):
        var base = program + header * entry_size
        if le_word(data, base, 4) != 4:  # PT_NOTE
            continue
        var offset = le_word(data, base + 8, 8)
        var size = le_word(data, base + 32, 8)
        if offset < 0 or size < 0 or offset > len(data) or size > len(data) - offset:
            continue
        var end = offset + size
        while end - offset >= 12:
            var name_size = le_word(data, offset, 4)
            var description_size = le_word(data, offset + 4, 4)
            var kind = le_word(data, offset + 8, 4)
            var name = offset + 12
            var description = name + ((name_size + 3) & ~3)
            if description > end or description_size > end - description:
                break
            if (kind == 3 and name_size == 4 and data[name] == 71 and data[name + 1] == 78
                    and data[name + 2] == 85 and data[name + 3] == 0 and 0 < description_size <= 64):
                var text = String()
                for index in range(description_size):
                    var byte = Int(data[description + index])
                    text += hex_digit(byte >> 4) + hex_digit(byte & 15)
                return text^
            offset = description + ((description_size + 3) & ~3)
    return String()


def executable_path() -> String:
    comptime if _CRASH_IS_WINDOWS:
        var buf = List[UInt8](length=1024, fill=0)
        var got = Int(external_call["GetModuleFileNameA", UInt32](Int(0), buf.unsafe_ptr(), UInt32(1023)))
        if got <= 0:
            return String()
        var out = List[UInt8](capacity=got)
        for i in range(got):
            out.append(buf[i])
        return String(unsafe_from_utf8=out)
    elif _CRASH_IS_MACOS:
        var buf = List[UInt8](length=1024, fill=0)
        var sz = List[UInt32](length=1, fill=UInt32(1023))
        var rc = Int(external_call["_NSGetExecutablePath", Int32](buf.unsafe_ptr(), sz.unsafe_ptr()))
        if rc != 0:
            return String()
        var n = 0
        while n < 1023 and buf[n] != 0:
            n += 1
        var out = List[UInt8](capacity=n)
        for i in range(n):
            out.append(buf[i])
        _ = sz^
        _ = buf^
        return String(unsafe_from_utf8=out)
    else:
        var buffer = List[UInt8](length=1024, fill=0)
        var link = c_string("/proc/self/exe")
        var count = sys(SYS_READLINKAT, AT_FDCWD, Int(link.unsafe_ptr()), Int(buffer.unsafe_ptr()), 1023)
        _ = link^
        if count <= 0:
            return String()
        var bytes = List[UInt8]()
        for index in range(count):
            bytes.append(buffer[index])
        _ = buffer^
        return String(unsafe_from_utf8=bytes)


def install_thread_stack() -> Bool:
    """Give this thread its own signal stack from the anchor. Every thread that may
    crash should have one; without it a stack overflow cannot be reported."""
    comptime if _CRASH_IS_WINDOWS:
        return True
    else:
        if not anchor_ready():
            return False
        var base = anchor_base()
        if base == 0:
            return False
        # The first thread (main) keeps slot 0; others take 1..31 in turn, so pools that
        # stop and start again reuse the stacks of threads that are gone.
        var claim = anchor_add(A_NEXT_STACK)
        var slot = 0 if claim == 0 else 1 + (claim - 1) % (STACK_SLOTS - 1)
        var stack = List[Int](length=3, fill=0)
        stack[0] = base + STACKS + slot * STACK_BYTES
        comptime if _CRASH_IS_MACOS:
            # Darwin stack_t: { void *ss_sp (0); size_t ss_size (8); int ss_flags (16); }
            stack[1] = STACK_BYTES
            stack[2] = 0
        else:
            # Linux stack_t: { void *ss_sp (0); int ss_flags (8); size_t ss_size (16); }
            stack[1] = 0
            stack[2] = STACK_BYTES
        var result = external_call["sigaltstack", Int32](Int(stack.unsafe_ptr()), Int(0))
        _ = stack^
        return result == 0


def on_windows_exception(ep: Int) abi("C") -> Int32:
    """Windows `SetUnhandledExceptionFilter` callback writing an MDMP crash dump & report."""
    var base = anchor_base()
    if base == 0 or ep == 0:
        return WIN_EXCEPTION_CONTINUE_SEARCH
    var exc_rec_ptr = load(ep)
    var exc_code = UInt32(0)
    var exc_addr = UInt64(0)
    if exc_rec_ptr != 0:
        exc_code = Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=exc_rec_ptr)[unsafe_offset=0]
        exc_addr = UInt64(load(exc_rec_ptr + 16))
    var dump_path = String("flint_crash.dmp")
    if text_length(T_STATE_DIR) > 0:
        var sdir = List[UInt8]()
        var slen = text_length(T_STATE_DIR)
        for i in range(slen):
            sdir.append(Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=base + T_STATE_DIR + i)[unsafe_offset=0])
        dump_path = String(unsafe_from_utf8=sdir) + "/flint_crash.dmp"
    _ = write_windows_minidump(dump_path, exc_code, exc_addr, UInt64(0), UInt64(0), String())
    return WIN_EXCEPTION_CONTINUE_SEARCH


def install_crash_handler(status: String = "") -> Bool:
    """Catch fatal signals on an alternate stack and write a crash report.
    Starts the log if nobody has. Call once, early, from the main thread."""
    if not anchor_ready() and not start_log():
        if not anchor_ready():
            return False
    var base = anchor_base()
    if base == 0:
        return False
    set_text(T_STAMP, build_stamp())
    var executable = executable_path()
    set_text(T_EXE_PATH, executable)
    set_text(T_BUILD_ID, binary_build_id(read_bytes(executable)) if executable.byte_length() > 0 else String())
    if status.byte_length() > 0:
        set_text(T_STATUS, status)
    comptime if _CRASH_IS_WINDOWS:
        var cb: WinExceptionFilter = on_windows_exception
        _ = external_call["SetUnhandledExceptionFilter", Int](cb)
        store(base + A_HANDLER_INSTALLED, 1)
        return True
    else:
        # Load the unwinder now: the first call may allocate, which a handler must not.
        var warm = List[Int](length=4, fill=0)
        _ = external_call["backtrace", Int32](Int(warm.unsafe_ptr()), Int32(4))
        _ = warm^
        if not install_thread_stack():
            return False
        comptime if _CRASH_IS_MACOS:
            # Darwin struct sigaction (16 bytes): { __sigaction_u (8), sa_mask (uint32 @ 8), sa_flags (int32 @ 12) }
            var action = List[UInt8](length=MACOS_SIGACTION_BYTES, fill=0)
            var a_addr = Int(action.unsafe_ptr())
            Pointer[CrashHandler, origin=MutAnyOrigin](unsafe_from_address=a_addr)[unsafe_offset=0] = on_crash
            Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=a_addr + MACOS_SIGACTION_FLAGS_OFFSET)[unsafe_offset=0] = Int32(SA_SIGINFO | SA_ONSTACK)
            var ok = True
            for signal in crash_signals():
                if set_signal_action(Int32(signal), a_addr, Int(0)) != 0:
                    ok = False
            _ = action^
            store(base + A_HANDLER_INSTALLED, 1 if ok else 0)
            return ok
        else:
            var action = List[Int](length=19, fill=0)  # Linux struct sigaction: 152 bytes
            Pointer[CrashHandler, origin=MutAnyOrigin](unsafe_from_address=Int(action.unsafe_ptr()))[unsafe_offset=0] = on_crash
            action[17] = SA_SIGINFO | SA_ONSTACK
            var ok = True
            for signal in crash_signals():
                if set_signal_action(Int32(signal), Int(action.unsafe_ptr()), Int(0)) != 0:
                    ok = False
            _ = action^
            store(base + A_HANDLER_INSTALLED, 1 if ok else 0)
            return ok


def set_crash_status(text: String):
    """A line for the report about what the game is doing (layer, backend, mode)."""
    if anchor_ready():
        set_text(T_STATUS, text)


def set_crash_cvars(text: String):
    """The console variables as the report should list them, one per line."""
    if anchor_ready():
        set_text(T_CVARS, text)


# ---------------------------------------------------------------------------
# The handler (signal-safe OS syscall / POSIX libc wrappers)
# ---------------------------------------------------------------------------


def _crash_bytes(address: Int) -> Pointer[UInt8, origin=MutAnyOrigin]:
    return Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=address)


def _crash_open_rdonly(path_ptr: Int) -> Int:
    comptime if _CRASH_IS_MACOS:
        return Int(external_call["open", Int32, num_fixed_args=2](_crash_bytes(path_ptr), Int32(0), Int32(0)))
    else:
        return sys(SYS_OPENAT, AT_FDCWD, path_ptr, O_READ)


def _crash_open_wronly_trunc(path_ptr: Int, mode: Int) -> Int:
    comptime if _CRASH_IS_MACOS:
        # Darwin: O_WRONLY (0x1) | O_CREAT (0x0200) | O_TRUNC (0x0400) = 0x0601
        return Int(external_call["open", Int32, num_fixed_args=2](_crash_bytes(path_ptr), Int32(0x0601), Int32(mode)))
    else:
        return sys(SYS_OPENAT, AT_FDCWD, path_ptr, O_WRONLY_CREATE_TRUNC, mode)


def _crash_open_wronly_append(path_ptr: Int, mode: Int) -> Int:
    comptime if _CRASH_IS_MACOS:
        # Darwin: O_WRONLY (0x1) | O_CREAT (0x0200) | O_APPEND (0x0008) = 0x0209
        return Int(external_call["open", Int32, num_fixed_args=2](_crash_bytes(path_ptr), Int32(0x0209), Int32(mode)))
    else:
        return sys(SYS_OPENAT, AT_FDCWD, path_ptr, O_WRONLY_CREATE_APPEND, mode)


def _crash_read(fd: Int, buf: Int, count: Int) -> Int:
    comptime if _CRASH_IS_MACOS:
        return Int(external_call["read", Int64](Int32(fd), _crash_bytes(buf), Int64(count)))
    else:
        return sys(SYS_READ, fd, buf, count)


def _crash_write(fd: Int, buf: Int, count: Int) -> Int:
    comptime if _CRASH_IS_MACOS:
        return Int(external_call["write", Int64](Int32(fd), _crash_bytes(buf), Int64(count)))
    else:
        return sys(SYS_WRITE, fd, buf, count)


def _crash_close(fd: Int) -> Int:
    comptime if _CRASH_IS_MACOS:
        return Int(external_call["close", Int32](Int32(fd)))
    else:
        return sys(SYS_CLOSE, fd)


def _crash_mkdir(path_ptr: Int, mode: Int) -> Bool:
    comptime if _CRASH_IS_MACOS:
        var rc = Int(external_call["mkdir", Int32](_crash_bytes(path_ptr), UInt16(mode)))
        return rc == 0 or last_errno() == Int32(17)  # EEXIST
    else:
        var result = sys(SYS_MKDIRAT, AT_FDCWD, path_ptr, mode)
        return result == 0 or result == -17  # EEXIST


def _crash_link(src_ptr: Int, dst_ptr: Int) -> Int:
    comptime if _CRASH_IS_MACOS:
        return Int(external_call["link", Int32](_crash_bytes(src_ptr), _crash_bytes(dst_ptr)))
    else:
        return sys(SYS_LINKAT, AT_FDCWD, src_ptr, AT_FDCWD, dst_ptr, 0)


def _crash_getpid() -> Int:
    comptime if _CRASH_IS_MACOS:
        return Int(external_call["getpid", Int32]())
    else:
        return sys(SYS_GETPID)


def _crash_gettid() -> Int:
    comptime if _CRASH_IS_MACOS:
        var t = external_call["pthread_self", Int]()
        return t if t != 0 else Int(external_call["getpid", Int32]())
    else:
        return sys(SYS_GETTID)


def _crash_nanosleep(ts_ptr: Int) -> Int:
    comptime if _CRASH_IS_MACOS:
        var ts = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=ts_ptr)
        return Int(external_call["nanosleep", Int32](ts, Int(0)))
    else:
        return sys(SYS_NANOSLEEP, ts_ptr, 0)


def _crash_reraise(signal: Int):
    comptime if _CRASH_IS_MACOS:
        _ = external_call["raise", Int32](Int32(signal))
    else:
        _ = sys(SYS_TGKILL, sys(SYS_GETPID), sys(SYS_GETTID), signal)


def _crash_write_raw_text(fd: Int, buf: RawText) -> Bool:
    return write_all_raw(fd, buf.base, buf.length)


def make_folder(path: RawText) -> Bool:
    return _crash_mkdir(path.base, 0o755)


def path_join(mut out: RawText, area: Int, tail: StaticString) -> Int:
    out.length = 0
    out.area(area)
    out.text(tail)
    return out.terminate()


def write_maps(fd: Int, mut out: RawText):
    """Copy the executable lines of /proc/self/maps: what symbolize needs."""
    comptime if _CRASH_IS_MACOS or _CRASH_IS_WINDOWS:
        out.text("(maps unavailable on non-Linux)\n")
        return
    var base = anchor_base()
    if base == 0:
        out.text("(maps unavailable)\n")
        return
    var path = RawText(base + SCRATCH_PATH2, 1024)
    path.text("/proc/self/maps")
    var maps = _crash_open_rdonly(path.terminate())
    if maps < 0:
        out.text("(maps unreadable)\n")
        return
    var line_start = out.length
    var keep = False
    var field = 0
    while True:
        var count = _crash_read(maps, base + SCRATCH_READ, 4096)
        if count <= 0:
            break
        for index in range(count):
            var byte = Int(Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=base + SCRATCH_READ + index)[unsafe_offset=0])
            out.byte(byte)
            if byte == 32:
                field += 1
            elif byte == 120 and field == 1:  # an 'x' among the permissions
                keep = True
            elif byte == 10:
                if not keep:
                    out.length = line_start
                elif out.length > FORMAT_BYTES - 2048:
                    _ = _crash_write_raw_text(fd, out)
                    out.length = 0
                line_start = out.length
                keep = False
                field = 0
    _ = _crash_close(maps)


def copy_file(source: Int, destination: Int) -> Bool:
    var base = anchor_base()
    if base == 0:
        return False
    var input = _crash_open_rdonly(source)
    if input < 0:
        return False
    var output = _crash_open_wronly_trunc(destination, 0o644)
    if output < 0:
        _ = _crash_close(input)
        return False
    var ok = True
    while True:
        var count = _crash_read(input, base + SCRATCH_READ, 4096)
        if count == 0:
            break
        if count < 0:
            ok = False
            break
        var written = 0
        while written < count:
            var step = _crash_write(output, base + SCRATCH_READ + written, count - written)
            if step <= 0:
                ok = False
                break
            written += step
        if not ok:
            break
    _ = _crash_close(input)
    _ = _crash_close(output)
    return ok


def save_replay(mut out: RawText, mut path: RawText, folder_length: Int) -> Int:
    """Append what the play loop had not written yet, then put the whole file in
    the crash folder. Returns the number of whole ticks, or -1 with no replay."""
    var base = anchor_base()
    if base == 0:
        return -1
    if load(base + A_REPLAY_ACTIVE) == 0:
        return -1
    var source = RawText(base + SCRATCH_PATH2, 1024)
    source.area(T_REPLAY_PATH)
    _ = source.terminate()
    var fd = _crash_open_wronly_append(source.base, 0o644)
    if fd < 0:
        return -1
    var buffer = load(base + A_REPLAY_BUFFER)
    var committed = load(base + A_REPLAY_COMMITTED)
    var pending = load(base + A_REPLAY_PENDING)
    if buffer != 0 and committed > 0:
        _ = write_all_raw(fd, buffer, committed)
    if buffer != 0 and pending > committed:
        # The crashing tick: its input, then zero checksums, which no real tick has.
        _ = write_all_raw(fd, buffer + committed, pending - committed)
        for index in range(CHECK_BYTES):
            Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=base + SCRATCH_READ + index)[unsafe_offset=0] = 0
        _ = write_all_raw(fd, base + SCRATCH_READ, CHECK_BYTES)
    _ = _crash_close(fd)
    path.length = folder_length
    path.text("/replay.sdrp")
    _ = path.terminate()
    if _crash_link(source.base, path.base) != 0:
        _ = copy_file(source.base, path.base)
    return load(base + A_REPLAY_TICKS)


def write_all_raw(fd: Int, address: Int, count: Int) -> Bool:
    var offset = 0
    while offset < count:
        var written = _crash_write(fd, address + offset, count - offset)
        if written <= 0:
            return False
        offset += written
    return True


def on_crash(signal: Int32, info: Int, context: Int) abi("C"):
    var number = Int(signal)
    var base = anchor_base()
    if base == 0:
        restore_and_reraise(number, info)
        return
    var tid = _crash_gettid()
    var expected = Int64(0)
    var first = 0
    if not atomic_word(A_CRASHED)[unsafe_offset=0].compare_exchange(expected, Int64(tid)):
        first = Int(expected)
    if first != 0:
        # Another thread is writing the report. Wait for it to end the process;
        # this same thread failing again falls through to the default action.
        if first != tid:
            store(base + SCRATCH_SIGNAL + 256, 10)  # a timespec: ten seconds
            store(base + SCRATCH_SIGNAL + 264, 0)
            _ = _crash_nanosleep(base + SCRATCH_SIGNAL + 256)
        restore_and_reraise(number, info)
        return
    var code = Int(Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=info + SIGINFO_CODE_OFFSET)[unsafe_offset=0]) if info != 0 else 0
    var address = load(info + SIGINFO_ADDR_OFFSET) if info != 0 else 0
    var pc = 0
    var sp = 0
    var fp = 0
    if context != 0:
        comptime if _CRASH_IS_MACOS:
            var mctx = load(context + MACOS_UCONTEXT_MCONTEXT_OFFSET)
            if mctx != 0:
                pc = load(mctx + MACOS_MCONTEXT_PC_OFFSET)
                sp = load(mctx + MACOS_MCONTEXT_SP_OFFSET)
                fp = load(mctx + MACOS_MCONTEXT_FP_OFFSET)
        else:
            pc = load(context + UCONTEXT_RIP)
            sp = load(context + UCONTEXT_RSP)
            fp = load(context + UCONTEXT_RBP)
    var frames = 0
    comptime if not _CRASH_IS_WINDOWS:
        frames = Int(external_call["backtrace", Int32](base + SCRATCH_FRAMES, Int32(64)))

    # The folder: <state>/crashes/<UTC>-<pid>
    var path = RawText(base + SCRATCH_PATH, 1024)
    path.area(T_STATE_DIR)
    _ = path.terminate()
    _ = make_folder(path)
    path.text("/crashes")
    _ = path.terminate()
    _ = make_folder(path)
    path.byte(47)
    var seconds = wall_seconds(base + SCRATCH_SIGNAL + 320)
    write_utc(path, seconds, True)
    path.byte(45)
    path.decimal(_crash_getpid())
    _ = path.terminate()
    _ = make_folder(path)
    var folder_length = path.length

    var out = RawText(base + FORMAT_BUFFER, FORMAT_BYTES)
    path.text("/crash.txt")
    var fd = _crash_open_wronly_trunc(path.terminate(), 0o644)
    var replay_ticks = save_replay(out, path, folder_length)

    out.text("Flint crash report\nsignal: ")
    write_signal_name(out, number)
    out.text(" (")
    out.decimal(number)
    out.text(") code=")
    out.decimal(code)
    if code > 0:
        out.text(" address=")
        out.hex(address)
    else:
        out.text(" (sent, not a fault)")
    out.text("\nreason: ")
    if text_length(T_REASON) > 0:
        out.area(T_REASON)
    else:
        out.text("a fatal signal")
    out.text("\ntime: ")
    write_utc(out, seconds, False)
    out.text("\nbuild: ")
    out.area(T_STAMP)
    out.text("\nbuild_id: ")
    out.area(T_BUILD_ID)
    out.text("\nexecutable: ")
    out.area(T_EXE_PATH)
    out.text("\npid: ")
    out.decimal(_crash_getpid())
    out.text(" tid: ")
    out.decimal(tid)
    out.text("\ntick: ")
    out.decimal(load(base + A_TICK))
    out.text("\nreplay: ")
    if replay_ticks >= 0:
        out.text("replay.sdrp (")
        out.decimal(replay_ticks)
        out.text(" whole ticks")
        if load(base + A_REPLAY_PENDING) > load(base + A_REPLAY_COMMITTED):
            out.text(", then the input of the tick that crashed")
        out.text(")")
    else:
        out.text("none (not recording)")
    out.text("\nstatus: ")
    out.area(T_STATUS)
    out.text("\ncounters: ensure_failures=")
    out.decimal(load(base + A_ENSURE_FAILURES))
    out.text(" check_failures=")
    out.decimal(load(base + A_CHECK_FAILURES))
    out.text(" gpu_hangs=")
    out.decimal(load(base + A_GPU_HANGS))
    out.text(" hot_reloads=")
    out.decimal(load(base + A_HOT_RELOADS))
    out.text(" log_entries=")
    out.decimal(load(base + A_LOG_HEAD))
    out.text(" log_dropped=")
    out.decimal(load(base + A_LOG_DROPPED))
    out.text("\nregisters: pc=")
    out.hex(pc)
    out.text(" sp=")
    out.hex(sp)
    out.text(" fp=")
    out.hex(fp)
    out.text("\nbacktrace:\n")
    for index in range(frames):
        out.text("  #")
        out.decimal(index)
        out.text(" ")
        out.hex(load(base + SCRATCH_FRAMES + index * 8))
        out.byte(10)
    out.text("  pc ")
    out.hex(pc)
    out.text("\ncvars:\n")
    out.area(T_CVARS)
    out.text("\nflight_recorder:\n")
    out.area(T_FLIGHT_RECORDER)
    out.text("\nlog:\n")
    if fd >= 0:
        _ = _crash_write_raw_text(fd, out)
    out.length = 0
    var head = load(base + A_LOG_HEAD)
    var first_entry = head - TAIL_ENTRIES if head > TAIL_ENTRIES else 0
    for index in range(first_entry, head):
        out.text("  ")
        if not format_entry(out, index):
            out.length -= 2
        if out.length > FORMAT_BYTES - 1024:
            if fd >= 0:
                _ = _crash_write_raw_text(fd, out)
            out.length = 0
    out.text("maps:\n")
    if fd >= 0:
        _ = _crash_write_raw_text(fd, out)
    out.length = 0
    write_maps(fd, out)
    out.text("end\n")
    if fd >= 0:
        _ = _crash_write_raw_text(fd, out)
        _ = _crash_close(fd)
    _ = flush_log()

    out.length = 0
    out.text("FLINT_CRASH ")
    write_signal_name(out, number)
    out.text(" report=")
    out.bytes_at(path.base, folder_length)
    out.text("/crash.txt\n")
    _ = _crash_write_raw_text(2, out)
    restore_and_reraise(number, info)


def restore_and_reraise(signal: Int, info: Int):
    """Put the default action back. A fault re-runs its instruction when the handler
    returns and dies of it; a signal that was sent is sent again."""
    comptime if _CRASH_IS_WINDOWS:
        os_sleep_ms(1)
        return
    else:
        var base = anchor_base()
        if base != 0:
            for index in range(19):  # a zeroed struct sigaction: SIG_DFL
                store(base + SCRATCH_SIGNAL + index * 8, 0)
            _ = set_signal_action(Int32(signal), base + SCRATCH_SIGNAL, Int(0))
        var code = Int(Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=info + SIGINFO_CODE_OFFSET)[unsafe_offset=0]) if info != 0 else 0
        if code <= 0 or signal == SIGABRT:
            _crash_reraise(signal)


# ---------------------------------------------------------------------------
# Pure-Mojo ELF64 .symtab / .dynsym Offline Symbolizer & Flight Recorder
# ---------------------------------------------------------------------------

@fieldwise_init
struct ElfSymbol(Copyable, Movable):
    """Parsed ELF64 symbol entry from `.symtab` or `.dynsym`."""
    var name: String
    var addr: UInt64
    var size: UInt64


def _read_u64_le(data: List[UInt8], offset: Int) -> UInt64:
    var v = UInt64(0)
    for i in range(8):
        v |= UInt64(data[offset + i]) << UInt64(i * 8)
    return v


def _read_u32_le(data: List[UInt8], offset: Int) -> UInt32:
    return (
        UInt32(data[offset])
        | (UInt32(data[offset + 1]) << 8)
        | (UInt32(data[offset + 2]) << 16)
        | (UInt32(data[offset + 3]) << 24)
    )


def _read_u16_le(data: List[UInt8], offset: Int) -> UInt16:
    return UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)


def _read_cstr_at(data: List[UInt8], start: Int, limit: Int) -> String:
    if start < 0 or start >= limit or limit > len(data):
        return String()
    var out = List[UInt8]()
    var pos = start
    while pos < limit and data[pos] != 0 and len(out) < 512:
        out.append(data[pos])
        pos += 1
    return String(unsafe_from_utf8=out)


def _hex_u64(v: UInt64) -> String:
    if v == 0:
        return "0x0"
    var tmp = v
    var rev = List[UInt8]()
    while tmp != 0:
        var nib = Int(tmp & UInt64(15))
        rev.append(UInt8(48 + nib if nib < 10 else 87 + nib))
        tmp >>= 4
    var out = List[UInt8](capacity=2 + len(rev))
    out.append(48)   # '0'
    out.append(120)  # 'x'
    for i in range(len(rev) - 1, -1, -1):
        out.append(rev[i])
    return String(unsafe_from_utf8=out)


def parse_elf64_symtab(data: List[UInt8]) -> List[ElfSymbol]:
    """Pure-Mojo ELF64 `.symtab` (and `.dynsym`) parser for offline crash address symbolization."""
    var syms = List[ElfSymbol]()
    var n = len(data)
    if n < 64 or data[0] != 0x7F or data[1] != 0x45 or data[2] != 0x4C or data[3] != 0x46:
        return syms^
    if data[4] != 2 or data[5] != 1:  # ELF64 little-endian
        return syms^
    var n_u = UInt64(n)
    var shoff_u = _read_u64_le(data, 40)
    var shentsize = Int(_read_u16_le(data, 58))
    var shnum = Int(_read_u16_le(data, 60))
    if shoff_u == 0 or shoff_u >= n_u or shentsize < 64 or shnum <= 0:
        return syms^
    var shoff = Int(shoff_u)
    if shnum > (n - shoff) // shentsize:
        return syms^

    for si in range(shnum):
        var sh = shoff + si * shentsize
        var sh_type = Int(_read_u32_le(data, sh + 4))
        if sh_type != 2 and sh_type != 11:  # SHT_SYMTAB (2) or SHT_DYNSYM (11)
            continue
        var sym_off_u = _read_u64_le(data, sh + 24)
        var sym_size_u = _read_u64_le(data, sh + 32)
        var sh_link_u = _read_u32_le(data, sh + 40)
        var entsize_u = _read_u64_le(data, sh + 56)
        if sym_off_u > n_u or sym_size_u == 0 or sym_size_u > n_u - sym_off_u:
            continue
        if entsize_u < UInt64(24):
            entsize_u = UInt64(24)
        if entsize_u > sym_size_u:
            continue
        if UInt64(sh_link_u) >= UInt64(shnum):
            continue
        var sh_link = Int(sh_link_u)
        var str_sh = shoff + sh_link * shentsize
        var str_off_u = _read_u64_le(data, str_sh + 24)
        var str_size_u = _read_u64_le(data, str_sh + 32)
        if str_off_u > n_u or str_size_u == 0 or str_size_u > n_u - str_off_u:
            continue
        var sym_off = Int(sym_off_u)
        var sym_size = Int(sym_size_u)
        var entsize = Int(entsize_u)
        var str_off = Int(str_off_u)
        var str_size = Int(str_size_u)
        var str_end = str_off + str_size
        var count = sym_size // entsize
        for k in range(count):
            var eoff = sym_off + k * entsize
            var st_name_u = _read_u32_le(data, eoff)
            var st_value = _read_u64_le(data, eoff + 8)
            var st_size = _read_u64_le(data, eoff + 16)
            if st_value == 0 or st_name_u == 0 or UInt64(st_name_u) >= str_size_u:
                continue
            var name = _read_cstr_at(data, str_off + Int(st_name_u), str_end)
            if name.byte_length() > 0:
                syms.append(ElfSymbol(name^, st_value, st_size))
    return syms^


def symbolize_address_elf(symbols: List[ElfSymbol], rel_addr: UInt64) -> String:
    """Resolves a relative/virtual address against parsed ELF64 symbols as `name+0xoffset`."""
    var best_idx = -1
    var best_dist = UInt64(0xFFFFFFFFFFFFFFFF)
    for i in range(len(symbols)):
        ref s = symbols[i]
        if rel_addr < s.addr:
            continue
        var dist = rel_addr - s.addr
        if s.size > 0:
            if dist < s.size and dist < best_dist:
                best_dist = dist
                best_idx = i
        elif dist < UInt64(65536) and dist < best_dist:
            best_dist = dist
            best_idx = i
    if best_idx < 0:
        return "<unknown> (" + _hex_u64(rel_addr) + ")"
    return symbols[best_idx].name + "+" + _hex_u64(best_dist)


@fieldwise_init
struct DwarfLineRow(Copyable, Movable):
    """Decoded DWARF `.debug_line` address-to-source-line matrix entry."""
    var address: UInt64
    var file: String
    var line: Int
    var end_sequence: Bool


def _dwarf_read_uleb128(data: List[UInt8], mut pos: Int, end: Int) -> UInt64:
    var result = UInt64(0)
    var shift = UInt64(0)
    while pos < end and shift < UInt64(64):
        var b = data[pos]
        pos += 1
        result |= UInt64(b & UInt8(0x7F)) << shift
        if (b & UInt8(0x80)) == 0:
            break
        shift += UInt64(7)
    return result


def _dwarf_read_sleb128(data: List[UInt8], mut pos: Int, end: Int) -> Int64:
    var result = Int64(0)
    var shift = 0
    var b = UInt8(0)
    while pos < end and shift < 64:
        b = data[pos]
        pos += 1
        result |= Int64(b & UInt8(0x7F)) << Int64(shift)
        shift += 7
        if (b & UInt8(0x80)) == 0:
            break
    if shift < 64 and (b & UInt8(0x40)) != 0:
        result |= -(Int64(1) << Int64(shift))
    return result


def _elf64_find_section(data: List[UInt8], target_name: String) -> Tuple[Bool, Int, Int]:
    """Finds an ELF64 section by name via `.shstrtab`, returning `(found, offset, size)`."""
    var n = len(data)
    if n < 64 or data[0] != 0x7F or data[1] != 0x45 or data[2] != 0x4C or data[3] != 0x46:
        return (False, 0, 0)
    if data[4] != 2 or data[5] != 1:
        return (False, 0, 0)
    var n_u = UInt64(n)
    var shoff_u = _read_u64_le(data, 40)
    var shentsize = Int(_read_u16_le(data, 58))
    var shnum = Int(_read_u16_le(data, 60))
    var shstrndx = Int(_read_u16_le(data, 62))
    if shoff_u == 0 or shoff_u >= n_u or shentsize < 64 or shnum <= 0:
        return (False, 0, 0)
    var shoff = Int(shoff_u)
    if shnum > (n - shoff) // shentsize or shstrndx < 0 or shstrndx >= shnum:
        return (False, 0, 0)
    var str_sh = shoff + shstrndx * shentsize
    var shstr_off_u = _read_u64_le(data, str_sh + 24)
    var shstr_size_u = _read_u64_le(data, str_sh + 32)
    if shstr_off_u > n_u or shstr_size_u == 0 or shstr_size_u > n_u - shstr_off_u:
        return (False, 0, 0)
    var shstr_off = Int(shstr_off_u)
    var shstr_size = Int(shstr_size_u)
    var shstr_end = shstr_off + shstr_size
    for si in range(shnum):
        var sh = shoff + si * shentsize
        var sh_name_u = _read_u32_le(data, sh)
        if UInt64(sh_name_u) >= shstr_size_u:
            continue
        var name = _read_cstr_at(data, shstr_off + Int(sh_name_u), shstr_end)
        if name == target_name:
            var sec_off_u = _read_u64_le(data, sh + 24)
            var sec_size_u = _read_u64_le(data, sh + 32)
            if sec_off_u <= n_u and sec_size_u > 0 and sec_size_u <= n_u - sec_off_u:
                return (True, Int(sec_off_u), Int(sec_size_u))
    return (False, 0, 0)


def _dwarf_read_form_str(
    data: List[UInt8],
    mut pos: Int,
    end: Int,
    form: Int,
    is_64: Bool,
    line_str_off: Int,
    line_str_size: Int,
    debug_str_off: Int,
    debug_str_size: Int,
) -> String:
    # DW_FORM_string (0x08)
    if form == 0x08:
        var s = _read_cstr_at(data, pos, end)
        pos += s.byte_length() + 1
        if pos > end:
            pos = end
        return s^
    # DW_FORM_strp (0x0E) / DW_FORM_line_strp (0x1F)
    if form == 0x0E or form == 0x1F:
        var off_sz = 8 if is_64 else 4
        if pos + off_sz > end:
            pos = end
            return String()
        var str_off = Int(_read_u64_le(data, pos)) if is_64 else Int(_read_u32_le(data, pos))
        pos += off_sz
        var base = line_str_off if form == 0x1F else debug_str_off
        var lim = line_str_size if form == 0x1F else debug_str_size
        if base > 0 and str_off >= 0 and str_off < lim:
            return _read_cstr_at(data, base + str_off, base + lim)
        return String()
    # Skip non-string forms safely
    if form == 0x0B or form == 0x0C:  # data1 / flag
        pos = min(end, pos + 1)
    elif form == 0x05:  # data2
        pos = min(end, pos + 2)
    elif form == 0x06:  # data4
        pos = min(end, pos + 4)
    elif form == 0x07:  # data8
        pos = min(end, pos + 8)
    elif form == 0x1E:  # data16 (MD5)
        pos = min(end, pos + 16)
    elif form == 0x0F:  # udata
        _ = _dwarf_read_uleb128(data, pos, end)
    elif form == 0x0D:  # sdata
        _ = _dwarf_read_sleb128(data, pos, end)
    return String()


def _dwarf_read_form_uint(data: List[UInt8], mut pos: Int, end: Int, form: Int) -> Int:
    if form == 0x0B and pos + 1 <= end:  # data1
        var v = Int(data[pos]); pos += 1; return v
    if form == 0x05 and pos + 2 <= end:  # data2
        var v = Int(_read_u16_le(data, pos)); pos += 2; return v
    if form == 0x06 and pos + 4 <= end:  # data4
        var v = Int(_read_u32_le(data, pos)); pos += 4; return v
    if form == 0x07 and pos + 8 <= end:  # data8
        var v = Int(_read_u64_le(data, pos)); pos += 8; return v
    if form == 0x0F:  # udata
        return Int(_dwarf_read_uleb128(data, pos, end))
    if form == 0x0D:  # sdata
        return Int(_dwarf_read_sleb128(data, pos, end))
    if form == 0x1E:  # data16
        pos = min(end, pos + 16)
        return 0
    if form == 0x08:  # string
        var s = _read_cstr_at(data, pos, end)
        pos = min(end, pos + s.byte_length() + 1)
        return 0
    return 0


def parse_elf64_dwarf_line(data: List[UInt8]) -> List[DwarfLineRow]:
    """Pure-Mojo DWARF v2/v3/v4/v5 `.debug_line` state-machine parser mapping PCs to `file:line`."""
    var rows = List[DwarfLineRow]()
    var sec = _elf64_find_section(data, ".debug_line")
    if not sec[0]:
        return rows^
    var line_str = _elf64_find_section(data, ".debug_line_str")
    var debug_str = _elf64_find_section(data, ".debug_str")
    var sec_end = sec[1] + sec[2]
    var cur = sec[1]

    while cur + 10 <= sec_end and len(rows) < 262144:
        var unit_len32 = _read_u32_le(data, cur)
        cur += 4
        var is_64 = False
        var unit_len_u = UInt64(unit_len32)
        if unit_len32 == UInt32(0xFFFFFFFF):
            if cur + 8 > sec_end:
                break
            is_64 = True
            unit_len_u = _read_u64_le(data, cur)
            cur += 8
        if unit_len_u == 0 or unit_len_u > UInt64(sec_end - cur):
            break
        var unit_len = Int(unit_len_u)
        var unit_end = cur + unit_len
        if cur + 6 > unit_end:
            cur = unit_end
            continue
        var version = Int(_read_u16_le(data, cur))
        cur += 2
        if version < 2 or version > 5:
            cur = unit_end
            continue
        var addr_size = 8
        if version == 5:
            if cur + 2 > unit_end:
                cur = unit_end
                continue
            addr_size = Int(data[cur])
            cur += 2  # address_size + segment_selector_size
        var hdr_len_sz = 8 if is_64 else 4
        if cur + hdr_len_sz > unit_end:
            cur = unit_end
            continue
        var hdr_len_u = _read_u64_le(data, cur) if is_64 else UInt64(_read_u32_le(data, cur))
        cur += hdr_len_sz
        if hdr_len_u > UInt64(unit_end - cur):
            cur = unit_end
            continue
        var prog_start = cur + Int(hdr_len_u)
        if cur + 5 > prog_start:
            cur = unit_end
            continue
        var min_inst_len = Int(data[cur]); cur += 1
        if min_inst_len <= 0:
            min_inst_len = 1
        if version >= 4:
            if cur + 1 > prog_start:
                cur = unit_end
                continue
            cur += 1  # maximum_operations_per_instruction
        if cur + 4 > prog_start:
            cur = unit_end
            continue
        var default_is_stmt = data[cur] != 0; cur += 1
        var lb_u = Int(data[cur]); cur += 1
        var line_base = lb_u - 256 if lb_u >= 128 else lb_u
        var line_range = Int(data[cur]); cur += 1
        if line_range <= 0:
            line_range = 1
        var opcode_base = Int(data[cur]); cur += 1
        var std_op_lens = List[Int](capacity=max(0, opcode_base - 1))
        for _ in range(max(0, opcode_base - 1)):
            if cur >= prog_start:
                break
            std_op_lens.append(Int(data[cur]))
            cur += 1

        var dirs = List[String]()
        var files = List[String]()
        if version <= 4:
            # Include directories (1-based; 0 = compilation dir)
            while cur < prog_start and data[cur] != 0:
                var d = _read_cstr_at(data, cur, prog_start)
                cur += d.byte_length() + 1
                dirs.append(d^)
            if cur < prog_start and data[cur] == 0:
                cur += 1
            # File names (1-based in DWARF v2-v4; insert placeholder at index 0)
            files.append(String())
            while cur < prog_start and data[cur] != 0:
                var fname = _read_cstr_at(data, cur, prog_start)
                cur += fname.byte_length() + 1
                var dir_idx = Int(_dwarf_read_uleb128(data, cur, prog_start))
                _ = _dwarf_read_uleb128(data, cur, prog_start)  # mtime
                _ = _dwarf_read_uleb128(data, cur, prog_start)  # file_len
                if dir_idx > 0 and dir_idx <= len(dirs) and dirs[dir_idx - 1].byte_length() > 0:
                    files.append(dirs[dir_idx - 1] + "/" + fname)
                else:
                    files.append(fname^)
        else:
            # DWARF v5 directory & file tables
            if cur < prog_start:
                var dfmt_cnt = Int(data[cur]); cur += 1
                var dfmt_ct = List[Int](capacity=dfmt_cnt)
                var dfmt_fm = List[Int](capacity=dfmt_cnt)
                for _ in range(dfmt_cnt):
                    dfmt_ct.append(Int(_dwarf_read_uleb128(data, cur, prog_start)))
                    dfmt_fm.append(Int(_dwarf_read_uleb128(data, cur, prog_start)))
                var d_cnt = Int(_dwarf_read_uleb128(data, cur, prog_start))
                for _ in range(d_cnt):
                    var dpath = String()
                    for fi in range(dfmt_cnt):
                        if dfmt_ct[fi] == 1:  # DW_LNCT_path
                            dpath = _dwarf_read_form_str(
                                data, cur, prog_start, dfmt_fm[fi], is_64,
                                line_str[1], line_str[2], debug_str[1], debug_str[2],
                            )
                        else:
                            _ = _dwarf_read_form_str(
                                data, cur, prog_start, dfmt_fm[fi], is_64,
                                line_str[1], line_str[2], debug_str[1], debug_str[2],
                            )
                    dirs.append(dpath^)
            if cur < prog_start:
                var ffmt_cnt = Int(data[cur]); cur += 1
                var ffmt_ct = List[Int](capacity=ffmt_cnt)
                var ffmt_fm = List[Int](capacity=ffmt_cnt)
                for _ in range(ffmt_cnt):
                    ffmt_ct.append(Int(_dwarf_read_uleb128(data, cur, prog_start)))
                    ffmt_fm.append(Int(_dwarf_read_uleb128(data, cur, prog_start)))
                var f_cnt = Int(_dwarf_read_uleb128(data, cur, prog_start))
                for _ in range(f_cnt):
                    var fpath = String()
                    var fdir = 0
                    for fi in range(ffmt_cnt):
                        if ffmt_ct[fi] == 1:  # DW_LNCT_path
                            fpath = _dwarf_read_form_str(
                                data, cur, prog_start, ffmt_fm[fi], is_64,
                                line_str[1], line_str[2], debug_str[1], debug_str[2],
                            )
                        elif ffmt_ct[fi] == 2:  # DW_LNCT_directory_index
                            fdir = _dwarf_read_form_uint(data, cur, prog_start, ffmt_fm[fi])
                        else:
                            _ = _dwarf_read_form_str(
                                data, cur, prog_start, ffmt_fm[fi], is_64,
                                line_str[1], line_str[2], debug_str[1], debug_str[2],
                            )
                    if fdir >= 0 and fdir < len(dirs) and dirs[fdir].byte_length() > 0 and not fpath.startswith("/"):
                        files.append(dirs[fdir] + "/" + fpath)
                    else:
                        files.append(fpath^)

        # Execute the DWARF Line Number Program state machine
        var pc = prog_start
        var reg_addr = UInt64(0)
        var reg_file = 1
        var reg_line = 1
        var reg_is_stmt = default_is_stmt
        while pc < unit_end and len(rows) < 262144:
            var op = Int(data[pc])
            pc += 1
            if op == 0:
                # Extended opcode
                var ext_len_u = _dwarf_read_uleb128(data, pc, unit_end)
                if ext_len_u == 0 or ext_len_u > UInt64(unit_end - pc):
                    pc = unit_end
                    continue
                var ext_end = pc + Int(ext_len_u)
                var ext_op = Int(data[pc])
                pc += 1
                if ext_op == 1:  # DW_LNE_end_sequence
                    var fname = files[reg_file] if (reg_file >= 0 and reg_file < len(files)) else String()
                    rows.append(DwarfLineRow(reg_addr, fname^, reg_line, True))
                    reg_addr = UInt64(0)
                    reg_file = 1
                    reg_line = 1
                    reg_is_stmt = default_is_stmt
                elif ext_op == 2:  # DW_LNE_set_address
                    if addr_size == 8 and pc + 8 <= ext_end:
                        reg_addr = _read_u64_le(data, pc)
                    elif addr_size == 4 and pc + 4 <= ext_end:
                        reg_addr = UInt64(_read_u32_le(data, pc))
                elif ext_op == 3:  # DW_LNE_define_file
                    var df_name = _read_cstr_at(data, pc, ext_end)
                    pc += df_name.byte_length() + 1
                    var df_dir = Int(_dwarf_read_uleb128(data, pc, ext_end))
                    if df_dir > 0 and df_dir <= len(dirs) and dirs[df_dir - 1].byte_length() > 0:
                        files.append(dirs[df_dir - 1] + "/" + df_name)
                    else:
                        files.append(df_name^)
                pc = ext_end
            elif op < opcode_base:
                if op == 1:  # DW_LNS_copy
                    var fname = files[reg_file] if (reg_file >= 0 and reg_file < len(files)) else String()
                    rows.append(DwarfLineRow(reg_addr, fname^, reg_line, False))
                elif op == 2:  # DW_LNS_advance_pc
                    reg_addr += _dwarf_read_uleb128(data, pc, unit_end) * UInt64(min_inst_len)
                elif op == 3:  # DW_LNS_advance_line
                    reg_line += Int(_dwarf_read_sleb128(data, pc, unit_end))
                elif op == 4:  # DW_LNS_set_file
                    reg_file = Int(_dwarf_read_uleb128(data, pc, unit_end))
                elif op == 5:  # DW_LNS_set_column
                    _ = _dwarf_read_uleb128(data, pc, unit_end)
                elif op == 6:  # DW_LNS_negate_stmt
                    reg_is_stmt = not reg_is_stmt
                elif op == 7 or op == 10 or op == 11:
                    pass  # set_basic_block / set_prologue_end / set_epilogue_begin
                elif op == 8:  # DW_LNS_const_add_pc
                    var adj = 255 - opcode_base
                    reg_addr += UInt64((adj // line_range) * min_inst_len)
                elif op == 9:  # DW_LNS_fixed_advance_pc
                    if pc + 2 <= unit_end:
                        reg_addr += UInt64(_read_u16_le(data, pc))
                        pc += 2
                elif op == 12:  # DW_LNS_set_isa
                    _ = _dwarf_read_uleb128(data, pc, unit_end)
                else:
                    var n_args = std_op_lens[op - 1] if (op - 1 < len(std_op_lens)) else 0
                    for _ in range(n_args):
                        _ = _dwarf_read_uleb128(data, pc, unit_end)
            else:
                # Special opcode
                var adj = op - opcode_base
                reg_addr += UInt64((adj // line_range) * min_inst_len)
                reg_line += line_base + (adj % line_range)
                var fname = files[reg_file] if (reg_file >= 0 and reg_file < len(files)) else String()
                rows.append(DwarfLineRow(reg_addr, fname^, reg_line, False))
        _ = reg_is_stmt
        cur = unit_end
    return rows^


def resolve_dwarf_line(rows: List[DwarfLineRow], rel_addr: UInt64) -> Tuple[Bool, String, Int]:
    """Resolves `rel_addr` against decoded DWARF `.debug_line` rows into `(found, file, line)`."""
    var n = len(rows)
    if n == 0:
        return (False, String(), 0)
    var best_idx = -1
    var best_dist = UInt64(0xFFFFFFFFFFFFFFFF)
    for i in range(n):
        ref r = rows[i]
        if r.end_sequence:
            continue
        if rel_addr < r.address:
            continue
        if i + 1 < n and rel_addr < rows[i + 1].address:
            var dist = rel_addr - r.address
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        elif rel_addr == r.address and best_idx < 0:
            best_dist = UInt64(0)
            best_idx = i
    if best_idx < 0:
        return (False, String(), 0)
    return (True, rows[best_idx].file, rows[best_idx].line)


def symbolize_crash_backtrace(
    elf_bytes: List[UInt8], addrs: List[UInt64], load_base: UInt64 = 0
) -> List[String]:
    """Offline symbolizer converting raw crash PC/frame addresses into `symbol+0xoff` strings,
    supporting ELF64, Mach-O 64, and PE binaries, appending ` at file:line` when DWARF `.debug_line` is present."""
    var syms = parse_binary_symtab(elf_bytes)
    var line_rows = parse_elf64_dwarf_line(elf_bytes)
    var out = List[String](capacity=len(addrs))
    for i in range(len(addrs)):
        var rel = addrs[i] - load_base if addrs[i] >= load_base else addrs[i]
        var entry = symbolize_address_elf(syms, rel)
        var loc = resolve_dwarf_line(line_rows, rel)
        if loc[0] and loc[1].byte_length() > 0:
            entry += " at " + loc[1] + ":" + String(loc[2])
        out.append(entry^)
    return out^


def _parse_hex_u64_slice(raw: Span[UInt8, _], start: Int, end: Int) -> Tuple[Bool, UInt64]:
    var pos = start
    if pos + 2 <= end and raw[pos] == 48 and (raw[pos + 1] == 120 or raw[pos + 1] == 88):
        pos += 2
    if pos >= end:
        return (False, UInt64(0))
    var val = UInt64(0)
    var digits = 0
    while pos < end:
        var b = raw[pos]
        var nib: Int
        if b >= 48 and b <= 57:
            nib = Int(b - 48)
        elif b >= 97 and b <= 102:
            nib = Int(b - 87)
        elif b >= 65 and b <= 70:
            nib = Int(b - 55)
        else:
            break
        val = (val << 4) | UInt64(nib)
        digits += 1
        pos += 1
    return (digits > 0, val)


def _extract_first_hex_addr(line: String) -> Tuple[Bool, UInt64]:
    """Finds the first `0x<hex>` address token in `line`."""
    var raw = line.as_bytes()
    var n = len(raw)
    var i = 0
    while i + 2 < n:
        if raw[i] == 48 and (raw[i + 1] == 120 or raw[i + 1] == 88):
            var parsed = _parse_hex_u64_slice(raw, i, n)
            if parsed[0]:
                return parsed
        i += 1
    return (False, UInt64(0))


def _path_basename(path: String) -> String:
    var raw = path.as_bytes()
    var last_slash = -1
    for i in range(len(raw)):
        if raw[i] == 47 or raw[i] == 92:
            last_slash = i
    if last_slash < 0 or last_slash + 1 >= len(raw):
        return path
    var out = List[UInt8](capacity=len(raw) - last_slash - 1)
    for i in range(last_slash + 1, len(raw)):
        out.append(raw[i])
    return String(unsafe_from_utf8=out)


def _infer_load_base_from_maps(lines: List[String], binary_path: String) -> UInt64:
    """Infers the PIE load base (`start - file_offset`) from `/proc/self/maps` lines in a crash log."""
    var base_name = _path_basename(binary_path)
    var in_maps = False
    var best_base = UInt64(0)
    var found = False
    for li in range(len(lines)):
        var line = String(lines[li].strip())
        if line == "maps:":
            in_maps = True
            continue
        if in_maps and (line == "end" or line.byte_length() == 0):
            break
        if not in_maps:
            continue
        var matches = binary_path.byte_length() > 0 and (
            line.find(binary_path).or_else(-1) >= 0 or (base_name.byte_length() > 0 and line.find(base_name).or_else(-1) >= 0)
        )
        if not matches:
            continue
        # Format: `<start>-<end> <perms> <offset> ...`
        var parts = line.split(" ")
        if len(parts) < 3:
            continue
        var range_str = String(parts[0])
        var dash = range_str.find("-").or_else(-1)
        if dash <= 0:
            continue
        var start_s = String(range_str[byte=:dash])
        var off_s = String(parts[2])
        var s_raw = start_s.as_bytes()
        var o_raw = off_s.as_bytes()
        var p_start = _parse_hex_u64_slice(s_raw, 0, len(s_raw))
        var p_off = _parse_hex_u64_slice(o_raw, 0, len(o_raw))
        if p_start[0] and p_off[0] and p_start[1] >= p_off[1]:
            var cand = p_start[1] - p_off[1]
            if not found or cand < best_base:
                best_base = cand
                found = True
    return best_base


def symbolize_crash_log_file(log_path: String, binary_path: String) -> String:
    """Offline crash-log symbolizer for `flint crash symbolize`.

    Reads `log_path` and `binary_path` (falling back to the log's `executable:` field if
    `binary_path` is empty), parses ELF64 `.symtab`/`.dynsym` + DWARF `.debug_line` tables,
    infers any PIE load base from `maps:`, and annotates every backtrace frame address with
    `symbol+0xoff` and `at file:line`.
    """
    var log_bytes = read_bytes(log_path)
    if len(log_bytes) == 0:
        return String()
    var log_text = String(unsafe_from_utf8=log_bytes)
    var raw_lines = log_text.split("\n")
    var lines = List[String](capacity=len(raw_lines))
    for i in range(len(raw_lines)):
        lines.append(String(raw_lines[i]))

    var bin_path = binary_path
    if bin_path.byte_length() == 0:
        for i in range(len(lines)):
            var s = String(lines[i].strip())
            if s.startswith("executable:"):
                bin_path = String(s[byte=11:].strip())
                break

    var elf_bytes = read_bytes(bin_path) if bin_path.byte_length() > 0 else List[UInt8]()
    var syms = parse_binary_symtab(elf_bytes)
    var line_rows = parse_elf64_dwarf_line(elf_bytes)
    var load_base = _infer_load_base_from_maps(lines, bin_path)

    var out = String()
    var in_backtrace = False
    for i in range(len(lines)):
        var line = lines[i]
        var trimmed = String(line.strip())
        if trimmed == "backtrace:":
            in_backtrace = True
            out += line + "\n"
            continue
        if in_backtrace and (
            trimmed.startswith("cvars:")
            or trimmed.startswith("log:")
            or trimmed.startswith("maps:")
            or trimmed == "end"
        ):
            in_backtrace = False

        var is_frame_line = in_backtrace or trimmed.startswith("#") or trimmed.startswith("pc ")
        if is_frame_line:
            var addr_res = _extract_first_hex_addr(line)
            if addr_res[0]:
                var addr = addr_res[1]
                var rel = addr - load_base if (load_base > 0 and addr >= load_base) else addr
                var entry = symbolize_address_elf(syms, rel)
                var loc = resolve_dwarf_line(line_rows, rel)
                if loc[0] and loc[1].byte_length() > 0:
                    entry += " at " + loc[1] + ":" + String(loc[2])
                out += line + "  -> " + entry + "\n"
                continue
        if i + 1 < len(lines) or line.byte_length() > 0:
            out += line + "\n"
    return out^


def format_profiler_flight_recorder(timeline: ProfileTimeline, max_frames: Int = 30) -> String:
    """Formats the last `max_frames` (default 30) profiled frames for crash flight-recorder reports."""
    return timeline.format_flight_recorder(max_frames)


def update_crash_flight_recorder(timeline: ProfileTimeline, max_frames: Int = 30):
    """Publishes the latest 30-frame `ProfileTimeline` flight-recorder snapshot into dedicated 8 KiB `T_FLIGHT_RECORDER` (#024)."""
    if anchor_ready():
        set_text(T_FLIGHT_RECORDER, format_profiler_flight_recorder(timeline, max_frames))


def dump_crash_flight_recorder(
    timeline: ProfileTimeline, out_path: String, max_frames: Int = 30
) -> Bool:
    """Writes the last-30-frame `ProfileTimeline` flight-recorder dump to `out_path`."""
    var txt = format_profiler_flight_recorder(timeline, max_frames)
    var raw = List[UInt8](capacity=txt.byte_length())
    for b in txt.as_bytes():
        raw.append(b)
    return write_bytes(out_path, raw)


# ---------------------------------------------------------------------------
# Cross-OS Binary Metadata & Symbolization: Mach-O 64 (macOS) & PE/COFF (Windows)
# ---------------------------------------------------------------------------


def _append_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> 8) & UInt32(0xFF)))
    out.append(UInt8((v >> 16) & UInt32(0xFF)))
    out.append(UInt8((v >> 24) & UInt32(0xFF)))


def _append_u64_le(mut out: List[UInt8], v: UInt64):
    for i in range(8):
        out.append(UInt8((v >> UInt64(i * 8)) & UInt64(0xFF)))


def _hex_bytes(data: List[UInt8], start: Int, count: Int) -> String:
    if start < 0 or count <= 0 or start + count > len(data):
        return String()
    var out = String()
    for i in range(count):
        var b = Int(data[start + i])
        out += hex_digit(b >> 4) + hex_digit(b & 15)
    return out^


def macho_build_id(data: List[UInt8]) -> String:
    """Extracts the 16-byte `LC_UUID` (cmd `0x1B`) build identifier from a 64-bit Mach-O binary."""
    var n = len(data)
    if n < 32:
        return String()
    var magic = _read_u32_le(data, 0)
    if magic != UInt32(0xFEEDFACF):  # MH_MAGIC_64 little-endian
        return String()
    var ncmds = Int(_read_u32_le(data, 16))
    var sizeofcmds = Int(_read_u32_le(data, 20))
    if ncmds <= 0 or sizeofcmds <= 0 or 32 + sizeofcmds > n:
        return String()
    var pos = 32
    var end = 32 + sizeofcmds
    for _ in range(ncmds):
        if pos + 8 > end:
            break
        var cmd = _read_u32_le(data, pos)
        var cmdsize = Int(_read_u32_le(data, pos + 4))
        if cmdsize < 8 or pos + cmdsize > end:
            break
        if cmd == UInt32(0x1B) and cmdsize >= 24:  # LC_UUID
            return _hex_bytes(data, pos + 8, 16)
        pos += cmdsize
    return String()


def parse_macho64_symtab(data: List[UInt8]) -> List[ElfSymbol]:
    """Pure-Mojo 64-bit Mach-O `LC_SYMTAB` (`0x02`) + `nlist_64` symbol table parser."""
    var syms = List[ElfSymbol]()
    var n = len(data)
    if n < 32:
        return syms^
    var magic = _read_u32_le(data, 0)
    if magic != UInt32(0xFEEDFACF):  # MH_MAGIC_64
        return syms^
    var ncmds = Int(_read_u32_le(data, 16))
    var sizeofcmds = Int(_read_u32_le(data, 20))
    if ncmds <= 0 or sizeofcmds <= 0 or 32 + sizeofcmds > n:
        return syms^
    var pos = 32
    var end = 32 + sizeofcmds
    for _ in range(ncmds):
        if pos + 8 > end:
            break
        var cmd = _read_u32_le(data, pos)
        var cmdsize = Int(_read_u32_le(data, pos + 4))
        if cmdsize < 8 or pos + cmdsize > end:
            break
        if cmd == UInt32(0x02) and cmdsize >= 24:  # LC_SYMTAB
            var symoff = Int(_read_u32_le(data, pos + 8))
            var nsyms = Int(_read_u32_le(data, pos + 12))
            var stroff = Int(_read_u32_le(data, pos + 16))
            var strsize = Int(_read_u32_le(data, pos + 20))
            if symoff < 0 or nsyms <= 0 or stroff < 0 or strsize <= 0:
                pos += cmdsize
                continue
            if symoff + nsyms * 16 > n or stroff + strsize > n:
                pos += cmdsize
                continue
            var str_end = stroff + strsize
            for k in range(nsyms):
                var eoff = symoff + k * 16
                var n_strx = Int(_read_u32_le(data, eoff))
                var n_type = Int(data[eoff + 4])
                var n_value = _read_u64_le(data, eoff + 8)
                # Skip STAB debug entries (0xE0 mask) and undefined/zero-addr entries
                if (n_type & 0xE0) != 0 or n_value == 0 or n_strx <= 0 or n_strx >= strsize:
                    continue
                var name = _read_cstr_at(data, stroff + n_strx, str_end)
                if name.byte_length() > 0:
                    syms.append(ElfSymbol(name^, n_value, UInt64(0)))
        pos += cmdsize
    return syms^


def pe_build_id(data: List[UInt8]) -> String:
    """Extracts a PE/COFF build ID: CodeView RSDS PDB GUID+Age if present, else `TimeDateStamp-SizeOfImage`."""
    var n = len(data)
    if n < 0x40 or data[0] != 0x4D or data[1] != 0x5A:  # "MZ"
        return String()
    var pe_off = Int(_read_u32_le(data, 0x3C))
    if pe_off < 0 or pe_off + 24 > n:
        return String()
    if data[pe_off] != 0x50 or data[pe_off + 1] != 0x45 or data[pe_off + 2] != 0 or data[pe_off + 3] != 0:
        return String()
    var coff = pe_off + 4
    var timestamp = _read_u32_le(data, coff + 4)
    var opt_size = Int(_read_u16_le(data, coff + 16))
    var opt_off = coff + 20
    var size_of_image = UInt32(0)
    if opt_size >= 60 and opt_off + 60 <= n:
        size_of_image = _read_u32_le(data, opt_off + 56)
    # Scan for embedded CodeView RSDS signature ("RSDS" + 16B GUID + 4B Age)
    var scan_lim = min(n - 24, 1024 * 1024)
    for i in range(pe_off + 24, scan_lim):
        if data[i] == 0x52 and data[i + 1] == 0x53 and data[i + 2] == 0x44 and data[i + 3] == 0x53:
            var guid_hex = _hex_bytes(data, i + 4, 16)
            var age = _read_u32_le(data, i + 20)
            return guid_hex + "-" + _hex_u64(UInt64(age))
    return _hex_u64(UInt64(timestamp)) + "-" + _hex_u64(UInt64(size_of_image))


def parse_pe_symtab(data: List[UInt8]) -> List[ElfSymbol]:
    """Pure-Mojo PE/COFF symbol table parser reading COFF `PointerToSymbolTable` entries."""
    var syms = List[ElfSymbol]()
    var n = len(data)
    if n < 0x40 or data[0] != 0x4D or data[1] != 0x5A:
        return syms^
    var pe_off = Int(_read_u32_le(data, 0x3C))
    if pe_off < 0 or pe_off + 24 > n:
        return syms^
    if data[pe_off] != 0x50 or data[pe_off + 1] != 0x45 or data[pe_off + 2] != 0 or data[pe_off + 3] != 0:
        return syms^
    var coff = pe_off + 4
    var sym_off = Int(_read_u32_le(data, coff + 8))
    var nsyms = Int(_read_u32_le(data, coff + 12))
    if sym_off <= 0 or nsyms <= 0 or sym_off + nsyms * 18 > n:
        return syms^
    var str_off = sym_off + nsyms * 18
    var str_size = Int(_read_u32_le(data, str_off)) if str_off + 4 <= n else 0
    var str_end = min(n, str_off + str_size)
    var k = 0
    while k < nsyms:
        var eoff = sym_off + k * 18
        var val = _read_u32_le(data, eoff + 8)
        var sec_num = Int(_read_u16_le(data, eoff + 12))
        var aux = Int(data[eoff + 17])
        var name = String()
        var first4 = _read_u32_le(data, eoff)
        if first4 == UInt32(0):
            var s_idx = Int(_read_u32_le(data, eoff + 4))
            if s_idx >= 4 and str_off + s_idx < str_end:
                name = _read_cstr_at(data, str_off + s_idx, str_end)
        else:
            var raw_n = List[UInt8]()
            for b_i in range(8):
                var ch = data[eoff + b_i]
                if ch == 0:
                    break
                raw_n.append(ch)
            name = String(unsafe_from_utf8=raw_n)
        if sec_num > 0 and val > 0 and name.byte_length() > 0:
            syms.append(ElfSymbol(name^, UInt64(val), UInt64(0)))
        k += 1 + aux
    return syms^


def binary_build_id(data: List[UInt8]) -> String:
    """Auto-detects ELF64, Mach-O 64, or PE/COFF binary and returns its build identifier."""
    var id = elf_build_id(data)
    if id.byte_length() > 0:
        return id^
    id = macho_build_id(data)
    if id.byte_length() > 0:
        return id^
    return pe_build_id(data)


def parse_binary_symtab(data: List[UInt8]) -> List[ElfSymbol]:
    """Auto-detects ELF64, Mach-O 64, or PE/COFF binary and returns parsed symbol entries."""
    var syms = parse_elf64_symtab(data)
    if len(syms) > 0:
        return syms^
    syms = parse_macho64_symtab(data)
    if len(syms) > 0:
        return syms^
    return parse_pe_symtab(data)


def encode_windows_minidump_bytes(
    exception_code: UInt32,
    pc: UInt64,
    sp: UInt64,
    fp: UInt64,
    build_id: String = "",
) -> List[UInt8]:
    """Encodes a standards-compliant Windows `MDMP` minidump payload containing 32B header,
    168-byte `MINIDUMP_EXCEPTION_STREAM` (type 6), 56-byte `MINIDUMP_SYSTEM_INFO` (type 7),
    and `CommentStreamA` (type 10)."""
    var n_streams = UInt32(3)
    var dir_rva = UInt32(32)  # Immediately after 32-byte MINIDUMP_HEADER
    var exc_rva = dir_rva + n_streams * UInt32(12)  # 68
    var exc_size = MINIDUMP_EXCEPTION_STREAM_BYTES  # 168
    var sys_rva = exc_rva + exc_size                # 236
    var sys_size = MINIDUMP_SYSTEM_INFO_BYTES       # 56
    var comment_rva = sys_rva + sys_size            # 292
    var comment = "flint-mdmp build_id=" + build_id
    var comment_bytes = comment.as_bytes()
    var comment_size = UInt32(len(comment_bytes) + 1)
    var out = List[UInt8](capacity=Int(comment_rva + comment_size))

    # MINIDUMP_HEADER (32 bytes)
    _append_u32_le(out, MINIDUMP_SIGNATURE)
    _append_u32_le(out, MINIDUMP_VERSION)
    _append_u32_le(out, n_streams)
    _append_u32_le(out, dir_rva)
    _append_u32_le(out, UInt32(0))  # CheckSum
    _append_u32_le(out, UInt32(0))  # TimeDateStamp
    _append_u64_le(out, UInt64(0))  # Flags (MiniDumpNormal)

    # MINIDUMP_DIRECTORY[3] (3 * 12 = 36 bytes)
    _append_u32_le(out, MINIDUMP_STREAM_EXCEPTION)
    _append_u32_le(out, exc_size)
    _append_u32_le(out, exc_rva)
    _append_u32_le(out, MINIDUMP_STREAM_SYSTEM_INFO)
    _append_u32_le(out, sys_size)
    _append_u32_le(out, sys_rva)
    _append_u32_le(out, MINIDUMP_STREAM_COMMENT_A)
    _append_u32_le(out, comment_size)
    _append_u32_le(out, comment_rva)

    # Standard MINIDUMP_EXCEPTION_STREAM (168 bytes):
    #   ThreadId (4) + __alignment (4) + MINIDUMP_EXCEPTION (152) + ThreadContext (8)
    _append_u32_le(out, UInt32(1))        # ThreadId
    _append_u32_le(out, UInt32(0))        # __alignment
    _append_u32_le(out, exception_code)   # ExceptionCode
    _append_u32_le(out, UInt32(0))        # ExceptionFlags
    _append_u64_le(out, UInt64(0))        # ExceptionRecord
    _append_u64_le(out, pc)               # ExceptionAddress
    _append_u32_le(out, UInt32(2))        # NumberParameters (SP, FP)
    _append_u32_le(out, UInt32(0))        # __unusedAlignment
    _append_u64_le(out, sp)               # ExceptionInformation[0]
    _append_u64_le(out, fp)               # ExceptionInformation[1]
    for _ in range(13):
        _append_u64_le(out, UInt64(0))    # ExceptionInformation[2..14]
    _append_u32_le(out, UInt32(0))        # ThreadContext.DataSize
    _append_u32_le(out, UInt32(0))        # ThreadContext.Rva

    # Standard MINIDUMP_SYSTEM_INFO (56 bytes):
    #   ProcessorArchitecture(u16), Level(u16), Revision(u16), NumberOfProcessors(u8), ProductType(u8) = 8B
    #   Major(u32), Minor(u32), Build(u32), PlatformId(u32), CSDVersionRva(u32) = 20B
    #   SuiteMask(u16), Reserved2(u16) = 4B
    #   CPU_INFORMATION union (24B) -> total 56B
    var arch16 = UInt16(9 if IS_X86 else 12)  # 9=AMD64, 12=ARM64
    out.append(UInt8(arch16 & UInt16(0xFF)))
    out.append(UInt8((arch16 >> 8) & UInt16(0xFF)))
    out.append(UInt8(0)); out.append(UInt8(0))  # ProcessorLevel
    out.append(UInt8(0)); out.append(UInt8(0))  # ProcessorRevision
    out.append(UInt8(1))                        # NumberOfProcessors
    out.append(UInt8(1))                        # ProductType = VER_NT_WORKSTATION
    _append_u32_le(out, UInt32(10))             # MajorVersion
    _append_u32_le(out, UInt32(0))              # MinorVersion
    _append_u32_le(out, UInt32(0))              # BuildNumber
    _append_u32_le(out, UInt32(2))              # PlatformId = VER_PLATFORM_WIN32_NT
    _append_u32_le(out, UInt32(0))              # CSDVersionRva
    out.append(UInt8(0)); out.append(UInt8(0))  # SuiteMask
    out.append(UInt8(0)); out.append(UInt8(0))  # Reserved2
    for _ in range(6):
        _append_u32_le(out, UInt32(0))          # CPU_INFORMATION (24 bytes)

    # CommentStreamA payload
    for i in range(len(comment_bytes)):
        out.append(comment_bytes[i])
    out.append(UInt8(0))
    return out^


def write_windows_minidump(
    path: String,
    exception_code: UInt32,
    pc: UInt64,
    sp: UInt64,
    fp: UInt64,
    build_id: String = "",
) -> Bool:
    """Writes a Windows `MDMP` minidump file to `path`."""
    var payload = encode_windows_minidump_bytes(exception_code, pc, sp, fp, build_id)
    return write_bytes(path, payload)
