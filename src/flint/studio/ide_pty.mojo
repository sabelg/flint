"""Private controlling terminal for a Studio-owned TurboMojo process on Linux."""
from std.collections import List
from std.ffi import external_call
from std.math import max, min
from flint.devtools.job_runner import (
    ChildExecPrelude,
    child_exec_prelude,
    reap_child,
    signal_process_group,
)

comptime IDE_PTY_DEFAULT_SCROLLBACK: Int = 2048


def _c_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length() + 1)
    for b in s.as_bytes():
        out.append(b)
    out.append(0)
    return out^


struct IdePty(Movable):
    var fd: Int32
    var pid: Int32
    var pending: List[UInt8]
    var scrollback_capacity: Int
    var scrollback_ring: List[String]
    var scrollback_head: Int
    var scrollback_len: Int
    var scroll_offset: Int
    var _line_accum: List[UInt8]

    def __init__(out self, scrollback_capacity: Int = IDE_PTY_DEFAULT_SCROLLBACK):
        self.fd = -1
        self.pid = -1
        self.pending = List[UInt8]()
        self.scrollback_capacity = max(1, scrollback_capacity)
        self.scrollback_ring = List[String]()
        self.scrollback_head = 0
        self.scrollback_len = 0
        self.scroll_offset = 0
        self._line_accum = List[UInt8]()

    def __moveinit__(out self, deinit existing: Self):
        self.fd = existing.fd
        self.pid = existing.pid
        self.pending = existing.pending^
        self.scrollback_capacity = existing.scrollback_capacity
        self.scrollback_ring = existing.scrollback_ring^
        self.scrollback_head = existing.scrollback_head
        self.scrollback_len = existing.scrollback_len
        self.scroll_offset = existing.scroll_offset
        self._line_accum = existing._line_accum^
        existing.fd = -1
        existing.pid = -1

    def __deinit__(deinit self):
        self.stop()

    def clear_scrollback(mut self):
        self.scrollback_ring.clear()
        self.scrollback_head = 0
        self.scrollback_len = 0
        self.scroll_offset = 0
        self._line_accum.clear()

    def set_scrollback_capacity(mut self, cap: Int):
        var new_cap = max(1, cap)
        if new_cap == self.scrollback_capacity:
            return
        var old_count = self.scrollback_len
        var keep = min(old_count, new_cap)
        var new_ring = List[String](capacity=keep)
        var start = old_count - keep
        for i in range(keep):
            new_ring.append(self.scrollback_line_at(start + i))
        self.scrollback_capacity = new_cap
        self.scrollback_ring = new_ring^
        self.scrollback_len = keep
        self.scrollback_head = keep % new_cap
        self.scroll_offset = min(self.scroll_offset, max(0, self.scrollback_len - 1))

    def push_scrollback_line(mut self, line: String):
        """Appends `line` into the O(1) bounded circular scrollback ring buffer."""
        var cap = max(1, self.scrollback_capacity)
        if len(self.scrollback_ring) < cap:
            self.scrollback_ring.append(line)
            self.scrollback_len = len(self.scrollback_ring)
            self.scrollback_head = self.scrollback_len % cap
        else:
            self.scrollback_ring[self.scrollback_head] = line
            self.scrollback_head = (self.scrollback_head + 1) % cap
            self.scrollback_len = cap
        if self.scroll_offset > 0:
            self.scroll_offset = min(self.scroll_offset + 1, max(0, self.scrollback_len - 1))

    def ingest_output_bytes(mut self, data: List[UInt8]) -> Int:
        """Splits PTY output bytes on `\\n` (stripping `\\r`) and pushes completed lines into scrollback."""
        var pushed = 0
        for i in range(len(data)):
            var b = data[i]
            if b == 13:  # '\r'
                continue
            if b == 10:  # '\n'
                var line = String(unsafe_from_utf8=self._line_accum) if len(self._line_accum) > 0 else String("")
                self._line_accum.clear()
                self.push_scrollback_line(line)
                pushed += 1
            else:
                self._line_accum.append(b)
        return pushed

    @always_inline
    def scrollback_count(self) -> Int:
        return self.scrollback_len

    def scrollback_line_at(self, logical_idx: Int) -> String:
        """Returns retained line `logical_idx` (`0` = oldest, `scrollback_count() - 1` = newest)."""
        if logical_idx < 0 or logical_idx >= self.scrollback_len or len(self.scrollback_ring) == 0:
            return ""
        var cap = max(1, self.scrollback_capacity)
        if self.scrollback_len < cap:
            return self.scrollback_ring[logical_idx]
        var ring_idx = (self.scrollback_head + logical_idx) % cap
        return self.scrollback_ring[ring_idx]

    def scroll_up(mut self, lines: Int, viewport_rows: Int = 1):
        var max_off = max(0, self.scrollback_len - max(1, viewport_rows))
        self.scroll_offset = min(max_off, self.scroll_offset + max(0, lines))

    def scroll_down(mut self, lines: Int):
        self.scroll_offset = max(0, self.scroll_offset - max(0, lines))

    def scroll_to_bottom(mut self):
        self.scroll_offset = 0

    def active_partial_line(self) -> String:
        """Returns the current non-newline-terminated PTY line (e.g. active shell prompt)."""
        if len(self._line_accum) == 0:
            return String("")
        return String(unsafe_from_utf8=self._line_accum)

    def visible_scrollback_lines(self, viewport_rows: Int) -> List[String]:
        """Returns up to `viewport_rows` lines anchored at `scroll_offset` from the bottom,
        including any active non-newline-terminated prompt line when at the bottom."""
        var rows = max(1, viewport_rows)
        var has_partial = (self.scroll_offset == 0) and len(self._line_accum) > 0
        var total = self.scrollback_len + (1 if has_partial else 0)
        var max_off = max(0, self.scrollback_len - rows)
        var eff_off = min(max_off, max(0, self.scroll_offset))
        var end = total - eff_off
        var start = max(0, end - rows)
        var out = List[String](capacity=max(0, end - start))
        for i in range(start, end):
            if has_partial and i == self.scrollback_len:
                out.append(self.active_partial_line())
            else:
                out.append(self.scrollback_line_at(i))
        return out^

    def start_shell(mut self, cols: Int, rows: Int, shell_path: String = "/bin/bash") -> Bool:
        """Starts a non-modal dockable interactive shell PTY without requiring an external launcher."""
        self.stop()
        var size: Array[UInt16, 4] = [UInt16(max(1, rows)), UInt16(max(1, cols)), UInt16(0), UInt16(0)]
        var master = Int32(-1)
        var program = _c_bytes(shell_path if shell_path.byte_length() > 0 else String("/bin/bash"))
        var argv = List[Int](length=2, fill=0)
        argv[0] = Int(program.unsafe_ptr())
        var prelude = ChildExecPrelude()
        var pid = external_call["forkpty", Int32](
            Pointer(to=master), Int(0), Int(0), Pointer(to=size)
        )
        if pid == 0:
            child_exec_prelude(prelude, new_group=False)
            _ = external_call["close_range", Int32](UInt32(3), UInt32(0xFFFFFFFF), UInt32(0))
            _ = external_call["execv", Int32](program.unsafe_ptr(), argv.unsafe_ptr())
            external_call["_exit", NoneType](Int32(127))
        _ = program[0]
        _ = argv[0]
        _ = prelude.sigdfl[0]
        if pid < 0:
            return False
        self.fd = master
        self.pid = pid
        _ = external_call["fcntl", Int32](master, Int32(2), Int32(1))
        var fl = external_call["fcntl", Int32](master, Int32(3), Int32(0))
        if fl < 0 or external_call["fcntl", Int32](master, Int32(4), fl | Int32(2048)) < 0:
            self.stop()
            return False
        self.pending.clear()
        return True

    def start(mut self, cols: Int, rows: Int) -> Bool:
        self.stop()
        var size: Array[UInt16, 4] = [UInt16(max(1, rows)), UInt16(max(1, cols)), UInt16(0), UInt16(0)]
        var master = Int32(-1)
        # Bash expands the launcher's paths as individual arguments, after exec.
        # Every C string and the argv array are built before fork: the child must not allocate.
        var program = _c_bytes("/bin/bash")
        var option = _c_bytes("-c")
        var command = _c_bytes(
            'cd -- "$FLINT_STUDIO_PROJECT" && exec bash "$FLINT_STUDIO_IDE_LAUNCHER" studio'
            ' --ide-embedded "$FLINT_STUDIO_IDE_FILE"'
        )
        var argv = List[Int](length=4, fill=0)
        argv[0] = Int(program.unsafe_ptr())
        argv[1] = Int(option.unsafe_ptr())
        argv[2] = Int(command.unsafe_ptr())
        var prelude = ChildExecPrelude()
        var pid = external_call["forkpty", Int32](
            Pointer(to=master), Int(0), Int(0), Pointer(to=size)
        )
        if pid == 0:
            # forkpty already made the child a session (and process-group) leader.
            child_exec_prelude(prelude, new_group=False)
            _ = external_call["close_range", Int32](UInt32(3), UInt32(0xFFFFFFFF), UInt32(0))
            _ = external_call["execv", Int32](program.unsafe_ptr(), argv.unsafe_ptr())
            external_call["_exit", NoneType](Int32(127))
        _ = program[0]
        _ = option[0]
        _ = command[0]
        _ = argv[0]
        _ = prelude.sigdfl[0]
        if pid < 0:
            return False
        self.fd = master
        self.pid = pid
        _ = external_call["fcntl", Int32](master, Int32(2), Int32(1))
        var fl = external_call["fcntl", Int32](master, Int32(3), Int32(0))
        if fl < 0 or external_call["fcntl", Int32](master, Int32(4), fl | Int32(2048)) < 0:
            self.stop()
            return False
        self.pending.clear()
        return True

    def resize(self, cols: Int, rows: Int):
        if self.fd < 0 or cols <= 0 or rows <= 0:
            return
        var size: Array[UInt16, 4] = [UInt16(rows), UInt16(cols), UInt16(0), UInt16(0)]
        _ = external_call["ioctl", Int32](self.fd, UInt64(0x5414), Pointer(to=size))

    def send(mut self, s: String):
        for b in s.as_bytes():
            self.pending.append(b)

    def flush(mut self):
        if self.fd < 0 or not len(self.pending):
            return
        var n = external_call["write", Int](self.fd, self.pending.unsafe_ptr(), len(self.pending))
        if n > 0:
            var rest = List[UInt8]()
            for i in range(n, len(self.pending)):
                rest.append(self.pending[i])
            self.pending = rest^

    def poll_nonblocking_bytes(mut self, max_reads: Int = 8) -> List[UInt8]:
        """Non-blocking PTY read returning raw bytes while also feeding circular scrollback."""
        var raw = List[UInt8]()
        if self.fd < 0:
            return raw^
        var buf = List[UInt8](length=4096, fill=0)
        for _ in range(max(1, max_reads)):
            var n = external_call["read", Int](self.fd, buf.unsafe_ptr(), len(buf))
            if n <= 0:
                _ = self.reap()
                break
            var chunk = List[UInt8](capacity=n)
            for i in range(n):
                chunk.append(buf[i])
                raw.append(buf[i])
            _ = self.ingest_output_bytes(chunk)
        return raw^

    def poll_nonblocking_into_scrollback(mut self, max_reads: Int = 8) -> Int:
        """Non-blocking PTY drain into the circular scrollback ring (zero sleep, safe per UI frame)."""
        if self.fd < 0:
            return 0
        var buf = List[UInt8](length=4096, fill=0)
        var total_lines = 0
        for _ in range(max(1, max_reads)):
            var n = external_call["read", Int](self.fd, buf.unsafe_ptr(), len(buf))
            if n <= 0:
                _ = self.reap()
                break
            var chunk = List[UInt8](capacity=n)
            for i in range(n):
                chunk.append(buf[i])
            total_lines += self.ingest_output_bytes(chunk)
        return total_lines

    def reap(mut self, wait: Bool = False) -> Bool:
        if self.pid <= 0:
            return True
        var rr = reap_child(self.pid, block=wait)
        if rr[0]:
            self.pid = -1
            if self.fd >= 0:
                _ = external_call["close", Int32](self.fd)
                self.fd = -1
            return True
        return False

    def stop(mut self):
        """Ends the session without sleeping on the UI thread: closing the master hangs up the
        terminal, SIGHUP goes to the whole process group (the launcher, TurboMojo and anything they
        started), and whatever is still alive at the following non-blocking check is SIGKILLed
        (group-wide) and reaped. SIGKILL is immediate, so the final reap does not wait on the child."""
        if self.reap():
            if self.fd >= 0:
                _ = external_call["close", Int32](self.fd)
                self.fd = -1
            return
        if self.fd >= 0:
            _ = external_call["close", Int32](self.fd)
            self.fd = -1
        if self.pid > 0:
            signal_process_group(self.pid, Int32(1))
            if self.reap():
                return
            signal_process_group(self.pid, Int32(9))
            _ = self.reap(True)
