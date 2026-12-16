"""Workspace-confined file access for agent-supplied paths (`flint.devtools.safe_fs`).

ACP agents (`fs/read_text_file`, `fs/write_text_file`) and MCP clients (`asset.import`) name files
by path. These helpers keep every such access inside an allowed root:

- `resolve_confined_path`: lexical checks (no `..`, no NUL/control/backslash bytes, no hidden
  tool-config components such as `.git` or `.claude`, absolute paths only below the root).
- `open_beneath`: opens the path one component at a time from a directory fd of the root, with
  `O_NOFOLLOW` on every component, so a symlink swapped in after a check can never redirect the
  open outside the root (no lstat -> open race).
- `read_confined_regular`: the above plus `O_NONBLOCK` (a FIFO cannot hang the UI thread) and a
  regular-file check on the opened fd.
- `prepare_confined_write` + `write_confined_durable` / `write_confined_durable_bytes`: confined
  atomic replacement holding an `O_DIRECTORY | O_NOFOLLOW` parent dirfd and staging/renaming
  entirely via `openat(O_CREAT|O_EXCL|O_NOFOLLOW)` + `fstat` + `fsync` + `renameat` + dir `fsync`
  (zero path-resolution TOCTOU window).
"""
from std.collections import List
from std.ffi import external_call
from std.sys.info import CompilationTarget
from flint.platform.os import (
    _current_process_id,
    _fstat_regular_size,
    close_fd,
    file_size,
    is_directory,
    is_symlink,
    last_errno,
    make_dirs,
    parent_directory,
    read_bytes,
    real_path,
    write_file_durable,
)

comptime _SAFE_FS_IS_MACOS: Bool = CompilationTarget.is_macos()
comptime _SAFE_FS_IS_WINDOWS: Bool = (not CompilationTarget.is_linux()) and (not CompilationTarget.is_macos())
comptime _O_RDONLY: Int32 = 0
comptime _O_WRONLY: Int32 = 1
comptime _O_CREAT: Int32 = 0x0200 if _SAFE_FS_IS_MACOS else 0o100
comptime _O_EXCL: Int32 = 0x0800 if _SAFE_FS_IS_MACOS else 0o200
comptime _O_NONBLOCK: Int32 = 0x0004 if _SAFE_FS_IS_MACOS else 0o4000
comptime _O_CLOEXEC: Int32 = 0x1000000 if _SAFE_FS_IS_MACOS else 0o2000000
comptime _O_PATH: Int32 = 0 if _SAFE_FS_IS_MACOS else 0o10000000
comptime _O_NOFOLLOW: Int32 = Int32(0x0100) if _SAFE_FS_IS_MACOS else (Int32(0o400000) if CompilationTarget.is_x86() else Int32(0o100000))
comptime _O_DIRECTORY: Int32 = Int32(0x100000) if _SAFE_FS_IS_MACOS else (Int32(0o200000) if CompilationTarget.is_x86() else Int32(0o40000))
comptime LINUX_AT_FDCWD: Int32 = -100
comptime MACOS_AT_FDCWD: Int32 = -2
comptime _AT_FDCWD: Int32 = MACOS_AT_FDCWD if _SAFE_FS_IS_MACOS else LINUX_AT_FDCWD
comptime _ENOENT: Int32 = 2
comptime _EINTR: Int32 = 4
comptime _EEXIST: Int32 = 17
comptime _ELOOP: Int32 = 62 if _SAFE_FS_IS_MACOS else 40
comptime _STAT_MODE_OFF: Int = 4 if _SAFE_FS_IS_MACOS else (24 if CompilationTarget.is_x86() else 16)
comptime _STAT_MODE_IS_U16: Bool = _SAFE_FS_IS_MACOS
comptime _S_IFMT: UInt32 = 0o170000
comptime _S_IFREG: UInt32 = 0o100000

comptime SAFE_FS_OK: Int = 0
comptime SAFE_FS_MISSING: Int = 1
comptime SAFE_FS_NOT_REGULAR: Int = 2
comptime SAFE_FS_TOO_LARGE: Int = 3
comptime SAFE_FS_IO_ERROR: Int = 4
comptime SAFE_FS_REJECTED: Int = 5

comptime MAX_AGENT_TEXT_FILE_BYTES: Int = 16 * 1024 * 1024


def _c_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length() + 1)
    for b in s.as_bytes():
        out.append(b)
    out.append(0)
    return out^


def fnv1a64(data: Span[UInt8, _]) -> UInt64:
    """64-bit FNV-1a content hash (file revert guards: "is the file still what we wrote?")."""
    var h = UInt64(0xCBF29CE484222325)
    for i in range(len(data)):
        h = (h ^ UInt64(data[i])) * UInt64(0x100000001B3)
    return h


def text_hash64(s: String) -> UInt64:
    return fnv1a64(s.as_bytes())


def _has_bad_bytes(s: String) -> Bool:
    for b in s.as_bytes():
        if b < 32 or b == 92 or b == 127:
            return True
    return False


def _split_segments(path: String) raises -> List[String]:
    var segs = List[String]()
    var b = path.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        while i < n and b[i] == 47:
            i += 1
        if i >= n:
            break
        var j = i
        while j < n and b[j] != 47:
            j += 1
        var seg = String(path[byte=i:j])
        if seg == "..":
            raise Error("path traversal '..' rejected")
        if seg != ".":
            segs.append(seg^)
        i = j
    return segs^


def _strip_slashes(path: String) -> String:
    var cur = path
    while cur.byte_length() > 1 and cur.endswith("/"):
        var nxt = String(cur[byte=0 : cur.byte_length() - 1])
        cur = nxt^
    return cur^


def _realpath(path: String) -> String:
    var rp = real_path(path)
    return rp[1] if rp[0] else String("")


def _cwd() -> String:
    comptime if not _SAFE_FS_IS_WINDOWS:
        var buf = List[UInt8](length=4096, fill=0)
        if external_call["getcwd", Int](buf.unsafe_ptr(), Int64(4096)) == 0:
            return String("/")
        var n = 0
        while n < len(buf) and buf[n] != 0:
            n += 1
        var bytes = List[UInt8](capacity=n)
        for i in range(n):
            bytes.append(buf[i])
        return String(unsafe_from_utf8=bytes)
    else:
        return String(".")


def canonical_root(root: String) raises -> String:
    """Absolute, symlink-resolved form of an allowed root directory."""
    if root.byte_length() == 0 or _has_bad_bytes(root):
        raise Error("invalid root")
    var base = root
    if not base.startswith("/"):
        var c = _strip_slashes(_cwd())
        base = (c + "/" + root) if c != "/" else ("/" + root)
    var rp = _realpath(base)
    if rp.byte_length() == 0:
        raise Error("root does not exist: " + root)
    return _strip_slashes(rp)


struct ConfinedPath(Copyable, Movable):
    """A path proven (lexically) to lie below `root`; `segments` are relative to `root`."""
    var root: String
    var segments: List[String]

    def __init__(out self):
        self.root = String()
        self.segments = List[String]()

    def rel(self) -> String:
        var out = String()
        for i in range(len(self.segments)):
            if i > 0:
                out += "/"
            out += self.segments[i]
        return out^

    def abs(self) -> String:
        var r = self.root
        if r == "/":
            return "/" + self.rel()
        return r + "/" + self.rel()


def resolve_confined_path(root: String, user_path: String, allow_hidden: Bool = False) raises -> ConfinedPath:
    """Lexically confines `user_path` (relative to `root`, or absolute below it). Rejects `..`,
    control bytes, backslashes and hidden components (`.git`, `.claude`, ...; `.flint` is allowed).
    Symlinks are handled at open time by `open_beneath`."""
    if user_path.byte_length() == 0:
        raise Error("empty path rejected")
    if _has_bad_bytes(user_path):
        raise Error("forbidden NUL/control/backslash byte in path")
    var raw = _split_segments(user_path)
    var canon = canonical_root(root)
    var out = ConfinedPath()
    out.root = canon
    if user_path.startswith("/"):
        var clean = _strip_slashes(user_path)
        var lex_root = _strip_slashes(root) if root.startswith("/") else String("")
        var rel: String
        if canon != "/" and clean.startswith(canon + "/"):
            rel = String(clean[byte = canon.byte_length() + 1 : clean.byte_length()])
        elif lex_root.byte_length() > 1 and clean.startswith(lex_root + "/"):
            rel = String(clean[byte = lex_root.byte_length() + 1 : clean.byte_length()])
        elif canon == "/":
            rel = clean
        else:
            raise Error("absolute path outside the allowed root rejected: " + user_path)
        out.segments = _split_segments(rel)
    else:
        out.segments = raw^
    if len(out.segments) == 0:
        raise Error("path must name a file inside the allowed root")
    if not allow_hidden:
        for i in range(len(out.segments)):
            ref seg = out.segments[i]
            if seg.startswith(".") and seg != ".flint":
                raise Error("hidden or tool-config path rejected: " + seg)
    return out^


def _is_safe_segment(seg: String) -> Bool:
    if seg.byte_length() == 0 or seg == "." or seg == "..":
        return False
    for b in seg.as_bytes():
        if b == 47 or b < 32 or b == 92 or b == 127:
            return False
    return True


def _openat(dfd: Int32, name: String, flags: Int32, mode: Int32 = 0) -> Int32:
    comptime if not _SAFE_FS_IS_WINDOWS:
        var c = _c_bytes(name)
        while True:
            var fd = external_call["openat", Int32](dfd, c.unsafe_ptr(), flags, mode)
            if fd < 0 and last_errno() == _EINTR:
                continue
            _ = c[0]
            return fd
    else:
        return Int32(-1)


def _renameat(old_dfd: Int32, old_name: String, new_dfd: Int32, new_name: String) -> Int32:
    comptime if not _SAFE_FS_IS_WINDOWS:
        var c_old = _c_bytes(old_name)
        var c_new = _c_bytes(new_name)
        var rc = external_call["renameat", Int32](old_dfd, c_old.unsafe_ptr(), new_dfd, c_new.unsafe_ptr())
        _ = c_old[0]
        _ = c_new[0]
        return rc
    else:
        return Int32(-1)


def _unlinkat(dfd: Int32, name: String, flags: Int32 = 0) -> Int32:
    comptime if not _SAFE_FS_IS_WINDOWS:
        var c = _c_bytes(name)
        var rc = external_call["unlinkat", Int32](dfd, c.unsafe_ptr(), flags)
        _ = c[0]
        return rc
    else:
        return Int32(-1)


def _fsync_fd(fd: Int) -> Bool:
    comptime if not _SAFE_FS_IS_WINDOWS:
        while True:
            var rc = external_call["fsync", Int32](Int32(fd))
            if rc == 0:
                return True
            if last_errno() == _EINTR:
                continue
            return False
    else:
        return True


def _write_all_fd(fd: Int, mut data: List[UInt8]) -> Bool:
    comptime if not _SAFE_FS_IS_WINDOWS:
        var total = len(data)
        var off = 0
        while off < total:
            var n = Int(
                external_call["write", Int64](
                    Int32(fd), data.unsafe_ptr().unsafe_offset(off), Int64(total - off)
                )
            )
            if n < 0 and last_errno() == _EINTR:
                continue
            if n <= 0:
                return False
            off += n
        _ = len(data)
        return True
    else:
        return False


def _open_parent_beneath(
    cp: ConfinedPath, create_dirs: Bool = False, readable: Bool = False
) -> Tuple[Int, Int]:
    """Opens the parent directory of `cp` walking from `cp.root` one component at a time with
    `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`. When `readable` is True, the final parent dirfd is
    opened with `O_RDONLY` (so it can be `fsync`'d). Returns `(dfd, status)`."""
    var n = len(cp.segments)
    if n <= 0 or cp.root.byte_length() == 0:
        return (-1, SAFE_FS_REJECTED)
    if not _is_safe_segment(cp.segments[n - 1]):
        return (-1, SAFE_FS_REJECTED)
    var root_flags = (_O_RDONLY if (readable and n == 1) else _O_PATH) | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC
    var dfd = _openat(_AT_FDCWD, cp.root, root_flags)
    if dfd < 0:
        var err = last_errno()
        return (-1, SAFE_FS_REJECTED if err == _ELOOP else SAFE_FS_IO_ERROR)
    for i in range(n - 1):
        if not _is_safe_segment(cp.segments[i]):
            close_fd(Int(dfd))
            return (-1, SAFE_FS_REJECTED)
        var step_flags = (
            (_O_RDONLY if (readable and i == n - 2) else _O_PATH)
            | _O_DIRECTORY
            | _O_NOFOLLOW
            | _O_CLOEXEC
        )
        var nfd = _openat(dfd, cp.segments[i], step_flags)
        if nfd < 0 and create_dirs and last_errno() == _ENOENT:
            comptime if not _SAFE_FS_IS_WINDOWS:
                var c = _c_bytes(cp.segments[i])
                _ = external_call["mkdirat", Int32](dfd, c.unsafe_ptr(), UInt32(0o755))
                _ = c[0]
            nfd = _openat(dfd, cp.segments[i], step_flags)
        if nfd < 0:
            var err = last_errno()
            close_fd(Int(dfd))
            return (-1, SAFE_FS_MISSING if err == _ENOENT else SAFE_FS_REJECTED)
        close_fd(Int(dfd))
        dfd = nfd
    return (Int(dfd), SAFE_FS_OK)


def open_beneath(cp: ConfinedPath, final_flags: Int32, create_dirs: Bool = False) -> Tuple[Int, Int]:
    """Opens `cp` walking from its root one component at a time with `O_NOFOLLOW`: no component,
    final one included, may be a symlink. Returns `(fd, status)`; `fd` is -1 unless status is OK.
    With `create_dirs`, missing parent directories are created (mode 0755) along the way."""
    var parent = _open_parent_beneath(cp, create_dirs=create_dirs, readable=False)
    if parent[1] != SAFE_FS_OK:
        return (-1, parent[1])
    var dfd = Int32(parent[0])
    var fd = _openat(dfd, cp.segments[len(cp.segments) - 1], final_flags | _O_NOFOLLOW | _O_CLOEXEC)
    var err2 = last_errno()
    close_fd(Int(dfd))
    if fd < 0:
        return (-1, SAFE_FS_MISSING if err2 == _ENOENT else SAFE_FS_REJECTED)
    return (Int(fd), SAFE_FS_OK)


def _fd_mode(fd: Int) -> UInt32:
    comptime if not _SAFE_FS_IS_WINDOWS:
        var buf = List[UInt8](length=256, fill=0)
        if external_call["fstat", Int32](Int32(fd), buf.unsafe_ptr()) != 0:
            return 0
        comptime if _STAT_MODE_IS_U16:
            return UInt32(buf[_STAT_MODE_OFF]) | (UInt32(buf[_STAT_MODE_OFF + 1]) << 8)
        else:
            return (
                UInt32(buf[_STAT_MODE_OFF])
                | (UInt32(buf[_STAT_MODE_OFF + 1]) << 8)
                | (UInt32(buf[_STAT_MODE_OFF + 2]) << 16)
                | (UInt32(buf[_STAT_MODE_OFF + 3]) << 24)
            )
    else:
        return _S_IFREG


def read_fd_regular(fd: Int, max_bytes: Int) -> Tuple[Int, List[UInt8]]:
    """Reads a whole regular file from `fd` (closed by the caller)."""
    comptime if not _SAFE_FS_IS_WINDOWS:
        var size = _fstat_regular_size(fd)
        if size < 0:
            return (SAFE_FS_NOT_REGULAR, List[UInt8]())
        if size > max_bytes:
            return (SAFE_FS_TOO_LARGE, List[UInt8]())
        var data = List[UInt8](length=size, fill=0)
        var off = 0
        while off < size:
            var n = Int(external_call["read", Int64](Int32(fd), data.unsafe_ptr().unsafe_offset(off), Int64(size - off)))
            if n < 0 and last_errno() == _EINTR:
                continue
            if n <= 0:
                break
            off += n
        if off < size:
            data.resize(off, 0)
        return (SAFE_FS_OK, data^)
    else:
        return (SAFE_FS_IO_ERROR, List[UInt8]())


def read_confined_regular(cp: ConfinedPath, max_bytes: Int = MAX_AGENT_TEXT_FILE_BYTES) -> Tuple[Int, List[UInt8]]:
    """Reads a regular file below the root: per-component `O_NOFOLLOW`, `O_NONBLOCK` (a FIFO or
    device cannot block the caller) and an `fstat` regular-file check on the opened fd."""
    comptime if not _SAFE_FS_IS_WINDOWS:
        var o = open_beneath(cp, _O_RDONLY | _O_NONBLOCK)
        if o[1] != SAFE_FS_OK:
            return (o[1], List[UInt8]())
        var res = read_fd_regular(o[0], max_bytes)
        close_fd(o[0])
        return res^
    else:
        var full = cp.abs()
        if is_symlink(full):
            return (SAFE_FS_REJECTED, List[UInt8]())
        if is_directory(full):
            return (SAFE_FS_NOT_REGULAR, List[UInt8]())
        var sz = file_size(full)
        if sz < 0:
            return (SAFE_FS_MISSING, List[UInt8]())
        if sz > max_bytes:
            return (SAFE_FS_TOO_LARGE, List[UInt8]())
        return (SAFE_FS_OK, read_bytes(full))


def read_agent_file(root: String, user_path: String, max_bytes: Int = MAX_AGENT_TEXT_FILE_BYTES) -> Tuple[Int, List[UInt8], String]:
    """`resolve_confined_path` + `read_confined_regular`. Returns `(status, bytes, error_text)`."""
    var cp: ConfinedPath
    try:
        cp = resolve_confined_path(root, user_path)
    except e:
        return (SAFE_FS_REJECTED, List[UInt8](), String(e))
    var r = read_confined_regular(cp, max_bytes)
    var why = String("")
    if r[0] == SAFE_FS_MISSING:
        why = "file not found: " + user_path
    elif r[0] == SAFE_FS_NOT_REGULAR:
        why = "not a regular file: " + user_path
    elif r[0] == SAFE_FS_TOO_LARGE:
        why = "file too large: " + user_path
    elif r[0] == SAFE_FS_REJECTED:
        why = "symlink or non-directory component rejected: " + user_path
    elif r[0] != SAFE_FS_OK:
        why = "read failed: " + user_path
    return (r[0], r[1].copy(), why^)


def _check_target_regular_or_missing(dfd: Int32, leaf: String) -> Tuple[Int, Bool, Int, String]:
    """Inspects `leaf` inside open parent dirfd `dfd` with `O_PATH | O_NOFOLLOW | O_NONBLOCK`.
    Returns `(status, exists, existing_mode, error_text)`."""
    var tfd = _openat(dfd, leaf, _O_PATH | _O_NOFOLLOW | _O_CLOEXEC | _O_NONBLOCK)
    if tfd >= 0:
        var raw_mode = _fd_mode(Int(tfd))
        close_fd(Int(tfd))
        if (raw_mode & _S_IFMT) != _S_IFREG:
            return (
                SAFE_FS_NOT_REGULAR,
                True,
                0,
                "target exists and is not a regular file (or is a symlink)",
            )
        return (SAFE_FS_OK, True, Int(raw_mode & 0o7777), String(""))
    var err = last_errno()
    if err == _ENOENT:
        return (SAFE_FS_OK, False, 0, String(""))
    return (SAFE_FS_REJECTED, False, 0, "symlink or non-directory component rejected")


def prepare_confined_write(cp: ConfinedPath) -> Tuple[Int, String]:
    """Checks that `cp` can be replaced in place: parents are real directories below the root
    (missing ones are created), and neither the target nor its `.tmp` sibling is a symlink or
    a non-regular file. Returns `(status, error_text)`."""
    comptime if not _SAFE_FS_IS_WINDOWS:
        var parent = _open_parent_beneath(cp, create_dirs=True, readable=False)
        if parent[1] != SAFE_FS_OK:
            return (parent[1], "symlink or non-directory component rejected")
        var dfd = Int32(parent[0])
        var leaf = cp.segments[len(cp.segments) - 1]
        var tgt = _check_target_regular_or_missing(dfd, leaf)
        if tgt[0] != SAFE_FS_OK:
            close_fd(Int(dfd))
            return (tgt[0], tgt[3])
        var tmp_chk = _check_target_regular_or_missing(dfd, leaf + ".tmp")
        close_fd(Int(dfd))
        if tmp_chk[0] != SAFE_FS_OK:
            return (SAFE_FS_REJECTED, "temporary sibling is a symlink or special file")
        return (SAFE_FS_OK, String(""))
    else:
        var full = cp.abs()
        var pdir = parent_directory(full)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        if is_symlink(full) or is_directory(full):
            return (SAFE_FS_NOT_REGULAR, "target exists and is not a regular file (or is a symlink)")
        if is_symlink(full + ".tmp"):
            return (SAFE_FS_REJECTED, "temporary sibling is a symlink or special file")
        return (SAFE_FS_OK, String(""))


def write_confined_durable(cp: ConfinedPath, text: String) -> Tuple[Bool, String]:
    """TOCTOU-free confined atomic replace via open parent dirfd + `openat` + `renameat`.
    Returns `(ok, error_text)`."""
    var data = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        data.append(b)
    return write_confined_durable_bytes(cp, data)


def write_confined_durable_bytes(cp: ConfinedPath, mut data: List[UInt8]) -> Tuple[Bool, String]:
    """Binary twin of `write_confined_durable`: opens the parent directory beneath `cp.root` with
    `O_DIRECTORY | O_NOFOLLOW`, verifies the target via `fstat` on an `O_NOFOLLOW` fd, writes a
    private `O_CREAT | O_EXCL | O_NOFOLLOW` staging file via `openat`, `fstat`-checks it, `fsync`s
    it, atomically replaces the target via `renameat`, and `fsync`s the parent dirfd."""
    comptime if not _SAFE_FS_IS_WINDOWS:
        var parent = _open_parent_beneath(cp, create_dirs=True, readable=True)
        if parent[1] != SAFE_FS_OK:
            return (False, "symlink or non-directory component rejected")
        var dfd = Int32(parent[0])
        var leaf = cp.segments[len(cp.segments) - 1]

        var tgt = _check_target_regular_or_missing(dfd, leaf)
        if tgt[0] != SAFE_FS_OK:
            close_fd(Int(dfd))
            return (False, tgt[3])
        var exists = tgt[1]
        var existing_mode = tgt[2]
        var create_mode = Int32(existing_mode) if exists else Int32(0o666)

        var pid = _current_process_id()
        var stage_name = String("")
        var stage_fd = Int32(-1)
        var open_flags = _O_WRONLY | _O_CREAT | _O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
        for attempt in range(4096):
            stage_name = ".flint-write-" + String(pid) + "-" + String(attempt) + ".tmp"
            stage_fd = _openat(dfd, stage_name, open_flags, create_mode)
            if stage_fd >= 0:
                break
            if last_errno() != _EEXIST:
                close_fd(Int(dfd))
                return (False, "write failed: " + cp.rel())
        if stage_fd < 0:
            close_fd(Int(dfd))
            return (False, "write failed: " + cp.rel())

        if (_fd_mode(Int(stage_fd)) & _S_IFMT) != _S_IFREG:
            close_fd(Int(stage_fd))
            _ = _unlinkat(dfd, stage_name)
            close_fd(Int(dfd))
            return (False, "staging file is not a regular file")

        if exists and external_call["fchmod", Int32](stage_fd, UInt32(existing_mode)) != 0:
            close_fd(Int(stage_fd))
            _ = _unlinkat(dfd, stage_name)
            close_fd(Int(dfd))
            return (False, "write failed: " + cp.rel())

        if not _write_all_fd(Int(stage_fd), data):
            close_fd(Int(stage_fd))
            _ = _unlinkat(dfd, stage_name)
            close_fd(Int(dfd))
            return (False, "write failed: " + cp.rel())

        var synced = _fsync_fd(Int(stage_fd))
        var closed = external_call["close", Int32](stage_fd) == 0
        if not synced or not closed:
            _ = _unlinkat(dfd, stage_name)
            close_fd(Int(dfd))
            return (False, "write failed: " + cp.rel())

        var tgt_post = _check_target_regular_or_missing(dfd, leaf)
        if tgt_post[0] != SAFE_FS_OK:
            _ = _unlinkat(dfd, stage_name)
            close_fd(Int(dfd))
            return (False, tgt_post[3])

        if _renameat(dfd, stage_name, dfd, leaf) != 0:
            _ = _unlinkat(dfd, stage_name)
            close_fd(Int(dfd))
            return (False, "write failed: " + cp.rel())

        var dir_synced = _fsync_fd(Int(dfd))
        close_fd(Int(dfd))
        if not dir_synced:
            return (False, "write failed: " + cp.rel())
        return (True, String(""))
    else:
        var chk = prepare_confined_write(cp)
        if chk[0] != SAFE_FS_OK:
            return (False, chk[1])
        var ok = write_file_durable(cp.abs(), data)
        if not ok:
            return (False, "write failed: " + cp.rel())
        return (True, String(""))
