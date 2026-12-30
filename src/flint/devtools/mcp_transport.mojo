"""Flint v5 Studio-Agnostic MCP v2 Transport, Framing, Security & Gating (`mcp_transport.mojo`).

Pure devtools layer with ZERO imports from `flint.studio.*`:
  - POSIX AF_UNIX non-blocking socket listener (`FlintMcpUnixListener`) with `0700` runtime dir,
    `0600` socket mode, `SO_PEERCRED` peer UID/PID verification, per-client 4 MiB rx caps,
    EAGAIN-safe non-blocking tx queues, and round-robin budgeted dispatch via `McpTransportHandler`.
  - Constant-time auth token comparison, workspace path confinement (`sanitize_output_path`),
    LSP `Content-Length` & NDJSON framing (`encode_mcp_frame`, `parse_mcp_frame_at`, `parse_next_mcp_frame`).
  - Approval gate / once-grant TTL / replay fingerprinting helpers, `McpClientSession`,
    unified `McpToolEvent`, tool schema catalog, `McpUnixSessionClient`, and `run_mcp_connect_stdio`.
"""
from std.ffi import external_call
from std.math import abs, cos, isfinite, max, min, sin
from std.sys.info import CompilationTarget
from flint.assets.cooker_v2 import DEFAULT_COOK_CACHE_DIR, CookWorkspaceReport, cook_workspace
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote, json_text
from flint.core.jobs import JobPool, default_worker_count
from flint.core.math import Quat, Vec3
from flint.devtools.mcp_auth import McpSessionAuth, sign_mcp_envelope
from flint.devtools.safe_fs import resolve_confined_path
from flint.platform.os import (
    close_fd,
    env_now,
    env_value,
    get_time,
    is_directory,
    is_symlink,
    last_errno,
    make_dirs,
    parent_directory,
    read_bytes,
)

comptime MCP_PROTOCOL_VERSION = "2024-11-05"
comptime MAX_MCP_MESSAGE_BYTES: Int = 4 * 1024 * 1024  # 4 MiB per-client / per-frame cap
comptime MAX_MCP_INLINE_IMAGE_BYTES: Int = 2 * 1024 * 1024  # 2 MiB raw PNG cap (~2.67 MiB b64, well below 4 MiB)
comptime MAX_MCP_HEADER_BYTES: Int = 8 * 1024          # 8 KiB max header before \r\n\r\n

comptime JSONRPC_PARSE_ERROR: Int = -32700
comptime JSONRPC_INVALID_REQUEST: Int = -32600
comptime JSONRPC_METHOD_NOT_FOUND: Int = -32601
comptime JSONRPC_INVALID_PARAMS: Int = -32602
comptime JSONRPC_INTERNAL_ERROR: Int = -32603
comptime MCP_ERR_UNAUTHORIZED: Int = -32001
"""Server-defined JSON-RPC error: missing or wrong `auth_token` (distinct from a malformed request)."""
comptime MCP_ERR_NOT_INITIALIZED: Int = -32002
"""Server-defined JSON-RPC error: a request other than `initialize`/`ping` before `initialize`."""
comptime MCP_PROTOCOL_LATEST = "2025-06-18"
"""Newest MCP revision this server speaks; `initialize` echoes a supported client version or offers this."""

comptime _MCP_IS_MACOS: Bool = CompilationTarget.is_macos()
comptime _MCP_IS_WINDOWS: Bool = (not CompilationTarget.is_linux()) and (not CompilationTarget.is_macos())
comptime _AF_UNIX: Int32 = 1
comptime _SOCK_STREAM: Int32 = 1
comptime _SOCK_NONBLOCK: Int32 = 0 if _MCP_IS_MACOS else 2048
comptime _SOCK_CLOEXEC: Int32 = 0 if _MCP_IS_MACOS else 524288
comptime _SOL_SOCKET: Int32 = 0xFFFF if _MCP_IS_MACOS else 1
comptime _SOL_LOCAL: Int32 = 0
comptime _SO_PEERCRED: Int32 = 17
comptime _LOCAL_PEERCRED: Int32 = 0x001
comptime _LOCAL_PEERPID: Int32 = 0x002
comptime _MSG_NOSIGNAL: Int32 = 0 if _MCP_IS_MACOS else 0x4000
comptime _EINTR: Int32 = 4
comptime _EAGAIN: Int32 = 35 if _MCP_IS_MACOS else 11
comptime _EINPROGRESS: Int32 = 36 if _MCP_IS_MACOS else 115
comptime _O_NONBLOCK: Int32 = 0x0004 if _MCP_IS_MACOS else 0o4000
comptime _AT_FDCWD: Int32 = -2 if _MCP_IS_MACOS else -100
comptime _SOCKADDR_UN_LEN: UInt32 = 106 if _MCP_IS_MACOS else 110
comptime _SOCKADDR_UN_MAX_PATH: Int = 103 if _MCP_IS_MACOS else 107
comptime _POLLOUT: Int16 = 0x0004
comptime _POLLERR_MASK: Int16 = 0x0008 | 0x0010 | 0x0020

comptime _STAT_MODE_OFF: Int = 4 if _MCP_IS_MACOS else (24 if CompilationTarget.is_x86() else 16)
comptime _STAT_UID_OFF: Int = 12 if _MCP_IS_MACOS else (28 if CompilationTarget.is_x86() else 24)
comptime _S_IFMT: UInt32 = 0o170000
comptime _S_IFDIR: UInt32 = 0o040000
comptime _S_IFLNK: UInt32 = 0o120000
comptime _S_IFSOCK: UInt32 = 0o140000
comptime _STAT_INO_OFF: Int = 8
"""`st_ino` offset in `struct stat` (x86_64, aarch64, and macOS 64-bit stat: `st_ino` at +8)."""

# Per-client RBAC scope presets
comptime MCP_SCOPE_READ_ONLY: Int = 0
comptime MCP_SCOPE_ASSETS_ONLY: Int = 1
comptime MCP_SCOPE_FULL_EDITOR: Int = 2


# ============================================================================
# 0. POSIX Socket Permissions, Peer Auth, Bounded Send & Workspace Sandbox
# ============================================================================

def _c_string_from_span(sp: Span[UInt8, _], max_len: Int = 4096) -> String:
    var out = List[UInt8]()
    var lim = min(max_len, len(sp))
    for i in range(lim):
        var b = sp[i]
        if b == 0:
            break
        out.append(b)
    return String(unsafe_from_utf8=out)


def _lstat_mode_uid(path: String) -> Tuple[Bool, UInt32, UInt32]:
    if path.byte_length() == 0:
        return (False, 0, 0)
    var owned = path
    var buf = List[UInt8](length=256, fill=0)
    if external_call["lstat", Int32](owned.as_c_string_span(), buf.unsafe_ptr()) != 0:
        return (False, 0, 0)
    var mode: UInt32
    comptime if _MCP_IS_MACOS:
        mode = UInt32(buf[_STAT_MODE_OFF]) | (UInt32(buf[_STAT_MODE_OFF + 1]) << 8)
    else:
        mode = (
            UInt32(buf[_STAT_MODE_OFF])
            | (UInt32(buf[_STAT_MODE_OFF + 1]) << 8)
            | (UInt32(buf[_STAT_MODE_OFF + 2]) << 16)
            | (UInt32(buf[_STAT_MODE_OFF + 3]) << 24)
        )
    var uid = (
        UInt32(buf[_STAT_UID_OFF])
        | (UInt32(buf[_STAT_UID_OFF + 1]) << 8)
        | (UInt32(buf[_STAT_UID_OFF + 2]) << 16)
        | (UInt32(buf[_STAT_UID_OFF + 3]) << 24)
    )
    return (True, mode, uid)


def _lstat_ino(path: String) -> UInt64:
    """`st_ino` of `path` without following symlinks, or 0 when it does not exist."""
    if path.byte_length() == 0:
        return 0
    var owned = path
    var buf = List[UInt8](length=256, fill=0)
    if external_call["lstat", Int32](owned.as_c_string_span(), buf.unsafe_ptr()) != 0:
        return 0
    var ino = UInt64(0)
    for i in range(8):
        ino |= UInt64(buf[_STAT_INO_OFF + i]) << UInt64(8 * i)
    return ino


def _getcwd_str() -> String:
    var buf = List[UInt8](length=4096, fill=0)
    var got = external_call["getcwd", Int](buf.unsafe_ptr(), Int64(4096))
    if got == 0:
        return String(".")
    return _c_string_from_span(Span(buf), 4096)


def _realpath_existing(path: String) -> Tuple[Bool, String]:
    if path.byte_length() == 0:
        return (False, String())
    var owned = path
    var resolved = List[UInt8](length=4096, fill=0)
    var got = external_call["realpath", Int](owned.as_c_string_span(), resolved.unsafe_ptr())
    if got == 0:
        return (False, String())
    return (True, _c_string_from_span(Span(resolved), 4096))


def _strip_trailing_slashes(path: String) -> String:
    var cur = path
    while cur.byte_length() > 1 and cur.as_bytes()[cur.byte_length() - 1] == 47:
        var next_s = String(cur[byte=0 : cur.byte_length() - 1])
        cur = next_s^
    return cur^


def _has_forbidden_path_bytes(s: String) -> Bool:
    for b in s.as_bytes():
        if b < 32 or b == 92 or b == 127:  # NUL, control chars, backslash, DEL
            return True
    return False


def _trim_ascii_span(bytes: Span[UInt8, _], start: Int, end: Int) -> String:
    var s = start
    var e = end
    while s < e and (bytes[s] == 32 or bytes[s] == 9 or bytes[s] == 13):
        s += 1
    while e > s and (bytes[e - 1] == 32 or bytes[e - 1] == 9 or bytes[e - 1] == 13):
        e -= 1
    var out = List[UInt8](capacity=max(0, e - s))
    for i in range(s, e):
        out.append(bytes[i])
    return String(unsafe_from_utf8=out)


def _resolve_packaged_flpk_name(manifest_path: String) -> String:
    var raw = read_bytes(manifest_path)
    if len(raw) == 0:
        return String("assets.flpk")
    var prefix = "assets_pack="
    var plen = prefix.byte_length()
    var line_start = 0
    var n = len(raw)
    for idx in range(n + 1):
        if idx < n and raw[idx] != 10:
            continue
        var line = _trim_ascii_span(raw, line_start, idx)
        line_start = idx + 1
        if line.startswith(prefix):
            var lb = line.as_bytes()
            var val = _trim_ascii_span(lb, plen, len(lb))
            if val.byte_length() == 0:
                return String("assets.flpk")
            if val == "none":
                return String("")
            if (
                val == "."
                or val == ".."
                or val.find("/").or_else(-1) >= 0
                or val.find("..").or_else(-1) >= 0
                or _has_forbidden_path_bytes(val)
            ):
                return String("")
            return val^
    return String("assets.flpk")


def _canonical_args_json(args_json: String) -> String:
    """The arguments as the gate sees them (`json_text` of the parsed object), so a grant or a replay
    key matches the call however the client or the UI formatted the JSON."""
    var t = String(args_json.strip())
    if t.byte_length() == 0:
        return t^
    var raw = List[UInt8](capacity=t.byte_length())
    for b in t.as_bytes():
        raw.append(b)
    var doc = parse_json(raw)
    if not doc.valid or doc.root < 0:
        return t^
    return json_text(doc, doc.root)


def _is_protected_segment(seg: String) -> Bool:
    """Hidden path components (`.git`, `.pixi`, `.claude`, `.vscode`, `.mcp.json`, ...) hold version
    control, toolchains and agent/editor configuration. MCP tools never read or write them; the one
    exception is Studio's own `.flint` project folder (autosaves)."""
    return seg.startswith(".") and seg != "." and seg != ".flint"


def _abs_path_has_hidden_segment(abs_path: String) -> Bool:
    """True when an absolute path walks through any hidden directory or names a hidden file."""
    return abs_path.find("/.").or_else(-1) >= 0


def _split_and_reject_dotdot(raw_path: String) raises -> List[String]:
    """Splits `raw_path` on `'/'` and raises immediately if any `'..'` segment is present."""
    var segs = List[String]()
    var b = raw_path.as_bytes()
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
        var seg = String(raw_path[byte=i:j])
        if seg == "..":
            raise Error("path traversal '..' rejected")
        if seg != "." and seg.byte_length() > 0:
            segs.append(seg^)
        i = j
    return segs^


def _normalize_abs_lexical(abs_path: String) -> String:
    """Normalizes `.` and `..` segments in an already-rooted absolute path (for `workspace_root` only)."""
    var segs = List[String]()
    var b = abs_path.as_bytes()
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
        var seg = String(abs_path[byte=i:j])
        if seg == "..":
            if len(segs) > 0:
                _ = segs.pop()
        elif seg != "." and seg.byte_length() > 0:
            segs.append(seg^)
        i = j
    if len(segs) == 0:
        return String("/")
    var out = String()
    for k in range(len(segs)):
        out += "/" + segs[k]
    return out^


def _resolve_workspace_root(workspace_root: String) raises -> Tuple[String, String]:
    """Returns `(canonical_root, lexical_abs_root)` for `workspace_root`."""
    if workspace_root.byte_length() == 0 or _has_forbidden_path_bytes(workspace_root):
        raise Error("invalid workspace_root")
    var base = workspace_root
    if not base.startswith("/"):
        var cwd = _strip_trailing_slashes(_getcwd_str())
        if base == ".":
            base = cwd
        else:
            base = (cwd + "/" + base) if cwd != "/" else ("/" + base)
    var lex = _normalize_abs_lexical(base)
    var rp = _realpath_existing(base)
    if rp[0]:
        return (_strip_trailing_slashes(rp[1]), lex)
    return (lex, lex)


def _sanitize_workspace_rel_and_abs(
    workspace_root: String,
    user_path: String,
    allow_root_dir: Bool = False,
) raises -> Tuple[String, String]:
    if user_path.byte_length() == 0:
        raise Error("empty path rejected")
    if _has_forbidden_path_bytes(user_path):
        raise Error("forbidden NUL/control/backslash byte in path")

    # Reject any '..' segment in raw input before any normalization!
    var raw_segs = _split_and_reject_dotdot(user_path)
    var roots = _resolve_workspace_root(workspace_root)
    var canon_root = roots[0]
    var lex_root = roots[1]

    var rel_segs = List[String]()
    if user_path.startswith("/"):
        var clean_u = _strip_trailing_slashes(user_path)
        var prefix_c = canon_root + "/"
        var prefix_l = lex_root + "/"
        if allow_root_dir and (clean_u == canon_root or clean_u == lex_root):
            pass
        elif canon_root == "/":
            rel_segs = raw_segs^
        elif clean_u.startswith(prefix_c):
            var sub = String(clean_u[byte=prefix_c.byte_length() : clean_u.byte_length()])
            rel_segs = _split_and_reject_dotdot(sub)
        elif lex_root != canon_root and clean_u.startswith(prefix_l):
            var sub = String(clean_u[byte=prefix_l.byte_length() : clean_u.byte_length()])
            rel_segs = _split_and_reject_dotdot(sub)
        else:
            raise Error("absolute path outside workspace_root rejected: " + user_path)
    else:
        rel_segs = raw_segs^

    if not allow_root_dir and len(rel_segs) == 0:
        raise Error("output path must specify a file inside workspace_root")
    if canon_root != "/":
        for si in range(len(rel_segs)):
            if _is_protected_segment(rel_segs[si]):
                raise Error("hidden or tool-config path rejected: " + rel_segs[si])

    # Walk every prefix under `canon_root` and reject symlinks (`S_ISLNK`) & non-dir parents!
    var root_ls = _lstat_mode_uid(canon_root)
    if root_ls[0] and (root_ls[1] & _S_IFMT) == _S_IFLNK:
        raise Error("workspace_root symlink rejected")

    var cur = canon_root
    var rel_out = String()
    var deepest_existing_dir = canon_root
    for i in range(len(rel_segs)):
        if i > 0:
            rel_out += "/"
        rel_out += rel_segs[i]
        cur = (cur + "/" + rel_segs[i]) if cur != "/" else ("/" + rel_segs[i])
        var ls = _lstat_mode_uid(cur)
        if ls[0]:
            var ftype = ls[1] & _S_IFMT
            if ftype == _S_IFLNK:
                raise Error("symlink in sandbox path rejected: " + cur)
            if i + 1 < len(rel_segs):
                if ftype != _S_IFDIR:
                    raise Error("parent component is not a directory: " + cur)
                deepest_existing_dir = cur

    var anc_rp = _realpath_existing(deepest_existing_dir)
    if anc_rp[0]:
        var resolved_anc = _strip_trailing_slashes(anc_rp[1])
        if canon_root != "/" and resolved_anc != canon_root and not resolved_anc.startswith(canon_root + "/"):
            raise Error("resolved parent directory escapes workspace_root")

    return (cur^, rel_out^)


def _sanitize_workspace_path(
    workspace_root: String,
    user_path: String,
    allow_root_dir: Bool = False,
) raises -> String:
    return _sanitize_workspace_rel_and_abs(workspace_root, user_path, allow_root_dir=allow_root_dir)[0]


def sanitize_output_path(workspace_root: String, user_path: String) raises -> String:
    """Validates and normalizes `user_path` strictly inside `workspace_root`:
    rejects empty strings, NUL/control/backslash bytes, leading `'/'` outside `workspace_root`,
    any `'..'` path segment, and any symlink (`lstat` `S_ISLNK`) along the path."""
    return _sanitize_workspace_path(workspace_root, user_path, allow_root_dir=False)


def _ensure_private_dir_0700(dir_path: String, expected_uid: UInt32) -> Bool:
    if dir_path.byte_length() == 0 or _has_forbidden_path_bytes(dir_path) or not dir_path.startswith("/"):
        return False
    if dir_path.find("..").or_else(-1) >= 0:
        return False
    var pdir = parent_directory(dir_path)
    if pdir.byte_length() > 0 and pdir != "/" and pdir != ".":
        var pls = _lstat_mode_uid(pdir)
        if not pls[0]:
            return False
    var owned = dir_path
    var old_umask = external_call["umask", UInt32](UInt32(0o077))
    var mrc = external_call["mkdirat", Int32](_AT_FDCWD, owned.as_c_string_span(), UInt32(0o700))
    _ = external_call["umask", UInt32](old_umask)
    if mrc != 0 and last_errno() != Int32(17):  # EEXIST = 17
        return False
    var ls = _lstat_mode_uid(dir_path)
    if not ls[0] or (ls[1] & _S_IFMT) != _S_IFDIR or ls[2] != expected_uid:
        return False
    if external_call["chmod", Int32](owned.as_c_string_span(), UInt32(0o700)) != 0:
        return False
    var ls2 = _lstat_mode_uid(dir_path)
    return ls2[0] and (ls2[1] & _S_IFMT) == _S_IFDIR and ls2[2] == expected_uid and (ls2[1] & UInt32(0o077)) == 0


def default_mcp_socket_path() -> String:
    """Returns a `0700` user-private MCP Unix socket path:
    `$XDG_RUNTIME_DIR/flint-<uid>/mcp.sock`, falling back to `/tmp/flint-mcp-<uid>/mcp.sock`."""
    var uid = external_call["getuid", UInt32]()
    var uid_str = String(Int(uid))
    var xdg = env_now("XDG_RUNTIME_DIR")
    if xdg.byte_length() == 0:
        xdg = env_value("XDG_RUNTIME_DIR")
    if xdg.byte_length() > 0:
        var clean_xdg = _strip_trailing_slashes(xdg)
        var xdg_dir = clean_xdg + "/flint-" + uid_str
        if xdg_dir.byte_length() + 9 <= _SOCKADDR_UN_MAX_PATH and _ensure_private_dir_0700(xdg_dir, uid):
            return xdg_dir + "/mcp.sock"

    var fallback_dir = "/tmp/flint-mcp-" + uid_str
    _ = _ensure_private_dir_0700(fallback_dir, uid)
    return fallback_dir + "/mcp.sock"


def _const_time_str_eq(a: String, b: String) -> Bool:
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    if len(ab) != len(bb):
        return False
    var diff: UInt8 = 0
    for i in range(len(ab)):
        diff |= ab[i] ^ bb[i]
    return diff == 0


def _write_pollfd_bytes(mut pfd: List[UInt8], fd: Int32, events: Int16):
    var ufd = UInt32(fd)
    pfd[0] = UInt8(ufd & 0xFF)
    pfd[1] = UInt8((ufd >> 8) & 0xFF)
    pfd[2] = UInt8((ufd >> 16) & 0xFF)
    pfd[3] = UInt8((ufd >> 24) & 0xFF)
    var uev = UInt16(events)
    pfd[4] = UInt8(uev & 0xFF)
    pfd[5] = UInt8((uev >> 8) & 0xFF)
    pfd[6] = 0
    pfd[7] = 0


def _read_pollfd_revents(pfd: List[UInt8]) -> Int16:
    var ur = UInt16(pfd[6]) | (UInt16(pfd[7]) << 8)
    return Int16(ur)


comptime _MSG_DONTWAIT: Int32 = 0x80 if _MCP_IS_MACOS else 0x40
comptime MCP_CLIENT_TX_SOFT_CAP: Int = 4 * 1024 * 1024
"""A socket client with more unsent reply bytes than this is not read or dispatched until it drains."""
comptime MCP_CLIENT_TX_HARD_CAP: Int = 64 * 1024 * 1024
"""A client whose unsent replies exceed this (it stopped reading) is disconnected."""
comptime MCP_CLIENT_EOF_LINGER_SEC: Float64 = 5.0
"""How long a half-closed client may take to read its remaining replies before it is dropped."""


def send_some_nonblocking(fd: Int, data: List[UInt8], mut off: Int, is_socket: Bool = True) -> Bool:
    """Sends as much of `data[off:]` as the kernel accepts right now, advancing `off`; never waits.
    Returns False only for a broken peer (EPIPE, ECONNRESET, ...)."""
    while off < len(data):
        var cur_ptr = data.unsafe_ptr().unsafe_offset(off)
        var rem = Int64(len(data) - off)
        var n: Int
        if is_socket:
            n = Int(external_call["send", Int64](Int32(fd), cur_ptr, rem, _MSG_NOSIGNAL | _MSG_DONTWAIT))
        else:
            n = Int(external_call["write", Int64](Int32(fd), cur_ptr, rem))
        if n > 0:
            off += n
            continue
        if n == 0:
            return False
        var err = last_errno()
        if err == _EINTR:
            continue
        if err == _EAGAIN:
            return True
        return False
    return True


def send_span_bounded(
    fd: Int,
    data: Span[UInt8, _],
    timeout_ms: Int = 2000,
    is_socket: Bool = True,
) -> Bool:
    """Writes all bytes in `data` to `fd`, retrying `EINTR` and polling `POLLOUT`
    on `EAGAIN`/`EWOULDBLOCK` up to `timeout_ms` while preserving `Span` origin lifetimes."""
    var length = len(data)
    if fd < 0 or length < 0:
        return False
    if length == 0:
        return True

    var deadline = get_time() + Float64(max(1, timeout_ms)) / 1000.0
    var sent = 0
    var pfd = List[UInt8](length=8, fill=0)

    while sent < length:
        var cur_ptr = data.unsafe_ptr().unsafe_offset(sent)
        var rem = Int64(length - sent)
        var n: Int
        if is_socket:
            n = Int(external_call["send", Int64](Int32(fd), cur_ptr, rem, _MSG_NOSIGNAL))
        else:
            n = Int(external_call["write", Int64](Int32(fd), cur_ptr, rem))

        if n > 0:
            sent += n
            continue
        if n == 0:
            return False

        var err = last_errno()
        if err == _EINTR:
            continue
        if err == _EAGAIN:
            var rem_ms = Int((deadline - get_time()) * 1000.0 + 0.999)
            if rem_ms <= 0:
                return False
            _write_pollfd_bytes(pfd, Int32(fd), _POLLOUT)
            var wait_slice = Int32(min(rem_ms, 50))
            var prc = external_call["poll", Int32](pfd.unsafe_ptr(), UInt64(1), wait_slice)
            if prc < 0:
                if last_errno() == _EINTR:
                    continue
                return False
            if prc > 0:
                var rev = _read_pollfd_revents(pfd)
                if (rev & _POLLERR_MASK) != 0 and (rev & _POLLOUT) == 0:
                    return False
            continue

        return False

    return True


def send_all_bounded(
    fd: Int,
    addr: Int,
    length: Int,
    timeout_ms: Int = 2000,
    is_socket: Bool = True,
) -> Bool:
    """Writes all `length` bytes from `addr` to `fd`, retrying `EINTR` and polling `POLLOUT`
    on `EAGAIN`/`EWOULDBLOCK` up to `timeout_ms` so large JSON-RPC payloads never truncate."""
    if fd < 0 or addr == 0 or length < 0:
        return False
    if length == 0:
        return True
    var ptr = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=addr)
    var sp = Span[UInt8, ImmAnyOrigin](unsafe_ptr=ptr, length=length)
    return send_span_bounded(fd, sp, timeout_ms=timeout_ms, is_socket=is_socket)


# ============================================================================
# 1. JSON-RPC 2.0 Helpers & Stream Frame Codec (`Content-Length` + Newline)
# ============================================================================

def _json_raw_id(doc: JsonDocument, id_node: Int) -> String:
    if id_node < 0 or id_node >= len(doc.nodes):
        return "null"
    var k = doc.nodes[id_node].kind
    if k == 2:
        return doc.nodes[id_node].text
    if k == 3:
        return json_quote(doc.nodes[id_node].text)
    return "null"


def negotiate_mcp_protocol_version(requested: String) -> String:
    """The revision `initialize` answers with: the newest one both sides speak.

    This server speaks `2024-11-05` and `2025-06-18`. A client that sent none gets the default
    (`MCP_PROTOCOL_VERSION`); one asking for a supported revision gets it back; one newer than
    `MCP_PROTOCOL_LATEST` gets the latest; one between the two (e.g. `2025-03-26`) gets `2024-11-05`,
    the newest revision that predates it. A client older than every supported revision gets the latest
    (spec: the server answers with a version it supports and the client decides whether to disconnect).
    """
    if requested.byte_length() == 0:
        return String(MCP_PROTOCOL_VERSION)
    if requested == MCP_PROTOCOL_LATEST or requested == MCP_PROTOCOL_VERSION:
        return requested
    # ISO dates compare correctly as strings.
    if requested > String(MCP_PROTOCOL_LATEST):
        return String(MCP_PROTOCOL_LATEST)
    if requested > String(MCP_PROTOCOL_VERSION):
        return String(MCP_PROTOCOL_VERSION)
    return String(MCP_PROTOCOL_LATEST)


def mcp_version_has_structured_content(protocol_version: String) -> Bool:
    """`structuredContent` in tool results and `outputSchema` in `tools/list` exist from `2025-06-18`."""
    return protocol_version >= String(MCP_PROTOCOL_LATEST)


def _cook_report_json(rep: CookWorkspaceReport) -> String:
    return (
        '{"ok":' + ("true" if rep.ok else "false")
        + ',"total_assets":' + String(rep.total_assets)
        + ',"cooked_count":' + String(rep.cooked_count)
        + ',"cache_hits":' + String(rep.cache_hits)
        + ',"archive_bytes":' + String(rep.archive_bytes)
        + ',"elapsed_ms":' + _fmt_json_f64(Float64(rep.elapsed_ms)) + "}"
    )


def _extract_cook_report_fields(output: String) -> String:
    """The `"total_assets":..,"elapsed_ms":..` fields (with a leading comma) of the last
    `MCP_COOK_REPORT_PREFIX` line in a cook worker's output, or "" (flint-pack prints none)."""
    var best = String("")
    for line in output.split("\n"):
        var ln = String(line.strip())
        if not ln.startswith(MCP_COOK_REPORT_PREFIX):
            continue
        var js = String(ln[byte = String(MCP_COOK_REPORT_PREFIX).byte_length() : ln.byte_length()])
        var jb = List[UInt8](capacity=js.byte_length())
        for b in js.as_bytes():
            jb.append(b)
        var d = parse_json(jb)
        if not d.valid or d.root < 0 or d.nodes[d.root].kind != 5:
            continue
        best = String(
            ',"total_assets":' + String(d.integer(d.object_get(d.root, "total_assets"), 0))
            + ',"cooked_count":' + String(d.integer(d.object_get(d.root, "cooked_count"), 0))
            + ',"cache_hits":' + String(d.integer(d.object_get(d.root, "cache_hits"), 0))
            + ',"archive_bytes":' + String(d.integer(d.object_get(d.root, "archive_bytes"), 0))
        )
    return best^


def run_mcp_cook_worker(source_dir: String, output_flpk: String, cache_dir: String, force_recook: Bool) -> Int:
    """Body of the `MCP_COOK_WORKER_FLAG` child process: cooks with its own `JobPool`, prints the
    report line, and exits 0 only when the archive was written. Paths were sandboxed by the parent."""
    var pool = JobPool()
    _ = pool.start(max(1, default_worker_count()))
    var rep = cook_workspace(source_dir, output_flpk, pool, cache_dir=cache_dir, force_recook=force_recook)
    pool.stop()
    print(MCP_COOK_REPORT_PREFIX + _cook_report_json(rep))
    return 0 if rep.ok else 1


def _jsonrpc_ok(id_raw: String, result_json: String) -> String:
    return '{"jsonrpc":"2.0","id":' + id_raw + ',"result":' + result_json + "}"


def _jsonrpc_err(id_raw: String, code: Int, message: String) -> String:
    return (
        '{"jsonrpc":"2.0","id":'
        + id_raw
        + ',"error":{"code":'
        + String(code)
        + ',"message":'
        + json_quote(message)
        + "}}"
    )


def base64_encode(data: Span[UInt8, _]) -> String:
    """Pure-Mojo RFC 4648 base64 encoder with `=` padding."""
    var n = len(data)
    if n == 0:
        return String("")
    comptime B64_TABLE = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    var tbl = B64_TABLE.as_bytes()
    var out_len = ((n + 2) // 3) * 4
    var out = List[UInt8](capacity=out_len)
    var i = 0
    while i + 3 <= n:
        var b0 = Int(data[i])
        var b1 = Int(data[i + 1])
        var b2 = Int(data[i + 2])
        var triple = (b0 << 16) | (b1 << 8) | b2
        out.append(tbl[(triple >> 18) & 0x3F])
        out.append(tbl[(triple >> 12) & 0x3F])
        out.append(tbl[(triple >> 6) & 0x3F])
        out.append(tbl[triple & 0x3F])
        i += 3
    var rem = n - i
    if rem == 1:
        var b0 = Int(data[i])
        out.append(tbl[(b0 >> 2) & 0x3F])
        out.append(tbl[(b0 & 0x03) << 4])
        out.append(UInt8(61))  # '='
        out.append(UInt8(61))  # '='
    elif rem == 2:
        var b0 = Int(data[i])
        var b1 = Int(data[i + 1])
        var pair = (b0 << 8) | b1
        out.append(tbl[(pair >> 10) & 0x3F])
        out.append(tbl[(pair >> 4) & 0x3F])
        out.append(tbl[(pair & 0x0F) << 2])
        out.append(UInt8(61))  # '='
    return String(unsafe_from_utf8=out)


def base64_encode_list(data: List[UInt8]) -> String:
    """Pure-Mojo RFC 4648 base64 encoder for `List[UInt8]`."""
    return base64_encode(Span(data))


def _mcp_tool_result(
    payload_json: String,
    is_error: Bool = False,
    structured: Bool = True,
    inline_image_b64: String = "",
    inline_mime: String = "image/png",
) -> String:
    """A `tools/call` result. `structured` (negotiated version >= 2025-06-18) adds `structuredContent`.
    When `inline_image_b64` is non-empty and fits safely below `MAX_MCP_MESSAGE_BYTES`, emits a native
    MCP multimodal `image` content block alongside the text & structured JSON payload."""
    var quoted = json_quote(payload_json)
    var out = '{"content":[{"type":"text","text":' + quoted + "}"
    var base_overhead = out.byte_length() + (payload_json.byte_length() + 24 if structured else 0) + 128
    var max_budget = MAX_MCP_MESSAGE_BYTES - 65536
    if inline_image_b64.byte_length() > 0:
        var mime = inline_mime if inline_mime.byte_length() > 0 else String("image/png")
        var img_block = ',{"type":"image","data":' + json_quote(inline_image_b64) + ',"mimeType":' + json_quote(mime) + "}"
        if base_overhead + img_block.byte_length() <= max_budget:
            out += img_block
    out += "]"
    if structured:
        out += ',"structuredContent":' + payload_json
    return out + ',"isError":' + ("true" if is_error else "false") + "}"


def _mcp_tool_result_with_images(
    payload_json: String,
    is_error: Bool,
    structured: Bool,
    inline_images_b64: List[String],
    inline_images_mime: List[String],
) -> String:
    """A `tools/call` result attaching zero or more inline MCP `image` blocks, strictly bounded well
    below `MAX_MCP_MESSAGE_BYTES`."""
    if len(inline_images_b64) == 0:
        return _mcp_tool_result(payload_json, is_error=is_error, structured=structured)
    var quoted = json_quote(payload_json)
    var out = '{"content":[{"type":"text","text":' + quoted + "}"
    var tail_bytes = (payload_json.byte_length() + 32 if structured else 0) + 64
    var max_budget = MAX_MCP_MESSAGE_BYTES - 65536
    for i in range(len(inline_images_b64)):
        ref b64 = inline_images_b64[i]
        if b64.byte_length() == 0:
            continue
        var mime = inline_images_mime[i] if i < len(inline_images_mime) and inline_images_mime[i].byte_length() > 0 else String("image/png")
        var img_block = ',{"type":"image","data":' + json_quote(b64) + ',"mimeType":' + json_quote(mime) + "}"
        if out.byte_length() + img_block.byte_length() + tail_bytes <= max_budget:
            out += img_block
    out += "]"
    if structured:
        out += ',"structuredContent":' + payload_json
    return out + ',"isError":' + ("true" if is_error else "false") + "}"


@always_inline
def _fmt_json_f64(v: Float64) -> String:
    if not isfinite(v):
        return "0.0"
    return String(v)


def _fmt_vec3_json(v: Vec3) -> String:
    return "[" + _fmt_json_f64(Float64(v.x)) + "," + _fmt_json_f64(Float64(v.y)) + "," + _fmt_json_f64(Float64(v.z)) + "]"


def _fmt_quat_json(q: Quat) -> String:
    return (
        "["
        + _fmt_json_f64(Float64(q.x)) + ","
        + _fmt_json_f64(Float64(q.y)) + ","
        + _fmt_json_f64(Float64(q.z)) + ","
        + _fmt_json_f64(Float64(q.w))
        + "]"
    )


def _parse_strict_json_int(doc: JsonDocument, node: Int) -> Tuple[Bool, Int]:
    if node < 0 or node >= len(doc.nodes) or doc.nodes[node].kind != 2:
        return (False, -1)
    var num = doc.nodes[node].number
    if not isfinite(num) or num < -9223372036854774784.0 or num > 9223372036854774784.0:
        return (False, -1)
    var iv = Int(num)
    if Float64(iv) != num:
        return (False, -1)
    return (True, iv)


def _is_supported_asset_ext(lower_path: String) -> Bool:
    return (
        lower_path.endswith(".glb")
        or lower_path.endswith(".flmodel")
        or lower_path.endswith(".png")
        or lower_path.endswith(".jpg")
        or lower_path.endswith(".jpeg")
        or lower_path.endswith(".hdr")
        or lower_path.endswith(".exr")
        or lower_path.endswith(".wav")
        or lower_path.endswith(".qoa")
        or lower_path.endswith(".flmat")
        or lower_path.endswith(".flprefab")
        or lower_path.endswith(".flrig")
        or lower_path.endswith(".flanim")
        or lower_path.endswith(".flscn")
        or lower_path.endswith(".flscnb")
        or lower_path.endswith(".ttf")
        or lower_path.endswith(".otf")
        or lower_path.endswith(".json")
    )


def _is_forbidden_abs_src(abs_path: String) -> Bool:
    return (
        abs_path.startswith("/etc/")
        or abs_path == "/etc"
        or abs_path.startswith("/proc/")
        or abs_path == "/proc"
        or abs_path.startswith("/sys/")
        or abs_path == "/sys"
        or abs_path.startswith("/dev/")
        or abs_path == "/dev"
        or abs_path.startswith("/boot/")
        or abs_path == "/boot"
        or abs_path.startswith("/root/")
        or abs_path == "/root"
    )


def _first_str_arg(doc: JsonDocument, args_node: Int, k0: String, k1: String = "", k2: String = "") -> String:
    if args_node < 0 or doc.nodes[args_node].kind != 5:
        return String()
    var n0 = doc.object_get(args_node, k0)
    if n0 >= 0 and doc.nodes[n0].kind == 3:
        var s0 = doc.text(n0, "")
        if s0.byte_length() > 0:
            return s0
    if k1.byte_length() > 0:
        var n1 = doc.object_get(args_node, k1)
        if n1 >= 0 and doc.nodes[n1].kind == 3:
            var s1 = doc.text(n1, "")
            if s1.byte_length() > 0:
                return s1
    if k2.byte_length() > 0:
        var n2 = doc.object_get(args_node, k2)
        if n2 >= 0 and doc.nodes[n2].kind == 3:
            var s2 = doc.text(n2, "")
            if s2.byte_length() > 0:
                return s2
    return String()


def _has_valid_scene_ext_and_stem(path: String) -> Bool:
    var b = path.as_bytes()
    var last_slash = -1
    for i in range(len(b)):
        if b[i] == 47:
            last_slash = i
    var base = String(path[byte=last_slash + 1 : len(b)])
    if base.endswith(".flscn"):
        return base.byte_length() > 6
    if base.endswith(".flscnb"):
        return base.byte_length() > 7
    if base.endswith(".flscene"):
        return base.byte_length() > 8
    return False


def _parse_finite_f32_arg(doc: JsonDocument, node: Int, fallback: Float32) -> Tuple[Bool, Float32]:
    if node < 0 or node >= len(doc.nodes):
        return (True, fallback)
    if doc.nodes[node].kind != 2:
        return (False, fallback)
    var val = Float32(doc.nodes[node].number)
    if not isfinite(val):
        return (False, fallback)
    return (True, val)


def _parse_vec3_arg(doc: JsonDocument, node: Int, fallback: Vec3) -> Tuple[Bool, Vec3]:
    if node < 0 or node >= len(doc.nodes):
        return (True, fallback)
    if doc.nodes[node].kind != 4 or doc.array_size(node) != 3:
        return (False, fallback)
    var c0 = doc.at(node, 0)
    var c1 = doc.at(node, 1)
    var c2 = doc.at(node, 2)
    if doc.nodes[c0].kind != 2 or doc.nodes[c1].kind != 2 or doc.nodes[c2].kind != 2:
        return (False, fallback)
    var x = Float32(doc.nodes[c0].number)
    var y = Float32(doc.nodes[c1].number)
    var z = Float32(doc.nodes[c2].number)
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        return (False, fallback)
    return (True, Vec3(x, y, z))


def _parse_quat_arg(doc: JsonDocument, node: Int, fallback: Quat) -> Tuple[Bool, Quat]:
    if node < 0 or node >= len(doc.nodes):
        return (True, fallback)
    if doc.nodes[node].kind != 4:
        return (False, fallback)
    var sz = doc.array_size(node)
    if sz == 4:
        var c0 = doc.at(node, 0); var c1 = doc.at(node, 1); var c2 = doc.at(node, 2); var c3 = doc.at(node, 3)
        if doc.nodes[c0].kind != 2 or doc.nodes[c1].kind != 2 or doc.nodes[c2].kind != 2 or doc.nodes[c3].kind != 2:
            return (False, fallback)
        var qx = Float32(doc.nodes[c0].number)
        var qy = Float32(doc.nodes[c1].number)
        var qz = Float32(doc.nodes[c2].number)
        var qw = Float32(doc.nodes[c3].number)
        if not (isfinite(qx) and isfinite(qy) and isfinite(qz) and isfinite(qw)):
            return (False, fallback)
        var q = Quat(qx, qy, qz, qw).normalized()
        if not (isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)):
            return (False, fallback)
        return (True, q)
    if sz == 3:
        var ev = _parse_vec3_arg(doc, node, Vec3())
        if not ev[0]:
            return (False, fallback)
        var hr = Float32(0.01745329252 * 0.5)
        var qx = Quat(sin(ev[1].x * hr), 0.0, 0.0, cos(ev[1].x * hr))
        var qy = Quat(0.0, sin(ev[1].y * hr), 0.0, cos(ev[1].y * hr))
        var qz = Quat(0.0, 0.0, sin(ev[1].z * hr), cos(ev[1].z * hr))
        var q = qz.multiply(qy).multiply(qx).normalized()
        if not (isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)):
            return (False, fallback)
        return (True, q)
    return (False, fallback)


def _parse_quat4_arg(doc: JsonDocument, node: Int, fallback: Quat) -> Tuple[Bool, Quat]:
    if node < 0 or node >= len(doc.nodes):
        return (True, fallback)
    if doc.nodes[node].kind != 4 or doc.array_size(node) != 4:
        return (False, fallback)
    var c0 = doc.at(node, 0); var c1 = doc.at(node, 1); var c2 = doc.at(node, 2); var c3 = doc.at(node, 3)
    if doc.nodes[c0].kind != 2 or doc.nodes[c1].kind != 2 or doc.nodes[c2].kind != 2 or doc.nodes[c3].kind != 2:
        return (False, fallback)
    var qx = Float32(doc.nodes[c0].number)
    var qy = Float32(doc.nodes[c1].number)
    var qz = Float32(doc.nodes[c2].number)
    var qw = Float32(doc.nodes[c3].number)
    if not (isfinite(qx) and isfinite(qy) and isfinite(qz) and isfinite(qw)):
        return (False, fallback)
    var len2 = qx * qx + qy * qy + qz * qz + qw * qw
    if not isfinite(len2) or len2 <= Float32(1.0e-12):
        return (False, fallback)
    var q = Quat(qx, qy, qz, qw).normalized()
    if not (isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)):
        return (False, fallback)
    return (True, q)



def encode_mcp_frame(json_payload: String, use_content_length: Bool = False) -> List[UInt8]:
    """Frames `json_payload` as either `Content-Length: <N>\\r\\n\\r\\n<body` or `<body\\n`."""
    var out = List[UInt8]()
    if json_payload.byte_length() == 0:
        return out^
    if use_content_length:
        var hdr = "Content-Length: " + String(json_payload.byte_length()) + "\r\n\r\n"
        for b in hdr.as_bytes():
            out.append(b)
        for b in json_payload.as_bytes():
            out.append(b)
    else:
        for b in json_payload.as_bytes():
            out.append(b)
        out.append(10)
    return out^


@always_inline
def _ascii_lower(b: UInt8) -> UInt8:
    return (b + 32) if (b >= 65 and b <= 90) else b


struct McpFrameParseResult(Movable):
    var has_frame: Bool
    var used_content_length: Bool
    var protocol_error: Bool
    var error_code: Int
    var error_message: String
    var payload: List[UInt8]
    var recoverable: Bool
    """A `protocol_error` that only cost one bad line: reply (id null) and keep the connection."""

    def __init__(out self):
        self.has_frame = False
        self.recoverable = False
        self.used_content_length = False
        self.protocol_error = False
        self.error_code = 0
        self.error_message = String()
        self.payload = List[UInt8]()

    @staticmethod
    def fatal(code: Int, message: String, content_len: Bool = False) -> Self:
        var r = Self()
        r.protocol_error = True
        r.used_content_length = content_len
        r.error_code = code
        r.error_message = message
        return r^


def parse_next_mcp_frame(mut buf: List[UInt8]) -> McpFrameParseResult:
    """Bounded, hostile-input-hardened MCP stream parser (`<= 4 MiB` per message, `<= 8 KiB` header).
    Consumes one frame (or one bad line) from the front of `buf`. Streams use `parse_mcp_frame_at`."""
    var off = 0
    var hint = 0
    var r = parse_mcp_frame_at(buf, off, hint)
    _compact_rx(buf, off)
    return r^


def _compact_rx(mut buf: List[UInt8], off: Int):
    """Drops the first `off` consumed bytes of `buf` (one copy for all frames parsed in a pass)."""
    if off <= 0:
        return
    if off >= len(buf):
        buf.clear()
        return
    var rem = List[UInt8](capacity=len(buf) - off)
    for i in range(off, len(buf)):
        rem.append(buf[i])
    buf = rem^


def parse_mcp_frame_at(buf: List[UInt8], mut off: Int, mut nl_hint: Int) -> McpFrameParseResult:
    """Parses the next frame of `buf` starting at `off` and advances `off` past what it consumed,
    without copying the rest of the buffer (callers compact once per pass with `_compact_rx`).
    `nl_hint` remembers how far a newline search already got, so a long line arriving in pieces
    is scanned once, not once per read.

    The 4 MiB cap is per message: several small frames may be buffered at once. A line that is
    neither a JSON value nor a `Content-Length` header is consumed and reported as a recoverable
    `-32700` (`McpFrameParseResult.recoverable`), so one bad line never costs the connection.
    Only broken `Content-Length` framing (where the stream position is lost) is fatal."""
    var n = len(buf)
    var start = off
    while start < n and (buf[start] == 32 or buf[start] == 9 or buf[start] == 10 or buf[start] == 13):
        start += 1
        if start - off > MAX_MCP_HEADER_BYTES:
            off = n
            return McpFrameParseResult.fatal(
                JSONRPC_PARSE_ERROR, "Excessive leading whitespace in MCP stream"
            )
    # A UTF-8 byte-order mark in front of a frame is ignored.
    if start + 3 <= n and buf[start] == 0xEF and buf[start + 1] == 0xBB and buf[start + 2] == 0xBF:
        start += 3
    if start >= n:
        if start > off and start == n:
            off = n
            nl_hint = n
        return McpFrameParseResult()
    if nl_hint < start:
        nl_hint = start
    var avail = n - start

    # Case 1: `Content-Length:` HTTP/LSP-style header framing
    var cl_prefix = "content-length:".as_bytes()
    var first = buf[start]
    if first != 123 and first != 91:  # Not '{' or '['
        var check_n = min(len(cl_prefix), avail)
        var matches_cl = True
        for k in range(check_n):
            if _ascii_lower(buf[start + k]) != cl_prefix[k]:
                matches_cl = False
                break

        if not matches_cl:
            # Not a header and not JSON: skip this line, answer `-32700`, keep the connection.
            var bad_nl = -1
            for i in range(max(start, nl_hint), n):
                if buf[i] == 10:
                    bad_nl = i
                    break
            if bad_nl < 0:
                nl_hint = n
                if avail > MAX_MCP_MESSAGE_BYTES:
                    off = n
                    return McpFrameParseResult.fatal(
                        JSONRPC_PARSE_ERROR, "Unterminated non-JSON line exceeds 4 MiB"
                    )
                return McpFrameParseResult()
            off = bad_nl + 1
            nl_hint = off
            var bad = McpFrameParseResult.fatal(
                JSONRPC_PARSE_ERROR, "Parse error: line is neither JSON nor a Content-Length header"
            )
            bad.recoverable = True
            return bad^

        if avail < len(cl_prefix):
            return McpFrameParseResult()

        var hdr_end = -1
        var body_start = -1
        var scan_limit = min(n - 1, start + MAX_MCP_HEADER_BYTES + 4)
        for i in range(start, scan_limit):
            if i + 3 < n and buf[i] == 13 and buf[i + 1] == 10 and buf[i + 2] == 13 and buf[i + 3] == 10:
                hdr_end = i
                body_start = i + 4
                break
            if buf[i] == 10 and buf[i + 1] == 10:
                hdr_end = i
                body_start = i + 2
                break

        if hdr_end < 0:
            if avail > MAX_MCP_HEADER_BYTES:
                off = n
                return McpFrameParseResult.fatal(
                    JSONRPC_INVALID_REQUEST, "MCP header exceeds 8 KiB without CRLFCRLF", content_len=True
                )
            var wait_cl = McpFrameParseResult()
            wait_cl.used_content_length = True
            return wait_cl^

        if hdr_end - start > MAX_MCP_HEADER_BYTES:
            off = n
            return McpFrameParseResult.fatal(
                JSONRPC_INVALID_REQUEST, "MCP header exceeds 8 KiB limit", content_len=True
            )

        # Parse strict positive decimal integer on the Content-Length line
        var line_end = start + len(cl_prefix)
        while line_end < hdr_end and buf[line_end] != 13 and buf[line_end] != 10:
            line_end += 1

        var cur = start + len(cl_prefix)
        while cur < line_end and (buf[cur] == 32 or buf[cur] == 9):
            cur += 1

        var clen = 0
        var digits = 0
        var bad_num = False
        while cur < line_end:
            var ch = buf[cur]
            if ch >= 48 and ch <= 57:
                var d = Int(ch - 48)
                if clen > (MAX_MCP_MESSAGE_BYTES - d) // 10:
                    clen = MAX_MCP_MESSAGE_BYTES + 1
                    bad_num = True
                else:
                    clen = clen * 10 + d
                digits += 1
            elif ch == 32 or ch == 9:
                while cur < line_end and (buf[cur] == 32 or buf[cur] == 9):
                    cur += 1
                if cur < line_end:
                    bad_num = True
                break
            else:
                bad_num = True
                break
            cur += 1

        if digits == 0 or bad_num or clen <= 0 or clen > MAX_MCP_MESSAGE_BYTES:
            off = n
            return McpFrameParseResult.fatal(
                JSONRPC_INVALID_REQUEST, "Invalid or oversized Content-Length value", content_len=True
            )

        if n - body_start < clen:
            var wait_body = McpFrameParseResult()
            wait_body.used_content_length = True
            return wait_body^

        var msg = List[UInt8](capacity=clen)
        for i in range(clen):
            msg.append(buf[body_start + i])
        off = body_start + clen
        nl_hint = off

        var ok = McpFrameParseResult()
        ok.has_frame = True
        ok.used_content_length = True
        ok.payload = msg^
        return ok^

    # Case 2: Newline-delimited JSON-RPC (`{...}\n` / `[...]\n`) or standalone valid JSON value
    var nl_at = -1
    for i in range(max(start, nl_hint), n):
        if buf[i] == 10:
            nl_at = i
            break
    if nl_at >= 0:
        if nl_at - start > MAX_MCP_MESSAGE_BYTES:
            off = n
            return McpFrameParseResult.fatal(
                JSONRPC_INVALID_REQUEST, "MCP message exceeds 4 MiB maximum size"
            )
        var msg = List[UInt8](capacity=nl_at - start)
        for i in range(start, nl_at):
            if buf[i] != 13:
                msg.append(buf[i])
        off = nl_at + 1
        nl_hint = off
        var ok_nl = McpFrameParseResult()
        ok_nl.has_frame = True
        ok_nl.used_content_length = False
        ok_nl.payload = msg^
        return ok_nl^
    nl_hint = n

    if avail > MAX_MCP_MESSAGE_BYTES:
        off = n
        return McpFrameParseResult.fatal(
            JSONRPC_INVALID_REQUEST, "MCP message exceeds 4 MiB maximum size"
        )

    # Check if buffer holds a complete un-terminated JSON value
    var last = buf[n - 1]
    if (first == 123 and last == 125) or (first == 91 and last == 93):
        var cand = List[UInt8](capacity=avail)
        for i in range(start, n):
            cand.append(buf[i])
        var probe = parse_json(cand)
        if probe.valid:
            off = n
            var ok_obj = McpFrameParseResult()
            ok_obj.has_frame = True
            ok_obj.used_content_length = False
            ok_obj.payload = cand^
            return ok_obj^

    return McpFrameParseResult()


def extract_next_mcp_frame(mut buf: List[UInt8]) -> Tuple[Bool, Bool, List[UInt8]]:
    """Extracts the next complete JSON-RPC message from dynamic byte stream `buf`.
    Returns `(has_message, used_content_length_framing, message_bytes)`."""
    var res = parse_next_mcp_frame(buf)
    if res.protocol_error or not res.has_frame:
        return (False, res.used_content_length, List[UInt8]())
    var payload = List[UInt8]()
    swap(payload, res.payload)
    return (True, res.used_content_length, payload^)


# ============================================================================
# 2. Tool Schema Catalog (`tools/list` — All 38 Tools)
# ============================================================================

def _mcp_tools_list_json(structured: Bool = False) -> String:
    """The static tool catalog; `structured` (>= 2025-06-18) declares an object `outputSchema` per tool,
    matching the `structuredContent` object every tool result then carries."""
    var out = String('{"tools":[')
    out += '{"name":"ecs.query_entities","description":"Queries live Studio/ECS entities with optional name or collider filters (visible_only: entities that are both Visible and Enabled).","inputSchema":{"type":"object","properties":{"name_contains":{"type":"string"},"collider":{"type":"string"},"visible_only":{"type":"boolean"}}}},'
    out += '{"name":"ecs.spawn_entity","description":"Spawns an entity recorded on the reversible Studio Undo/Redo stack.","inputSchema":{"type":"object","properties":{"name":{"type":"string"},"position":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"},"collider":{"type":"string"},"mass":{"type":"number"},"base_color":{"type":"array"},"roughness":{"type":"number"},"metallic":{"type":"number"}}}},'
    out += '{"name":"ecs.patch_components","description":"Patches entity TRS, material, visibility, or physics properties via reversible EditorTransaction (target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"name":{"type":"string"},"position":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"},"base_color":{"type":"array"},"roughness":{"type":"number"},"metallic":{"type":"number"},"mass":{"type":"number"},"visible":{"type":"boolean"},"coalesce_key":{"type":"integer"}}}},'
    out += '{"name":"ecs.despawn_entity","description":"Despawns an entity reversibly (restorable via studio.undo_redo; target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"}}}},'
    out += '{"name":"creative.workflows","description":"List native creative workflows and their option defaults.","inputSchema":{"type":"object","properties":{}}},'
    out += '{"name":"creative.run","description":"Execute a named creative workflow in the current project and save the result and replayable request.","inputSchema":{"type":"object","required":["workflow"],"properties":{"workflow":{"type":"string"},"title":{"type":"string"},"options":{"type":"object"}}}},'
    out += '{"name":"creative.place","description":"Use a saved mesh, material or audio file in the current scene.","inputSchema":{"type":"object","required":["id"],"properties":{"id":{"type":"string"},"step":{"type":"string"},"entity_id":{"type":"integer"}}}},'
    out += '{"name":"creative.history","description":"List saved creative runs in the current project.","inputSchema":{"type":"object","properties":{}}},'
    out += '{"name":"render.capture_viewport","description":"Captures a viewport PNG screenshot inside workspace_root, optionally computes perceptual FLIP error against reference_path, and optionally embeds an inline MCP image block (inline_image: true).","inputSchema":{"type":"object","required":["output_path"],"properties":{"output_path":{"type":"string"},"reference_path":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"inline_image":{"type":"boolean"}}}},'
    out += '{"name":"render.capture_multiview","description":"Read-only multi-angle visual self-critique capture (hero, turntable_4, closeup, ortho_top, or explicit views[]) with atomic camera restore, labeled SimdCanvas contact sheet, VisBuffer Set-of-Mark [editor_id] callouts, optional FLIP magma diff panel, objective exposure/framing/coverage telemetry, and inline MCP image block.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"views":{"type":"array"},"editor_id":{"type":"integer"},"entity_id":{"type":"integer"},"output_path":{"type":"string"},"reference_path":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"annotate_som":{"type":"boolean"},"inline_image":{"type":"boolean"}}}},'
    out += '{"name":"scene.inspect_semantic","description":"Read-only semantic scene health audit returning world AABBs, downward PhysicsWorld.raycast grounding/floating (>2 cm) diagnostics, overlap_aabb interpenetrations, symbolic pairwise spatial relations, camera frustum coverage, dominant light irradiance, and NavMesh walkability.","inputSchema":{"type":"object","properties":{"focus_editor_id":{"type":"integer"},"focus_entity_id":{"type":"integer"},"radius_m":{"type":"number"},"max_entities":{"type":"integer"},"max_relations":{"type":"integer"}}}},'
    out += '{"name":"ecs.inspect_components","description":"Read-only inspection of all ComponentRegistry codecs (built-in and game POD schemas) attached to an entity (target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"}}}},'
    out += '{"name":"tweaks.list","description":"Read-only listing of all registered F6 TweakPanel sliders, toggles, choices, and actions with live values, ranges, and defaults.","inputSchema":{"type":"object","properties":{"group":{"type":"string"}}}},'
    out += '{"name":"tweaks.set","description":"Updates a live F6 TweakPanel value (number, integer, toggle, choice, action press, or reset) and optionally saves tweaks.cfg.","inputSchema":{"type":"object","required":["name"],"properties":{"name":{"type":"string"},"value":{},"press":{"type":"boolean"},"reset":{"type":"boolean"},"save":{"type":"boolean"}}}},'
    out += '{"name":"scene.solve_layout","description":"Deterministic seeded spatial constraint & layout solver (on_top_of, flush_against, drop_to_surface, face_target, distance_range, line_of_sight, no_overlap, keep_walkable_corridor via NavMesh; arrangements ring_around, grid_on, along_path, scatter_on; optional cloned-PhysicsWorld settle_ticks; dry_run ghost preview in AgentTheatre3D).","inputSchema":{"type":"object","properties":{"seed":{"type":"integer"},"dry_run":{"type":"boolean"},"settle_ticks":{"type":"integer"},"targets":{"type":"array"},"entity_ids":{"type":"array"},"editor_ids":{"type":"array"},"arrangement":{"type":"object"},"constraints":{"type":"array"}}}},'
    out += '{"name":"pie.inject_input","description":"Injects named InputMap actions (pressed, axis_1d, axis_2d) or raw key/pointer events into the active cloned-World PIE session and advances deterministic pie_step ticks.","inputSchema":{"type":"object","properties":{"action":{"type":"string"},"pressed":{"type":"boolean"},"axis_1d":{"type":"number"},"axis_2d":{"type":"array"},"key":{"type":"integer"},"mouse_button":{"type":"integer"},"mouse_delta":{"type":"array"},"hold_ticks":{"type":"integer"},"step_ticks":{"type":"boolean"}}}},'
    out += '{"name":"pie.run_playtest","description":"Runs a 100x-realtime deterministic scripted or NavMesh-guided autonomous playtest inside an isolated cloned PIE session, evaluates per-tick invariants (no_fall_below_y, no_nan_state, max_penetration_m, trigger_reached, stagnation_stuck_ticks, component_check), writes a .flrp repro and ProblemStore diagnostics, and atomically restores the authoring scene via pie_stop().","inputSchema":{"type":"object","properties":{"player_entity_id":{"type":"integer"},"player_editor_id":{"type":"integer"},"player_name":{"type":"string"},"mode":{"type":"string"},"max_ticks":{"type":"integer"},"dt":{"type":"number"},"seed":{"type":"integer"},"move_speed":{"type":"number"},"script":{"type":"array"},"goal":{"type":"array"},"goal_position":{"type":"array"},"goal_entity_id":{"type":"integer"},"goal_editor_id":{"type":"integer"},"invariants":{"type":"object"},"replay_path":{"type":"string"},"capture_on_failure":{"type":"boolean"},"inline_image":{"type":"boolean"}}}},'
    out += '{"name":"shader.compile_and_hotswap","description":"Compiles a pure-Mojo ShaderDsl v2 SurfaceShader to SSA IR, WGSL, and GLSL ES 3.00, extracts typed ShaderParamBlock sliders into TweakPanel, and hot-swaps the material onto an optional target entity.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"name":{"type":"string"},"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"base_color":{"type":"array"},"roughness":{"type":"number"},"metallic":{"type":"number"},"rim_power":{"type":"number"},"emissive_strength":{"type":"number"},"register_tweaks":{"type":"boolean"}}}},'
    out += '{"name":"render.set_stylized_post","description":"Configures StylizedLookdevConfig (crease-ink outline, anisotropic Kuwahara painterly filter, cross-hatch, Ben-Day halftone) and 32^3 CubeLut3D grading (preset or .cube path) in Studio.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"lut_preset":{"type":"string"},"lut_cube_path":{"type":"string"},"lut_intensity":{"type":"number"},"crease_ink":{"type":"boolean"},"ink_thickness_px":{"type":"number"},"ink_strength":{"type":"number"},"ink_color":{"type":"array"},"kuwahara":{"type":"boolean"},"kuwahara_radius_px":{"type":"integer"},"kuwahara_anisotropy":{"type":"number"},"kuwahara_strength":{"type":"number"},"hatch":{"type":"boolean"},"hatch_density":{"type":"number"},"hatch_strength":{"type":"number"},"halftone":{"type":"boolean"},"halftone_dot_scale":{"type":"number"},"halftone_strength":{"type":"number"}}}},'
    out += '{"name":"render.capture_turntable_gif","description":"Captures a multi-angle orbit turntable using stage_capture.mojo (TurntableConfig + write_animated_gif), writes an animated GIF89a inside workspace_root, and atomically restores the camera.","inputSchema":{"type":"object","properties":{"output_path":{"type":"string"},"frames":{"type":"integer"},"fps":{"type":"integer"},"width":{"type":"integer"},"height":{"type":"integer"},"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"elevation_deg":{"type":"number"},"radius":{"type":"number"},"inline_image":{"type":"boolean"}}}},'
    out += '{"name":"studio.publish_web","description":"Generates a <flint-stage> web embed snippet, #remix URL parameters, and publish manifest (optionally invoking tools/flint_cli.py publish for web, itch, steamdeck, appimage, or flatpak).","inputSchema":{"type":"object","properties":{"target":{"type":"string"},"output_dir":{"type":"string"},"title":{"type":"string"},"execute":{"type":"boolean"},"remix":{"type":"boolean"}}}},'
    out += '{"name":"procedural.eval_sdf","description":"Reads and edits named model placements, patterns, parts and materials. Preview a typed edit and commit it as one undo step. Also evaluates SDF recipes and creates procedural meshes.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["inspect","apply","source","read","preview_patch","apply_patch"],"description":"Inspect without registering geometry, apply as one undoable edit, or read the exact stored recipe. Use read for one declaration. Preview then apply a typed patch using the returned token and revision. Omit mode for legacy behavior."},"kind":{"type":"string","enum":["placement","pattern","part","material"]},"key":{"type":"string","description":"Stable declaration name or pattern prefix."},"offset":{"type":"integer","minimum":0,"maximum":2048},"field":{"type":"string","enum":["position_m","rotation_deg","count","radius_m","step_m","material","pivot_m","resolution","color_linear","metallic","roughness","geometry","uv_scale","uv_offset"]},"value":{"description":"New field value in parent-space metres, XYZ degrees, linear RGB, or the units of the named field."},"proof":{"enum":["sheet","finish"],"description":"Optional paired PNG evidence on preview_patch."},"rebase_subject_revision":{"type":"string","description":"Preview only. Revalidate an older proposal against current source when its selected declaration still matches this read token."},"preview_revision":{"type":"string"},"preview_token":{"type":"string"},"target_editor_id":{"type":"integer","description":"Existing model root or placement editor ID."},"expected_revision":{"type":"string","description":"Required for replacement. Get the current revision with source."},"recipe_path":{"type":"string","description":"Project-relative .flmodel file for inspect or apply, exclusive with recipe. The scene retains the applied text."},"recipe":{"type":"string","description":"In explicit modes also accepts named assemblies. Flint model text. First line is a shape, later lines start with add, cut or intersect. Shapes: box W H D, round_box W H D R, sphere R, cylinder R H, torus MAJOR MINOR. Append at X Y Z to place any shape. Uses automatic bounds. Exclusive with ops and preset."},"preset":{"type":"string"},"name":{"type":"string"},"ops":{"type":"array"},"resolution":{"type":"integer"},"bounds_min":{"type":"array"},"bounds_max":{"type":"array"},"bake_weathering":{"type":"boolean"},"spawn":{"type":"boolean"},"position":{"type":"array"},"base_color":{"type":"array"}}}},'
    out += '{"name":"procedural.biome_scatter","description":"Evaluates a deterministic BiomeScatterGraph (biome_scatter.mojo) with Poisson-disk spacing, slope/altitude masks, and exclusion zones, optionally spawning instanced Studio entities in one undo transaction.","inputSchema":{"type":"object","properties":{"seed":{"type":"integer"},"surface_entity_id":{"type":"integer"},"surface_editor_id":{"type":"integer"},"patch_size":{"type":"number"},"layers":{"type":"array"},"exclusions":{"type":"array"},"spawn_entities":{"type":"boolean"},"spawn_cap":{"type":"integer"}}}},'
    out += '{"name":"studio.fit_material_from_image","description":"Inverse-fits a compact <2 KB ProceduralMaterialRecipe from a workspace PNG image or RGB swatch via diff_material.mojo, registers F6 TweakPanel sliders, and optionally assigns the fitted PBR material to an entity.","inputSchema":{"type":"object","properties":{"image_path":{"type":"string"},"target_color":{"type":"array"},"name":{"type":"string"},"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"steps":{"type":"integer"},"num_starts":{"type":"integer"},"use_gpu":{"type":"boolean"},"register_tweaks":{"type":"boolean"}}}},'
    out += '{"name":"studio.preview_neural_transition","description":"Seeds a NeuralInbetweenComponent (neural_motion.mojo) with 4-frame SOMA context, synthesizes a smooth foot-locked preview transition clip, evaluates foot stance contacts, and optionally attaches the component to an entity.","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"duration_sec":{"type":"number"},"num_frames":{"type":"integer"},"heading":{"type":"array"},"attach_component":{"type":"boolean"}}}},'
    out += '{"name":"render.inspect_gpu_frame","description":"Returns GPU render-graph pass timings, VRAM aliasing savings, residency streaming stats, and memory watermarks.","inputSchema":{"type":"object","properties":{}}},'
    out += '{"name":"assets.list_and_cook","description":"Lists mounted .flpk v3 archives & live AssetServer arenas, and optionally runs incremental parallel cook_workspace inside workspace_root.","inputSchema":{"type":"object","properties":{"source_dir":{"type":"string"},"output_flpk":{"type":"string"},"cache_dir":{"type":"string"},"force_recook":{"type":"boolean"}}}},'
    out += '{"name":"procedural.generate_asset","description":"Generates a Procedural Forge asset (material_orb, catmull_torus, colonnade, reference_grid, foliage_sample, oak, bollard) and bakes .glb inside workspace_root.","inputSchema":{"type":"object","required":["preset"],"properties":{"preset":{"type":"string"},"output_glb_path":{"type":"string"},"seed":{"type":"integer"},"spawn_in_scene":{"type":"boolean"},"position":{"type":"array"}}}},'
    out += '{"name":"physics.step_deterministic","description":"Advances deterministic IEEE-754 rigid-body physics for N fixed ticks (optional sandboxed output_path checkpoint).","inputSchema":{"type":"object","properties":{"ticks":{"type":"integer"},"dt":{"type":"number"},"output_path":{"type":"string"}}}},'
    out += '{"name":"physics.raycast_query","description":"Casts a 3D analytical ray against scene colliders (Sphere, OBB Box, Capsule, Bvh8MeshCollider). Give origin+direction, or screen_u/screen_v (0..1 across the Studio scene viewport, as in a viewport capture) to cast from the editor camera through that point.","inputSchema":{"type":"object","properties":{"origin":{"type":"array"},"direction":{"type":"array"},"screen_u":{"type":"number"},"screen_v":{"type":"number"},"max_distance":{"type":"number"}}}},'
    out += '{"name":"studio.pie_control","description":"Controls 1-Click Play-In-Editor (play, pause, step, stop) backed by LZ4 checkpoint restoration.","inputSchema":{"type":"object","required":["action"],"properties":{"action":{"type":"string"},"ticks":{"type":"integer"}}}},'
    out += '{"name":"studio.undo_redo","description":"Executes algebraic undo or redo transactions on FlintStudioState.","inputSchema":{"type":"object","required":["action"],"properties":{"action":{"type":"string"},"steps":{"type":"integer"}}}},'
    out += '{"name":"render.configure_npr_cel","description":"Configures PBR / NPR Cel / Stylized VFX shading, outlines, rim/SSS/hair-halo, UV-scroll erosion, stepped anime Hz, and volume-preserving smear stretch on an entity with reversible Undo/Redo recording (target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"shading_mode":{"type":"string"},"cel_shadow_tint":{"type":"array"},"cel_outline_width_px":{"type":"number"},"cel_outline_color":{"type":"array"},"cel_rim_color":{"type":"array"},"cel_hair_halo":{"type":"number"},"vfx_erosion":{"type":"number"},"vfx_scroll_speed":{"type":"number"},"vfx_core_color":{"type":"array"},"vfx_edge_color":{"type":"array"},"anim_step_hz":{"type":"number"},"smear_stretch":{"type":"number"},"coalesce_key":{"type":"integer"}}}},'
    out += '{"name":"render.trigger_post_fx","description":"Sets or clears Manga Impact Frame blend/invert, chromatic-dispersion shockwave ring, and limited-animation SteppedAnimClock hitstop freeze on Studio.","inputSchema":{"type":"object","properties":{"impact_blend":{"type":"number"},"impact_invert":{"type":"boolean"},"shockwave_active":{"type":"boolean"},"shockwave_radius":{"type":"number"},"hitstop_sec":{"type":"number"},"clear":{"type":"boolean"}}}},'
    out += '{"name":"scene.save","description":"Saves the live Studio scene (.flscn or .flscnb) inside workspace_root.","inputSchema":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}},'
    out += '{"name":"scene.load","description":"Loads a Studio scene (.flscn or .flscnb) from inside workspace_root.","inputSchema":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}},'
    out += '{"name":"scene.set_entity_enabled","description":"Sets the Enabled flag of an entity (Inspector Enabled: gameplay, colliders and drawing; independent of Visible) with reversible Undo/Redo recording (target via editor_id or entity_id).","inputSchema":{"type":"object","required":["enabled"],"properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"enabled":{"type":"boolean"},"coalesce_key":{"type":"integer"}}}},'
    out += '{"name":"entity.set_transform","description":"Updates entity position, rotation ([x,y,z,w]), and/or scale with reversible Undo/Redo recording (target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"position":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"},"coalesce_key":{"type":"integer"}}}},'
    out += '{"name":"asset.revise_motion","description":"Read a named rig joint or labeled shot key, preview translation or timing, and publish an immutable candidate. Use the returned path to reopen the candidate.","inputSchema":{"type":"object","required":["mode","path","key"],"properties":{"mode":{"enum":["read","preview_patch","apply_patch"]},"path":{"type":"string"},"track":{"type":"string"},"key":{"type":"string"},"field":{"enum":["translation_m","time_sec"]},"value":{},"expected_revision":{"type":"string"},"preview_revision":{"type":"string"}}}},'
    out += '{"name":"asset.import","description":"Validates and imports an asset (.glb, .png, .jpg, .wav, .qoa, .flmat, .flprefab, .flrig, .flanim) into the project workspace.","inputSchema":{"type":"object","properties":{"source_path":{"type":"string"},"src_path":{"type":"string"},"path":{"type":"string"},"dest_path":{"type":"string"},"rel_path":{"type":"string"},"target_path":{"type":"string"}}}},'
    out += '{"name":"asset.list","description":"Lists project-relative assets inside workspace_root (default dir: assets).","inputSchema":{"type":"object","properties":{"dir":{"type":"string"}}}},'
    out += '{"name":"material.assign","description":"Parses and assigns a .flmat material asset onto an entity with Undo/Redo support (target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"material_path":{"type":"string"},"path":{"type":"string"},"asset_path":{"type":"string"}}}},'
    out += '{"name":"prefab.spawn","description":"Instantiates a .flprefab asset into the live Studio scene with Undo/Redo support.","inputSchema":{"type":"object","properties":{"prefab_path":{"type":"string"},"path":{"type":"string"},"asset_path":{"type":"string"},"position":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"}}}},'
    out += '{"name":"physics.trigger_events","description":"Reads PIE trigger enter/stay/exit events emitted since the last query (requires active PIE).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"}}}},'
    out += '{"name":"anim.set_state","description":"Sets animation state/clip on a live entity during active PIE (attaching AnimatorComponent if missing; target via editor_id or entity_id).","inputSchema":{"type":"object","required":["state"],"properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"state":{"type":"string"},"playing":{"type":"boolean"},"loop":{"type":"boolean"},"speed":{"type":"number"}}}},'
    out += '{"name":"audio.play","description":"Plays a workspace-sandboxed .wav or .qoa sound via AudioServer during active PIE.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"volume":{"type":"number"},"pitch":{"type":"number"},"looping":{"type":"boolean"},"position":{"type":"array"}}}},'
    out += '{"name":"nav.query_path","description":"Queries a deterministic NavMesh A* path between start and goal during active PIE (auto-baking NavMesh if needed).","inputSchema":{"type":"object","required":["start","goal"],"properties":{"start":{"type":"array"},"goal":{"type":"array"},"search_radius":{"type":"number"}}}},'
    out += '{"name":"project.package","description":"Packages the open Flint project into a self-contained distribution bundle inside workspace_root via tools/flint.sh package.","inputSchema":{"type":"object","properties":{"output_dir":{"type":"string"},"profile":{"type":"string"},"loose_assets":{"type":"boolean"},"target":{"type":"string"}}}},'
    out += '{"name":"code.build_hot_reload","description":"Compiles project gameplay Mojo code into a shared library inside workspace_root, parses compiler diagnostics, and hot-reloads it via HotReloadHost without resetting World state.","inputSchema":{"type":"object","properties":{"entry_path":{"type":"string"},"output_so":{"type":"string"},"reload_only":{"type":"boolean"},"opt_level":{"type":"string"},"compiler":{"type":"string"},"async":{"type":"boolean"}}}},'
    out += '{"name":"code.build_status","description":"Polls an async code.build_hot_reload (socket clients build async by default). Returns pending:true until the build finishes, then the build result and hot-reload outcome.","inputSchema":{"type":"object","required":["build_id"],"properties":{"build_id":{"type":"integer"}}}},'
    out += '{"name":"code.diagnostics","description":"Returns merged Mojo LSP, build, test, and agent diagnostics currently tracked by Studio.","inputSchema":{"type":"object","properties":{"file":{"type":"string"},"severity":{"type":"string"},"max_items":{"type":"integer"}}}},'
    out += '{"name":"nav.bake","description":"Rebuilds the deterministic scene NavMesh from live static colliders and returns baked polygon count.","inputSchema":{"type":"object","properties":{}}},'
    out += '{"name":"scene.set_mood","description":"Applies one of 6 curated creative 3D mood presets (golden_hour, overcast_studio, neon_rain, moonlit_fog, stylized_meadow, void_gallery) to sky, IBL, volumetrics, and grading.","inputSchema":{"type":"object","properties":{"mood":{"type":"string"},"preset":{"type":"string"},"name":{"type":"string"}}}},'
    out += '{"name":"render.set_atmosphere","description":"Updates sun direction/intensity, fog density, exposure, IBL/ambient intensity, bloom intensity, turbidity, cloud coverage, star intensity, and weather wetness.","inputSchema":{"type":"object","properties":{"sun_azimuth":{"type":"number"},"sun_azimuth_deg":{"type":"number"},"azimuth":{"type":"number"},"sun_elevation":{"type":"number"},"sun_elevation_deg":{"type":"number"},"elevation":{"type":"number"},"sun_intensity":{"type":"number"},"intensity":{"type":"number"},"sun_color":{"type":"array"},"fog_density":{"type":"number"},"density":{"type":"number"},"fog":{"type":"number"},"fog_height_falloff":{"type":"number"},"fog_albedo":{"type":"array"},"exposure":{"type":"number"},"ibl_intensity":{"type":"number"},"ambient_intensity":{"type":"number"},"bloom_intensity":{"type":"number"},"turbidity":{"type":"number"},"cloud_coverage":{"type":"number"},"star_intensity":{"type":"number"},"aerial_perspective":{"type":"boolean"},"rain_intensity":{"type":"number"},"wetness":{"type":"number"}}}},'
    out += '{"name":"procedural.create_mesh","description":"Generates a parametric procedural mesh (box, sphere, icosahedron, cylinder, cone, torus, torus_knot, capsule, disc, grid) via flint.procedural.shapes and optionally spawns it into the scene with reversible Undo/Redo.","inputSchema":{"type":"object","properties":{"shape":{"type":"string"},"primitive":{"type":"string"},"preset":{"type":"string"},"kind":{"type":"string"},"type":{"type":"string"},"name":{"type":"string"},"entity_name":{"type":"string"},"position":{"type":"array"},"pos":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"},"size":{"type":"array"},"extents":{"type":"array"},"radius":{"type":"number"},"minor_radius":{"type":"number"},"height":{"type":"number"},"segments":{"type":"integer"},"bevel":{"type":"number"},"smooth":{"type":"boolean"},"material":{"type":"string"},"material_name":{"type":"string"},"base_color":{"type":"array"},"color":{"type":"array"},"roughness":{"type":"number"},"metallic":{"type":"number"},"spawn_in_scene":{"type":"boolean"}}}},'
    out += '{"name":"material.create_procedural","description":"Authors a procedural TexCanvas PBR material or expressive shader material (weathered_stone, wood_grain, wood, brushed_metal, marble, brick, checker, fbm, ridged, voronoi, worley, simplex, gradient, foliage, pbr, emissive, glass, frosted_glass, toon, subsurface, iridescent, clearcoat, clay) and optionally assigns it to an entity (via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"name":{"type":"string"},"id":{"type":"string"},"material_name":{"type":"string"},"preset":{"type":"string"},"pattern":{"type":"string"},"kind":{"type":"string"},"type":{"type":"string"},"color":{"type":"array"},"base_color":{"type":"array"},"secondary_color":{"type":"array"},"roughness":{"type":"number"},"metallic":{"type":"number"},"opacity":{"type":"number"},"emissive":{"type":"array"},"emissive_intensity":{"type":"number"},"intensity":{"type":"number"},"ior":{"type":"number"},"thickness":{"type":"number"},"clearcoat":{"type":"number"},"subsurface":{"type":"number"},"tex_size":{"type":"integer"},"seed":{"type":"integer"},"entity_id":{"type":"integer"},"editor_id":{"type":"integer"}}}},'
    out += '{"name":"light.spawn","description":"Spawns a point, spot, or directional/sun light into the Studio scene with reversible Undo/Redo.","inputSchema":{"type":"object","properties":{"kind":{"type":"string"},"type":{"type":"string"},"light_type":{"type":"string"},"name":{"type":"string"},"position":{"type":"array"},"pos":{"type":"array"},"target":{"type":"array"},"direction":{"type":"array"},"color":{"type":"array"},"intensity":{"type":"number"},"radius":{"type":"number"},"range":{"type":"number"},"inner_deg":{"type":"number"},"outer_deg":{"type":"number"},"cone_angle":{"type":"number"}}}},'
    out += '{"name":"camera.set_view","description":"Positions the Studio viewport camera (eye, target, optional fov_deg) with reversible Undo/Redo.","inputSchema":{"type":"object","properties":{"eye":{"type":"array"},"position":{"type":"array"},"pos":{"type":"array"},"target":{"type":"array"},"look_at":{"type":"array"},"center":{"type":"array"},"fov_deg":{"type":"number"},"fov":{"type":"number"}}}},'
    out += '{"name":"scene.batch_apply","description":"Atomically executes a batch of allowlisted pure in-memory reversible MCP scene/ECS/art mutation operations inside a single EditorTransaction and single approval gate, rolling back all changes if any operation fails.","inputSchema":{"type":"object","properties":{"ops":{"type":"array"},"operations":{"type":"array"},"actions":{"type":"array"},"commands":{"type":"array"},"steps":{"type":"array"},"label":{"type":"string"}}}},'
    out += '{"name":"character.refine_and_qa","description":"Loads a workspace .glb character rig, optionally aligns bind pose and feet, cleans dressed-character skinning weights, solves fist grip sockets, and runs character QA checks.","inputSchema":{"type":"object","required":["path"],"properties":{"path":{"type":"string"},"align_feet":{"type":"boolean"},"clean_weights":{"type":"boolean"},"solve_fist_socket":{"type":"boolean"},"hand_side":{"type":"string"},"base_path":{"type":"string"},"max_tris":{"type":"integer"}}}},'
    out += '{"name":"vfx.compile_and_eval","description":"Compiles an executable .flvfx EffectTree (from tree_json, workspace path, or preset), optionally recombines with a donor_preset, evaluates emitters/lights/decals/screen effects, and scores the VFX checklist.","inputSchema":{"type":"object","properties":{"tree_json":{"type":"string"},"path":{"type":"string"},"preset":{"type":"string"},"donor_preset":{"type":"string"},"seed":{"type":"integer"},"require_light":{"type":"boolean"},"require_decal":{"type":"boolean"},"require_screen":{"type":"boolean"},"time_sec":{"type":"number"}}}},'
    out += '{"name":"procedural.study_bake_and_qa","description":"Synthesizes a procedural microstructure PBR study, evaluates SDF sculpt Lipschitz stability QA, and runs exact-Jacobian geometry checks.","inputSchema":{"type":"object","properties":{"material_id":{"type":"string"},"sculpt_study":{"type":"string"},"resolution":{"type":"integer"},"run_geometry_checks":{"type":"boolean"}}}},'
    out += '{"name":"studio.build_explainer_and_qa","description":"Routes a topic to the 3D CAD cutaway or 2D tactile explainer engine, builds a preset/GLB/CAD/scene explainer deck, runs explainer QA checks, and optionally writes offline HTML inside workspace_root.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"topic":{"type":"string"},"title":{"type":"string"},"glb_path":{"type":"string"},"cad_preset":{"type":"string"},"scene_path":{"type":"string"},"out_html":{"type":"string"}}}},'
    out += '{"name":"cad.build_and_export_step","description":"Builds a parametric B-Rep CAD preset solid, measures volume/surface area/Euler characteristic, validates topology, exports ISO 10303-21 STEP AP214 text, and optionally writes out_step inside workspace_root.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"units":{"type":"string"},"up_axis":{"type":"string"},"out_step":{"type":"string"}}}},'
    out += '{"name":"anim.rig_pipe_eval","description":"Evaluates a Rig-Pipe headless rigging/IK/inertia DSL script and optionally renders a zero-GPU 8-frame contact-sheet PNG inside workspace_root.","inputSchema":{"type":"object","properties":{"script":{"type":"string"},"contact_sheet_mode":{"type":"string"},"out_png":{"type":"string"}}}},'
    out += '{"name":"ai.verify_and_arena_env","description":"Verifies controls, determinism, solvability, and policy separation of a pure-Mojo AgentEnv (big_o_warehouse, harmony_chord_band, pid_rocket_lander) and runs the AI practice arena benchmark.","inputSchema":{"type":"object","properties":{"env_id":{"type":"string"},"seeds":{"type":"integer"},"episodes":{"type":"integer"},"train_episodes":{"type":"integer"}}}},'
    out += '{"name":"mesh.analyze_and_repair","description":"Analyzes mesh topology quality (watertightness, manifoldness, 45-degree 3D-print overhangs, wall thickness, degenerate triangles, loose vertices) on a workspace .glb or CAD preset, optionally runs topology/watertight auto-repair, and optionally exports repaired .glb or binary .stl to out_path inside workspace_root.","inputSchema":{"type":"object","properties":{"glb_path":{"type":"string"},"preset":{"type":"string"},"repair":{"type":"boolean"},"watertight":{"type":"boolean"},"weld_tol":{"type":"number"},"min_wall_thickness_m":{"type":"number"},"out_path":{"type":"string"}}}},'
    out += '{"name":"studio.expert_prompt","description":"Read-only lookup of curated Flint 3D expert guidance prompts/checklists and real-world metric scale references.","inputSchema":{"type":"object","properties":{"name":{"type":"string"},"scale_query":{"type":"string"}}}},'
    out += '{"name":"pbr.atlas_search","description":"Read-only search and object/environment recommendation query over the 50-material exact-periodic PBR atlas.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"object":{"type":"string"},"environment":{"type":"string"},"limit":{"type":"integer"}}}},'
    out += '{"name":"pbr.synth_weather_blend","description":"Synthesizes an exact-periodic PBR material set, optionally height-blends a second material and applies weathering presets, verifies physical PBR bounds, and optionally exports maps to out_dir inside workspace_root.","inputSchema":{"type":"object","properties":{"material_id":{"type":"string"},"blend_with":{"type":"string"},"blend_mode":{"type":"string"},"blend_factor":{"type":"number"},"weather_preset":{"type":"string"},"size":{"type":"integer"},"out_dir":{"type":"string"}}}},'
    out += '{"name":"mesh.benchmark_compare","description":"Read-only 3D shape benchmark comparing predicted vs ground-truth meshes (workspace .glb or CAD presets) via Chamfer L1/L2, F-score@0.01/0.05, normal consistency, and AABB IoU.","inputSchema":{"type":"object","properties":{"pred_glb":{"type":"string"},"gt_glb":{"type":"string"},"pred_preset":{"type":"string"},"gt_preset":{"type":"string"},"points":{"type":"integer"},"pred_frame":{"type":"string"},"align_yaw":{"type":"boolean"}}}},'
    out += '{"name":"cad.dxf_diff_and_html","description":"Diffs two ASCII DXF drawings (workspace paths or presets), computes revision clouds, generates an interactive HTML diff report, and optionally writes html_out inside workspace_root.","inputSchema":{"type":"object","properties":{"old_preset":{"type":"string"},"new_preset":{"type":"string"},"old_dxf":{"type":"string"},"new_dxf":{"type":"string"},"html_out":{"type":"string"}}}},'
    out += '{"name":"cad.dxf_to_brep","description":"Extrudes closed 2D DXF profiles (workspace dxf_path or preset) into validated 3D B-Rep solids and optionally writes an offline CAD HTML viewer to viewer_html_out inside workspace_root.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"dxf_path":{"type":"string"},"height":{"type":"number"},"layer":{"type":"string"},"viewer_html_out":{"type":"string"}}}},'
    out += '{"name":"studio.render_programmatic_video","description":"Renders a programmatic motion-graphics video preset (or scene_path=\\"live\\") and optionally writes .gif, .y4m, .mp4 (H.264/AVC avc1 or mp4v with optional audio), .wav, .svg, and preview .html outputs inside workspace_root.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"scene_path":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"fps":{"type":"integer"},"frames":{"type":"integer"},"bpm":{"type":"number"},"gif_out":{"type":"string"},"y4m_out":{"type":"string"},"mp4_out":{"type":"string"},"codec":{"type":"string"},"use_avc1":{"type":"boolean"},"mp4_with_audio":{"type":"boolean"},"wav_out":{"type":"string"},"svg_out":{"type":"string"},"preview_html_out":{"type":"string"},"svg_frame":{"type":"integer"}}}},'
    out += '{"name":"assets.build_virtual_mesh","description":"Builds a watertight Nanite-style virtual-mesh cluster-group DAG with 3-point FEM L2 normal projection from a workspace .glb or procedural/CAD preset, packs a 4 KB-aligned 3D-Hilbert .flvm archive, and optionally writes flvm_out inside workspace_root.","inputSchema":{"type":"object","properties":{"glb_path":{"type":"string"},"preset":{"type":"string"},"max_tris":{"type":"integer"},"group_size":{"type":"integer"},"max_lods":{"type":"integer"},"flvm_out":{"type":"string"}}}},'
    out += '{"name":"studio.render_product_reel","description":"Renders a 4-pass 3D product render reel (coral hero, mono mirror, scan-line finish swap, wireframe-to-dust-to-solid) from scene_path=\\"live\\", a workspace .glb, or procedural/CAD preset, analyzes beat-sheet cuts/pacing, and optionally writes .gif, .y4m, .mp4 (H.264/AVC avc1 or mp4v with optional audio), .html, beats.json, and timeline .png inside workspace_root.","inputSchema":{"type":"object","properties":{"scene_path":{"type":"string"},"glb_path":{"type":"string"},"preset":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"fps":{"type":"integer"},"frames":{"type":"integer"},"gif_out":{"type":"string"},"y4m_out":{"type":"string"},"mp4_out":{"type":"string"},"codec":{"type":"string"},"use_avc1":{"type":"boolean"},"mp4_with_audio":{"type":"boolean"},"html_out":{"type":"string"},"beats_out":{"type":"string"},"timeline_png_out":{"type":"string"}}}},'
    out += '{"name":"scene.import_sfm_poses","description":"Imports commercial-safe COLMAP or TUM SfM camera trajectories (or runs the synthetic orbit benchmark), converts OpenCV poses to Flint Y-up, optionally runs coarse pose-graph averaging + adaptive-stopping bundle refinement and keyframe SLERP interpolation, and optionally exports COLMAP/TUM outputs inside workspace_root.","inputSchema":{"type":"object","properties":{"tum_path":{"type":"string"},"colmap_dir":{"type":"string"},"demo_orbit":{"type":"boolean"},"refine":{"type":"boolean"},"interp_fps":{"type":"integer"},"tum_out":{"type":"string"},"colmap_out_dir":{"type":"string"}}}},'
    out += '{"name":"cad.plan_and_validate","description":"Validates a parametric architectural or level-greybox floorplan preset via area-balance accounting, BFS door connectivity, 3-tier spatial audit, and DXF readback verification, and optionally writes .dxf, .svg, .html report, and 3D .glb greybox inside workspace_root.","inputSchema":{"type":"object","properties":{"preset":{"type":"string"},"dxf_out":{"type":"string"},"svg_out":{"type":"string"},"html_out":{"type":"string"},"glb_out":{"type":"string"}}}},'
    out += '{"name":"render.bake_octa_impostor","description":"Bakes a hemi-octahedral parallax impostor atlas (albedo+AO, normal+spread, depth+coverage) from a workspace .glb or procedural preset, verifies parallax ray-march hit quality, and optionally writes atlas PNGs inside workspace_root.","inputSchema":{"type":"object","properties":{"glb_path":{"type":"string"},"preset":{"type":"string"},"grid_n":{"type":"integer"},"cell_res":{"type":"integer"},"albedo_png_out":{"type":"string"},"normal_png_out":{"type":"string"},"depth_png_out":{"type":"string"}}}},'
    out += '{"name":"scene.build_city_world","description":"Builds a real-scale twilight waterfront city world from workspace GeoJSON/CityGML PLATEAU data or the Yokohama Minato Mirai demo (up to 2,559+ buildings), extrudes skyline + Ferris wheel + rooftop beacons, and optionally writes a 3D .glb and spline drone flyover .gif/.y4m/.png inside workspace_root.","inputSchema":{"type":"object","properties":{"gis_path":{"type":"string"},"buildings":{"type":"integer"},"glb_out":{"type":"string"},"flyover_gif_out":{"type":"string"},"flyover_y4m_out":{"type":"string"},"hero_png_out":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"frames":{"type":"integer"}}}},'
    out += '{"name":"anim.neko_animator","description":"Runs the Pure-Mojo Neko-Animator engine (6-ecosystem auto-rig, analytic 2-bone IK + pole hints, timeline Pin bars, 8 Ninja moves, 18-pt OpenPose fitter, binary glTF 2.0 .glb baker, squat foot-slide audit & character-POV MCP session).","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["demo","presets","agent","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"cad.agent_verify","description":"Runs the Pure-Mojo CADIO-parity Co-Edit CAD Agent session, motor-plate pilot-fit suite, E1-E4 analytic/robustness/unseen/rule evidence suite, or typed verb catalog.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["demo","fit-test","e1-e4","tools"]},"work_dir":{"type":"string"}}}},'
    out += '{"name":"render.threert_benchmark","description":"Runs the Pure-Mojo ThreeRT flat Scene-Packet Bridge, CIE D65 CIELAB dE76 scorer, and Hybrid RT vs Plain Raster benchmark (optional NVIDIA Vulkan verification).","inputSchema":{"type":"object","properties":{"scene":{"type":"string","enum":["porcelain_gallery","solar_orrery","neon_circuit","kaleido_orbs"]},"merged":{"type":"boolean"},"ray_scale":{"type":"string"},"sampling":{"type":"string"},"verify_vulkan":{"type":"boolean"}}}},'
    out += '{"name":"shader.compile_mojo_wgsl","description":"Compiles a Pure-Mojo 1.3 GPU shader preset (raymarch, compute, texture_pbr, workgroup_reduce) to validated WebGPU WGSL + full-body SPIR-V 1.5 binary with optimization telemetry.","inputSchema":{"type":"object","properties":{"preset":{"type":"string","enum":["raymarch","compute","texture_pbr","workgroup_reduce"]},"opt_level":{"type":"integer"}}}},'
    out += '{"name":"ml.uspace_stream","description":"Runs the clean-room Pure-Mojo Uspace streaming 3D reconstruction & proactive spatial QA engine (StreamLink bounded sink/window memory, Dual-Stream causal mask, 3x3 flying-pixel voxel fusion, Silence/Standby/Response QA, PLY/TUM/GLB export).","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["demo","streamlink","qa","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"mesh.vibe_qa","description":"Runs the Pure-Mojo OpenVibeModel-parity dual-track QA suite: tri-state (pass/fail/degraded) 10-defect quad-mesh & per-island parity shell auditor, BVH same-vs-cross island split, rear-profile +Y hair silhouette audit, pose rigidity & contact-interval audit, and multi-focal NDC fit_view camera lock + workspace.json export.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["quad","rear","pose","studio","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"render.luxcore_transport","description":"Runs the clean-room Apache-2.0 Pure-Mojo LuxCore light-transport engine: Cauchy spectral dispersion & Airy thin-film BSDFs, Kelemen PSSMLT & Sobol QMC, BIDIRVM SDS caustics + PhotonGI KD-Tree cache, Woodcock heterogeneous volumes & priority stack, and 4-Light-Group image pipeline + PPM export.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["spectral","bidir","volumes","pipeline","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"render.mitsuba_diff","description":"Runs the clean-room Pure-Mojo Mitsuba 3 differentiable & polarized renderer: O(1)-memory Path Replay Backpropagation (PRB) + Adam inverse recovery, Projective silhouette-edge boundary gradients, LargeSteps (I+lambda*L) Laplacian preconditioner, full Stokes/Mueller polarized transport (Brewster, Malus, QWP, Gold conductor), Jakob-Hanika RGB->Spectrum upsampling & VolPrim RF.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["prb","projective","largesteps","polarized","spectral","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"render.appleseed_vfx","description":"Runs the clean-room MIT Pure-Mojo Appleseed VFX rendering kit: Conty-Kulla 512-light oriented-cone LightTree, Kulla-Conty multiscatter GGX energy compensation & Chiang Hair BSDF, Burley NormalizedDiffusion & 3D RandomWalk BSSRDF, Adaptive Tile Sampler & Cryptomatte 1.2 MurmurHash3 AOV manifest, and 6-element Double-Gauss MultiLens optical ray tracer.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["lighttree","ggx","bssrdf","adaptive","lens","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"render.ospray_scivis","description":"Runs the clean-room Apache-2.0 Pure-Mojo Intel OSPRay SciVis & SIMD-8 engine: native SIMD[float32,8] 8-wide ray packets, 3D structured volumes with macrocells, Viridis Transfer Function & direct implicit isosurfaces + CSG clipping planes, Urena SphericalQuad exact solid-angle sampling, and 4-rank distributed Porter-Duff sort-last compositing + PPM export.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["simd8","isosurface","squad","sortlast","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"ml.depth_pro2","description":"Runs the clean-room Pure-Mojo Depth Pro 2-parity metric monocular video depth runtime: canonical focal-normalized inverse depth, MAX_ASPECT=1.7778 center-crop & median video FOV lock, dual-mode buffered (overlap blend_ramp) & unbuffered (causal ring KVCache) DepthStream, 16-bit raw inverse-depth quantizer & sky-clipped 3D PLY export.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["fov","streaming","quant16","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"mesh.open3d_geom","description":"Runs the clean-room MIT Pure-Mojo Open3D geometry & reconstruction engine: 33-D FPFH descriptors + Huber/Tukey SymmetricICP on SE(3), multi-way PoseGraph line-process loop closure, 8-view weighted TSDFVolume + Surface-Nets mesh extraction (.obj), PCA OBB, SOR, RANSAC plane segmentation, DBSCAN & Taubin non-shrinking smoothing.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["icp","posegraph","tsdf","filters","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"cad.sections_sdf","description":"Runs the clean-room MIT-0 Pure-Mojo Sections dual-distance multi-material SDF cutaway & metrology engine (NSK 6205 bearing, 18-pleat oil filter, MLB regulation baseball): 3D zero-overlap verification, 8192-sample 1D line profiles, polar periodicity checks, keep-part-uncut half-space slicing, 2D material slice map (.ppm) & standard NRRD0005 volume export.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["bearing","filter","baseball","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"character.joe_higan_bust","description":"Builds the Pure-Mojo 7-part stylized 3D Joe Higan (Ninja Kamui) character bust with 84 faceted anime hair blade spikes, 272-guide 5-zone groom metadata, rolled hoodie collar, metric QA & binary glTF 2.0 (.glb), Wavefront .obj and Graphite Pencil preview (.ppm) export.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["bust","export","qa","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"character.studio_pipeline","description":"Runs the Pure-Mojo 7-pillar Character Creation Studio (ECON d-BiNI clothed depth fusion & cloth clearance, Gaussian Haircut strand-aligned 3DGS, DECA dynamic wrinkle maps, HaMeR 15-joint hand IK, WHAM world-space foot-contact lock, Keemap bone retargeter) and builds/exports the 8-part 28-bone skinned Vesper character (.glb).","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["econ","haircut","deca","hamer","wham","keemap","export","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"character.merita_cleanup","description":"Runs the clean-room Pure-Mojo MeRiTA-parity rig-cleanup, monocular video motion repair & living-head synthesis pipeline (crotch/hem/arm-clearance weight fixes, level-pose lean removal, unseen-legs standing lock, toe-roll, body-surface hand touch, 28-tooth/tongue/eyeball GLB synthesis, eyelid smoothing, neck seam blend & big-hair height guard).","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["garment","motion","head","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"character.shared_base_body","description":"Builds the clean-room Pure-Mojo Dual-LOD Universal Shared Base Body (PC 16,704 tris & Mobile 3,500 tris) with 93 glTF 2.0 sparse morph targets (66 Dressing-Support Shrink keys + 27 Body-Shape keys: _Slim/_Medium/_Large & 3-tier bust), calibrated headless neck-socket audit, zero-poke-through outfit QA & .glb export.","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["pc","mobile","qa","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"render.cv_visual_qa","description":"Runs the Pure-Mojo OpenCV-parity autonomous visual QA loop v2 (4-view training + 3-view Holdout anti-overfit split, Silhouette IoU, Chamfer DT, Hu moments, depth RMSE, hair-off peek occlusion check, 4x zoomed defect crops, anti-cheat camera-hash lock, 12-tile composite diagnostic .ppm sheet, and Pareto non-regression auto-rollback).","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["checkup","repair","holdout","peek","sheet","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"character.foundry_pipeline","description":"Runs the Pure-Mojo Unified Character Foundry (GarmentCode 10-panel 2D sewing patterns + 12-seam XPBD drape for tailored jacket & pencil skirt, Handcraft 64-clip 15-DOF hand gesture library with ball-catch & zero collisions, Kimodo natural-language text-to-motion prompt compiler with WHAM foot lock, and unified Mira binary glTF 2.0 .glb + SVG export).","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["garment","handcraft","kimodo","mira","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"character.anime_pilot","description":"Runs the Pure-Mojo Anime Pilot engine (millimeter Catmull-Rom curve-drawn face/eyes with blink & sliding glisten, 2-tone tinted cel shading & constant-width outlines, 6-pace Stroll->Sprint gait synthesizer, popliteal anti-collapse knee helper, coupled bead-capsule coat/hair springs, and .glb/.ppm export).","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["face","gait","knees","springs","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"assets.gis_terrain","description":"Runs the clean-room Pure-Mojo GIS terrain & building engine (EPSG:4326<->3857 Web Mercator, Slippy Z/X/Y tiles, 2-point scale & unit audit, binary SRTM .hgt & GeoTIFF DEM displacement + slope analysis, binary ESRI .shp & OSM XML Drop-to-Terrain, 2D Bowyer-Watson Delaunay TIN + dual Voronoi, and Georender .ppm/.tfw + unified .glb export).","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["crs","dem","osm","delaunay","georender","all"]},"out_dir":{"type":"string"}}}},'
    out += '{"name":"cad.step_three_view","description":"Runs the Pure-Mojo STEP-to-Three-View engineering drafting engine (FIPS 180-4 SHA-256 model hash, NIST FTC11-style feature recognition & MRR %, dual quote vs. GB/T 4458.4-2003 First-Angle + axial A-A bore sectioning, edge-handle associative dimensioning, Sheet-2 overflow supplement routing, editable .dxf/.svg readback & review.json).","inputSchema":{"type":"object","properties":{"mode":{"type":"string","enum":["quote","professional","all"]},"out_dir":{"type":"string"}}}}'
    out += "]}"
    if structured:
        return out.replace('"inputSchema":', '"outputSchema":{"type":"object"},"inputSchema":')
    return out^


def _mcp_resources_list_json() -> String:
    """Live MCP `resources/list` catalog exposing `flint://` scene, project schema, and art recipes URIs."""
    return (
        '{"resources":['
        + '{"uri":"flint://scene/digest","name":"Live Scene Digest","description":"Compact semantic scene summary: entity counts, bounds, mood, atmosphere, camera, active lights, NavMesh status, and spatial health alerts.","mimeType":"application/json"},'
        + '{"uri":"flint://project/schema","name":"Project Schema","description":"Registered ComponentRegistry codecs (built-in and POD), InputMap actions & contexts, TweakPanel keys, and workspace asset summary.","mimeType":"application/json"},'
        + '{"uri":"flint://docs/art_recipes","name":"Flint Art Recipes","description":"Section-indexed docs/FLINT_ART_RECIPES.md cookbook for Stage3D, procedural shapes/textures, SurfaceShader, and Studio MCP art workflows.","mimeType":"text/markdown"}'
        + "]}"
    )


def _mcp_prompts_list_json() -> String:
    """Live MCP `prompts/list` catalog of hydrated closed-loop authoring & QA templates."""
    return (
        '{"prompts":['
        + '{"name":"compose-scene","description":"Compose and ground a 3D scene using declarative layout solving (scene.solve_layout), semantic health audit, and multiview visual verification.","arguments":[{"name":"theme","description":"Scene theme or brief","required":false},{"name":"style","description":"Visual style (pbr, npr_cel, stylized_meadow, neon_rain, etc.)","required":false}]},'
        + '{"name":"lookdev-audit","description":"Audit lighting, exposure, framing, materials, and F6 tweaks using render.capture_multiview Set-of-Mark telemetry and FLIP diffs.","arguments":[{"name":"focus_entity","description":"Optional entity name or editor_id to focus closeup lookdev on","required":false},{"name":"mood","description":"Target mood preset","required":false}]},'
        + '{"name":"debug-gameplay","description":"Diagnose gameplay, physics, trigger, and NavMesh bugs with 100x-realtime pie.run_playtest, .flrp repros, and code.diagnostics.","arguments":[{"name":"symptom","description":"Bug description or failing invariant","required":false},{"name":"target_entity","description":"Optional entity name or editor_id under test","required":false}]},'
        + '{"name":"web-export","description":"Prepare and verify a scene for zero-npm single-file WebGL2+WASM export and visual parity.","arguments":[{"name":"title","description":"Project or showcase title","required":false},{"name":"profile","description":"Target export profile","required":false}]}'
        + "]}"
    )



comptime MCP_ASYNC_BUILD_TIMEOUT_SEC: Float64 = 600.0
comptime MCP_MAX_PENDING_BUILDS: Int = 4
comptime MCP_MAX_IMPORT_BYTES: Int = 512 * 1024 * 1024
comptime MCP_PENDING_GAMEPLAY_BUILD: Int = 0
comptime MCP_PENDING_PACKAGE: Int = 1
comptime MCP_PENDING_COOK: Int = 2
"""Kinds of async jobs `code.build_status` finishes: socket clients never run `project.package` or a
cook inline (each can take minutes and would freeze the editor); they get a `build_id` to poll."""
comptime MCP_COOK_WORKER_FLAG = "--mcp-cook-worker"
"""Hidden Studio CLI mode: `<exe> --mcp-cook-worker <source_dir> <output.flpk> <cache_dir> <0|1 force>`
runs `cook_workspace` in a child process (see `run_mcp_cook_worker`)."""
comptime MCP_COOK_REPORT_PREFIX = "FLINT_COOK_REPORT "
"""Line prefix the cook worker prints before its JSON report; `code.build_status` lifts it into the result."""
comptime MCP_MAX_FINISHED_BUILDS: Int = 32
comptime MCP_APPROVED_REPLAY_TTL_SEC: Float64 = 120.0
comptime MCP_ONCE_GRANT_TTL_SEC: Float64 = 120.0
comptime MCP_MAX_CAPTURE_DIM: Int = 4096
comptime MCP_GATE_AUTO: Int = 0       # All MCP tool calls execute immediately
comptime MCP_GATE_MUTATING: Int = 1   # Mutating tools require explicit approval
comptime MCP_GATE_ALL: Int = 2        # All tool calls require explicit approval
comptime MAX_MCP_TOOL_EVENTS: Int = 512



struct McpToolEvent(Copyable, Movable):
    """Unified observable telemetry & approval-replay record emitted on every MCP v2 `tools/call`."""
    var seq: UInt64
    var agent_id: UInt32
    var tool_name: String
    var params_json: String
    var result_json: String
    var affected_entities: List[Int]
    var elapsed_ms: Float64
    var ok: Bool
    var is_mutating: Bool
    var blocked_by_gate: Bool
    var client_key: Int
    """MCP connection that made the call (0 = in-process / stdio)."""
    var client_name: String
    var mcp_client_key: Int
    """Compatibility alias kept in sync with `client_key` for callers migrating from `BridgedMcpEvent`."""
    var mcp_client_name: String
    """Compatibility alias kept in sync with `client_name` for callers migrating from `BridgedMcpEvent`."""
    var replay_step_id: UInt64
    """Non-zero when Studio re-ran this call after the user approved it: the agent step it completes."""
    var target_editor_id: UInt64
    """Optional stable editor ID captured when queuing an approved MCP replay."""
    # Optional spatial hints supplied by Studio when entity world positions are known
    var world_pos: Vec3
    var has_world_pos: Bool
    var prev_world_pos: Vec3
    var has_prev_world_pos: Bool
    var half_extents: Vec3

    def __init__(
        out self,
        seq: UInt64 = 0,
        tool_name: String = "",
        params_json: String = "{}",
        result_json: String = "{}",
        elapsed_ms: Float64 = 0.0,
        ok: Bool = True,
        is_mutating: Bool = False,
        blocked_by_gate: Bool = False,
        agent_id: UInt32 = 0,
    ):
        self.seq = seq
        self.agent_id = agent_id
        self.tool_name = tool_name
        self.params_json = params_json
        self.result_json = result_json
        self.affected_entities = List[Int]()
        self.elapsed_ms = elapsed_ms
        self.ok = ok
        self.is_mutating = is_mutating
        self.blocked_by_gate = blocked_by_gate
        self.client_key = 0
        self.client_name = String("")
        self.mcp_client_key = 0
        self.mcp_client_name = String("")
        self.replay_step_id = 0
        self.target_editor_id = 0
        self.world_pos = Vec3()
        self.has_world_pos = False
        self.prev_world_pos = Vec3()
        self.has_prev_world_pos = False
        self.half_extents = Vec3(0.5, 0.5, 0.5)

    def effective_client_key(self) -> Int:
        return self.mcp_client_key if self.mcp_client_key != 0 else self.client_key

    def effective_client_name(self) -> String:
        return self.mcp_client_name if self.mcp_client_name.byte_length() > 0 else self.client_name


def _capture_writes_outside_scratch(
    workspace_root: String, doc: JsonDocument, args_node: Int
) -> Bool:
    """A viewport capture into `build/` or `captures/` (or inline-only with empty `output_path`) is a
    read-only look at the scene; one that writes anywhere else (or fails workspace path sanitization,
    e.g. `..` or symlinks) is treated as an edit by the approval gate."""
    var p = String("build/mcp_capture.png")
    if args_node >= 0:
        var p_node = doc.object_get(args_node, "output_path")
        if p_node >= 0:
            p = doc.text(p_node, "")
            if p.byte_length() == 0:
                return False
    try:
        var san = _sanitize_workspace_rel_and_abs(workspace_root, p, allow_root_dir=False)
        var rel = san[1]
        return not (rel.startswith("build/") or rel.startswith("captures/"))
    except:
        return True


def mcp_tool_allowed_in_batch(tool_name: String) -> Bool:
    """Strict allowlist of pure in-memory reversible scene/ECS/art mutation tools allowed in `scene.batch_apply`.

    Disk, process, network, PIE, and undo-stack tools (`scene.save`, `scene.load`, `asset.import`,
    `assets.list_and_cook`, `procedural.generate_asset`, `render.capture_viewport`,
    `code.build_hot_reload`, `project.package`, `studio.pie_control`, `studio.undo_redo`,
    `scene.batch_apply`, etc.) are explicitly rejected."""
    return (
        tool_name == "ecs.spawn_entity"
        or tool_name == "ecs.patch_components"
        or tool_name == "ecs.despawn_entity"
        or tool_name == "entity.set_transform"
        or tool_name == "scene.set_entity_enabled"
        or tool_name == "render.configure_npr_cel"
        or tool_name == "scene.set_mood"
        or tool_name == "render.set_atmosphere"
        or tool_name == "procedural.create_mesh"
        or tool_name == "material.create_procedural"
        or tool_name == "light.spawn"
        or tool_name == "camera.set_view"
        or tool_name == "scene.solve_layout"
        or tool_name == "shader.compile_and_hotswap"
        or tool_name == "render.set_stylized_post"
        or tool_name == "procedural.eval_sdf"
        or tool_name == "procedural.biome_scatter"
        or tool_name == "studio.fit_material_from_image"
    )


def mcp_tool_is_mutating(tool_name: String) -> Bool:
    """Returns False for pure read-only inspection tools (and scratch-confined captures, which
    `studio_mcp_handlers.mojo` escalates via `_capture_writes_outside_scratch`) and True for all
    scene, code, runtime, and file-writing tools (e.g. `cad.dxf_diff_and_html`, `cad.dxf_to_brep`,
    `cad.build_and_export_step`, `studio.build_explainer_and_qa`, `anim.rig_pipe_eval`,
    `pbr.synth_weather_blend`, `studio.render_programmatic_video`)."""
    if (
        tool_name == "creative.workflows"
        or tool_name == "creative.history"
        or tool_name == "ecs.query_entities"
        or tool_name == "ecs.inspect_components"
        or tool_name == "scene.inspect_semantic"
        or tool_name == "tweaks.list"
        or tool_name == "render.capture_viewport"
        or tool_name == "render.capture_multiview"
        or tool_name == "render.capture_turntable_gif"
        or tool_name == "render.inspect_gpu_frame"
        or tool_name == "physics.raycast_query"
        or tool_name == "asset.list"
        or tool_name == "physics.trigger_events"
        or tool_name == "nav.query_path"
        or tool_name == "code.diagnostics"
        or tool_name == "code.build_status"
        or tool_name == "studio.expert_prompt"
        or tool_name == "pbr.atlas_search"
        or tool_name == "mesh.benchmark_compare"
        or tool_name == "assets.semantic_search"
        or tool_name == "anim.inspect_rig"
        or tool_name == "anim.list_sockets"
        or tool_name == "anim.job_status"
        or tool_name == "gen.job_status"
        or tool_name == "anim.neko_animator"
        or tool_name == "cad.agent_verify"
        or tool_name == "render.threert_benchmark"
        or tool_name == "shader.compile_mojo_wgsl"
        or tool_name == "ml.uspace_stream"
        or tool_name == "mesh.vibe_qa"
        or tool_name == "render.luxcore_transport"
        or tool_name == "render.mitsuba_diff"
        or tool_name == "render.appleseed_vfx"
        or tool_name == "render.ospray_scivis"
        or tool_name == "ml.depth_pro2"
        or tool_name == "mesh.open3d_geom"
        or tool_name == "cad.sections_sdf"
        or tool_name == "character.joe_higan_bust"
        or tool_name == "character.studio_pipeline"
        or tool_name == "character.merita_cleanup"
        or tool_name == "character.shared_base_body"
        or tool_name == "render.cv_visual_qa"
        or tool_name == "character.foundry_pipeline"
        or tool_name == "character.anime_pilot"
        or tool_name == "assets.gis_terrain"
        or tool_name == "cad.step_three_view"
    ):
        return False
    return True


def _extract_affected_entities(
    args_doc: JsonDocument, args_node: Int, result_json: String
) -> List[Int]:
    var out = List[Int]()
    if args_node >= 0 and args_node < len(args_doc.nodes) and args_doc.nodes[args_node].kind == 5:
        var eid_node = args_doc.object_get(args_node, "entity_id")
        if eid_node >= 0 and args_doc.nodes[eid_node].kind == 2:
            var eid = args_doc.integer(eid_node, -1)
            if eid >= 0:
                out.append(eid)
    if result_json.byte_length() > 0:
        var rb = List[UInt8](capacity=result_json.byte_length())
        for b in result_json.as_bytes():
            rb.append(b)
        var rdoc = parse_json(rb)
        if rdoc.valid and rdoc.root >= 0 and rdoc.nodes[rdoc.root].kind == 5:
            var reid_node = rdoc.object_get(rdoc.root, "entity_id")
            if reid_node >= 0 and rdoc.nodes[reid_node].kind == 2:
                var reid = rdoc.integer(reid_node, -1)
                if reid >= 0 and reid not in out:
                    out.append(reid)
            var seid_node = rdoc.object_get(rdoc.root, "spawned_entity_id")
            if seid_node >= 0 and rdoc.nodes[seid_node].kind == 2:
                var seid = rdoc.integer(seid_node, -1)
                if seid >= 0 and seid not in out:
                    out.append(seid)
            var arr_node = rdoc.object_get(rdoc.root, "entity_ids")
            if arr_node >= 0 and rdoc.nodes[arr_node].kind == 4:
                for i in range(rdoc.array_size(arr_node)):
                    var it = rdoc.at(arr_node, i)
                    if it >= 0 and rdoc.nodes[it].kind == 2:
                        var idv = rdoc.integer(it, -1)
                        if idv >= 0 and idv not in out:
                            out.append(idv)
    return out^


struct McpClientSession(Copyable, Movable):
    """Per-connection MCP state: who the client is, its HMAC auth context, bound Director
    session identity, and what the user has approved for it.
    Key 0 is the in-process / stdio client; socket clients get a unique connection id."""
    var client_key: Int
    var client_name: String
    var initialized: Bool
    var gate_mode: Int
    var once_allow_tools: List[String]
    var session_allow_tools: List[String]
    var trigger_event_cursor: Int
    """Each client reads `physics.trigger_events` from its own cursor, so one agent never eats another's."""
    var turn_allow: Bool
    """"Approve for turn": gated calls pass while the host keeps this set (cleared when the turn ends)."""
    var protocol_version: String
    var session_auth: McpSessionAuth
    """Per-client HMAC-SHA256 signer and monotonic anti-replay sequence state."""
    var hmac_auth_enabled: Bool
    var session_authenticated: Bool
    var director_session_id: String
    """Optional `DirectorGraph` session identity bound to this MCP connection."""
    var director_stage_id: Int
    var director_role: UInt8
    var client_scope: Int
    """Per-client RBAC scope preset (`MCP_SCOPE_READ_ONLY`, `MCP_SCOPE_ASSETS_ONLY`, `MCP_SCOPE_FULL_EDITOR`)."""

    def __init__(out self, client_key: Int, gate_mode: Int):
        self.client_key = client_key
        self.client_name = String("unknown-mcp-client")
        self.initialized = False
        self.gate_mode = gate_mode
        self.once_allow_tools = List[String]()
        self.session_allow_tools = List[String]()
        self.trigger_event_cursor = 0
        self.turn_allow = False
        self.protocol_version = String(MCP_PROTOCOL_VERSION)
        self.session_auth = McpSessionAuth(UInt64(max(1, client_key + 1)))
        self.hmac_auth_enabled = False
        self.session_authenticated = True
        self.director_session_id = String("")
        self.director_stage_id = -1
        self.director_role = 0
        self.client_scope = MCP_SCOPE_FULL_EDITOR



# ============================================================================
# 4b. Studio-Agnostic Approval Gate, Auth Token & Replay Fingerprinting Helpers
# ============================================================================

def mcp_sanitize_gate(mode: Int) -> Int:
    if mode == MCP_GATE_AUTO or mode == MCP_GATE_MUTATING or mode == MCP_GATE_ALL:
        return mode
    return MCP_GATE_MUTATING


def mcp_call_fingerprint(client_key: Int, tool_name: String, args_json: String) -> String:
    return String(client_key) + "\x1f" + tool_name + "\x1f" + _canonical_args_json(args_json)


def mcp_grant_token(tool_name: String, args_json: String, now: Float64) -> String:
    return String(Int(now)) + "\x1e" + tool_name + "\x1f" + _canonical_args_json(args_json)


def mcp_extract_auth_token(doc: JsonDocument) -> String:
    var p = doc.object_get(doc.root, "params")
    if p >= 0 and doc.nodes[p].kind == 5:
        var t0 = doc.text(doc.object_get(p, "auth_token"), "")
        if t0.byte_length() > 0:
            return t0
        var t1 = doc.text(doc.object_get(p, "authToken"), "")
        if t1.byte_length() > 0:
            return t1
    var r0 = doc.text(doc.object_get(doc.root, "auth_token"), "")
    if r0.byte_length() > 0:
        return r0
    return doc.text(doc.object_get(doc.root, "authToken"), "")


def mcp_consume_once_grant(
    mut once_allow_tools: List[String],
    tool_name: String,
    args_json: String,
    now: Float64,
) -> Bool:
    var want_args = _canonical_args_json(args_json)
    var i = len(once_allow_tools) - 1
    while i >= 0:
        var g = once_allow_tools[i]
        var sep_t = g.find("\x1e").or_else(-1)
        var sep_a = g.find("\x1f").or_else(-1)
        if sep_t < 0 or sep_a < sep_t:
            _ = once_allow_tools.pop(i)  # malformed
            i -= 1
            continue
        var issued: Float64
        try:
            issued = Float64(atol(String(g[byte=0:sep_t])))
        except:
            issued = Float64(0.0)
        if now - issued > MCP_ONCE_GRANT_TTL_SEC:
            _ = once_allow_tools.pop(i)
            i -= 1
            continue
        var g_tool = String(g[byte = sep_t + 1 : sep_a])
        var g_args = String(g[byte = sep_a + 1 : g.byte_length()])
        if g_tool == tool_name and (g_args.byte_length() == 0 or g_args == want_args):
            _ = once_allow_tools.pop(i)
            return True
        i -= 1
    return False


trait McpTransportHandler:
    """Studio-agnostic transport dispatch interface implemented by `McpServerV2` (or any MCP host)."""

    def mcp_default_authed(self) -> Bool: ...
    def mcp_set_client_peer_pid(mut self, key: Int, pid: Int): ...
    def mcp_get_session_authenticated(self) -> Bool: ...
    def mcp_set_session_authenticated(mut self, val: Bool): ...
    def mcp_select_client(mut self, key: Int): ...
    def mcp_forget_client(mut self, key: Int): ...
    def mcp_handle_raw_frame(
        mut self,
        payload: List[UInt8],
        studio_ptr: Int,
        assets_ptr: Int,
        pool_ptr: Int,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String: ...


# ============================================================================
# 5. Persistent Non-Blocking Unix Domain Socket Server (`FlintMcpUnixListener`)
# ============================================================================

def _build_sockaddr_un_for_os(path: String, is_macos: Bool) -> List[UInt8]:
    """Builds `sockaddr_un` with BSD/macOS `(sun_len, sun_family)` or Linux `(sun_family: u16)` layout."""
    var pb = path.as_bytes()
    var max_path = 103 if is_macos else 107
    var lim = min(max_path, len(pb))
    var total_len = 106 if is_macos else 110
    var addr = List[UInt8](length=total_len, fill=0)
    if is_macos:
        addr[0] = UInt8(2 + lim + 1)  # sun_len
        addr[1] = UInt8(1)            # sun_family = AF_UNIX
    else:
        addr[0] = UInt8(1)            # sun_family lo = AF_UNIX
        addr[1] = UInt8(0)            # sun_family hi
    for i in range(lim):
        addr[2 + i] = pb[i]
    return addr^


def _build_sockaddr_un(path: String) -> List[UInt8]:
    return _build_sockaddr_un_for_os(path, _MCP_IS_MACOS)


@no_inline
def _bind_unix(fd: Int32, addr: List[UInt8]) -> Int32:
    return external_call["bind", Int32](fd, addr.unsafe_ptr(), UInt32(len(addr)))


@no_inline
def _connect_unix(fd: Int32, addr: List[UInt8]) -> Int32:
    return external_call["connect", Int32](fd, addr.unsafe_ptr(), UInt32(len(addr)))


def _set_fd_nonblock_cloexec(fd: Int, set_nonblock: Bool = True):
    """Sets `FD_CLOEXEC` and optionally `O_NONBLOCK` via `fcntl` (required on macOS where
    `SOCK_NONBLOCK`/`SOCK_CLOEXEC`/`accept4` do not exist)."""
    var fd_fl = external_call["fcntl", Int32](Int32(fd), Int32(1), Int32(0))  # F_GETFD
    if fd_fl >= 0:
        _ = external_call["fcntl", Int32](Int32(fd), Int32(2), fd_fl | Int32(1))  # F_SETFD, FD_CLOEXEC
    if set_nonblock:
        var fl = external_call["fcntl", Int32](Int32(fd), Int32(3), Int32(0))  # F_GETFL
        if fl >= 0:
            _ = external_call["fcntl", Int32](Int32(fd), Int32(4), fl | _O_NONBLOCK)  # F_SETFL


def _unlink_socket(path: String):
    if path.byte_length() == 0:
        return
    var owned = path
    _ = external_call["unlink", Int32](owned.as_c_string_span())


def _unlink_own_socket(path: String, bound_ino: UInt64):
    """Unlinks `path` only while it is still the socket file this process bound (same inode)."""
    if path.byte_length() == 0 or bound_ino == 0:
        return
    var ls = _lstat_mode_uid(path)
    if not ls[0] or (ls[1] & _S_IFMT) != _S_IFSOCK:
        return
    if _lstat_ino(path) != bound_ino:
        return
    _unlink_socket(path)


def _unix_socket_is_live(path: String) -> Bool:
    """True when a listener accepts connections at `path` (connect() succeeds, or its backlog is full),
    so the socket file belongs to a running process and must not be unlinked."""
    var fd = Int(external_call["socket", Int32](_AF_UNIX, _SOCK_STREAM | _SOCK_NONBLOCK | _SOCK_CLOEXEC, Int32(0)))
    if fd < 0:
        return False
    comptime if _MCP_IS_MACOS:
        _set_fd_nonblock_cloexec(fd, True)
    var addr = _build_sockaddr_un(path)
    var rc = _connect_unix(Int32(fd), addr)
    var err = last_errno()
    close_fd(fd)
    return rc == 0 or err == _EAGAIN or err == _EINPROGRESS


def _peer_pid(cfd: Int) -> Int:
    """Peer PID of a connected `AF_UNIX` client (`SO_PEERCRED` on Linux, `LOCAL_PEERPID` on macOS), or -1."""
    comptime if _MCP_IS_MACOS:
        var pid = Array[Int32, 1](fill=Int32(-1))
        var optlen = Array[UInt32, 1](fill=UInt32(4))
        var rc = external_call["getsockopt", Int32](
            Int32(cfd), _SOL_LOCAL, _LOCAL_PEERPID, Pointer(to=pid[0]), Pointer(to=optlen[0])
        )
        if rc != 0:
            return -1
        return Int(pid[0])
    elif _MCP_IS_WINDOWS:
        return -1
    else:
        var ucred = Array[UInt32, 3](fill=0xFFFFFFFF)
        var optlen = Array[UInt32, 1](fill=12)
        var rc = external_call["getsockopt", Int32](
            Int32(cfd), _SOL_SOCKET, _SO_PEERCRED, Pointer(to=ucred[0]), Pointer(to=optlen[0])
        )
        if rc != 0 or optlen[0] != UInt32(12):
            return -1
        return Int(Int32(ucred[0]))


def pid_is_descendant_of(pid: Int, ancestor: Int) -> Bool:
    """True when `ancestor` is `pid` or one of its parents (walks `/proc/<pid>/stat` ppid links).
    Used to recognise the MCP bridge that Studio's own ACP agent spawned."""
    if pid <= 0 or ancestor <= 0:
        return False
    var cur = pid
    for _ in range(64):
        if cur == ancestor:
            return True
        if cur <= 1:
            return False
        var raw = read_bytes("/proc/" + String(cur) + "/stat")
        if len(raw) == 0:
            return False
        # Format: `pid (comm) state ppid ...`; comm may hold spaces/parens, so parse after the last ')'.
        var close_at = -1
        for i in range(len(raw)):
            if raw[i] == 41:
                close_at = i
        if close_at < 0:
            return False
        var i = close_at + 2  # skip ") "
        while i < len(raw) and raw[i] != 32:
            i += 1  # state
        i += 1
        var ppid = 0
        var got = False
        while i < len(raw) and raw[i] >= 48 and raw[i] <= 57:
            ppid = ppid * 10 + Int(raw[i] - 48)
            got = True
            i += 1
        if not got:
            return False
        cur = ppid
    return False


def _verify_peer_uid(cfd: Int, expected_uid_override: Int = -1) -> Bool:
    """Verifies peer UID on accepted `AF_UNIX` client (`SO_PEERCRED` on Linux, `LOCAL_PEERCRED` `struct xucred` on macOS)."""
    comptime if _MCP_IS_WINDOWS:
        return expected_uid_override < 0
    elif _MCP_IS_MACOS:
        # Darwin struct xucred: { u_int cr_version (0); uid_t cr_uid (4); short cr_ngroups (8); ... } (76 bytes)
        var xucred = List[UInt8](length=76, fill=0)
        var optlen = Array[UInt32, 1](fill=UInt32(76))
        var rc = external_call["getsockopt", Int32](
            Int32(cfd),
            _SOL_LOCAL,
            _LOCAL_PEERCRED,
            xucred.unsafe_ptr(),
            Pointer(to=optlen[0]),
        )
        if rc != 0 or optlen[0] < UInt32(8):
            return False
        var peer_uid = (
            UInt32(xucred[4])
            | (UInt32(xucred[5]) << 8)
            | (UInt32(xucred[6]) << 16)
            | (UInt32(xucred[7]) << 24)
        )
        var req_uid = UInt32(expected_uid_override) if expected_uid_override >= 0 else external_call["getuid", UInt32]()
        return peer_uid == req_uid
    else:
        var ucred = Array[UInt32, 3](fill=0xFFFFFFFF)
        var optlen = Array[UInt32, 1](fill=12)
        var rc = external_call["getsockopt", Int32](
            Int32(cfd),
            _SOL_SOCKET,
            _SO_PEERCRED,
            Pointer(to=ucred[0]),
            Pointer(to=optlen[0]),
        )
        if rc != 0 or optlen[0] != UInt32(12):
            return False
        var req_uid = UInt32(expected_uid_override) if expected_uid_override >= 0 else external_call["getuid", UInt32]()
        return ucred[1] == req_uid


struct FlintMcpUnixListener(Movable):
    """Hardened persistent non-blocking Unix Domain Socket MCP v2 listener:
    `0700` runtime dir + `0600` socket mode, `SO_PEERCRED` UID verification, per-client `4 MiB` rx caps,
    bad-header recovery, and `poll(POLLOUT)` EAGAIN-safe bounded sends."""
    var socket_path: String
    var listen_fd: Int
    var active: Bool
    var expected_peer_uid: Int
    var rejected_peers: Int
    var client_fds: List[Int]
    var client_rx_bufs: List[List[UInt8]]
    var client_authed: List[Bool]
    var client_conn_ids: List[Int]
    """Unique per-connection key for `McpServerV2.select_client` (fds are reused; these never are)."""
    var client_rx_off: List[Int]
    var client_rx_hint: List[Int]
    var client_tx_bufs: List[List[UInt8]]
    """Replies not yet accepted by the peer's socket; flushed without blocking every tick."""
    var client_tx_off: List[Int]
    var client_eof_at: List[Float64]
    """When the peer half-closed (0 = still open). It is dropped once its replies are delivered."""
    var next_conn_id: Int
    var _io_scratch: List[UInt8]
    var rr_cursor: Int
    """Client index the next budgeted dispatch pass starts at, so one busy client cannot starve the rest."""
    var bound_ino: UInt64
    """Inode of the socket file this listener bound. `close` unlinks `socket_path` only while it still
    names that inode, so a newer Studio that replaced the path never loses its socket."""

    def __init__(out self, socket_path: String = ""):
        self.socket_path = String()
        self.listen_fd = -1
        self.active = False
        self.expected_peer_uid = -1
        self.rejected_peers = 0
        self.client_fds = List[Int]()
        self.client_rx_bufs = List[List[UInt8]]()
        self.client_authed = List[Bool]()
        self.client_conn_ids = List[Int]()
        self.client_rx_off = List[Int]()
        self.client_rx_hint = List[Int]()
        self.client_tx_bufs = List[List[UInt8]]()
        self.client_tx_off = List[Int]()
        self.client_eof_at = List[Float64]()
        self.next_conn_id = 1
        self._io_scratch = List[UInt8](length=8192, fill=0)
        self.rr_cursor = 0
        self.bound_ino = 0
        var effective_path = socket_path if socket_path.byte_length() > 0 else default_mcp_socket_path()
        _ = self.start(effective_path)

    def __deinit__(deinit self):
        for i in range(len(self.client_fds)):
            close_fd(self.client_fds[i])
        if self.listen_fd >= 0:
            close_fd(self.listen_fd)
        if self.active:
            _unlink_own_socket(self.socket_path, self.bound_ino)

    def start(mut self, socket_path: String = "") -> Bool:
        self.close()
        var target_sock = socket_path if socket_path.byte_length() > 0 else default_mcp_socket_path()
        if target_sock.byte_length() == 0 or target_sock.byte_length() > _SOCKADDR_UN_MAX_PATH or _has_forbidden_path_bytes(target_sock):
            return False

        var pdir = parent_directory(target_sock)
        if pdir.byte_length() > 0 and pdir != ".":
            _ = make_dirs(pdir)
            if pdir.startswith("/tmp/flint-mcp-"):
                var uid = external_call["getuid", UInt32]()
                if not _ensure_private_dir_0700(pdir, uid):
                    return False

        # Never unlink or bind over a symlink or a non-socket file (a stale path is only ever a socket).
        var existing = _lstat_mode_uid(target_sock)
        if existing[0] and (existing[1] & _S_IFMT) != _S_IFSOCK:
            return False

        # Another live Studio answers on this path (connect probe): never unlink its socket. Listen on a
        # per-pid path beside it instead. Only a socket nobody answers on is stale and gets unlinked.
        if existing[0] and _unix_socket_is_live(target_sock):
            var pid_sock = (pdir + "/" if pdir.byte_length() > 0 else String("")) + "mcp-" + String(Int(external_call["getpid", Int32]())) + ".sock"
            if pid_sock.byte_length() > _SOCKADDR_UN_MAX_PATH:
                return False
            var existing_pid = _lstat_mode_uid(pid_sock)
            if existing_pid[0] and ((existing_pid[1] & _S_IFMT) != _S_IFSOCK or _unix_socket_is_live(pid_sock)):
                return False
            target_sock = pid_sock

        self.socket_path = target_sock
        self.bound_ino = 0
        if _lstat_mode_uid(target_sock)[0]:
            _unlink_socket(target_sock)  # stale: it exists, is a socket, and no server answered the probe
        var fd = Int(external_call["socket", Int32](_AF_UNIX, _SOCK_STREAM | _SOCK_NONBLOCK | _SOCK_CLOEXEC, Int32(0)))
        if fd < 0:
            return False
        comptime if _MCP_IS_MACOS:
            _set_fd_nonblock_cloexec(fd, True)

        var addr = _build_sockaddr_un(target_sock)
        var old_umask = external_call["umask", UInt32](UInt32(0o077))
        var brc = _bind_unix(Int32(fd), addr)
        _ = external_call["umask", UInt32](old_umask)
        if brc != 0:
            close_fd(fd)
            return False

        var owned_sock = target_sock
        if external_call["chmod", Int32](owned_sock.as_c_string_span(), UInt32(0o600)) != 0:
            close_fd(fd)
            _unlink_socket(target_sock)
            return False

        if external_call["listen", Int32](Int32(fd), Int32(16)) != 0:
            close_fd(fd)
            _unlink_socket(target_sock)
            return False

        self.listen_fd = fd
        self.bound_ino = _lstat_ino(target_sock)
        self.active = True
        return True

    def close(mut self):
        for i in range(len(self.client_fds)):
            close_fd(self.client_fds[i])
        self.client_fds.clear()
        self.client_rx_bufs.clear()
        self.client_authed.clear()
        self.client_conn_ids.clear()
        self.client_rx_off.clear()
        self.client_rx_hint.clear()
        self.client_tx_bufs.clear()
        self.client_tx_off.clear()
        self.client_eof_at.clear()
        if self.listen_fd >= 0:
            close_fd(self.listen_fd)
            self.listen_fd = -1
        if self.active:
            _unlink_own_socket(self.socket_path, self.bound_ino)
        self.active = False
        self.bound_ino = 0

    def client_count(self) -> Int:
        return len(self.client_fds)

    def _drop_client(mut self, idx: Int):
        close_fd(self.client_fds[idx])
        _ = self.client_fds.pop(idx)
        _ = self.client_rx_bufs.pop(idx)
        _ = self.client_authed.pop(idx)
        _ = self.client_conn_ids.pop(idx)
        _ = self.client_rx_off.pop(idx)
        _ = self.client_rx_hint.pop(idx)
        _ = self.client_tx_bufs.pop(idx)
        _ = self.client_tx_off.pop(idx)
        _ = self.client_eof_at.pop(idx)

    def tx_backlog(self, idx: Int) -> Int:
        """Reply bytes queued for client `idx` that its socket has not taken yet."""
        return len(self.client_tx_bufs[idx]) - self.client_tx_off[idx]

    def _flush_tx(mut self, idx: Int) -> Bool:
        """Non-blocking flush of client `idx`'s reply queue. False = the peer is gone."""
        if self.tx_backlog(idx) <= 0:
            return True
        var ok = send_some_nonblocking(self.client_fds[idx], self.client_tx_bufs[idx], self.client_tx_off[idx], True)
        if self.client_tx_off[idx] >= len(self.client_tx_bufs[idx]):
            self.client_tx_bufs[idx].clear()
            self.client_tx_off[idx] = 0
        elif self.client_tx_off[idx] >= 1024 * 1024:
            _compact_rx(self.client_tx_bufs[idx], self.client_tx_off[idx])
            self.client_tx_off[idx] = 0
        return ok

    def _queue_tx(mut self, idx: Int, data: List[UInt8]) -> Bool:
        """Queues one encoded reply and pushes what the socket takes now. False = drop the client."""
        for b in data:
            self.client_tx_bufs[idx].append(b)
        if self.tx_backlog(idx) > MCP_CLIENT_TX_HARD_CAP:
            return False
        return self._flush_tx(idx)

    def _poll_internal[M: McpTransportHandler](
        mut self,
        mut mcp: M,
        studio_ptr: Int,
        assets_ptr: Int,
        pool_ptr: Int,
        has_renderer: Bool,
        ren_ptr: Int,
        max_frames: Int = 0,
        max_budget_sec: Float64 = 0.0,
    ) -> Int:
        if not self.active or self.listen_fd < 0:
            return 0
        var t_start = get_time() if max_budget_sec > 0.0 else Float64(0.0)

        # Accept up to 8 pending non-blocking connections per tick & verify `SO_PEERCRED`!
        for _ in range(8):
            if len(self.client_fds) >= 32:
                break
            var cfd: Int
            comptime if _MCP_IS_MACOS:
                cfd = Int(external_call["accept", Int32](Int32(self.listen_fd), Int(0), Int(0)))
                if cfd >= 0:
                    _set_fd_nonblock_cloexec(cfd, True)
            else:
                cfd = Int(
                    external_call["accept4", Int32](
                        Int32(self.listen_fd), Int(0), Int(0), _SOCK_CLOEXEC | _SOCK_NONBLOCK
                    )
                )
            if cfd < 0:
                break
            if not _verify_peer_uid(cfd, self.expected_peer_uid):
                close_fd(cfd)
                self.rejected_peers += 1
                continue
            self.client_fds.append(cfd)
            self.client_rx_bufs.append(List[UInt8]())
            self.client_authed.append(mcp.mcp_default_authed())
            self.client_conn_ids.append(self.next_conn_id)
            self.client_rx_off.append(0)
            self.client_rx_hint.append(0)
            self.client_tx_bufs.append(List[UInt8]())
            self.client_tx_off.append(0)
            self.client_eof_at.append(0.0)
            mcp.mcp_set_client_peer_pid(self.next_conn_id, _peer_pid(cfd))
            self.next_conn_id += 1

        # Socket frames swap their own auth flag in; the in-process / stdio client's flag is put back after.
        var key0_auth = mcp.mcp_get_session_authenticated()

        # Phase 1: drain readable bytes from every client (non-blocking) and note closed/broken peers.
        var n_clients = len(self.client_fds)
        var closed = List[Bool](length=n_clients, fill=False)
        var drop = List[Bool](length=n_clients, fill=False)
        var now_t = get_time()
        for ci in range(n_clients):
            var cfd = self.client_fds[ci]
            # Replies first: a peer that reads slowly gets them without the UI thread ever waiting.
            if not self._flush_tx(ci):
                drop[ci] = True
                continue
            if self.client_eof_at[ci] > 0.0:
                closed[ci] = True
                continue
            # Backpressure: no new input while replies pile up or a full message is still buffered.
            if self.tx_backlog(ci) > MCP_CLIENT_TX_SOFT_CAP:
                continue
            while len(self.client_rx_bufs[ci]) - self.client_rx_off[ci] <= MAX_MCP_MESSAGE_BYTES:
                var ask = min(8192, (MAX_MCP_MESSAGE_BYTES + 1) - (len(self.client_rx_bufs[ci]) - self.client_rx_off[ci]))
                var n = Int(external_call["read", Int64](Int32(cfd), self._io_scratch.unsafe_ptr(), Int64(ask)))
                if n > 0:
                    for k in range(n):
                        self.client_rx_bufs[ci].append(self._io_scratch[k])
                elif n == 0:
                    closed[ci] = True
                    self.client_eof_at[ci] = now_t
                    break
                else:
                    var err = last_errno()
                    if err == _EINTR:
                        continue
                    if err == _EAGAIN:
                        break
                    drop[ci] = True
                    break

        # Phase 2: dispatch round-robin, one frame per client per pass, starting where the last
        # budgeted tick stopped. Clients are only removed after the loop so indices stay stable.
        var processed = 0
        var budget_hit = False
        var resume_at = 0
        if n_clients > 0:
            var start = self.rr_cursor % n_clients
            var progress = True
            while progress and not budget_hit:
                progress = False
                for k in range(n_clients):
                    var ci = (start + k) % n_clients
                    if drop[ci]:
                        continue
                    if max_frames > 0 and processed >= max_frames:
                        budget_hit = True
                    elif max_budget_sec > 0.0 and processed > 0 and (get_time() - t_start) >= max_budget_sec:
                        budget_hit = True
                    if budget_hit:
                        resume_at = ci
                        break
                    if self.tx_backlog(ci) > MCP_CLIENT_TX_SOFT_CAP:
                        continue
                    var frame = parse_mcp_frame_at(self.client_rx_bufs[ci], self.client_rx_off[ci], self.client_rx_hint[ci])
                    if frame.protocol_error:
                        var err_resp = _jsonrpc_err("null", frame.error_code, frame.error_message)
                        var err_b = encode_mcp_frame(err_resp, use_content_length=frame.used_content_length)
                        var queued = self._queue_tx(ci, err_b)
                        if frame.recoverable and queued:
                            progress = True
                            continue
                        drop[ci] = True
                        continue
                    if not frame.has_frame:
                        continue
                    progress = True
                    mcp.mcp_select_client(self.client_conn_ids[ci])
                    mcp.mcp_set_session_authenticated(self.client_authed[ci])
                    var resp = mcp.mcp_handle_raw_frame(
                        frame.payload, studio_ptr, assets_ptr, pool_ptr, has_renderer, ren_ptr
                    )
                    self.client_authed[ci] = mcp.mcp_get_session_authenticated()
                    mcp.mcp_select_client(0)
                    processed += 1
                    if resp.byte_length() > 0:
                        var out_b = encode_mcp_frame(resp, use_content_length=frame.used_content_length)
                        if not self._queue_tx(ci, out_b):
                            drop[ci] = True

        # One compaction per client per tick (not one buffer copy per frame).
        for ci in range(n_clients):
            if self.client_rx_off[ci] > 0:
                self.client_rx_hint[ci] = max(0, self.client_rx_hint[ci] - self.client_rx_off[ci])
                _compact_rx(self.client_rx_bufs[ci], self.client_rx_off[ci])
                self.client_rx_off[ci] = 0

        # A closed (half-closed) peer is dropped once its buffered requests are done and its replies
        # delivered, or after `MCP_CLIENT_EOF_LINGER_SEC` if it never reads them.
        for ci in range(n_clients):
            if closed[ci] and not budget_hit and not drop[ci]:
                var delivered = self._flush_tx(ci) and self.tx_backlog(ci) <= 0
                if delivered or (get_time() - self.client_eof_at[ci]) > MCP_CLIENT_EOF_LINGER_SEC:
                    drop[ci] = True
        var i = n_clients - 1
        while i >= 0:
            if drop[i]:
                mcp.mcp_forget_client(self.client_conn_ids[i])
                self._drop_client(i)
                if resume_at > i:
                    resume_at -= 1
            i -= 1
        self.rr_cursor = resume_at if budget_hit else 0
        mcp.mcp_set_session_authenticated(key0_auth)

        return processed

    def poll_once[M: McpTransportHandler, S: Movable, A: Movable, P: Movable](
        mut self,
        mut mcp: M,
        mut studio: S,
        mut assets: A,
        mut pool: P,
    ) -> Int:
        return self._poll_internal(
            mcp,
            Int(Pointer(to=studio)),
            Int(Pointer(to=assets)),
            Int(Pointer(to=pool)),
            False,
            0,
            0,
            0.0,
        )

    def poll_once_with_renderer[M: McpTransportHandler, S: Movable, A: Movable, P: Movable, R: Movable](
        mut self,
        mut mcp: M,
        mut studio: S,
        mut assets: A,
        mut pool: P,
        mut ren: R,
        max_frames: Int = 4,
        max_budget_sec: Float64 = 0.012,
    ) -> Int:
        return self._poll_internal(
            mcp,
            Int(Pointer(to=studio)),
            Int(Pointer(to=assets)),
            Int(Pointer(to=pool)),
            True,
            Int(Pointer(to=ren)),
            max_frames,
            max_budget_sec,
        )


struct McpUnixSessionClient(Movable):
    """Persistent Unix Domain Socket client for multi-turn JSON-RPC 2.0 MCP sessions."""
    var fd: Int
    var rx_buf: List[UInt8]
    var use_content_length: Bool

    def __init__(out self, use_content_length: Bool = True):
        self.fd = -1
        self.rx_buf = List[UInt8]()
        self.use_content_length = use_content_length

    def __deinit__(deinit self):
        if self.fd >= 0:
            close_fd(self.fd)

    def connect(mut self, socket_path: String) -> Bool:
        if self.fd >= 0:
            close_fd(self.fd)
            self.fd = -1
        self.rx_buf.clear()
        var fd = Int(external_call["socket", Int32](_AF_UNIX, _SOCK_STREAM | _SOCK_CLOEXEC, Int32(0)))
        if fd < 0:
            return False
        comptime if _MCP_IS_MACOS:
            _set_fd_nonblock_cloexec(fd, False)
        var addr = _build_sockaddr_un(socket_path)
        var rc = _connect_unix(Int32(fd), addr)
        if rc != 0:
            close_fd(fd)
            return False
        self.fd = fd
        return True

    def send_raw_bytes(mut self, raw: List[UInt8], timeout_ms: Int = 2000) -> Bool:
        if self.fd < 0 or len(raw) == 0:
            return False
        return send_span_bounded(self.fd, Span(raw), timeout_ms=timeout_ms, is_socket=True)

    def send_raw_request(mut self, req_json: String, timeout_ms: Int = 2000) -> Bool:
        if self.fd < 0:
            return False
        var frame = encode_mcp_frame(req_json, use_content_length=self.use_content_length)
        return send_span_bounded(self.fd, Span(frame), timeout_ms=timeout_ms, is_socket=True)

    def try_recv_response(mut self) -> Tuple[Bool, String]:
        if self.fd < 0:
            return (False, String())
        var scratch = List[UInt8](length=16384, fill=0)
        while len(self.rx_buf) <= MAX_MCP_MESSAGE_BYTES:
            var n = Int(
                external_call["recv", Int64](Int32(self.fd), scratch.unsafe_ptr(), Int64(16384), _MSG_DONTWAIT)
            )
            if n < 0:
                if last_errno() == _EINTR:
                    continue
                break
            if n == 0:
                break
            for i in range(n):
                self.rx_buf.append(scratch[i])
        var parsed = parse_next_mcp_frame(self.rx_buf)
        if parsed.protocol_error or not parsed.has_frame:
            return (False, String())
        return (True, String(unsafe_from_utf8=parsed.payload))

    def recv_response_blocking(mut self, timeout_ms: Int = 2000) -> Tuple[Bool, String]:
        """Polls `self.fd` up to `timeout_ms` until a complete response frame arrives."""
        if self.fd < 0:
            return (False, String())
        var deadline = get_time() + Float64(max(1, timeout_ms)) / 1000.0
        var pfd = List[UInt8](length=8, fill=0)
        while True:
            var got = self.try_recv_response()
            if got[0]:
                return (True, got[1])
            var rem_ms = Int((deadline - get_time()) * 1000.0 + 0.999)
            if rem_ms <= 0:
                break
            _write_pollfd_bytes(pfd, Int32(self.fd), Int16(0x0001))  # POLLIN
            var prc = external_call["poll", Int32](pfd.unsafe_ptr(), UInt64(1), Int32(min(rem_ms, 25)))
            if prc < 0 and last_errno() != _EINTR:
                break
            if prc > 0:
                var rev = _read_pollfd_revents(pfd)
                if (rev & _POLLERR_MASK) != 0 and (rev & Int16(0x0001)) == 0:
                    return self.try_recv_response()
        return self.try_recv_response()

    def close(mut self):
        if self.fd >= 0:
            close_fd(self.fd)
            self.fd = -1


def _write_two_pollfds(mut pfds: List[UInt8], fd0: Int32, ev0: Int16, fd1: Int32, ev1: Int16):
    var u0 = UInt32(fd0)
    pfds[0] = UInt8(u0 & 0xFF)
    pfds[1] = UInt8((u0 >> 8) & 0xFF)
    pfds[2] = UInt8((u0 >> 16) & 0xFF)
    pfds[3] = UInt8((u0 >> 24) & 0xFF)
    var e0 = UInt16(ev0)
    pfds[4] = UInt8(e0 & 0xFF)
    pfds[5] = UInt8((e0 >> 8) & 0xFF)
    pfds[6] = 0
    pfds[7] = 0

    var u1 = UInt32(fd1)
    pfds[8] = UInt8(u1 & 0xFF)
    pfds[9] = UInt8((u1 >> 8) & 0xFF)
    pfds[10] = UInt8((u1 >> 16) & 0xFF)
    pfds[11] = UInt8((u1 >> 24) & 0xFF)
    var e1 = UInt16(ev1)
    pfds[12] = UInt8(e1 & 0xFF)
    pfds[13] = UInt8((e1 >> 8) & 0xFF)
    pfds[14] = 0
    pfds[15] = 0


def _set_pollfd_at(mut pfds: List[UInt8], idx: Int, fd: Int32, events: Int16):
    var o = idx * 8
    var u = UInt32(fd)
    pfds[o] = UInt8(u & 0xFF)
    pfds[o + 1] = UInt8((u >> 8) & 0xFF)
    pfds[o + 2] = UInt8((u >> 16) & 0xFF)
    pfds[o + 3] = UInt8((u >> 24) & 0xFF)
    var e = UInt16(events)
    pfds[o + 4] = UInt8(e & 0xFF)
    pfds[o + 5] = UInt8((e >> 8) & 0xFF)
    pfds[o + 6] = 0
    pfds[o + 7] = 0


def _revents_at(pfds: List[UInt8], idx: Int) -> Int16:
    var o = idx * 8
    return Int16(UInt16(pfds[o + 6]) | (UInt16(pfds[o + 7]) << 8))


comptime MCP_BRIDGE_QUEUE_CAP: Int = 8 * 1024 * 1024
"""Per direction: the bridge stops reading a side while this much is waiting for the other side."""


def _read_mcp_connect_hmac_secret() -> String:
    """Reads an ephemeral HMAC-SHA256 secret from an inherited pipe/memfd (`FLINT_MCP_HMAC_SECRET_FD`)
    or fallback env var (`FLINT_MCP_HMAC_SECRET`) so `run_mcp_connect_stdio` can sign outbound frames."""
    var fd_str = env_value("FLINT_MCP_HMAC_SECRET_FD")
    if fd_str.byte_length() > 0:
        try:
            var fd = Int(fd_str)
            if fd > 2:
                var buf = List[UInt8](length=256, fill=0)
                var n = Int(external_call["read", Int64](Int32(fd), buf.unsafe_ptr(), Int64(len(buf))))
                close_fd(fd)
                if n > 0:
                    var out = List[UInt8](capacity=n)
                    for i in range(n):
                        if buf[i] != 10 and buf[i] != 13:
                            out.append(buf[i])
                    if len(out) > 0:
                        return String(unsafe_from_utf8=out)
        except:
            pass
    return env_value("FLINT_MCP_HMAC_SECRET")


def run_mcp_connect_stdio(sock_path: String) -> Int:
    """Pure-Mojo `stdio <-> AF_UNIX` MCP proxy (`flint-studio --mcp-connect <sock>`).

    Connects stdin/stdout directly to a live Studio `FlintMcpUnixListener` socket so
    in-Studio ACP agents can invoke live Studio MCP v2 tools with zero Python wrappers,
    automatic `SO_PEERCRED` UID authentication, and optional HMAC-SHA256 envelope signing
    via `FLINT_MCP_HMAC_SECRET_FD` / `FLINT_MCP_HMAC_SECRET`.
    """
    var target = sock_path if sock_path.byte_length() > 0 else default_mcp_socket_path()
    if target.byte_length() == 0 or target.byte_length() > _SOCKADDR_UN_MAX_PATH or _has_forbidden_path_bytes(target):
        return 1

    var hmac_secret = _read_mcp_connect_hmac_secret()
    var hmac_active = hmac_secret.byte_length() > 0
    var hmac_sec_bytes = List[UInt8]()
    if hmac_active:
        var sb = hmac_secret.as_bytes()
        var all_hex = (len(sb) == 64)
        if all_hex:
            for hi in range(len(sb)):
                var ch = sb[hi]
                if not ((ch >= 48 and ch <= 57) or (ch >= 97 and ch <= 102) or (ch >= 65 and ch <= 70)):
                    all_hex = False
                    break
        if all_hex:
            for hi in range(0, 64, 2):
                var c0 = sb[hi]
                var c1 = sb[hi + 1]
                var n0 = Int(c0 - 48) if (c0 >= 48 and c0 <= 57) else (Int(c0 - 87) if c0 >= 97 else Int(c0 - 55))
                var n1 = Int(c1 - 48) if (c1 >= 48 and c1 <= 57) else (Int(c1 - 87) if c1 >= 97 else Int(c1 - 55))
                hmac_sec_bytes.append(UInt8((n0 << 4) | n1))
        else:
            for bi in range(len(sb)):
                hmac_sec_bytes.append(sb[bi])
    var hmac_auth = McpSessionAuth(hmac_sec_bytes^, True) if hmac_active else McpSessionAuth(UInt64(1))
    var stdin_line_accum = List[UInt8]()

    var sock_fd = Int(external_call["socket", Int32](_AF_UNIX, _SOCK_STREAM | _SOCK_CLOEXEC, Int32(0)))
    if sock_fd < 0:
        return 1
    comptime if _MCP_IS_MACOS:
        _set_fd_nonblock_cloexec(sock_fd, False)
    var addr = _build_sockaddr_un(target)
    if _connect_unix(Int32(sock_fd), addr) != 0:
        close_fd(sock_fd)
        return 1
    # F_GETFL = 3, F_SETFL = 4, OS-correct _O_NONBLOCK (0x0004 macOS, 0o4000 Linux).
    var fl = external_call["fcntl", Int32](Int32(sock_fd), Int32(3), Int32(0))
    if fl >= 0:
        _ = external_call["fcntl", Int32](Int32(sock_fd), Int32(4), fl | _O_NONBLOCK)

    comptime _POLLIN: Int16 = 0x0001
    comptime _PIPE_BUF: Int = 4096
    var pfds = List[UInt8](length=24, fill=0)
    var scratch = List[UInt8](length=65536, fill=0)
    var up = List[UInt8]()  # stdin -> socket
    var up_off = 0
    var down = List[UInt8]()  # socket -> stdout
    var down_off = 0
    var stdin_eof = False
    var sock_eof = False
    var shut_wr = False
    var rc_out = 0

    while True:
        var up_n = len(up) - up_off
        var down_n = len(down) - down_off
        if stdin_eof and up_n == 0 and not shut_wr and not sock_eof:
            _ = external_call["shutdown", Int32](Int32(sock_fd), Int32(1))  # SHUT_WR
            shut_wr = True
        if sock_eof and down_n == 0:
            break
        var want_in = not stdin_eof and up_n < MCP_BRIDGE_QUEUE_CAP
        _set_pollfd_at(pfds, 0, Int32(0) if want_in else Int32(-1), _POLLIN)
        var sock_ev = Int16(0)
        if not sock_eof and down_n < MCP_BRIDGE_QUEUE_CAP:
            sock_ev = sock_ev | _POLLIN
        if up_n > 0 and not sock_eof:
            sock_ev = sock_ev | _POLLOUT
        _set_pollfd_at(pfds, 1, Int32(sock_fd) if sock_ev != 0 else Int32(-1), sock_ev)
        _set_pollfd_at(pfds, 2, Int32(1) if down_n > 0 else Int32(-1), _POLLOUT)
        var prc = external_call["poll", Int32](pfds.unsafe_ptr(), UInt64(3), Int32(250))
        if prc < 0:
            if last_errno() == _EINTR:
                continue
            rc_out = 1
            break
        if prc == 0:
            continue
        var rev0 = _revents_at(pfds, 0)
        var rev1 = _revents_at(pfds, 1)
        var rev2 = _revents_at(pfds, 2)

        if want_in and (rev0 & (_POLLIN | _POLLERR_MASK)) != 0:
            var n0 = Int(external_call["read", Int64](Int32(0), scratch.unsafe_ptr(), Int64(len(scratch))))
            if n0 > 0:
                if hmac_active:
                    for i in range(n0):
                        var b = scratch[i]
                        if b == 10:
                            if len(stdin_line_accum) > 0:
                                var raw_line = String(unsafe_from_utf8=stdin_line_accum)
                                stdin_line_accum.clear()
                                var signed = sign_mcp_envelope(hmac_auth, raw_line) + "\n"
                                for sb in signed.as_bytes():
                                    up.append(sb)
                        elif b != 13:
                            stdin_line_accum.append(b)
                else:
                    for i in range(n0):
                        up.append(scratch[i])
            elif n0 == 0:
                if hmac_active and len(stdin_line_accum) > 0:
                    var raw_line = String(unsafe_from_utf8=stdin_line_accum)
                    stdin_line_accum.clear()
                    var signed = sign_mcp_envelope(hmac_auth, raw_line) + "\n"
                    for sb in signed.as_bytes():
                        up.append(sb)
                stdin_eof = True
            elif last_errno() != _EINTR and last_errno() != _EAGAIN:
                stdin_eof = True

        if (rev1 & _POLLIN) != 0 or ((rev1 & _POLLERR_MASK) != 0 and (sock_ev & _POLLIN) != 0):
            var n1 = Int(external_call["read", Int64](Int32(sock_fd), scratch.unsafe_ptr(), Int64(len(scratch))))
            if n1 > 0:
                for i in range(n1):
                    down.append(scratch[i])
            elif n1 == 0:
                sock_eof = True
            elif last_errno() != _EINTR and last_errno() != _EAGAIN:
                sock_eof = True
                rc_out = 1

        if (rev1 & (_POLLOUT | _POLLERR_MASK)) != 0 and len(up) - up_off > 0:
            if not send_some_nonblocking(sock_fd, up, up_off, True):
                sock_eof = True
                rc_out = 1
            if up_off >= len(up):
                up.clear()
                up_off = 0
            elif up_off >= 1024 * 1024:
                _compact_rx(up, up_off)
                up_off = 0

        if (rev2 & (_POLLOUT | _POLLERR_MASK)) != 0 and len(down) - down_off > 0:
            # POLLOUT on a pipe guarantees PIPE_BUF bytes of room: one write of at most that never blocks.
            var chunk = min(_PIPE_BUF, len(down) - down_off)
            var nw = Int(
                external_call["write", Int64](Int32(1), down.unsafe_ptr().unsafe_offset(down_off), Int64(chunk))
            )
            if nw > 0:
                down_off += nw
                if down_off >= len(down):
                    down.clear()
                    down_off = 0
                elif down_off >= 1024 * 1024:
                    _compact_rx(down, down_off)
                    down_off = 0
            elif nw < 0 and last_errno() != _EINTR and last_errno() != _EAGAIN:
                rc_out = 1  # stdout is gone: nobody can read Studio's replies any more
                break

    close_fd(sock_fd)
    return rc_out


# ============================================================================
# 6. MCP Streamable HTTP (`POST /mcp` + SSE), Pagination & Per-Client RBAC
# ============================================================================


def mcp_scope_name(scope: Int) -> String:
    if scope == MCP_SCOPE_READ_ONLY:
        return "READ_ONLY"
    if scope == MCP_SCOPE_ASSETS_ONLY:
        return "ASSETS_ONLY"
    return "FULL_EDITOR"


def mcp_scope_from_name(name: String) -> Int:
    """Parses an RBAC scope name, failing closed to `MCP_SCOPE_READ_ONLY` on unknown/typo strings."""
    if name == "FULL_EDITOR" or name == "full_editor":
        return MCP_SCOPE_FULL_EDITOR
    if name == "ASSETS_ONLY" or name == "assets_only":
        return MCP_SCOPE_ASSETS_ONLY
    return MCP_SCOPE_READ_ONLY


def mcp_scope_allows_tool(scope: Int, tool_name: String) -> Bool:
    """Enforces per-client RBAC scope presets (`READ_ONLY`, `ASSETS_ONLY`, `FULL_EDITOR`)."""
    if scope == MCP_SCOPE_FULL_EDITOR:
        return True
    if scope == MCP_SCOPE_READ_ONLY:
        return not mcp_tool_is_mutating(tool_name)
    if scope == MCP_SCOPE_ASSETS_ONLY:
        if not mcp_tool_is_mutating(tool_name):
            return True
        return (
            tool_name.startswith("asset.")
            or tool_name.startswith("assets.")
            or tool_name.startswith("creative.")
            or tool_name.startswith("material.")
            or tool_name.startswith("cook.")
        )
    return False


def mcp_scope_allows_tool_call(scope: Int, tool_name: String, has_output_path: Bool = False) -> Bool:
    """Enforces per-client RBAC scope presets including blocking disk writes under `MCP_SCOPE_READ_ONLY`
    for capture tools (`render.capture_viewport`, `render.capture_multiview`, `render.capture_turntable_gif`,
    `director.scrub_and_capture`) when `output_path` is set."""
    if scope == MCP_SCOPE_READ_ONLY and has_output_path and (
        tool_name == "render.capture_viewport"
        or tool_name == "render.capture_multiview"
        or tool_name == "render.capture_turntable_gif"
        or tool_name == "director.scrub_and_capture"
    ):
        return False
    return mcp_scope_allows_tool(scope, tool_name)


@fieldwise_init
struct McpHttpRequest(Copyable, Movable):
    """Parsed MCP Streamable HTTP (`POST /mcp`) request frame."""
    var valid: Bool
    var method: String
    var path: String
    var content_type: String
    var accept: String
    var session_id: String
    var authorization: String
    var body: String

    def __init__(out self):
        self.valid = False
        self.method = String()
        self.path = String()
        self.content_type = String()
        self.accept = String()
        self.session_id = String()
        self.authorization = String()
        self.body = String()

    def wants_sse(self) -> Bool:
        return self.accept.find("text/event-stream").or_else(-1) >= 0


def _ascii_lower_str(s: String) -> String:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        var c = b[i]
        if c >= 65 and c <= 90:
            out.append(c + 32)
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


def _has_crlf_or_nul(s: String) -> Bool:
    for b in s.as_bytes():
        if b == 13 or b == 10 or b == 0:
            return True
    return False


def _parse_strict_nonneg_decimal(s: String, max_val: Int) -> Tuple[Bool, Int]:
    var b = s.as_bytes()
    if len(b) == 0:
        return (False, -1)
    var val = 0
    for i in range(len(b)):
        var ch = b[i]
        if ch < 48 or ch > 57:
            return (False, -1)
        var d = Int(ch - 48)
        if val > (max_val - d) // 10:
            return (False, -1)
        val = val * 10 + d
    return (True, val)


def parse_mcp_http_request(raw: List[UInt8]) -> McpHttpRequest:
    """Parses an HTTP/1.1 MCP Streamable HTTP request (`POST /mcp` + JSON-RPC body),
    strictly rejecting HTTP smuggling (negative/duplicate `Content-Length`, any `Transfer-Encoding`),
    non-`/mcp` paths, invalid HTTP versions, and CRLF injection in headers/session IDs."""
    var req = McpHttpRequest()
    var n = len(raw)
    if n < 16 or n > MAX_MCP_MESSAGE_BYTES + MAX_MCP_HEADER_BYTES:
        return req^
    # Locate "\r\n\r\n" header terminator
    var hdr_end = -1
    var hdr_lim = min(n - 3, MAX_MCP_HEADER_BYTES)
    for i in range(hdr_lim):
        if raw[i] == 13 and raw[i + 1] == 10 and raw[i + 2] == 13 and raw[i + 3] == 10:
            hdr_end = i
            break
    if hdr_end <= 0:
        return req^

    var hdr_bytes = List[UInt8](capacity=hdr_end)
    for i in range(hdr_end):
        if raw[i] == 0:
            return req^
        hdr_bytes.append(raw[i])
    var hdr_str = String(unsafe_from_utf8=hdr_bytes)
    var lines = hdr_str.split("\r\n")
    if len(lines) == 0:
        return req^
    var first_line = String(lines[0])
    if _has_crlf_or_nul(first_line):
        return req^
    var req_line = first_line.split(" ")
    if len(req_line) != 3:
        return req^
    req.method = String(req_line[0])
    req.path = String(req_line[1])
    var http_ver = String(req_line[2])
    if http_ver != "HTTP/1.1" and http_ver != "HTTP/1.0":
        return req^
    if req.method != "POST" and req.method != "GET" and req.method != "DELETE":
        return req^
    if req.path != "/mcp" and not req.path.startswith("/mcp?"):
        return req^

    var saw_content_len = False
    var content_len = -1
    for li in range(1, len(lines)):
        var line = String(lines[li])
        if _has_crlf_or_nul(line):
            return req^
        var colon = line.find(":").or_else(-1)
        if colon <= 0:
            return req^
        var k_raw = String(line[byte=0:colon])
        if k_raw != String(k_raw.strip()):
            return req^  # RFC 7230 §3.2.4: no whitespace allowed between header field-name and ':'
        var k = _ascii_lower_str(k_raw)
        var v = String(line[byte=colon + 1 :].strip())
        if k == "transfer-encoding":
            return req^  # Reject all Transfer-Encoding headers to prevent TE/CL smuggling
        elif k == "content-length":
            if saw_content_len:
                return req^  # Reject duplicate Content-Length smuggling
            saw_content_len = True
            var parsed_cl = _parse_strict_nonneg_decimal(v, MAX_MCP_MESSAGE_BYTES)
            if not parsed_cl[0]:
                return req^
            content_len = parsed_cl[1]
        elif k == "content-type":
            req.content_type = v
        elif k == "accept":
            req.accept = v
        elif k == "mcp-session-id":
            if _has_crlf_or_nul(v):
                return req^
            req.session_id = v
        elif k == "authorization":
            req.authorization = v

    var body_start = hdr_end + 4
    var avail = n - body_start
    if saw_content_len:
        if content_len < 0 or content_len > avail or content_len > MAX_MCP_MESSAGE_BYTES:
            return req^
        avail = content_len
    elif avail > MAX_MCP_MESSAGE_BYTES:
        return req^
    var body_bytes = List[UInt8](capacity=avail)
    for i in range(avail):
        body_bytes.append(raw[body_start + i])
    req.body = String(unsafe_from_utf8=body_bytes)
    req.valid = True
    return req^


def format_mcp_http_json_response(
    status_code: Int,
    body_json: String,
    session_id: String = "",
) -> String:
    """Formats an HTTP/1.1 JSON-RPC response for MCP Streamable HTTP (`POST /mcp`),
    rejecting CRLF injection in `session_id`."""
    var reason = "OK"
    if status_code == 202:
        reason = "Accepted"
    elif status_code == 400:
        reason = "Bad Request"
    elif status_code == 401:
        reason = "Unauthorized"
    elif status_code == 403:
        reason = "Forbidden"
    elif status_code == 404:
        reason = "Not Found"
    var out = "HTTP/1.1 " + String(status_code) + " " + reason + "\r\n"
    out += "Content-Type: application/json\r\n"
    if session_id.byte_length() > 0 and not _has_crlf_or_nul(session_id):
        out += "Mcp-Session-Id: " + session_id + "\r\n"
    out += "Content-Length: " + String(body_json.byte_length()) + "\r\n"
    out += "Connection: close\r\n\r\n"
    out += body_json
    return out^


def format_mcp_sse_event(
    event_type: String,
    data_json: String,
    event_id: String = "",
) -> String:
    """Formats a single Server-Sent Event (`text/event-stream`) frame for MCP Streamable HTTP,
    rejecting CRLF in `event_id`/`event_type` and splitting multi-line `data_json` safely."""
    var out = String()
    if event_id.byte_length() > 0 and not _has_crlf_or_nul(event_id):
        out += "id: " + event_id + "\n"
    if event_type.byte_length() > 0 and not _has_crlf_or_nul(event_type):
        out += "event: " + event_type + "\n"
    var db = data_json.as_bytes()
    var n = len(db)
    var line_start = 0
    var i = 0
    while i < n:
        if db[i] == 13 or db[i] == 10:
            out += "data: " + String(data_json[byte=line_start:i]) + "\n"
            if db[i] == 13 and i + 1 < n and db[i + 1] == 10:
                i += 2
            else:
                i += 1
            line_start = i
        else:
            i += 1
    out += "data: " + String(data_json[byte=line_start:n]) + "\n\n"
    return out^


def format_mcp_http_sse_response(
    events: List[String],
    session_id: String = "",
) -> String:
    """Formats an HTTP/1.1 `text/event-stream` response carrying one or more MCP SSE frames,
    rejecting CRLF injection in `session_id`."""
    var body = String()
    for i in range(len(events)):
        body += events[i]
    var out = String("HTTP/1.1 200 OK\r\n")
    out += "Content-Type: text/event-stream\r\n"
    out += "Cache-Control: no-cache\r\n"
    if session_id.byte_length() > 0 and not _has_crlf_or_nul(session_id):
        out += "Mcp-Session-Id: " + session_id + "\r\n"
    out += "Content-Length: " + String(body.byte_length()) + "\r\n"
    out += "Connection: close\r\n\r\n"
    out += body
    return out^


def mcp_paginate_tools_list_json(
    full_tools_json: String,
    cursor: String = "",
    page_size: Int = 20,
) -> String:
    """Applies MCP cursor pagination (`cursor` / `nextCursor`) over a `{"tools":[...]}` catalog JSON."""
    var b = full_tools_json.as_bytes()
    var n = len(b)
    # Locate start of the tools array '['
    var arr_start = -1
    var key_pos = full_tools_json.find('"tools"').or_else(-1)
    if key_pos >= 0:
        var p = key_pos + 7
        while p < n and b[p] != 91:  # '['
            p += 1
        if p < n:
            arr_start = p + 1
    if arr_start < 0:
        return full_tools_json

    # Extract each top-level tool object `{...}` inside `"tools":[...]`
    var items = List[String]()
    var i = arr_start
    while i < n:
        while i < n and (b[i] == 32 or b[i] == 9 or b[i] == 10 or b[i] == 13 or b[i] == 44):
            i += 1
        if i >= n or b[i] == 93:  # ']'
            break
        if b[i] != 123:  # '{'
            break
        var obj_start = i
        var depth = 0
        var in_str = False
        while i < n:
            var ch = b[i]
            if in_str:
                if ch == 92 and i + 1 < n:
                    i += 2
                    continue
                if ch == 34:
                    in_str = False
            else:
                if ch == 34:
                    in_str = True
                elif ch == 123:
                    depth += 1
                elif ch == 125:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
            i += 1
        items.append(String(full_tools_json[byte=obj_start:i]))

    var total = len(items)
    var start_idx = 0
    if cursor.byte_length() > 0:
        try:
            start_idx = max(0, Int(cursor))
        except:
            start_idx = 0
    var psize = max(1, page_size)
    var end_idx = min(total, start_idx + psize)

    var out = String('{"tools":[')
    for k in range(start_idx, end_idx):
        if k > start_idx:
            out += ","
        out += items[k]
    out += "]"
    if end_idx < total:
        out += ',"nextCursor":"' + String(end_idx) + '"'
    out += "}"
    return out^
