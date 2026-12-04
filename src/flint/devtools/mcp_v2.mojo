"""Flint v5 AI-Native Model Context Protocol v2 (`McpServerV2`, JSON-RPC 2.0, `mcp_v2.mojo`).

Spec-compliant Model Context Protocol (`2024-11-05` and `2025-06-18`, negotiated in `initialize`) JSON-RPC 2.0 server supporting:
  - **`stdio` Transport**: Both LSP/MCP `Content-Length: <N>\\r\\n\\r\\n` framing and newline-delimited JSON-RPC 2.0.
  - **Persistent Non-Blocking Unix Domain Sockets (`FlintMcpUnixListener`)**: Dynamic per-client stream buffers
    with multi-request session persistence and **zero** fixed `mmap` address collisions!
  - **Core Protocol**: `initialize`, `ping`, `notifications/initialized`, `tools/list`, and `tools/call`.
  - **All 38 Engine / Studio / Asset / Physics / Render / Creative 3D Art AI Tools**:
    - ECS & Scene: `ecs.query_entities`, `ecs.spawn_entity`, `ecs.patch_components`, `ecs.despawn_entity`,
      `entity.set_transform`, `scene.set_entity_enabled`, `scene.save`, `scene.load`, `scene.set_mood`, `scene.batch_apply`
    - Render & Materials: `render.capture_viewport`, `render.inspect_gpu_frame`, `render.configure_npr_cel`,
      `render.trigger_post_fx`, `render.set_atmosphere`, `material.assign`, `material.create_procedural`,
      `light.spawn`, `camera.set_view`
    - Assets & Procedural: `assets.list_and_cook`, `asset.import`, `asset.list`, `prefab.spawn`,
      `procedural.generate_asset`, `procedural.create_mesh`
    - Physics, Nav, Anim & Audio: `physics.step_deterministic`, `physics.raycast_query`,
      `physics.trigger_events`, `nav.bake`, `nav.query_path`, `anim.set_state`, `audio.play`
    - Studio, Code & Packaging: `studio.pie_control`, `studio.undo_redo`, `code.build_hot_reload`,
      `code.build_status`, `code.diagnostics`, `project.package`
"""
from std.ffi import external_call
from std.math import abs, cos, isfinite, max, min, sin
from std.sys.info import CompilationTarget
from flint.anim.flanim_ecs import load_flanim_bytes
from flint.anim.flrig import load_flrig_bytes
from flint.anim.plugin import AnimAssetCache, AnimatorComponent, SkeletonComponent
from flint.assets.asset_ref import AssetRef, normalize_asset_rel_path
from flint.assets.checkpoint import pack_checkpoint_lz4
from flint.assets.cooker_v2 import DEFAULT_COOK_CACHE_DIR, CookWorkspaceReport, cook_workspace
from flint.assets.flmat import FlmatAsset, load_flmat_bytes
from flint.assets.flpk_v3 import ASSET_KIND_AUDIO, ASSET_KIND_MESH, ASSET_KIND_RAW, ASSET_KIND_TEXTURE
from flint.assets.glb_native import parse_native_glb
from flint.assets.glb_writer import encode_native_glb
from flint.assets.model import NativeMesh
from flint.assets.image import decode_png, write_png
from flint.assets.jpeg import decode_image_auto
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote, json_text
from flint.assets.server import AssetServer
from flint.audio.qoa import decode_qoa
from flint.audio.server import AudioServer, BUS_SFX
from flint.core.build_info import build_stamp
from flint.core.detmath import det_asin, det_atan2, det_cos, det_sin
from std.collections import Dict
from flint.devtools.safe_fs import (
    SAFE_FS_MISSING,
    SAFE_FS_NOT_REGULAR,
    SAFE_FS_OK,
    SAFE_FS_TOO_LARGE,
    ConfinedPath,
    read_agent_file,
    resolve_confined_path,
    write_confined_durable_bytes,
)
from flint.devtools.job_runner import JOB_KIND_COOK, JOB_KIND_TASK, JOB_SUCCEEDED, JobRunner
from flint.devtools.problems import (
    DIAG_ERROR,
    DIAG_INFO,
    DIAG_SRC_BUILD,
    DIAG_WARNING,
    Diagnostic,
    ProblemFilter,
    ProblemStore,
    severity_label,
    source_label,
)
from flint.core.jobs import JobPool, default_worker_count
from flint.core.math import Quat, Vec3
from flint.core.memory import W_CPU_LIVE, W_VRAM_LIVE, mem_total
from flint.core.serial import BlobWriter
from flint.ecs.world import Entity
from flint.nav.plugin import NavPluginStateResource
from flint.platform.audio import decode_wav
from flint.platform.os import (
    close_fd,
    env_now,
    env_value,
    file_size,
    get_time,
    is_directory,
    is_symlink,
    last_errno,
    list_directory,
    make_dirs,
    parent_directory,
    read_bytes,
    write_bytes,
)
from flint.physics.world import TRIGGER_ENTER, TRIGGER_EXIT, TRIGGER_STAY
from flint.procedural.shapes import (
    box as proc_box,
    capsule as proc_capsule,
    cone as proc_cone,
    cylinder as proc_cylinder,
    disc as proc_disc,
    grid as proc_grid,
    icosahedron as proc_icosahedron,
    sphere as proc_sphere,
    torus as proc_torus,
    torus_knot as proc_torus_knot,
)
from flint.procedural.textures import (
    TexCanvas,
    bake_pbr_maps,
    mat_clay,
    mat_clearcoat,
    mat_emissive,
    mat_glass,
    mat_iridescent,
    mat_pbr,
    mat_subsurface,
    mat_toon,
)
from flint.render.aaa_npr_vfx import AaaImpactFrameParams, AaaShockwaveRing
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.flip import flip_error_map, flip_mean
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import (
    EnvironmentComponent,
    MaterialOverrideComponent,
    MeshRendererComponent,
    PointLightComponent,
    SpotLightComponent,
)
from flint.render.render_world import ScalableRenderer
from flint.render.simd_canvas import Camera3D, SimdCanvas, pack_argb
from flint.render.stage_material import STAGE_MAT_CEL, STAGE_MAT_GLASS, STAGE_MAT_PBR, StageMaterial
from flint.scene.scene import Prefab, PrefabInstanceComponent, load_flprefab_bytes
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, PrevGlobalTransform
from flint.studio.studio_app import (
    COLLIDER_BOX,
    COLLIDER_CAPSULE,
    COLLIDER_NONE,
    COLLIDER_SPHERE,
    COLLIDER_STATIC_MESH,
    PIE_PAUSED,
    PIE_PLAYING,
    PIE_STOPPED,
    SHADING_NPR_CEL,
    SHADING_PBR,
    SHADING_STYLIZED_VFX,
    TX_BATCH_EDIT,
    TX_PATCH_ENTITY,
    TX_SPAWN_ENTITY,
    EditorTransaction,
    FlintStudioState,
    StudioArtEnvState,
    StudioCachedProcMaterial,
    StudioEntityMetaComponent,
    StudioStyleComponent,
    _copy_proc_mat_dict,
    _resolve_flint_launcher_path,
    bake_procedural_to_glb,
    generate_procedural_forge_model,
)

comptime MCP_PROTOCOL_VERSION = "2024-11-05"
comptime MAX_MCP_MESSAGE_BYTES: Int = 4 * 1024 * 1024  # 4 MiB per-client / per-frame cap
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

comptime _AF_UNIX: Int32 = 1
comptime _SOCK_STREAM: Int32 = 1
comptime _SOCK_NONBLOCK: Int32 = 2048
comptime _SOCK_CLOEXEC: Int32 = 524288
comptime _SOL_SOCKET: Int32 = 1
comptime _SO_PEERCRED: Int32 = 17
comptime _MSG_NOSIGNAL: Int32 = 0x4000
comptime _EINTR: Int32 = 4
comptime _EAGAIN: Int32 = 11
comptime _POLLOUT: Int16 = 0x0004
comptime _POLLERR_MASK: Int16 = 0x0008 | 0x0010 | 0x0020

comptime _STAT_MODE_OFF: Int = 24 if CompilationTarget.is_x86() else 16
comptime _STAT_UID_OFF: Int = 28 if CompilationTarget.is_x86() else 24
comptime _S_IFMT: UInt32 = 0o170000
comptime _S_IFDIR: UInt32 = 0o040000
comptime _S_IFLNK: UInt32 = 0o120000
comptime _S_IFSOCK: UInt32 = 0o140000
comptime _STAT_INO_OFF: Int = 8
"""`st_ino` offset in `struct stat` (x86_64 and aarch64 both: `st_dev` then `st_ino`)."""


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
    var mode = (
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
                or val.find("/") >= 0
                or val.find("..") >= 0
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
    return abs_path.find("/.") >= 0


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
    if dir_path.find("..") >= 0:
        return False
    var pdir = parent_directory(dir_path)
    if pdir.byte_length() > 0 and pdir != "/" and pdir != ".":
        var pls = _lstat_mode_uid(pdir)
        if not pls[0]:
            return False
    var owned = dir_path
    var old_umask = external_call["umask", UInt32](UInt32(0o077))
    var mrc = external_call["mkdirat", Int32](Int32(-100), owned.as_c_string_span(), UInt32(0o700))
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
        if xdg_dir.byte_length() + 9 < 107 and _ensure_private_dir_0700(xdg_dir, uid):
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


comptime _MSG_DONTWAIT: Int32 = 0x40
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
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=addr)
    var sp = Span[UInt8, ImmutAnyOrigin](ptr=ptr, length=length)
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


def _mcp_tool_result(payload_json: String, is_error: Bool = False, structured: Bool = True) -> String:
    """A `tools/call` result. `structured` (negotiated version >= 2025-06-18) adds `structuredContent`."""
    var out = '{"content":[{"type":"text","text":' + json_quote(payload_json) + "}]"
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


def _collider_from_string(s: String) -> Int:
    if s == "none":
        return COLLIDER_NONE
    if s == "sphere":
        return COLLIDER_SPHERE
    if s == "capsule":
        return COLLIDER_CAPSULE
    if s == "mesh" or s == "bvh8":
        return COLLIDER_STATIC_MESH
    return COLLIDER_BOX


def _collider_to_string(k: Int) -> String:
    if k == COLLIDER_NONE:
        return "none"
    if k == COLLIDER_SPHERE:
        return "sphere"
    if k == COLLIDER_CAPSULE:
        return "capsule"
    if k == COLLIDER_STATIC_MESH:
        return "bvh8"
    return "box"


def _shading_mode_to_string(mode: Int) -> String:
    if mode == SHADING_NPR_CEL:
        return "npr_cel"
    if mode == SHADING_STYLIZED_VFX:
        return "stylized_vfx"
    return "pbr"


def _shading_mode_from_string(s: String) -> Tuple[Bool, Int]:
    if s == "pbr":
        return (True, SHADING_PBR)
    if s == "npr_cel" or s == "cel":
        return (True, SHADING_NPR_CEL)
    if s == "stylized_vfx" or s == "vfx":
        return (True, SHADING_STYLIZED_VFX)
    return (False, SHADING_PBR)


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
    return (True, res.used_content_length, res.payload^)


# ============================================================================
# 2. Tool Schema Catalog (`tools/list` — All 38 Tools)
# ============================================================================

def _mcp_tools_list_json(structured: Bool = False) -> String:
    """The static tool catalog; `structured` (>= 2025-06-18) declares an object `outputSchema` per tool,
    matching the `structuredContent` object every tool result then carries."""
    var out = (
        '{"tools":['
        + '{"name":"ecs.query_entities","description":"Queries live Studio/ECS entities with optional name or collider filters (visible_only: entities that are both Visible and Enabled).","inputSchema":{"type":"object","properties":{"name_contains":{"type":"string"},"collider":{"type":"string"},"visible_only":{"type":"boolean"}}}},'
        + '{"name":"ecs.spawn_entity","description":"Spawns an entity recorded on the reversible Studio Undo/Redo stack.","inputSchema":{"type":"object","properties":{"name":{"type":"string"},"position":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"},"collider":{"type":"string"},"mass":{"type":"number"},"base_color":{"type":"array"},"roughness":{"type":"number"},"metallic":{"type":"number"}}}},'
        + '{"name":"ecs.patch_components","description":"Patches entity TRS, material, visibility, or physics properties via reversible EditorTransaction (target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"name":{"type":"string"},"position":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"},"base_color":{"type":"array"},"roughness":{"type":"number"},"metallic":{"type":"number"},"mass":{"type":"number"},"visible":{"type":"boolean"},"coalesce_key":{"type":"integer"}}}},'
        + '{"name":"ecs.despawn_entity","description":"Despawns an entity reversibly (restorable via studio.undo_redo; target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"}}}},'
        + '{"name":"render.capture_viewport","description":"Captures a viewport PNG screenshot inside workspace_root and optionally computes perceptual FLIP error against reference_path.","inputSchema":{"type":"object","required":["output_path"],"properties":{"output_path":{"type":"string"},"reference_path":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"}}}},'
        + '{"name":"render.inspect_gpu_frame","description":"Returns GPU render-graph pass timings, VRAM aliasing savings, residency streaming stats, and memory watermarks.","inputSchema":{"type":"object","properties":{}}},'
        + '{"name":"assets.list_and_cook","description":"Lists mounted .flpk v3 archives & live AssetServer arenas, and optionally runs incremental parallel cook_workspace inside workspace_root.","inputSchema":{"type":"object","properties":{"source_dir":{"type":"string"},"output_flpk":{"type":"string"},"cache_dir":{"type":"string"},"force_recook":{"type":"boolean"}}}},'
        + '{"name":"procedural.generate_asset","description":"Generates a Procedural Forge asset (material_orb, catmull_torus, colonnade, reference_grid, foliage_sample, oak, bollard) and bakes .glb inside workspace_root.","inputSchema":{"type":"object","required":["preset"],"properties":{"preset":{"type":"string"},"output_glb_path":{"type":"string"},"seed":{"type":"integer"},"spawn_in_scene":{"type":"boolean"},"position":{"type":"array"}}}},'
        + '{"name":"physics.step_deterministic","description":"Advances deterministic IEEE-754 rigid-body physics for N fixed ticks (optional sandboxed output_path checkpoint).","inputSchema":{"type":"object","properties":{"ticks":{"type":"integer"},"dt":{"type":"number"},"output_path":{"type":"string"}}}},'
        + '{"name":"physics.raycast_query","description":"Casts a 3D analytical ray against scene colliders (Sphere, OBB Box, Capsule, Bvh8MeshCollider). Give origin+direction, or screen_u/screen_v (0..1 across the Studio scene viewport, as in a viewport capture) to cast from the editor camera through that point.","inputSchema":{"type":"object","properties":{"origin":{"type":"array"},"direction":{"type":"array"},"screen_u":{"type":"number"},"screen_v":{"type":"number"},"max_distance":{"type":"number"}}}},'
        + '{"name":"studio.pie_control","description":"Controls 1-Click Play-In-Editor (play, pause, step, stop) backed by LZ4 checkpoint restoration.","inputSchema":{"type":"object","required":["action"],"properties":{"action":{"type":"string"},"ticks":{"type":"integer"}}}},'
        + '{"name":"studio.undo_redo","description":"Executes algebraic undo or redo transactions on FlintStudioState.","inputSchema":{"type":"object","required":["action"],"properties":{"action":{"type":"string"},"steps":{"type":"integer"}}}},'
        + '{"name":"render.configure_npr_cel","description":"Configures PBR / NPR Cel / Stylized VFX shading, outlines, rim/SSS/hair-halo, UV-scroll erosion, stepped anime Hz, and volume-preserving smear stretch on an entity with reversible Undo/Redo recording (target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"shading_mode":{"type":"string"},"cel_shadow_tint":{"type":"array"},"cel_outline_width_px":{"type":"number"},"cel_outline_color":{"type":"array"},"cel_rim_color":{"type":"array"},"cel_hair_halo":{"type":"number"},"vfx_erosion":{"type":"number"},"vfx_scroll_speed":{"type":"number"},"vfx_core_color":{"type":"array"},"vfx_edge_color":{"type":"array"},"anim_step_hz":{"type":"number"},"smear_stretch":{"type":"number"},"coalesce_key":{"type":"integer"}}}},'
        + '{"name":"render.trigger_post_fx","description":"Sets or clears Manga Impact Frame blend/invert, chromatic-dispersion shockwave ring, and limited-animation SteppedAnimClock hitstop freeze on Studio.","inputSchema":{"type":"object","properties":{"impact_blend":{"type":"number"},"impact_invert":{"type":"boolean"},"shockwave_active":{"type":"boolean"},"shockwave_radius":{"type":"number"},"hitstop_sec":{"type":"number"},"clear":{"type":"boolean"}}}},'
        + '{"name":"scene.save","description":"Saves the live Studio scene (.flscn or .flscnb) inside workspace_root.","inputSchema":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}},'
        + '{"name":"scene.load","description":"Loads a Studio scene (.flscn or .flscnb) from inside workspace_root.","inputSchema":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}},'
        + '{"name":"scene.set_entity_enabled","description":"Sets the Enabled flag of an entity (Inspector Enabled: gameplay, colliders and drawing; independent of Visible) with reversible Undo/Redo recording (target via editor_id or entity_id).","inputSchema":{"type":"object","required":["enabled"],"properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"enabled":{"type":"boolean"},"coalesce_key":{"type":"integer"}}}},'
        + '{"name":"entity.set_transform","description":"Updates entity position, rotation ([x,y,z,w]), and/or scale with reversible Undo/Redo recording (target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"position":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"},"coalesce_key":{"type":"integer"}}}},'
        + '{"name":"asset.import","description":"Validates and imports an asset (.glb, .png, .jpg, .wav, .qoa, .flmat, .flprefab, .flrig, .flanim) into the project workspace.","inputSchema":{"type":"object","properties":{"source_path":{"type":"string"},"src_path":{"type":"string"},"path":{"type":"string"},"dest_path":{"type":"string"},"rel_path":{"type":"string"},"target_path":{"type":"string"}}}},'
        + '{"name":"asset.list","description":"Lists project-relative assets inside workspace_root (default dir: assets).","inputSchema":{"type":"object","properties":{"dir":{"type":"string"}}}},'
        + '{"name":"material.assign","description":"Parses and assigns a .flmat material asset onto an entity with Undo/Redo support (target via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"material_path":{"type":"string"},"path":{"type":"string"},"asset_path":{"type":"string"}}}},'
        + '{"name":"prefab.spawn","description":"Instantiates a .flprefab asset into the live Studio scene with Undo/Redo support.","inputSchema":{"type":"object","properties":{"prefab_path":{"type":"string"},"path":{"type":"string"},"asset_path":{"type":"string"},"position":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"}}}},'
        + '{"name":"physics.trigger_events","description":"Reads PIE trigger enter/stay/exit events emitted since the last query (requires active PIE).","inputSchema":{"type":"object","properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"}}}},'
        + '{"name":"anim.set_state","description":"Sets animation state/clip on a live entity during active PIE (attaching AnimatorComponent if missing; target via editor_id or entity_id).","inputSchema":{"type":"object","required":["state"],"properties":{"entity_id":{"type":"integer"},"editor_id":{"type":"integer"},"state":{"type":"string"},"playing":{"type":"boolean"},"loop":{"type":"boolean"},"speed":{"type":"number"}}}},'
        + '{"name":"audio.play","description":"Plays a workspace-sandboxed .wav or .qoa sound via AudioServer during active PIE.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"volume":{"type":"number"},"pitch":{"type":"number"},"looping":{"type":"boolean"},"position":{"type":"array"}}}},'
        + '{"name":"nav.query_path","description":"Queries a deterministic NavMesh A* path between start and goal during active PIE (auto-baking NavMesh if needed).","inputSchema":{"type":"object","required":["start","goal"],"properties":{"start":{"type":"array"},"goal":{"type":"array"},"search_radius":{"type":"number"}}}},'
        + '{"name":"project.package","description":"Packages the open Flint project into a self-contained distribution bundle inside workspace_root via tools/flint.sh package.","inputSchema":{"type":"object","properties":{"output_dir":{"type":"string"},"profile":{"type":"string"},"loose_assets":{"type":"boolean"},"target":{"type":"string"}}}},'
        + '{"name":"code.build_hot_reload","description":"Compiles project gameplay Mojo code into a shared library inside workspace_root, parses compiler diagnostics, and hot-reloads it via HotReloadHost without resetting World state.","inputSchema":{"type":"object","properties":{"entry_path":{"type":"string"},"output_so":{"type":"string"},"reload_only":{"type":"boolean"},"opt_level":{"type":"string"},"compiler":{"type":"string"},"async":{"type":"boolean"}}}},'
        + '{"name":"code.build_status","description":"Polls an async code.build_hot_reload (socket clients build async by default). Returns pending:true until the build finishes, then the build result and hot-reload outcome.","inputSchema":{"type":"object","required":["build_id"],"properties":{"build_id":{"type":"integer"}}}},'
        + '{"name":"code.diagnostics","description":"Returns merged Mojo LSP, build, test, and agent diagnostics currently tracked by Studio.","inputSchema":{"type":"object","properties":{"file":{"type":"string"},"severity":{"type":"string"},"max_items":{"type":"integer"}}}},'
        + '{"name":"nav.bake","description":"Rebuilds the deterministic scene NavMesh from live static colliders and returns baked polygon count.","inputSchema":{"type":"object","properties":{}}},'
        + '{"name":"scene.set_mood","description":"Applies one of 6 curated creative 3D mood presets (golden_hour, overcast_studio, neon_rain, moonlit_fog, stylized_meadow, void_gallery) to sky, IBL, volumetrics, and grading.","inputSchema":{"type":"object","properties":{"mood":{"type":"string"},"preset":{"type":"string"},"name":{"type":"string"}}}},'
        + '{"name":"render.set_atmosphere","description":"Updates sun direction/intensity, fog density, exposure, IBL/ambient intensity, bloom intensity, turbidity, cloud coverage, star intensity, and weather wetness.","inputSchema":{"type":"object","properties":{"sun_azimuth":{"type":"number"},"sun_azimuth_deg":{"type":"number"},"azimuth":{"type":"number"},"sun_elevation":{"type":"number"},"sun_elevation_deg":{"type":"number"},"elevation":{"type":"number"},"sun_intensity":{"type":"number"},"intensity":{"type":"number"},"sun_color":{"type":"array"},"fog_density":{"type":"number"},"density":{"type":"number"},"fog":{"type":"number"},"fog_height_falloff":{"type":"number"},"fog_albedo":{"type":"array"},"exposure":{"type":"number"},"ibl_intensity":{"type":"number"},"ambient_intensity":{"type":"number"},"bloom_intensity":{"type":"number"},"turbidity":{"type":"number"},"cloud_coverage":{"type":"number"},"star_intensity":{"type":"number"},"aerial_perspective":{"type":"boolean"},"rain_intensity":{"type":"number"},"wetness":{"type":"number"}}}},'
        + '{"name":"procedural.create_mesh","description":"Generates a parametric procedural mesh (box, sphere, icosahedron, cylinder, cone, torus, torus_knot, capsule, disc, grid) via flint.procedural.shapes and optionally spawns it into the scene with reversible Undo/Redo.","inputSchema":{"type":"object","properties":{"shape":{"type":"string"},"primitive":{"type":"string"},"preset":{"type":"string"},"kind":{"type":"string"},"type":{"type":"string"},"name":{"type":"string"},"entity_name":{"type":"string"},"position":{"type":"array"},"pos":{"type":"array"},"rotation":{"type":"array"},"scale":{"type":"array"},"size":{"type":"array"},"extents":{"type":"array"},"radius":{"type":"number"},"minor_radius":{"type":"number"},"height":{"type":"number"},"segments":{"type":"integer"},"bevel":{"type":"number"},"smooth":{"type":"boolean"},"material":{"type":"string"},"material_name":{"type":"string"},"base_color":{"type":"array"},"color":{"type":"array"},"roughness":{"type":"number"},"metallic":{"type":"number"},"spawn_in_scene":{"type":"boolean"}}}},'
        + '{"name":"material.create_procedural","description":"Authors a procedural TexCanvas PBR material or expressive shader material (weathered_stone, wood_grain, wood, brushed_metal, marble, brick, checker, fbm, ridged, voronoi, worley, simplex, gradient, foliage, pbr, emissive, glass, frosted_glass, toon, subsurface, iridescent, clearcoat, clay) and optionally assigns it to an entity (via editor_id or entity_id).","inputSchema":{"type":"object","properties":{"name":{"type":"string"},"id":{"type":"string"},"material_name":{"type":"string"},"preset":{"type":"string"},"pattern":{"type":"string"},"kind":{"type":"string"},"type":{"type":"string"},"color":{"type":"array"},"base_color":{"type":"array"},"secondary_color":{"type":"array"},"roughness":{"type":"number"},"metallic":{"type":"number"},"opacity":{"type":"number"},"emissive":{"type":"array"},"emissive_intensity":{"type":"number"},"intensity":{"type":"number"},"ior":{"type":"number"},"thickness":{"type":"number"},"clearcoat":{"type":"number"},"subsurface":{"type":"number"},"tex_size":{"type":"integer"},"seed":{"type":"integer"},"entity_id":{"type":"integer"},"editor_id":{"type":"integer"}}}},'
        + '{"name":"light.spawn","description":"Spawns a point, spot, or directional/sun light into the Studio scene with reversible Undo/Redo.","inputSchema":{"type":"object","properties":{"kind":{"type":"string"},"type":{"type":"string"},"light_type":{"type":"string"},"name":{"type":"string"},"position":{"type":"array"},"pos":{"type":"array"},"target":{"type":"array"},"direction":{"type":"array"},"color":{"type":"array"},"intensity":{"type":"number"},"radius":{"type":"number"},"range":{"type":"number"},"inner_deg":{"type":"number"},"outer_deg":{"type":"number"},"cone_angle":{"type":"number"}}}},'
        + '{"name":"camera.set_view","description":"Positions the Studio viewport camera (eye, target, optional fov_deg) with reversible Undo/Redo.","inputSchema":{"type":"object","properties":{"eye":{"type":"array"},"position":{"type":"array"},"pos":{"type":"array"},"target":{"type":"array"},"look_at":{"type":"array"},"center":{"type":"array"},"fov_deg":{"type":"number"},"fov":{"type":"number"}}}},'
        + '{"name":"scene.batch_apply","description":"Atomically executes a batch of allowlisted pure in-memory reversible MCP scene/ECS/art mutation operations inside a single EditorTransaction and single approval gate, rolling back all changes if any operation fails.","inputSchema":{"type":"object","properties":{"ops":{"type":"array"},"operations":{"type":"array"},"actions":{"type":"array"},"commands":{"type":"array"},"steps":{"type":"array"},"label":{"type":"string"}}}}'
        + "]}"
    )
    if structured:
        return out.replace('"inputSchema":', '"outputSchema":{"type":"object"},"inputSchema":')
    return out^


# ============================================================================
# 3. Deterministic Software Viewport Preview Fallback (for Headless CPU Capture)
# ============================================================================

@always_inline
def _clamp_color_u8(v: Float32) -> Int:
    if not isfinite(v) or v <= Float32(0.0):
        return 0
    if v >= Float32(1.0):
        return 255
    return max(0, min(255, Int(v * Float32(255.0))))


def _render_studio_software_preview(studio: FlintStudioState, width: Int, height: Int) -> SimdCanvas:
    var w = max(64, min(2048, width))
    var h = max(64, min(2048, height))
    var canvas = SimdCanvas(w, h)
    canvas.clear_gradient_simd(0x111B2B, 0x24364F)

    var cam = Camera3D(
        screen_w=w,
        screen_h=h,
        eye=studio.cam_pos,
        target=studio.cam_pos + studio.cam_fwd * Float32(10.0),
        fov_deg=studio.fov_y_deg,
    )

    # Ground reference grid
    for g in range(-8, 9):
        var gf = Float32(g) * Float32(1.5)
        var col = UInt32(0xFF394E6A) if g == 0 else UInt32(0xFF28384E)
        canvas.draw_line_3d(cam, Vec3(gf, studio.ground_plane_y, -12.0), Vec3(gf, studio.ground_plane_y, 12.0), col, 1)
        canvas.draw_line_3d(cam, Vec3(-12.0, studio.ground_plane_y, gf), Vec3(12.0, studio.ground_plane_y, gf), col, 1)

    # Render oriented 3D bounding boxes for all live visible entities
    var corners = [
        Vec3(-1, -1, -1), Vec3(1, -1, -1), Vec3(1, 1, -1), Vec3(-1, 1, -1),
        Vec3(-1, -1, 1), Vec3(1, -1, 1), Vec3(1, 1, 1), Vec3(-1, 1, 1),
    ]
    var tris = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5), (0, 4, 7), (0, 7, 3),
    ]
    for i in range(len(studio.entities)):
        ref ent = studio.entities[i]
        if not ent.alive or not ent.visible:
            continue
        var he = Vec3(
            max(Float32(0.15), ent.collider_half_extents.x * ent.scale.x),
            max(Float32(0.15), ent.collider_half_extents.y * ent.scale.y),
            max(Float32(0.15), ent.collider_half_extents.z * ent.scale.z),
        )
        var wc = List[Vec3](capacity=8)
        for ci in range(8):
            var lc = Vec3(corners[ci].x * he.x, corners[ci].y * he.y, corners[ci].z * he.z)
            wc.append(ent.translation + ent.rotation.rotate(lc))
        var col = pack_argb(
            _clamp_color_u8(ent.base_color.x),
            _clamp_color_u8(ent.base_color.y),
            _clamp_color_u8(ent.base_color.z),
        )
        for ti in range(12):
            var t = tris[ti]
            canvas.draw_tri_3d_lit(cam, wc[t[0]], wc[t[1]], wc[t[2]], col)

    # Draw 3D gizmo axes on selected entity
    if studio.selected_entity_id >= 0 and studio.selected_entity_id < len(studio.entities) and studio.entities[studio.selected_entity_id].alive:
        var p = studio.entities[studio.selected_entity_id].translation
        canvas.draw_line_3d(cam, p, p + Vec3(1.5, 0.0, 0.0), 0xFFE84848, 2)
        canvas.draw_line_3d(cam, p, p + Vec3(0.0, 1.5, 0.0), 0xFF3DDC68, 2)
        canvas.draw_line_3d(cam, p, p + Vec3(0.0, 0.0, 1.5), 0xFF428BF5, 2)

    return canvas^


# ============================================================================
# 4. Observable Tool Telemetry Hook, Gate & `McpServerV2` Dispatcher
# ============================================================================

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
    """Observable telemetry record emitted on every MCP v2 `tools/call` invocation."""
    var seq: UInt64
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
    var replay_step_id: UInt64
    """Non-zero when Studio re-ran this call after the user approved it: the agent step it completes."""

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
    ):
        self.seq = seq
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
        self.replay_step_id = 0


def _capture_writes_outside_scratch(
    workspace_root: String, doc: JsonDocument, args_node: Int
) -> Bool:
    """A viewport capture into `build/` or `captures/` is a read-only look at the scene; one that
    writes anywhere else (or fails workspace path sanitization, e.g. `..` or symlinks) is treated
    as an edit by the approval gate."""
    var p = String("build/mcp_capture.png")
    if args_node >= 0:
        p = doc.text(doc.object_get(args_node, "output_path"), p)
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
    )


def mcp_tool_is_mutating(tool_name: String) -> Bool:
    """Returns False for pure read-only inspection tools and True for scene/code/runtime mutations."""
    if (
        tool_name == "ecs.query_entities"
        or tool_name == "render.capture_viewport"
        or tool_name == "render.inspect_gpu_frame"
        or tool_name == "physics.raycast_query"
        or tool_name == "asset.list"
        or tool_name == "physics.trigger_events"
        or tool_name == "nav.query_path"
        or tool_name == "code.diagnostics"
        or tool_name == "code.build_status"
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
    """Per-connection MCP state: who the client is and what the user has approved for it.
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


struct McpServerV2(Movable):
    var initialized: Bool
    var requests_handled: Int
    var tool_calls_handled: Int
    var client_name: String
    var workspace_root: String
    var auth_token: String
    var session_authenticated: Bool
    var trigger_event_cursor: Int
    var diagnostics_store: ProblemStore
    var tool_events: List[McpToolEvent]
    var next_event_seq: UInt64
    var gate_mode: Int
    var once_allow_tools: List[String]
    var session_allow_tools: List[String]
    var proc_mesh_cache_keys: List[String]
    var proc_mesh_cache_mesh_ids: List[Int]
    var proc_mesh_cache_mat_ids: List[Int]
    var build_jobs: JobRunner
    """Async `code.build_hot_reload` jobs; finished by `code.build_status` on the UI thread."""
    var pending_build_ids: List[Int]
    var pending_build_rel_so: List[String]
    var pending_build_abs_so: List[String]
    var pending_build_deadline: List[Float64]
    var pending_build_owner: List[Int]
    var pending_build_kind: List[Int]
    """`MCP_PENDING_*` of each pending job (gameplay build, package, cook)."""
    var pending_build_extra: List[String]
    """Kind-specific JSON fields echoed in the finished result (profile, loose_assets, ...)."""
    var finished_build_results: Dict[Int, String]
    var finished_build_failed: Dict[Int, Bool]
    var finished_build_owner: Dict[Int, Int]
    var finished_build_order: List[Int]
    """Oldest-first ids of remembered results; only the last `MCP_MAX_FINISHED_BUILDS` are kept."""
    var client_peer_pids: Dict[Int, Int]
    """`SO_PEERCRED` pid of each socket connection (used to recognise Studio's own ACP agent)."""
    var dropped_client_keys: List[Int]
    """Connections closed since the host last called `take_dropped_clients`."""
    var approved_replay_keys: List[String]
    var approved_replay_results: List[String]
    var approved_replay_at: List[Float64]
    """Results of calls Studio re-ran after the user approved them, so the agent's identical retry
    gets the result instead of running the call a second time."""
    var _gate_bypass: Bool
    var _replay_step_id: UInt64
    var _last_outcome_json: String
    var _last_outcome_failed: Bool
    var client_sessions: List[McpClientSession]
    """Stored state of every client except the active one, whose state lives in the fields above."""
    var active_client_key: Int
    var default_gate_mode: Int
    """Gate a newly connected socket client starts with. `MCP_GATE_MUTATING` unless the host chose
    otherwise with `set_gate_mode`: an agent Studio has not mapped never runs mutating tools unasked."""
    var turn_allow: Bool
    var protocol_version: String
    var require_initialize: Bool
    """Reject everything but `initialize`/`ping` until `initialize`. Always on for socket clients;
    `serve_stdio_loop` turns it on for its client. The in-process key-0 API stays lenient."""
    var cook_helper_exe: String
    """Executable that understands `MCP_COOK_WORKER_FLAG` (Studio sets its own `/proc/self/exe`). With it,
    socket-client cooks (including `force_recook`) always run in a child process, so the editor's frame
    loop never blocks even when `<engine>/build/flint-pack` was never built. Empty: only flint-pack."""
    var import_allow_dirs: List[String]
    """Directories outside the workspace that `asset.import` may read from (`allow_import_dir`,
    `FLINT_MCP_IMPORT_DIRS`). Everything else outside the workspace is refused."""
    var suppress_stdio_on_gpu_init: Bool
    """True in `--mcp-stdio` so lazy headless Vulkan initialization silences fd 1/2."""

    def __init__(out self, workspace_root: String = ".", auth_token: String = ""):
        self.initialized = False
        self.requests_handled = 0
        self.tool_calls_handled = 0
        self.client_name = String("unknown-mcp-client")
        self.workspace_root = workspace_root if workspace_root.byte_length() > 0 else String(".")
        self.auth_token = auth_token
        self.session_authenticated = auth_token.byte_length() == 0
        self.trigger_event_cursor = 0
        self.diagnostics_store = ProblemStore()
        self.tool_events = List[McpToolEvent]()
        self.next_event_seq = 1
        self.gate_mode = MCP_GATE_AUTO
        self.once_allow_tools = List[String]()
        self.session_allow_tools = List[String]()
        self.proc_mesh_cache_keys = List[String]()
        self.proc_mesh_cache_mesh_ids = List[Int]()
        self.proc_mesh_cache_mat_ids = List[Int]()
        self.build_jobs = JobRunner()
        self.pending_build_ids = List[Int]()
        self.pending_build_rel_so = List[String]()
        self.pending_build_abs_so = List[String]()
        self.pending_build_deadline = List[Float64]()
        self.pending_build_owner = List[Int]()
        self.pending_build_kind = List[Int]()
        self.pending_build_extra = List[String]()
        self.finished_build_results = Dict[Int, String]()
        self.finished_build_failed = Dict[Int, Bool]()
        self.finished_build_owner = Dict[Int, Int]()
        self.finished_build_order = List[Int]()
        self.client_peer_pids = Dict[Int, Int]()
        self.dropped_client_keys = List[Int]()
        self.approved_replay_keys = List[String]()
        self.approved_replay_results = List[String]()
        self.approved_replay_at = List[Float64]()
        self._gate_bypass = False
        self._replay_step_id = 0
        self._last_outcome_json = String()
        self._last_outcome_failed = False
        self.client_sessions = List[McpClientSession]()
        self.active_client_key = 0
        self.default_gate_mode = MCP_GATE_MUTATING
        self.turn_allow = False
        self.protocol_version = String(MCP_PROTOCOL_VERSION)
        self.require_initialize = False
        self.cook_helper_exe = String()
        self.import_allow_dirs = List[String]()
        self.suppress_stdio_on_gpu_init = False
        var env_dirs = env_value("FLINT_MCP_IMPORT_DIRS")
        if env_dirs.byte_length() > 0:
            for part in env_dirs.split(":"):
                self.allow_import_dir(String(part))

    def allow_import_dir(mut self, dir_path: String):
        """Lets `asset.import` read source files below `dir_path` (absolute; symlinks never followed)."""
        var d = String(dir_path.strip())
        if d.byte_length() == 0 or not d.startswith("/"):
            return
        while d.byte_length() > 1 and d.endswith("/"):
            var d_trim = String(d[byte = 0 : d.byte_length() - 1])
            d = d_trim^
        if d not in self.import_allow_dirs:
            self.import_allow_dirs.append(d)

    def set_client_turn_allowance(mut self, key: Int, on: Bool):
        """Host-driven "approve for turn": while set, `key`'s gated calls pass without a prompt."""
        if key == self.active_client_key:
            self.turn_allow = on
            return
        var si = self._find_stored(key)
        if si >= 0:
            self.client_sessions[si].turn_allow = on

    # ---- Per-client sessions ----
    @staticmethod
    def _sanitize_gate(mode: Int) -> Int:
        if mode == MCP_GATE_MUTATING or mode == MCP_GATE_ALL:
            return mode
        return MCP_GATE_AUTO

    def _find_stored(self, key: Int) -> Int:
        for i in range(len(self.client_sessions)):
            if self.client_sessions[i].client_key == key:
                return i
        return -1

    def select_client(mut self, key: Int):
        """Makes `key` the active client: its name, init flag, gate mode and approvals are swapped into
        the server fields, so approvals for one agent never let another agent's calls through."""
        if key == self.active_client_key:
            return
        var cur = McpClientSession(self.active_client_key, self.gate_mode)
        cur.client_name = self.client_name
        cur.initialized = self.initialized
        cur.trigger_event_cursor = self.trigger_event_cursor
        cur.turn_allow = self.turn_allow
        cur.protocol_version = self.protocol_version
        swap(cur.once_allow_tools, self.once_allow_tools)
        swap(cur.session_allow_tools, self.session_allow_tools)
        var si = self._find_stored(key)
        var nxt = self.client_sessions.pop(si) if si >= 0 else McpClientSession(key, self.default_gate_mode)
        self.client_sessions.append(cur^)
        self.active_client_key = key
        self.client_name = nxt.client_name
        self.initialized = nxt.initialized
        self.gate_mode = nxt.gate_mode
        self.trigger_event_cursor = nxt.trigger_event_cursor
        self.turn_allow = nxt.turn_allow
        self.protocol_version = nxt.protocol_version
        swap(self.once_allow_tools, nxt.once_allow_tools)
        swap(self.session_allow_tools, nxt.session_allow_tools)

    def forget_client(mut self, key: Int):
        """Drops a disconnected client's session; a later connection never inherits its approvals."""
        if key == 0:
            return
        if key == self.active_client_key:
            self.select_client(0)
        var si = self._find_stored(key)
        if si >= 0:
            _ = self.client_sessions.pop(si)
        try:
            if key in self.client_peer_pids:
                _ = self.client_peer_pids.pop(key)
        except:
            pass
        # Its approved-call results and in-flight builds die with it.
        var prefix = String(key) + "\x1f"
        var ri = len(self.approved_replay_keys) - 1
        while ri >= 0:
            if self.approved_replay_keys[ri].startswith(prefix):
                _ = self.approved_replay_keys.pop(ri)
                _ = self.approved_replay_results.pop(ri)
                _ = self.approved_replay_at.pop(ri)
            ri -= 1
        var bi = len(self.pending_build_ids) - 1
        while bi >= 0:
            if self.pending_build_owner[bi] == key:
                _ = self.build_jobs.cancel(self.pending_build_ids[bi])
                self._pop_pending(bi)
            bi -= 1
        self.dropped_client_keys.append(key)

    def take_dropped_clients(mut self) -> List[Int]:
        """Connection keys closed since the last call, so the host can release their agent sessions."""
        var out = List[Int]()
        swap(out, self.dropped_client_keys)
        return out^

    def set_client_peer_pid(mut self, key: Int, pid: Int):
        self.client_peer_pids[key] = pid

    def peer_pid_of(self, key: Int) -> Int:
        return self.client_peer_pids.get(key, -1)

    def _remember_build_result(mut self, bid: Int, failed: Bool, res: String):
        self.finished_build_results[bid] = res
        self.finished_build_failed[bid] = failed
        self.finished_build_owner[bid] = self.active_client_key
        self.finished_build_order.append(bid)
        while len(self.finished_build_order) > MCP_MAX_FINISHED_BUILDS:
            var old = self.finished_build_order.pop(0)
            try:
                if old in self.finished_build_results:
                    _ = self.finished_build_results.pop(old)
                if old in self.finished_build_failed:
                    _ = self.finished_build_failed.pop(old)
                if old in self.finished_build_owner:
                    _ = self.finished_build_owner.pop(old)
            except:
                pass

    def _pop_pending(mut self, k: Int):
        _ = self.pending_build_ids.pop(k)
        _ = self.pending_build_rel_so.pop(k)
        _ = self.pending_build_abs_so.pop(k)
        _ = self.pending_build_deadline.pop(k)
        _ = self.pending_build_owner.pop(k)
        _ = self.pending_build_kind.pop(k)
        _ = self.pending_build_extra.pop(k)

    def _start_async_job(
        mut self,
        kind: Int,
        job_kind: Int,
        title: String,
        argv: List[String],
        cwd: String,
        rel_path: String,
        abs_path: String,
        extra_json: String,
    ) -> Tuple[Bool, String]:
        """Starts `argv` in the background for the active socket client; `code.build_status` finishes it."""
        if len(self.pending_build_ids) >= MCP_MAX_PENDING_BUILDS:
            return (True, '{"ok":false,"error":"too many jobs in flight; poll code.build_status first"}')
        var jid = self.build_jobs.start_argv_job(job_kind, title, argv, cwd)
        if jid < 0:
            return (True, '{"ok":false,"error":' + json_quote("failed to start " + title) + "}")
        self.pending_build_ids.append(jid)
        self.pending_build_rel_so.append(rel_path)
        self.pending_build_abs_so.append(abs_path)
        self.pending_build_deadline.append(get_time() + MCP_ASYNC_BUILD_TIMEOUT_SEC)
        self.pending_build_owner.append(self.active_client_key)
        self.pending_build_kind.append(kind)
        self.pending_build_extra.append(extra_json)
        return (
            False,
            '{"ok":true,"pending":true,"build_id":' + String(jid) + ',"job":' + json_quote(title)
            + ',"poll":"code.build_status"}',
        )

    def _package_result_json(self, studio: FlintStudioState, abs_out: String, rel_out: String, extra: String) -> String:
        var manifest_path = abs_out + "/MANIFEST.txt"
        var run_sh_path = abs_out + "/run.sh"
        var pack_name = _resolve_packaged_flpk_name(manifest_path)
        var flpk_path = (abs_out + "/" + pack_name) if pack_name.byte_length() > 0 else String("")
        var has_flpk = flpk_path.byte_length() > 0 and file_size(flpk_path) > 0
        return (
            '{"ok":true,"output_dir":' + json_quote(rel_out)
            + ',"abs_output_dir":' + json_quote(abs_out)
            + ',"run_sh":' + json_quote(run_sh_path)
            + ',"has_assets_flpk":' + ("true" if has_flpk else "false")
            + ',"assets_flpk":' + json_quote(flpk_path if has_flpk else String(""))
            + ',"manifest":' + json_quote(manifest_path if file_size(manifest_path) > 0 else String(""))
            + extra
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}"
        )

    def tick_builds(mut self):
        """Called once per editor frame: drains build pipes (a chatty compiler can never stall on a
        full pipe while nobody polls), cancels builds past their deadline, and keeps reaping
        cancelled jobs (their process groups get SIGKILL after the grace period)."""
        if len(self.pending_build_ids) == 0:
            if self.build_jobs.reaping_count() > 0:
                _ = self.build_jobs.poll_all()
            return
        _ = self.build_jobs.poll_all()
        var now = get_time()
        for k in range(len(self.pending_build_ids)):
            if now > self.pending_build_deadline[k]:
                var bj = self.build_jobs.find_index(self.pending_build_ids[k])
                if bj >= 0 and self.build_jobs.jobs[bj].is_running():
                    _ = self.build_jobs.cancel(self.pending_build_ids[k])

    @staticmethod
    def call_fingerprint(client_key: Int, tool_name: String, args_json: String) -> String:
        """Identity of one exact call by one client: approvals are bound to it, never to the tool name."""
        return String(client_key) + "\x1f" + tool_name + "\x1f" + _canonical_args_json(args_json)

    def _take_replayed_result(mut self, fp: String) -> Tuple[Bool, String]:
        var now = get_time()
        var i = len(self.approved_replay_keys) - 1
        while i >= 0:
            if now - self.approved_replay_at[i] > MCP_APPROVED_REPLAY_TTL_SEC:
                _ = self.approved_replay_keys.pop(i)
                _ = self.approved_replay_results.pop(i)
                _ = self.approved_replay_at.pop(i)
            i -= 1
        for k in range(len(self.approved_replay_keys)):
            if self.approved_replay_keys[k] == fp:
                var res = self.approved_replay_results[k]
                _ = self.approved_replay_keys.pop(k)
                _ = self.approved_replay_results.pop(k)
                _ = self.approved_replay_at.pop(k)
                return (True, res^)
        return (False, String(""))

    def replay_approved_call(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> String:
        return self._replay_approved(client_key, tool_name, args_json, step_id, target_editor_id, studio, assets, pool, False, 0)

    def replay_approved_call_with_renderer(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        mut ren: FlintAaaVulkanRenderer,
    ) -> String:
        return self._replay_approved(
            client_key, tool_name, args_json, step_id, target_editor_id, studio, assets, pool, True, Int(Pointer(to=ren))
        )

    def _replay_approved(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        """Runs a call the user approved in the Agents panel exactly as the agent sent it, attributed to
        that agent, and remembers the result so the agent's identical retry does not run it twice.
        `target_editor_id` re-targets the call at the entity the user saw, even if its slot moved."""
        var prev_key = self.active_client_key
        var prev_auth = self.session_authenticated
        self.select_client(client_key)
        self.session_authenticated = True
        var call_args = String(args_json.strip())
        if call_args.byte_length() < 2 or not call_args.startswith("{"):
            call_args = String("{}")
        if target_editor_id != 0:
            var ab = call_args.as_bytes()
            var body = String(unsafe_from_utf8=ab[1 : len(ab) - 1])
            var sep = "," if body.strip().byte_length() > 0 else ""
            call_args = '{"editor_id":' + String(target_editor_id) + sep + body + "}"
        var req = (
            '{"jsonrpc":"2.0","id":0,"method":"tools/call","params":{"name":'
            + json_quote(tool_name) + ',"arguments":' + call_args + "}}"
        )
        var raw = List[UInt8](capacity=req.byte_length())
        for b in req.as_bytes():
            raw.append(b)
        self._gate_bypass = True
        self._replay_step_id = step_id
        self._last_outcome_json = String("")
        var resp = self._handle_request_bytes(raw, studio, assets, pool, has_renderer, ren_ptr)
        self._gate_bypass = False
        self._replay_step_id = 0
        if self._last_outcome_json.byte_length() > 0:
            self.approved_replay_keys.append(Self.call_fingerprint(client_key, tool_name, args_json))
            self.approved_replay_results.append(self._last_outcome_json)
            self.approved_replay_at.append(get_time())
        self.select_client(prev_key)
        self.session_authenticated = prev_auth
        return resp^

    def client_keys(self) -> List[Int]:
        var out = List[Int]()
        out.append(self.active_client_key)
        for i in range(len(self.client_sessions)):
            out.append(self.client_sessions[i].client_key)
        return out^

    def client_name_of(self, key: Int) -> String:
        if key == self.active_client_key:
            return self.client_name
        var si = self._find_stored(key)
        return self.client_sessions[si].client_name if si >= 0 else String("")

    def _structured(self) -> Bool:
        """Whether the active client negotiated `structuredContent` / `outputSchema` (>= 2025-06-18)."""
        return mcp_version_has_structured_content(self.protocol_version)

    def client_initialized(self, key: Int) -> Bool:
        if key == self.active_client_key:
            return self.initialized
        var si = self._find_stored(key)
        return self.client_sessions[si].initialized if si >= 0 else False

    def set_client_gate_mode(mut self, key: Int, mode: Int):
        var m = Self._sanitize_gate(mode)
        if key == self.active_client_key:
            self.gate_mode = m
            return
        var si = self._find_stored(key)
        if si >= 0:
            self.client_sessions[si].gate_mode = m

    def allow_tool_once_for_client(mut self, key: Int, tool_name: String, args_json: String = ""):
        """One-shot grant for `key`. With `args_json` it only lets that exact call through; it always
        expires after `MCP_ONCE_GRANT_TTL_SEC`, so a forgotten grant cannot wave a later call through."""
        if tool_name.byte_length() == 0:
            return
        var grant = Self._grant_token(tool_name, args_json, get_time())
        if key == self.active_client_key:
            self.once_allow_tools.append(grant)
            return
        var si = self._find_stored(key)
        if si >= 0:
            self.client_sessions[si].once_allow_tools.append(grant)

    @staticmethod
    def _grant_token(tool_name: String, args_json: String, now: Float64) -> String:
        return String(Int(now)) + "\x1e" + tool_name + "\x1f" + _canonical_args_json(args_json)

    def set_gate_mode(mut self, mode: Int):
        """Sets the gate for every client (and for clients that connect later)."""
        var m = Self._sanitize_gate(mode)
        self.default_gate_mode = m
        self.gate_mode = m
        for i in range(len(self.client_sessions)):
            self.client_sessions[i].gate_mode = m

    def allow_tool_once(mut self, tool_name: String, args_json: String = ""):
        if tool_name.byte_length() > 0:
            self.once_allow_tools.append(Self._grant_token(tool_name, args_json, get_time()))

    def allow_tool_session(mut self, tool_name: String):
        if tool_name.byte_length() > 0 and tool_name not in self.session_allow_tools:
            self.session_allow_tools.append(tool_name)

    def clear_session_allows(mut self):
        self.once_allow_tools.clear()
        self.session_allow_tools.clear()

    def _consume_gate_allowance(mut self, tool_name: String, is_mutating: Bool, args_json: String = "") -> Bool:
        if self._gate_bypass:
            return True
        if self.gate_mode == MCP_GATE_AUTO:
            return True
        if self.gate_mode == MCP_GATE_MUTATING and not is_mutating:
            return True
        if self.turn_allow:
            return True
        if tool_name in self.session_allow_tools:
            return True
        var now = get_time()
        var want_args = _canonical_args_json(args_json)
        var i = len(self.once_allow_tools) - 1
        while i >= 0:
            var g = self.once_allow_tools[i]
            var sep_t = g.find("\x1e")
            var sep_a = g.find("\x1f")
            if sep_t < 0 or sep_a < sep_t:
                _ = self.once_allow_tools.pop(i)  # malformed
                i -= 1
                continue
            var issued: Float64
            try:
                issued = Float64(atol(String(g[byte=0:sep_t])))
            except:
                issued = Float64(0.0)
            if now - issued > MCP_ONCE_GRANT_TTL_SEC:
                _ = self.once_allow_tools.pop(i)
                i -= 1
                continue
            var g_tool = String(g[byte = sep_t + 1 : sep_a])
            var g_args = String(g[byte = sep_a + 1 : g.byte_length()])
            if g_tool == tool_name and (g_args.byte_length() == 0 or g_args == want_args):
                _ = self.once_allow_tools.pop(i)
                return True
            i -= 1
        return False

    def _record_tool_event(mut self, var ev: McpToolEvent):
        ev.client_key = self.active_client_key
        ev.client_name = self.client_name
        if len(self.tool_events) >= MAX_MCP_TOOL_EVENTS:
            _ = self.tool_events.pop(0)
        self.tool_events.append(ev^)

    def peek_tool_event_count(self) -> Int:
        return len(self.tool_events)

    def take_tool_events(mut self) -> List[McpToolEvent]:
        var out = List[McpToolEvent]()
        swap(out, self.tool_events)
        return out^

    @staticmethod
    def _extract_auth_token(doc: JsonDocument) -> String:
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

    def _finish_gameplay_build(
        mut self,
        mut studio: FlintStudioState,
        compiled: Bool,
        build_ok: Bool,
        build_output: String,
        build_diags: List[Diagnostic],
        rel_so: String,
        abs_so: String,
    ) -> Tuple[Bool, String]:
        """Diagnostics JSON + hot-reload once a gameplay build is done (sync or async)."""
        var err_cnt = 0
        var warn_cnt = 0
        var diags_json = String("[")
        for di in range(len(build_diags)):
            ref d = build_diags[di]
            if d.severity == DIAG_ERROR:
                err_cnt += 1
            elif d.severity == DIAG_WARNING:
                warn_cnt += 1
            if di > 0:
                diags_json += ","
            diags_json += (
                '{"severity":'
                + json_quote(severity_label(d.severity))
                + ',"path":'
                + json_quote(d.path)
                + ',"line":'
                + String(d.line)
                + ',"col":'
                + String(d.col)
                + ',"message":'
                + json_quote(d.message)
                + "}"
            )
        diags_json += "]"

        if not build_ok:
            return (
                True,
                '{"ok":false,"compiled":false,"reloaded":false,"so_path":'
                + json_quote(rel_so)
                + ',"error_count":'
                + String(err_cnt)
                + ',"warning_count":'
                + String(warn_cnt)
                + ',"diagnostics":'
                + diags_json
                + ',"output":'
                + json_quote(build_output)
                + "}",
            )

        var reloaded = studio.load_gameplay_plugin(abs_so)
        if not reloaded:
            return (
                True,
                '{"ok":false,"compiled":'
                + ("true" if compiled else "false")
                + ',"reloaded":false,"so_path":'
                + json_quote(rel_so)
                + ',"error":'
                + json_quote(studio.hot_reload_host.last_error)
                + ',"error_count":'
                + String(err_cnt)
                + ',"warning_count":'
                + String(warn_cnt)
                + ',"diagnostics":'
                + diags_json
                + "}",
            )

        return (
            False,
            '{"ok":true,"compiled":'
            + ("true" if compiled else "false")
            + ',"reloaded":true,"so_path":'
            + json_quote(rel_so)
            + ',"reload_generation":'
            + String(studio.hot_reload_host.reload_generation)
            + ',"reload_ms":'
            + _fmt_json_f64(studio.hot_reload_host.last_reload_ms)
            + ',"error_count":'
            + String(err_cnt)
            + ',"warning_count":'
            + String(warn_cnt)
            + ',"diagnostics":'
            + diags_json
            + ',"state_hash":'
            + json_quote(String(studio.state_hash()))
            + "}",
        )

    @staticmethod
    def _first_arg_node(
        doc: JsonDocument,
        args_node: Int,
        k0: String,
        k1: String = "",
        k2: String = "",
        k3: String = "",
        k4: String = "",
    ) -> Int:
        if args_node < 0 or args_node >= len(doc.nodes) or doc.nodes[args_node].kind != 5:
            return -1
        var n0 = doc.object_get(args_node, k0)
        if n0 >= 0:
            return n0
        if k1.byte_length() > 0:
            var n1 = doc.object_get(args_node, k1)
            if n1 >= 0:
                return n1
        if k2.byte_length() > 0:
            var n2 = doc.object_get(args_node, k2)
            if n2 >= 0:
                return n2
        if k3.byte_length() > 0:
            var n3 = doc.object_get(args_node, k3)
            if n3 >= 0:
                return n3
        if k4.byte_length() > 0:
            var n4 = doc.object_get(args_node, k4)
            if n4 >= 0:
                return n4
        return -1

    @staticmethod
    def _first_str_arg5(
        doc: JsonDocument,
        args_node: Int,
        k0: String,
        k1: String = "",
        k2: String = "",
        k3: String = "",
        k4: String = "",
    ) -> String:
        if args_node < 0 or args_node >= len(doc.nodes) or doc.nodes[args_node].kind != 5:
            return String()
        var ks = [k0, k1, k2, k3, k4]
        for i in range(5):
            if ks[i].byte_length() == 0:
                continue
            var nd = doc.object_get(args_node, ks[i])
            if nd >= 0 and doc.nodes[nd].kind == 3:
                var s = doc.text(nd, "")
                if s.byte_length() > 0:
                    return s
        return String()

    @staticmethod
    def _parse_size_or_vec3(doc: JsonDocument, node: Int, fallback: Vec3) -> Tuple[Bool, Vec3]:
        if node < 0 or node >= len(doc.nodes):
            return (True, fallback)
        if doc.nodes[node].kind == 2:
            var s = Float32(doc.nodes[node].number)
            if not isfinite(s) or s <= Float32(0.0):
                return (False, fallback)
            return (True, Vec3(s, s, s))
        var vr = _parse_vec3_arg(doc, node, fallback)
        if not vr[0]:
            return (False, fallback)
        if vr[1].x <= Float32(0.0) or vr[1].y <= Float32(0.0) or vr[1].z <= Float32(0.0):
            return (False, fallback)
        return vr

    @staticmethod
    def _color_vec3_to_argb(c: Vec3) -> UInt32:
        var r = _clamp_color_u8(c.x)
        var g = _clamp_color_u8(c.y)
        var b = _clamp_color_u8(c.z)
        return pack_argb(r, g, b, 255)

    @staticmethod
    def _record_art_tx(
        mut studio: FlintStudioState,
        primary_id: Int,
        var affected: List[Int],
        var before_blob: List[UInt8],
        prev_ids: List[Int],
        prev_primary: Int,
        prev_anchor: Int,
        prev_cam_pos: Vec3,
        prev_cam_target: Vec3,
        prev_fov: Float32,
        var prev_env: StudioArtEnvState,
        label: String,
    ):
        studio._ensure_editor_ids()
        if studio._suppress_undo_record or studio.pie.mode != PIE_STOPPED:
            return
        var after_blob = studio._capture_world_blob()
        if len(before_blob) == 0 or len(after_blob) == 0:
            return
        var tx = EditorTransaction(TX_BATCH_EDIT, primary_id, label)
        tx.affected_ids = affected^
        tx.before_world_blob = before_blob^
        tx.after_world_blob = after_blob^
        tx.prev_selected_id = prev_primary
        tx.next_selected_id = studio.selected_entity_id
        tx.prev_selected_ids = prev_ids.copy()
        tx.next_selected_ids = studio.selected_entity_ids.copy()
        tx.prev_anchor_id = prev_anchor
        tx.next_anchor_id = studio.selection_anchor_id
        tx.changes_art_view = True
        tx.prev_cam_pos = prev_cam_pos
        tx.prev_cam_target = prev_cam_target
        tx.prev_fov_y_deg = prev_fov
        tx.next_cam_pos = studio.cam_pos
        tx.next_cam_target = studio.cam_target
        tx.next_fov_y_deg = studio.fov_y_deg
        tx.prev_art_env = prev_env^
        tx.next_art_env = studio.art_env.copy()
        studio._push_undo(tx^)
        studio.redo_stack.clear()
        studio.mark_dirty(True)

    def _dispatch_tool_call(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> Tuple[Bool, String]:
        self.tool_calls_handled += 1
        return self._dispatch_tool_call_inner(
            tool_name, doc, args_node, studio, assets, pool, has_renderer, ren_ptr, record_undo=True
        )

    def _dispatch_tool_call_inner(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:

        # 1. ecs.query_entities
        if tool_name == "ecs.query_entities":
            var sub_filter = doc.text(doc.object_get(args_node, "name_contains"), "")
            var col_filter = doc.text(doc.object_get(args_node, "collider"), "")
            var vis_only = doc.boolean(doc.object_get(args_node, "visible_only"), False)

            var items = String("[")
            var matched = 0
            for i in range(len(studio.entities)):
                ref e = studio.entities[i]
                if not e.alive:
                    continue
                if vis_only and not (e.visible and e.enabled):
                    continue  # only entities that actually draw: Visible and Enabled
                if sub_filter.byte_length() > 0 and e.name.find(sub_filter) < 0:
                    continue
                if col_filter.byte_length() > 0 and _collider_to_string(e.collider_kind) != col_filter:
                    continue
                if matched > 0:
                    items += ","
                var ent = studio.resolve_entity(e.entity_id)
                var mesh_ref = AssetRef()
                var mat_ref = AssetRef()
                if ent.valid():
                    var mr_opt = studio.app.world.get_ptr[MeshRendererComponent](ent)
                    if mr_opt:
                        mesh_ref = mr_opt.value()[].mesh_ref.copy()
                        mat_ref = mr_opt.value()[].material_ref.copy()
                    var mo_opt = studio.app.world.get_ptr[MaterialOverrideComponent](ent)
                    if mo_opt and not mo_opt.value()[].material_ref.is_empty():
                        mat_ref = mo_opt.value()[].material_ref.copy()
                items += (
                    '{"entity_id":' + String(e.entity_id)
                    + ',"editor_id":' + String(studio.editor_id_of(e.entity_id))
                    + ',"name":' + json_quote(e.name)
                    + ',"parent_id":' + String(e.parent_id)
                    + ',"position":' + _fmt_vec3_json(e.translation)
                    + ',"rotation":' + _fmt_quat_json(e.rotation)
                    + ',"scale":' + _fmt_vec3_json(e.scale)
                    + ',"collider":' + json_quote(_collider_to_string(e.collider_kind))
                    + ',"shading_mode":' + json_quote(_shading_mode_to_string(e.shading_mode))
                    + ',"mass":' + _fmt_json_f64(Float64(e.mass))
                    + ',"visible":' + ("true" if e.visible else "false")
                    + ',"enabled":' + ("true" if e.enabled else "false")
                    + ',"mesh_id":' + String(e.mesh_id)
                    + ',"material_id":' + String(e.material_id)
                    + ',"mesh_ref":' + mesh_ref.write_json()
                    + ',"material_ref":' + mat_ref.write_json()
                    + ',"material_path":' + json_quote(mat_ref.rel_path)
                    + "}"
                )
                matched += 1
            items += "]"
            return (
                False,
                '{"ok":true,"count":' + String(matched)
                + ',"selected_entity_id":' + String(studio.selected_entity_id)
                + ',"state_hash":' + json_quote(String(studio.state_hash()))
                + ',"entities":' + items + "}",
            )

        # 2. ecs.spawn_entity
        if tool_name == "ecs.spawn_entity":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"ecs.spawn_entity requires PIE to be stopped (PIE is active)"}')
            var name = doc.text(doc.object_get(args_node, "name"), "SpawnedEntity")
            var p_res = _parse_vec3_arg(doc, doc.object_get(args_node, "position"), Vec3(0.0, 0.0, 0.0))
            var r_res = _parse_quat_arg(doc, doc.object_get(args_node, "rotation"), Quat(0.0, 0.0, 0.0, 1.0))
            var s_res = _parse_vec3_arg(doc, doc.object_get(args_node, "scale"), Vec3(1.0, 1.0, 1.0))
            var bc_res = _parse_vec3_arg(doc, doc.object_get(args_node, "base_color"), Vec3(0.82, 0.84, 0.88))
            if not (p_res[0] and r_res[0] and s_res[0] and bc_res[0]):
                return (True, '{"ok":false,"error":"invalid Vec3/Quat argument"}')
            var col_k = _collider_from_string(doc.text(doc.object_get(args_node, "collider"), "box"))
            var m_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "mass"), Float32(0.0))
            var rg_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "roughness"), Float32(0.38))
            var mt_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "metallic"), Float32(0.10))
            if not (m_res[0] and rg_res[0] and mt_res[0]):
                return (True, '{"ok":false,"error":"invalid non-finite numeric argument"}')
            var mass = max(Float32(0.0), m_res[1])
            var rough = rg_res[1]
            var metal = mt_res[1]

            var eid = studio.spawn_entity(
                name=name,
                position=p_res[1],
                rotation=r_res[1],
                scale=s_res[1],
                collider_kind=col_k,
                mass=mass,
                base_color=bc_res[1],
                roughness=rough,
                metallic=metal,
                record_undo=record_undo,
            )
            return (
                False,
                '{"ok":true,"entity_id":' + String(eid)
                + ',"editor_id":' + String(studio.editor_id_of(eid))
                + ',"name":' + json_quote(name)
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 3. ecs.patch_components
        if tool_name == "ecs.patch_components":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"ecs.patch_components requires PIE to be stopped (PIE is active)"}')
            var eid = doc.integer(doc.object_get(args_node, "entity_id"), -1)
            if eid < 0 or eid >= len(studio.entities) or not studio.entities[eid].alive:
                return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
            var nd = studio.entities[eid].copy()
            var n_node = doc.object_get(args_node, "name")
            if n_node >= 0 and doc.nodes[n_node].kind == 3:
                nd.name = doc.text(n_node)
            var p_node = doc.object_get(args_node, "position")
            if p_node >= 0:
                var pr = _parse_vec3_arg(doc, p_node, nd.translation)
                if not pr[0]:
                    return (True, '{"ok":false,"error":"invalid position"}')
                nd.translation = pr[1]
            var r_node = doc.object_get(args_node, "rotation")
            if r_node >= 0:
                var rr = _parse_quat_arg(doc, r_node, nd.rotation)
                if not rr[0]:
                    return (True, '{"ok":false,"error":"invalid rotation"}')
                nd.rotation = rr[1]
            var s_node = doc.object_get(args_node, "scale")
            if s_node >= 0:
                var sr = _parse_vec3_arg(doc, s_node, nd.scale)
                if not sr[0]:
                    return (True, '{"ok":false,"error":"invalid scale"}')
                nd.scale = sr[1]
            var bc_node = doc.object_get(args_node, "base_color")
            if bc_node >= 0:
                var br = _parse_vec3_arg(doc, bc_node, nd.base_color)
                if not br[0]:
                    return (True, '{"ok":false,"error":"invalid base_color"}')
                nd.base_color = br[1]
            var rg_node = doc.object_get(args_node, "roughness")
            if rg_node >= 0:
                var rg_r = _parse_finite_f32_arg(doc, rg_node, nd.roughness)
                if not rg_r[0]:
                    return (True, '{"ok":false,"error":"invalid roughness"}')
                nd.roughness = max(Float32(0.04), min(Float32(1.0), rg_r[1]))
            var mt_node = doc.object_get(args_node, "metallic")
            if mt_node >= 0:
                var mt_r = _parse_finite_f32_arg(doc, mt_node, nd.metallic)
                if not mt_r[0]:
                    return (True, '{"ok":false,"error":"invalid metallic"}')
                nd.metallic = max(Float32(0.0), min(Float32(1.0), mt_r[1]))
            var ms_node = doc.object_get(args_node, "mass")
            if ms_node >= 0:
                var ms_r = _parse_finite_f32_arg(doc, ms_node, nd.mass)
                if not ms_r[0]:
                    return (True, '{"ok":false,"error":"invalid mass"}')
                nd.mass = max(Float32(0.0), ms_r[1])
            var vis_node = doc.object_get(args_node, "visible")
            if vis_node >= 0 and doc.nodes[vis_node].kind == 1:
                nd.visible = doc.boolean(vis_node)
            var ckey = UInt64(max(0, doc.integer(doc.object_get(args_node, "coalesce_key"), 0)))

            _ = studio.commit_node_edit(eid, nd^, "MCP Patch", ckey)
            return (
                False,
                '{"ok":true,"entity_id":' + String(eid)
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 4. ecs.despawn_entity
        if tool_name == "ecs.despawn_entity":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"ecs.despawn_entity requires PIE to be stopped (PIE is active)"}')
            var eid = doc.integer(doc.object_get(args_node, "entity_id"), -1)
            if not studio.despawn_entity(eid, record_undo=record_undo):
                return (True, '{"ok":false,"error":"entity not found or already despawned"}')
            return (
                False,
                '{"ok":true,"despawned":true,"entity_id":' + String(eid)
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 5. render.capture_viewport (with `flip.mojo` perceptual error diff & workspace sandbox!)
        if tool_name == "render.capture_viewport":
            var raw_out_path = doc.text(doc.object_get(args_node, "output_path"), "build/mcp_capture.png")
            var raw_ref_path = doc.text(doc.object_get(args_node, "reference_path"), "")
            var req_w = max(64, min(MCP_MAX_CAPTURE_DIM, doc.integer(doc.object_get(args_node, "width"), 320)))
            var req_h = max(64, min(MCP_MAX_CAPTURE_DIM, doc.integer(doc.object_get(args_node, "height"), 180)))

            if not FlintStudioState._ascii_lower(raw_out_path).endswith(".png"):
                return (True, '{"ok":false,"error":"output_path must be a .png file"}')
            var out_path: String
            try:
                out_path = sanitize_output_path(self.workspace_root, raw_out_path)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_path: " + String(e)) + "}")

            var ref_path = String("")
            if raw_ref_path.byte_length() > 0:
                try:
                    ref_path = sanitize_output_path(self.workspace_root, raw_ref_path)
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected reference_path: " + String(e)) + "}")

            var out_parent = parent_directory(out_path)
            if out_parent.byte_length() > 0 and out_parent != ".":
                _ = make_dirs(out_parent)

            var cap_w = req_w
            var cap_h = req_h
            var pixels: List[UInt32]

            if has_renderer and ren_ptr != 0:
                ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
                if ren.active:
                    var prev_force_rb = ren.force_readback
                    var prev_tsr_w = ren.tsr_history_weight
                    ren.force_readback = True
                    ren.tsr_history_weight = Float32(0.0)
                    cap_w = ren.output_w
                    cap_h = ren.output_h
                    studio.render_editor_frame(cap_w, cap_h, mounted_packs=len(assets.mounts), mcp_clients=1)
                    ren.flush_deferred_frame()
                    ren.force_readback = prev_force_rb
                    ren.tsr_history_weight = prev_tsr_w
                    pixels = ren.readback_pixels()
                else:
                    var cap_res = studio.render_viewport_capture(
                        req_w, req_h, suppress_stdio=self.suppress_stdio_on_gpu_init
                    )
                    cap_w = cap_res[0]
                    cap_h = cap_res[1]
                    pixels = cap_res[2].copy()
            else:
                var cap_res = studio.render_viewport_capture(
                    req_w, req_h, suppress_stdio=self.suppress_stdio_on_gpu_init
                )
                cap_w = cap_res[0]
                cap_h = cap_res[1]
                pixels = cap_res[2].copy()

            var wrote = write_png(out_path, pixels, cap_w, cap_h)
            if not wrote:
                return (True, '{"ok":false,"error":"failed to write viewport PNG"}')

            var flip_val = Float64(-1.0)
            var has_flip = False
            if ref_path.byte_length() > 0:
                var ref_img = decode_png(read_bytes(ref_path), 4096)
                if ref_img.valid and ref_img.width == cap_w and ref_img.height == cap_h:
                    flip_val = flip_mean(flip_error_map(pixels, ref_img.pixels, cap_w, cap_h))
                    has_flip = True

            return (
                False,
                '{"ok":true,"output_path":' + json_quote(out_path)
                + ',"width":' + String(cap_w)
                + ',"height":' + String(cap_h)
                + ',"has_flip_diff":' + ("true" if has_flip else "false")
                + ',"flip_mean":' + _fmt_json_f64(max(Float64(0.0), flip_val)) + "}",
            )

        # 6. render.inspect_gpu_frame
        if tool_name == "render.inspect_gpu_frame":
            var cpu_bytes = mem_total(W_CPU_LIVE)
            var vram_bytes = mem_total(W_VRAM_LIVE)
            if has_renderer and ren_ptr != 0:
                ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
                var passes = String("[")
                for pi in range(len(ren.render_graph.pass_timings)):
                    if pi > 0:
                        passes += ","
                    ref pt = ren.render_graph.pass_timings[pi]
                    passes += '{"name":' + json_quote(pt.pass_name) + ',"gpu_ms":' + _fmt_json_f64(Float64(pt.gpu_ms)) + "}"
                passes += "]"
                return (
                    False,
                    '{"ok":true,"backend":"VULKAN-AAA","frame_index":' + String(ren.frame_index)
                    + ',"total_gpu_ms":' + _fmt_json_f64(Float64(ren.render_graph.total_gpu_ms))
                    + ',"aliasing_savings_ratio":' + _fmt_json_f64(Float64(ren.render_graph.aliasing_savings_ratio()))
                    + ',"culled_meshlet_draws":' + String(ren.last_culled_meshlet_draws)
                    + ',"cpu_live_bytes":' + String(cpu_bytes)
                    + ',"vram_live_bytes":' + String(vram_bytes)
                    + ',"passes":' + passes + "}",
                )
            return (
                False,
                '{"ok":true,"backend":"HEADLESS-STUDIO","build":' + json_quote(build_stamp())
                + ',"sim_tick":' + String(studio.sim_tick)
                + ',"streamed_bytes_total":' + String(assets.streamer.streamed_bytes_total)
                + ',"cpu_live_bytes":' + String(cpu_bytes)
                + ',"vram_live_bytes":' + String(vram_bytes) + "}",
            )

        # 7. assets.list_and_cook (strictly sandboxed inside `workspace_root`)
        if tool_name == "assets.list_and_cook":
            var raw_src_dir = doc.text(doc.object_get(args_node, "source_dir"), "")
            var raw_out_flpk = doc.text(doc.object_get(args_node, "output_flpk"), "")
            var raw_c_dir = doc.text(doc.object_get(args_node, "cache_dir"), DEFAULT_COOK_CACHE_DIR)
            var force_c = doc.boolean(doc.object_get(args_node, "force_recook"), False)

            var cook_json = String("null")
            if raw_out_flpk.byte_length() > 0 or raw_src_dir.byte_length() > 0:
                if raw_src_dir.byte_length() == 0 or raw_out_flpk.byte_length() == 0:
                    return (True, '{"ok":false,"error":"both source_dir and output_flpk are required when cooking"}')
                var src_dir: String
                var out_flpk: String
                var c_dir: String
                try:
                    src_dir = _sanitize_workspace_path(self.workspace_root, raw_src_dir, allow_root_dir=True)
                    out_flpk = sanitize_output_path(self.workspace_root, raw_out_flpk)
                    c_dir = _sanitize_workspace_path(self.workspace_root, raw_c_dir, allow_root_dir=False)
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected cook path: " + String(e)) + "}")

                if self.active_client_key != 0:
                    # Socket clients cook in a child process so the editor's frame loop never stalls for a
                    # whole cook; `code.build_status` mounts the archive when it is done. Studio's own
                    # executable (`cook_helper_exe`, always present and built from the same cooker) is
                    # preferred; `<engine>/build/flint-pack --cook` is the fallback (it has no force flag).
                    var cargv = List[String]()
                    if self.cook_helper_exe.byte_length() > 0 and file_size(self.cook_helper_exe) > 0:
                        cargv.append(self.cook_helper_exe)
                        cargv.append(String(MCP_COOK_WORKER_FLAG))
                        cargv.append(src_dir)
                        cargv.append(out_flpk)
                        cargv.append(c_dir)
                        cargv.append("1" if force_c else "0")
                    elif not force_c:
                        var launcher_c = _resolve_flint_launcher_path()
                        var pack_bin = String("")
                        if launcher_c.byte_length() > 0:
                            pack_bin = parent_directory(parent_directory(launcher_c)) + "/build/flint-pack"
                        if pack_bin.byte_length() > 0 and file_size(pack_bin) > 0:
                            cargv.append(pack_bin)
                            cargv.append("--cook")
                            cargv.append(src_dir)
                            cargv.append(out_flpk)
                            cargv.append("--cache-dir")
                            cargv.append(c_dir)
                    if len(cargv) > 0:
                        var ws_cwd = self.workspace_root
                        return self._start_async_job(
                            MCP_PENDING_COOK, JOB_KIND_COOK, "assets.cook", cargv, ws_cwd,
                            raw_out_flpk, out_flpk, String(""),
                        )
                # In-process / stdio callers (no frame loop to protect) cook inline and get the report now.
                var rep = cook_workspace(src_dir, out_flpk, pool, cache_dir=c_dir, force_recook=force_c)
                if rep.ok:
                    _ = assets.mount_flpk(out_flpk)
                cook_json = _cook_report_json(rep)

            return (
                False,
                '{"ok":true,"mounted_archives":' + String(len(assets.mounts))
                + ',"live_meshes":' + String(assets.meshes.live_count)
                + ',"live_textures":' + String(assets.textures.live_count)
                + ',"resident_bytes":' + String(assets.total_resident_bytes())
                + ',"hot_reloads":' + String(assets.hot_reloads_applied)
                + ',"cook_report":' + cook_json + "}",
            )

        # 8. procedural.generate_asset (strictly sandboxed inside `workspace_root`)
        if tool_name == "procedural.generate_asset":
            var preset = doc.text(doc.object_get(args_node, "preset"), "material_orb")
            var raw_out_glb = doc.text(doc.object_get(args_node, "output_glb_path"), "")
            var seed = max(1, doc.integer(doc.object_get(args_node, "seed"), 1))
            var do_spawn = doc.boolean(doc.object_get(args_node, "spawn_in_scene"), False)
            if do_spawn and studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"procedural.generate_asset with spawn_in_scene=true requires PIE to be stopped (PIE is active)"}')
            var pos_r = _parse_vec3_arg(doc, doc.object_get(args_node, "position"), Vec3(0.0, 0.0, 0.0))
            if not pos_r[0]:
                return (True, '{"ok":false,"error":"invalid position"}')

            var abs_glb = String("")
            var rel_glb = String("")
            if raw_out_glb.byte_length() > 0:
                try:
                    var san = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_out_glb, allow_root_dir=False)
                    abs_glb = san[0]
                    rel_glb = san[1]
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_glb_path: " + String(e)) + "}")
                var pdir = parent_directory(abs_glb)
                if pdir.byte_length() > 0 and pdir != ".":
                    _ = make_dirs(pdir)

            var mdl = generate_procedural_forge_model(preset, seed)
            var v_sum = 0
            var t_sum = 0
            for mi in range(len(mdl.meshes)):
                v_sum += mdl.meshes[mi].vertex_count()
                t_sum += len(mdl.meshes[mi].indices) // 3
            var glb_bytes = encode_native_glb(mdl)
            if abs_glb.byte_length() > 0:
                if not write_bytes(abs_glb, glb_bytes):
                    return (True, '{"ok":false,"error":"failed to write procedural GLB"}')

            var uploaded_mesh_id = 0
            var uploaded_mat_id = -1
            var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
            if rend_opt:
                var cache_key = preset + "#" + String(seed)
                var cached_idx = -1
                for ci in range(len(self.proc_mesh_cache_keys)):
                    if self.proc_mesh_cache_keys[ci] == cache_key:
                        cached_idx = ci
                        break
                if cached_idx >= 0:
                    uploaded_mesh_id = self.proc_mesh_cache_mesh_ids[cached_idx]
                    uploaded_mat_id = self.proc_mesh_cache_mat_ids[cached_idx]
                else:
                    var up = rend_opt.value()[unsafe_offset=0].upload_native_model(
                        mdl, build_lods=False, upload_skinned=False
                    )
                    if len(up.mesh_entries) > 0:
                        uploaded_mesh_id = up.mesh_entries[0].mesh_id
                    if len(up.material_ids) > 0:
                        uploaded_mat_id = up.material_ids[0]
                    if len(self.proc_mesh_cache_keys) < 64:
                        self.proc_mesh_cache_keys.append(cache_key)
                        self.proc_mesh_cache_mesh_ids.append(uploaded_mesh_id)
                        self.proc_mesh_cache_mat_ids.append(uploaded_mat_id)

            var mesh_ref = (
                AssetRef.from_path(rel_glb, ASSET_KIND_MESH)
                if rel_glb.byte_length() > 0
                else AssetRef()
            )
            var spawned_id = -1
            if do_spawn:
                spawned_id = studio.spawn_entity(
                    "Proc_" + preset,
                    position=pos_r[1],
                    mesh_id=uploaded_mesh_id,
                    record_undo=record_undo,
                )
                var se = studio.resolve_entity(spawned_id)
                if se.valid():
                    var mr_opt = studio.app.world.get_ptr_mut[MeshRendererComponent](se)
                    if mr_opt:
                        mr_opt.value()[].mesh_id = uploaded_mesh_id
                        if uploaded_mat_id >= 0:
                            mr_opt.value()[].material_id = uploaded_mat_id
                        if not mesh_ref.is_empty():
                            mr_opt.value()[].mesh_ref = mesh_ref.copy()
                    studio._sync_ecs_and_physics()
                    if len(studio.undo_stack) > 0:
                        studio.undo_stack[len(studio.undo_stack) - 1].after_world_blob = studio._capture_world_blob()

            if rel_glb.byte_length() > 0:
                studio.asset_browser_scanned = False
                if assets.loose_root.byte_length() == 0:
                    assets.loose_root = self.workspace_root
                assets.index_loose_directory()

            return (
                False,
                '{"ok":true,"preset":' + json_quote(preset)
                + ',"vertex_count":' + String(v_sum)
                + ',"triangle_count":' + String(t_sum)
                + ',"glb_bytes":' + String(len(glb_bytes))
                + ',"mesh_id":' + String(uploaded_mesh_id)
                + ',"output_glb_path":' + json_quote(rel_glb)
                + ',"asset_ref":' + (mesh_ref.write_json() if not mesh_ref.is_empty() else String('""'))
                + ',"spawned_entity_id":' + String(spawned_id) + "}",
            )

        # 9. physics.step_deterministic (optional checkpoint output strictly sandboxed inside `workspace_root`)
        if tool_name == "physics.step_deterministic":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"physics.step_deterministic requires PIE to be stopped (PIE is active)"}')
            var ticks = max(1, min(3600, doc.integer(doc.object_get(args_node, "ticks"), 1)))
            var dt_raw = doc.number(doc.object_get(args_node, "dt"), 1.0 / 60.0)
            if not isfinite(dt_raw):
                return (True, '{"ok":false,"error":"invalid non-finite dt"}')
            var dt = Float32(max(0.0005, min(0.1, dt_raw)))
            var raw_out_cp = doc.text(doc.object_get(args_node, "output_path"), "")
            var safe_out_cp = String("")
            if raw_out_cp.byte_length() > 0:
                try:
                    safe_out_cp = sanitize_output_path(self.workspace_root, raw_out_cp)
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_path: " + String(e)) + "}")

            var done = studio.step_physics_deterministic(ticks, dt)
            if safe_out_cp.byte_length() > 0:
                var pdir = parent_directory(safe_out_cp)
                if pdir.byte_length() > 0 and pdir != ".":
                    _ = make_dirs(pdir)
                var w = BlobWriter()
                studio.serialize(w)
                var cp_bytes = pack_checkpoint_lz4(w)
                if not write_bytes(safe_out_cp, cp_bytes):
                    return (True, '{"ok":false,"error":"failed to write physics checkpoint"}')

            return (
                False,
                '{"ok":true,"ticks_advanced":' + String(done)
                + ',"sim_tick":' + String(studio.sim_tick)
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 10. physics.raycast_query
        if tool_name == "physics.raycast_query":
            var o_res = _parse_vec3_arg(doc, doc.object_get(args_node, "origin"), Vec3(0.0, 5.0, 0.0))
            var d_res = _parse_vec3_arg(doc, doc.object_get(args_node, "direction"), Vec3(0.0, -1.0, 0.0))
            var su_node = doc.object_get(args_node, "screen_u") if args_node >= 0 else -1
            var sv_node = doc.object_get(args_node, "screen_v") if args_node >= 0 else -1
            if su_node >= 0 or sv_node >= 0:
                # Screen-space query: a point in the scene panel (what a capture shows), cast from the
                # editor camera exactly as a mouse click there would be.
                var su = _parse_finite_f32_arg(doc, su_node, Float32(0.5))
                var sv = _parse_finite_f32_arg(doc, sv_node, Float32(0.5))
                if not (su[0] and sv[0]) or su[1] < 0.0 or su[1] > 1.0 or sv[1] < 0.0 or sv[1] > 1.0:
                    return (True, '{"ok":false,"error":"screen_u and screen_v must be numbers in 0..1"}')
                var pnl = studio.viewport_xf.panel_phys()
                var ray = studio.viewport_xf.ray_phys(
                    pnl.x + su[1] * pnl.w, pnl.y + sv[1] * pnl.h,
                    studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg,
                )
                o_res = (True, ray.origin)
                d_res = (True, ray.dir)
            if not (o_res[0] and d_res[0]):
                return (True, '{"ok":false,"error":"origin and direction must be [x,y,z]"}')
            var md_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "max_distance"), Float32(1000.0))
            if not md_res[0]:
                return (True, '{"ok":false,"error":"invalid max_distance"}')
            var max_d = max(Float32(0.01), md_res[1])
            var hit = studio.raycast_scene(o_res[1], d_res[1], max_d)
            var ename = String("")
            if hit.hit and hit.entity_id >= 0 and hit.entity_id < len(studio.entities):
                ename = studio.entities[hit.entity_id].name
            elif hit.hit and hit.entity_id == -2:
                ename = "__ground_plane__"
            return (
                False,
                '{"ok":true,"hit":' + ("true" if hit.hit else "false")
                + ',"entity_id":' + String(hit.entity_id)
                + ',"entity_name":' + json_quote(ename)
                + ',"distance":' + _fmt_json_f64(Float64(hit.distance if hit.hit else Float32(0.0)))
                + ',"point":' + _fmt_vec3_json(hit.point)
                + ',"normal":' + _fmt_vec3_json(hit.normal) + "}",
            )

        # 11. studio.pie_control
        if tool_name == "studio.pie_control":
            var act = doc.text(doc.object_get(args_node, "action"), "play")
            var ticks = max(1, min(3600, doc.integer(doc.object_get(args_node, "ticks"), 1)))
            var restored_exact = False
            var was_stopped = studio.pie.mode == PIE_STOPPED
            if act == "play":
                if not studio.pie_play():
                    return (True, '{"ok":false,"error":"pie_play failed"}')
                if was_stopped:
                    self.trigger_event_cursor = studio._pie_trigger_buffer.total_seq
            elif act == "pause":
                _ = studio.pie_pause()
            elif act == "step":
                if was_stopped:
                    self.trigger_event_cursor = studio._pie_trigger_buffer.total_seq
                _ = studio.pie_step(ticks)
                studio.invalidate_capture_cache()
            elif act == "stop":
                try:
                    restored_exact = studio.pie_stop()
                except:
                    return (True, '{"ok":false,"error":"pie_stop LZ4 verification failed"}')
                self.trigger_event_cursor = studio._pie_trigger_buffer.total_seq
                studio.invalidate_capture_cache()
            else:
                return (True, '{"ok":false,"error":"unknown PIE action"}')

            var m_str = "playing" if studio.pie.mode == PIE_PLAYING else ("paused" if studio.pie.mode == PIE_PAUSED else "stopped")
            return (
                False,
                '{"ok":true,"pie_mode":' + json_quote(m_str)
                + ',"ticks_simulated":' + String(studio.pie.ticks_simulated)
                + ',"restored_exact":' + ("true" if restored_exact else "false")
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 12. studio.undo_redo
        if tool_name == "studio.undo_redo":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"studio.undo_redo requires PIE to be stopped (PIE is active)"}')
            var act = doc.text(doc.object_get(args_node, "action"), "undo")
            var steps = max(1, min(1024, doc.integer(doc.object_get(args_node, "steps"), 1)))
            var applied = 0
            # A socket agent may only undo / redo its own entries: stepping over the user's (or another
            # agent's) edits would silently throw their work away. It stops at the first foreign entry.
            var caller = studio._active_tx_agent_id
            var own_only = self.active_client_key != 0 and caller > 0
            var stopped_at_foreign = False
            if act == "undo":
                for _ in range(steps):
                    if own_only and len(studio.undo_stack) > 0 and studio.undo_stack[len(studio.undo_stack) - 1].agent_id != caller:
                        stopped_at_foreign = True
                        break
                    if studio.undo():
                        applied += 1
                    else:
                        break
            elif act == "redo":
                for _ in range(steps):
                    if own_only and len(studio.redo_stack) > 0 and studio.redo_stack[len(studio.redo_stack) - 1].agent_id != caller:
                        stopped_at_foreign = True
                        break
                    if studio.redo():
                        applied += 1
                    else:
                        break
            else:
                return (True, '{"ok":false,"error":"action must be undo or redo"}')
            if stopped_at_foreign and applied == 0:
                return (True, '{"ok":false,"error":"the next entry was made by the user or another agent; only your own edits can be undone or redone"}')
            return (
                False,
                '{"ok":true,"action":' + json_quote(act)
                + ',"applied_steps":' + String(applied)
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"redo_depth":' + String(len(studio.redo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 13. render.configure_npr_cel
        if tool_name == "render.configure_npr_cel":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"render.configure_npr_cel requires PIE to be stopped (PIE is active)"}')
            var eid = doc.integer(doc.object_get(args_node, "entity_id"), -1)
            if eid < 0 or eid >= len(studio.entities) or not studio.entities[eid].alive:
                return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
            var nd = studio.entities[eid].copy()

            var mode_node = doc.object_get(args_node, "shading_mode")
            if mode_node >= 0:
                if doc.nodes[mode_node].kind == 3:
                    var m_parsed = _shading_mode_from_string(doc.text(mode_node))
                    if not m_parsed[0]:
                        return (True, '{"ok":false,"error":"shading_mode must be pbr, npr_cel, or stylized_vfx"}')
                    nd.shading_mode = m_parsed[1]
                elif doc.nodes[mode_node].kind == 2:
                    var mi = doc.integer(mode_node, -1)
                    if mi < SHADING_PBR or mi > SHADING_STYLIZED_VFX:
                        return (True, '{"ok":false,"error":"shading_mode integer must be 0, 1, or 2"}')
                    nd.shading_mode = mi
                else:
                    return (True, '{"ok":false,"error":"invalid shading_mode type"}')
            elif nd.shading_mode == SHADING_PBR:
                var has_vfx_arg = (
                    doc.object_get(args_node, "vfx_erosion") >= 0
                    or doc.object_get(args_node, "vfx_scroll_speed") >= 0
                    or doc.object_get(args_node, "vfx_core_color") >= 0
                    or doc.object_get(args_node, "vfx_edge_color") >= 0
                )
                var has_cel_arg = (
                    doc.object_get(args_node, "cel_shadow_tint") >= 0
                    or doc.object_get(args_node, "cel_outline_width_px") >= 0
                    or doc.object_get(args_node, "cel_outline_color") >= 0
                    or doc.object_get(args_node, "cel_rim_color") >= 0
                    or doc.object_get(args_node, "cel_hair_halo") >= 0
                )
                nd.shading_mode = SHADING_STYLIZED_VFX if (has_vfx_arg and not has_cel_arg) else SHADING_NPR_CEL

            var cst_node = doc.object_get(args_node, "cel_shadow_tint")
            if cst_node >= 0:
                var r_cst = _parse_vec3_arg(doc, cst_node, nd.cel_shadow_tint)
                if not r_cst[0]:
                    return (True, '{"ok":false,"error":"invalid cel_shadow_tint"}')
                nd.cel_shadow_tint = r_cst[1]

            var cow_node = doc.object_get(args_node, "cel_outline_width_px")
            if cow_node >= 0:
                var cow_r = _parse_finite_f32_arg(doc, cow_node, nd.cel_outline_width_px)
                if not cow_r[0]:
                    return (True, '{"ok":false,"error":"invalid cel_outline_width_px"}')
                nd.cel_outline_width_px = max(Float32(0.0), min(Float32(24.0), cow_r[1]))

            var coc_node = doc.object_get(args_node, "cel_outline_color")
            if coc_node >= 0:
                var r_coc = _parse_vec3_arg(doc, coc_node, nd.cel_outline_color)
                if not r_coc[0]:
                    return (True, '{"ok":false,"error":"invalid cel_outline_color"}')
                nd.cel_outline_color = r_coc[1]

            var crc_node = doc.object_get(args_node, "cel_rim_color")
            if crc_node >= 0:
                var r_crc = _parse_vec3_arg(doc, crc_node, nd.cel_rim_color)
                if not r_crc[0]:
                    return (True, '{"ok":false,"error":"invalid cel_rim_color"}')
                nd.cel_rim_color = r_crc[1]

            var chh_node = doc.object_get(args_node, "cel_hair_halo")
            if chh_node >= 0:
                var chh_r = _parse_finite_f32_arg(doc, chh_node, nd.cel_hair_halo)
                if not chh_r[0]:
                    return (True, '{"ok":false,"error":"invalid cel_hair_halo"}')
                nd.cel_hair_halo = max(Float32(0.0), chh_r[1])

            var ver_node = doc.object_get(args_node, "vfx_erosion")
            if ver_node >= 0:
                var ver_r = _parse_finite_f32_arg(doc, ver_node, nd.vfx_erosion)
                if not ver_r[0]:
                    return (True, '{"ok":false,"error":"invalid vfx_erosion"}')
                nd.vfx_erosion = max(Float32(0.0), min(Float32(1.0), ver_r[1]))

            var vss_node = doc.object_get(args_node, "vfx_scroll_speed")
            if vss_node >= 0:
                var vss_r = _parse_finite_f32_arg(doc, vss_node, nd.vfx_scroll_speed)
                if not vss_r[0]:
                    return (True, '{"ok":false,"error":"invalid vfx_scroll_speed"}')
                nd.vfx_scroll_speed = vss_r[1]

            var vcc_node = doc.object_get(args_node, "vfx_core_color")
            if vcc_node >= 0:
                var r_vcc = _parse_vec3_arg(doc, vcc_node, nd.vfx_core_color)
                if not r_vcc[0]:
                    return (True, '{"ok":false,"error":"invalid vfx_core_color"}')
                nd.vfx_core_color = r_vcc[1]

            var vec_node = doc.object_get(args_node, "vfx_edge_color")
            if vec_node >= 0:
                var r_vec = _parse_vec3_arg(doc, vec_node, nd.vfx_edge_color)
                if not r_vec[0]:
                    return (True, '{"ok":false,"error":"invalid vfx_edge_color"}')
                nd.vfx_edge_color = r_vec[1]

            var ash_node = doc.object_get(args_node, "anim_step_hz")
            if ash_node >= 0:
                var ash_r = _parse_finite_f32_arg(doc, ash_node, nd.anim_step_hz)
                if not ash_r[0]:
                    return (True, '{"ok":false,"error":"invalid anim_step_hz"}')
                nd.anim_step_hz = max(Float32(0.0), ash_r[1])

            var sms_node = doc.object_get(args_node, "smear_stretch")
            if sms_node >= 0:
                var sms_r = _parse_finite_f32_arg(doc, sms_node, nd.smear_stretch)
                if not sms_r[0]:
                    return (True, '{"ok":false,"error":"invalid smear_stretch"}')
                nd.smear_stretch = max(Float32(0.55), min(Float32(3.2), sms_r[1]))

            var ckey = UInt64(max(0, doc.integer(doc.object_get(args_node, "coalesce_key"), 0)))
            _ = studio.commit_node_edit(eid, nd^, "MCP Configure NPR/VFX", ckey)
            ref ent_after = studio.entities[eid]
            return (
                False,
                '{"ok":true,"entity_id":' + String(eid)
                + ',"shading_mode":' + json_quote(_shading_mode_to_string(ent_after.shading_mode))
                + ',"shading_mode_id":' + String(ent_after.shading_mode)
                + ',"cel_outline_width_px":' + _fmt_json_f64(Float64(ent_after.cel_outline_width_px))
                + ',"vfx_erosion":' + _fmt_json_f64(Float64(ent_after.vfx_erosion))
                + ',"anim_step_hz":' + _fmt_json_f64(Float64(ent_after.anim_step_hz))
                + ',"smear_stretch":' + _fmt_json_f64(Float64(ent_after.smear_stretch))
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 14. render.trigger_post_fx
        if tool_name == "render.trigger_post_fx":
            if doc.boolean(doc.object_get(args_node, "clear"), False):
                studio.preview_impact_blend = Float32(0.0)
                studio.preview_impact_invert = False
                studio.preview_shockwave_active = False
                studio.preview_shockwave_radius = Float32(0.22)
                studio.stepped_clock.hitstop_remaining_sec = Float32(0.0)

            var ib_node = doc.object_get(args_node, "impact_blend")
            if ib_node >= 0:
                var ib_r = _parse_finite_f32_arg(doc, ib_node, studio.preview_impact_blend)
                if not ib_r[0]:
                    return (True, '{"ok":false,"error":"invalid impact_blend"}')
                studio.preview_impact_blend = max(Float32(0.0), min(Float32(1.0), ib_r[1]))

            var ii_node = doc.object_get(args_node, "impact_invert")
            if ii_node >= 0 and doc.nodes[ii_node].kind == 1:
                studio.preview_impact_invert = doc.boolean(ii_node)

            var sa_node = doc.object_get(args_node, "shockwave_active")
            if sa_node >= 0 and doc.nodes[sa_node].kind == 1:
                studio.preview_shockwave_active = doc.boolean(sa_node)

            var sr_node = doc.object_get(args_node, "shockwave_radius")
            if sr_node >= 0:
                var sr_r = _parse_finite_f32_arg(doc, sr_node, studio.preview_shockwave_radius)
                if not sr_r[0]:
                    return (True, '{"ok":false,"error":"invalid shockwave_radius"}')
                studio.preview_shockwave_radius = max(Float32(0.002), min(Float32(2.0), sr_r[1]))

            var hs_node = doc.object_get(args_node, "hitstop_sec")
            if hs_node >= 0:
                var hs_r = _parse_finite_f32_arg(doc, hs_node, Float32(0.0))
                if not hs_r[0]:
                    return (True, '{"ok":false,"error":"invalid hitstop_sec"}')
                var hs_val = hs_r[1]
                if hs_val <= Float32(0.0):
                    studio.stepped_clock.hitstop_remaining_sec = Float32(0.0)
                else:
                    studio.stepped_clock.trigger_hitstop(hs_val)

            if has_renderer and ren_ptr != 0:
                ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
                if studio.preview_impact_blend > Float32(0.0):
                    ren.set_impact_frame(
                        AaaImpactFrameParams(
                            blend=studio.preview_impact_blend,
                            invert_polarity=studio.preview_impact_invert,
                        )
                    )
                else:
                    ren.clear_impact_frame()
                if studio.preview_shockwave_active:
                    ren.submit_shockwave(
                        AaaShockwaveRing(
                            center_u=Float32(0.5),
                            center_v=Float32(0.5),
                            radius_uv=studio.preview_shockwave_radius,
                        )
                    )

            studio.invalidate_capture_cache()
            return (
                False,
                '{"ok":true,"impact_blend":' + _fmt_json_f64(Float64(studio.preview_impact_blend))
                + ',"impact_invert":' + ("true" if studio.preview_impact_invert else "false")
                + ',"shockwave_active":' + ("true" if studio.preview_shockwave_active else "false")
                + ',"shockwave_radius":' + _fmt_json_f64(Float64(studio.preview_shockwave_radius))
                + ',"hitstop_remaining_sec":' + _fmt_json_f64(Float64(studio.stepped_clock.hitstop_remaining_sec))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 15. scene.save
        if tool_name == "scene.save":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"scene.save requires PIE to be stopped (PIE is active)"}')
            var raw_path = _first_str_arg(doc, args_node, "path", "scene_path", "file_path")
            if raw_path.byte_length() == 0:
                return (True, '{"ok":false,"error":"path string is required"}')
            var safe_path: String
            var rel_path: String
            try:
                var san = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_path, allow_root_dir=False)
                safe_path = san[0]
                rel_path = san[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}")
            if not _has_valid_scene_ext_and_stem(safe_path):
                return (True, '{"ok":false,"error":"scene path must have a non-empty filename ending with .flscn or .flscnb"}')
            if is_directory(safe_path, follow_symlinks=True):
                return (True, '{"ok":false,"error":"scene path is a directory"}')
            if not studio.save_scene_file(safe_path):
                return (True, '{"ok":false,"error":"failed to save scene file"}')
            return (
                False,
                '{"ok":true,"path":' + json_quote(rel_path)
                + ',"entity_count":' + String(studio.live_entity_count())
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 16. scene.load
        if tool_name == "scene.load":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"scene.load requires PIE to be stopped (PIE is active)"}')
            var raw_path = _first_str_arg(doc, args_node, "path", "scene_path", "file_path")
            if raw_path.byte_length() == 0:
                return (True, '{"ok":false,"error":"path string is required"}')
            var safe_path: String
            var rel_path: String
            try:
                var san = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_path, allow_root_dir=False)
                safe_path = san[0]
                rel_path = san[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}")
            if not _has_valid_scene_ext_and_stem(safe_path):
                return (True, '{"ok":false,"error":"scene path must have a non-empty filename ending with .flscn or .flscnb"}')
            if is_directory(safe_path, follow_symlinks=True):
                return (True, '{"ok":false,"error":"scene path is a directory"}')
            var raw_bytes = read_bytes(safe_path)
            if len(raw_bytes) == 0:
                return (True, '{"ok":false,"error":"scene file missing or empty"}')
            if not studio.load_scene_file(safe_path):
                return (True, '{"ok":false,"error":"failed to parse or load scene file"}')
            return (
                False,
                '{"ok":true,"path":' + json_quote(rel_path)
                + ',"entity_count":' + String(studio.live_entity_count())
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 17. scene.set_entity_enabled
        if tool_name == "scene.set_entity_enabled":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"scene.set_entity_enabled requires PIE to be stopped (PIE is active)"}')
            var eid_node = doc.object_get(args_node, "entity_id")
            var en_node = doc.object_get(args_node, "enabled")
            var eid_parsed = _parse_strict_json_int(doc, eid_node)
            if not eid_parsed[0]:
                return (True, '{"ok":false,"error":"integer entity_id is required"}')
            if en_node < 0 or doc.nodes[en_node].kind != 1:
                return (True, '{"ok":false,"error":"boolean enabled is required"}')
            var eid = eid_parsed[1]
            if eid < 0 or eid >= len(studio.entities) or not studio.entities[eid].alive:
                return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
            var enabled = doc.boolean(en_node, True)
            var nd = studio.entities[eid].copy()
            # The Inspector's Enabled switch (SMET meta `enabled`): gameplay/colliders off and the mesh
            # hidden, while the separate Visible switch keeps its own value.
            nd.enabled = enabled
            var ckey = UInt64(max(0, doc.integer(doc.object_get(args_node, "coalesce_key"), 0)))
            if not studio.commit_node_edit(eid, nd^, "MCP Set Entity Enabled", ckey):
                return (True, '{"ok":false,"error":"failed to update entity enabled state"}')
            return (
                False,
                '{"ok":true,"entity_id":' + String(eid)
                + ',"enabled":' + ("true" if studio.entities[eid].enabled else "false")
                + ',"visible":' + ("true" if studio.entities[eid].visible else "false")
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 18. entity.set_transform
        if tool_name == "entity.set_transform":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"entity.set_transform requires PIE to be stopped (PIE is active)"}')
            var eid_node = doc.object_get(args_node, "entity_id")
            var eid_parsed = _parse_strict_json_int(doc, eid_node)
            if not eid_parsed[0]:
                return (True, '{"ok":false,"error":"integer entity_id is required"}')
            var eid = eid_parsed[1]
            if eid < 0 or eid >= len(studio.entities) or not studio.entities[eid].alive:
                return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')

            var p_node = doc.object_get(args_node, "position")
            var r_node = doc.object_get(args_node, "rotation")
            var s_node = doc.object_get(args_node, "scale")
            if p_node < 0 and r_node < 0 and s_node < 0:
                return (True, '{"ok":false,"error":"at least one of position, rotation, or scale is required"}')

            var pos = studio.entities[eid].translation
            var rot = studio.entities[eid].rotation
            var scl = studio.entities[eid].scale

            if p_node >= 0:
                var pr = _parse_vec3_arg(doc, p_node, pos)
                if not pr[0]:
                    return (True, '{"ok":false,"error":"invalid position (expected 3 finite numbers)"}')
                pos = pr[1]
            if r_node >= 0:
                var rr = _parse_quat4_arg(doc, r_node, rot)
                if not rr[0]:
                    return (True, '{"ok":false,"error":"invalid rotation (expected 4 finite numbers [x,y,z,w])"}')
                rot = rr[1]
            if s_node >= 0:
                var sr = _parse_vec3_arg(doc, s_node, scl)
                if not sr[0]:
                    return (True, '{"ok":false,"error":"invalid scale (expected 3 finite numbers)"}')
                scl = sr[1]

            var ckey = UInt64(max(0, doc.integer(doc.object_get(args_node, "coalesce_key"), 0)))
            if not studio.set_entity_transform(eid, pos, rot, scl, coalesce_key=ckey):
                return (True, '{"ok":false,"error":"failed to apply entity transform"}')
            return (
                False,
                '{"ok":true,"entity_id":' + String(eid)
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 19. asset.import
        if tool_name == "asset.import":
            var raw_src = _first_str_arg(doc, args_node, "source_path", "src_path", "path")
            var raw_dst = _first_str_arg(doc, args_node, "dest_path", "rel_path", "target_path")
            if raw_src.byte_length() == 0:
                return (True, '{"ok":false,"error":"source_path or path is required"}')
            if _has_forbidden_path_bytes(raw_src):
                return (True, '{"ok":false,"error":"forbidden byte in source path"}')
            try:
                _ = _split_and_reject_dotdot(raw_src)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected source_path: " + String(e)) + "}")

            if raw_dst.byte_length() == 0:
                if raw_src.startswith("/"):
                    return (True, '{"ok":false,"error":"dest_path is required when importing from absolute source_path"}')
                raw_dst = raw_src

            var abs_dst: String
            var rel_dst: String
            try:
                var san_dst = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_dst, allow_root_dir=False)
                abs_dst = san_dst[0]
                rel_dst = san_dst[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected dest_path: " + String(e)) + "}")

            var lower_dst = FlintStudioState._ascii_lower(rel_dst)
            if not _is_supported_asset_ext(lower_dst):
                return (True, '{"ok":false,"error":' + json_quote("invalid destination asset extension: " + rel_dst) + "}")

            # The source must live in the workspace or in a directory the user allowed for imports
            # (`allow_import_dir` / `FLINT_MCP_IMPORT_DIRS`); it is opened one component at a time
            # with O_NOFOLLOW, so no symlink (anywhere on the path) can redirect the read.
            var abs_src: String
            var src_root = self.workspace_root
            if raw_src.startswith("/"):
                if _is_forbidden_abs_src(raw_src):
                    return (True, '{"ok":false,"error":"forbidden system source path rejected"}')
                abs_src = _normalize_abs_lexical(raw_src)
                if _is_forbidden_abs_src(abs_src) or _abs_path_has_hidden_segment(abs_src):
                    return (True, '{"ok":false,"error":"forbidden system source path rejected"}')
                var lower_src = FlintStudioState._ascii_lower(abs_src)
                if not _is_supported_asset_ext(lower_src):
                    return (True, '{"ok":false,"error":"invalid source asset extension"}')
                var ws_abs = self.workspace_root
                try:
                    ws_abs = _resolve_workspace_root(self.workspace_root)[0]
                except:
                    pass
                var found_root = abs_src.startswith(_strip_trailing_slashes(ws_abs) + "/")
                if found_root:
                    src_root = ws_abs
                else:
                    for di in range(len(self.import_allow_dirs)):
                        ref ad = self.import_allow_dirs[di]
                        if abs_src.startswith(ad + "/") or ad == "/":
                            src_root = ad
                            found_root = True
                            break
                if not found_root:
                    return (
                        True,
                        '{"ok":false,"error":"source_path is outside the workspace and the import allow-list (FLINT_MCP_IMPORT_DIRS)"}',
                    )
            else:
                try:
                    var san_src = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_src, allow_root_dir=False)
                    abs_src = san_src[0]
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected source_path: " + String(e)) + "}")

            var src_read = read_agent_file(src_root, abs_src if raw_src.startswith("/") else raw_src, MCP_MAX_IMPORT_BYTES)
            if src_read[0] == SAFE_FS_MISSING:
                return (True, '{"ok":false,"error":"source asset file not found"}')
            if src_read[0] == SAFE_FS_NOT_REGULAR:
                return (True, '{"ok":false,"error":"source path must be a regular non-symlink file"}')
            if src_read[0] == SAFE_FS_TOO_LARGE:
                return (True, '{"ok":false,"error":"source asset is too large to import"}')
            if src_read[0] != SAFE_FS_OK:
                return (True, '{"ok":false,"error":' + json_quote("source_path rejected: " + src_read[2]) + "}")
            var raw_data = src_read[1].copy()
            var vres = FlintStudioState._validate_asset_payload(lower_dst, raw_data)
            if not vres[0]:
                return (True, '{"ok":false,"error":' + json_quote("asset validation failed: " + vres[1]) + "}")

            if abs_src != abs_dst:
                # Durable, confined replace: parents are created below the workspace without following
                # symlinks, then `.tmp` + fsync + rename + dir fsync, so a crash never leaves a torn asset.
                var dst_cp: ConfinedPath
                try:
                    dst_cp = resolve_confined_path(self.workspace_root, rel_dst)
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected dest_path: " + String(e)) + "}")
                var wr = write_confined_durable_bytes(dst_cp, raw_data)
                if not wr[0]:
                    return (True, '{"ok":false,"error":' + json_quote("failed to write imported asset: " + wr[1]) + "}")

            if assets.loose_root.byte_length() == 0:
                assets.loose_root = self.workspace_root
            assets.index_loose_directory()
            _ = assets._hot_reload_path(rel_dst)
            var app_srv = studio.app.resources.get_ptr_mut[AssetServer]()
            if app_srv:
                if app_srv.value()[].loose_root.byte_length() == 0:
                    app_srv.value()[].loose_root = self.workspace_root
                app_srv.value()[].index_loose_directory()
                _ = app_srv.value()[]._hot_reload_path(rel_dst)
            studio.asset_browser_scanned = False

            var kind = FlintStudioState._asset_kind_for_ext(lower_dst)
            var aref = AssetRef.from_path(rel_dst, kind)
            return (
                False,
                '{"ok":true,"rel_path":' + json_quote(rel_dst)
                + ',"path":' + json_quote(rel_dst)
                + ',"bytes":' + String(len(raw_data))
                + ',"asset_ref":' + aref.write_json() + "}",
            )

        # 20. asset.list
        if tool_name == "asset.list":
            var raw_dir = doc.text(doc.object_get(args_node, "dir"), "assets")
            if raw_dir.byte_length() == 0:
                raw_dir = "assets"
            var abs_dir: String
            var rel_dir: String
            try:
                var san_dir = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_dir, allow_root_dir=True)
                abs_dir = san_dir[0]
                rel_dir = san_dir[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected dir: " + String(e)) + "}")

            if not is_directory(abs_dir, follow_symlinks=False):
                return (False, '{"ok":true,"count":0,"assets":[]}')

            var found_rels = List[String]()
            var dir_stack = List[String]()
            var rel_stack = List[String]()
            var depth_stack = List[Int]()
            dir_stack.append(abs_dir)
            rel_stack.append(rel_dir)
            depth_stack.append(0)
            while len(dir_stack) > 0:
                var cur_d = dir_stack.pop()
                var cur_r = rel_stack.pop()
                var cur_depth = depth_stack.pop()
                var names = list_directory(cur_d)
                for nm in names:
                    if (
                        nm == "."
                        or nm == ".."
                        or nm == ".git"
                        or nm == "build"
                        or nm == ".pixi"
                        or nm == "__pycache__"
                        or nm == ".agents"
                        or nm == "scenes"
                        or nm == "flint.toml"
                        or nm.endswith(".flmeta")
                    ):
                        continue
                    var full = cur_d + "/" + nm
                    if is_symlink(full):
                        continue
                    var rpath = (cur_r + "/" + nm) if cur_r.byte_length() > 0 else nm
                    if is_directory(full, follow_symlinks=False):
                        if cur_depth < 16:
                            dir_stack.append(full)
                            rel_stack.append(rpath)
                            depth_stack.append(cur_depth + 1)
                    else:
                        var low_nm = FlintStudioState._ascii_lower(nm)
                        if (
                            _is_supported_asset_ext(low_nm)
                            and not low_nm.endswith(".flscn")
                            and not low_nm.endswith(".flscnb")
                            and not low_nm.endswith(".flscene")
                        ):
                            found_rels.append(rpath)

            for i in range(1, len(found_rels)):
                var k = found_rels[i]
                var j = i - 1
                while j >= 0 and found_rels[j] > k:
                    found_rels[j + 1] = found_rels[j]
                    j -= 1
                found_rels[j + 1] = k

            var arr_json = String("[")
            for i in range(len(found_rels)):
                if i > 0:
                    arr_json += ","
                var rp = found_rels[i]
                var sz = file_size(self.workspace_root + "/" + rp)
                arr_json += (
                    '{"rel_path":' + json_quote(rp)
                    + ',"path":' + json_quote(rp)
                    + ',"bytes":' + String(max(0, sz)) + "}"
                )
            arr_json += "]"
            return (
                False,
                '{"ok":true,"count":' + String(len(found_rels))
                + ',"assets":' + arr_json + "}",
            )

        # 21. material.assign
        if tool_name == "material.assign":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"material.assign requires PIE to be stopped (PIE is active)"}')
            var eid_parsed = _parse_strict_json_int(doc, doc.object_get(args_node, "entity_id"))
            if not eid_parsed[0]:
                return (True, '{"ok":false,"error":"integer entity_id is required"}')
            var eid = eid_parsed[1]
            if not studio.is_alive_id(eid):
                return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
            var raw_mat = _first_str_arg(doc, args_node, "material_path", "path", "asset_path")
            if raw_mat.byte_length() == 0:
                return (True, '{"ok":false,"error":"material_path string is required"}')
            var abs_mat: String
            var rel_mat: String
            try:
                var san_mat = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_mat, allow_root_dir=False)
                abs_mat = san_mat[0]
                rel_mat = san_mat[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected material_path: " + String(e)) + "}")
            if not FlintStudioState._ascii_lower(rel_mat).endswith(".flmat"):
                return (True, '{"ok":false,"error":"material_path must end with .flmat"}')

            var ls = _lstat_mode_uid(abs_mat)
            if not ls[0] or (ls[1] & _S_IFMT) != UInt32(0o100000):
                return (True, '{"ok":false,"error":"material file not found"}')
            var raw_bytes = read_bytes(abs_mat)
            if len(raw_bytes) == 0:
                return (True, '{"ok":false,"error":"empty material file"}')
            try:
                _ = load_flmat_bytes(raw_bytes)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("invalid .flmat payload: " + String(e)) + "}")

            if not studio._assign_flmat_to_entity(eid, rel_mat):
                return (True, '{"ok":false,"error":"failed to assign material"}')
            return (
                False,
                '{"ok":true,"entity_id":' + String(eid)
                + ',"material_path":' + json_quote(rel_mat)
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 22. prefab.spawn
        if tool_name == "prefab.spawn":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"prefab.spawn requires PIE to be stopped (PIE is active)"}')
            var raw_pf = _first_str_arg(doc, args_node, "prefab_path", "path", "asset_path")
            if raw_pf.byte_length() == 0:
                return (True, '{"ok":false,"error":"prefab_path string is required"}')
            var p_node = doc.object_get(args_node, "position")
            var r_node = doc.object_get(args_node, "rotation")
            var s_node = doc.object_get(args_node, "scale")
            var p_res = _parse_vec3_arg(doc, p_node, Vec3(0.0, 0.0, 0.0))
            var r_res = _parse_quat_arg(doc, r_node, Quat(0.0, 0.0, 0.0, 1.0))
            var s_res = _parse_vec3_arg(doc, s_node, Vec3(1.0, 1.0, 1.0))
            if not (p_res[0] and r_res[0] and s_res[0]):
                return (True, '{"ok":false,"error":"invalid transform argument in prefab.spawn"}')

            var abs_pf: String
            var rel_pf: String
            try:
                var san_pf = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_pf, allow_root_dir=False)
                abs_pf = san_pf[0]
                rel_pf = san_pf[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected prefab_path: " + String(e)) + "}")

            var ls = _lstat_mode_uid(abs_pf)
            if not ls[0] or (ls[1] & _S_IFMT) != UInt32(0o100000):
                return (True, '{"ok":false,"error":"prefab file not found"}')
            var raw_bytes = read_bytes(abs_pf)
            if len(raw_bytes) == 0:
                return (True, '{"ok":false,"error":"empty prefab file"}')
            var pf: Prefab
            try:
                pf = load_flprefab_bytes(raw_bytes)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("invalid .flprefab payload: " + String(e)) + "}")
            if len(pf.nodes) == 0:
                return (True, '{"ok":false,"error":"prefab contains zero nodes"}')

            var before_blob = studio._capture_world_blob()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var spawned: List[Entity]
            try:
                spawned = pf.instantiate(studio.app.world, studio.registry)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("prefab instantiate failed: " + String(e)) + "}")
            if len(spawned) == 0:
                return (True, '{"ok":false,"error":"prefab instantiated zero entities"}')

            var pf_ref = AssetRef.from_path(rel_pf, ASSET_KIND_RAW)
            var aff = List[Int]()
            var eids_json = String("[")
            for si in range(len(spawned)):
                var se = spawned[si]
                var seid = Int(se.index)
                aff.append(seid)
                if si > 0:
                    eids_json += ","
                eids_json += String(seid)
                var nname = pf.nodes[si].name if si < len(pf.nodes) else (pf.name + "_" + String(si))
                if not studio.app.world.has[StudioEntityMetaComponent](se):
                    _ = studio.app.world.insert[StudioEntityMetaComponent](se, StudioEntityMetaComponent(name=nname))
                if not studio.app.world.has[StudioStyleComponent](se):
                    _ = studio.app.world.insert[StudioStyleComponent](se, StudioStyleComponent())
                if si < len(pf.nodes) and pf.nodes[si].parent_slot < 0:
                    var lt_opt = studio.app.world.get_ptr_mut[LocalTransform](se)
                    if lt_opt:
                        if p_node >= 0:
                            lt_opt.value()[unsafe_offset=0].translation = p_res[1]
                        if r_node >= 0:
                            lt_opt.value()[unsafe_offset=0].rotation = r_res[1]
                        if s_node >= 0:
                            lt_opt.value()[unsafe_offset=0].scale = s_res[1]
                    else:
                        _ = studio.app.world.insert[LocalTransform](se, LocalTransform(p_res[1], r_res[1], s_res[1]))
                var lt_cur = studio.app.world.get[LocalTransform](se) if studio.app.world.has[LocalTransform](se) else LocalTransform()
                var gt_cur = GlobalTransform.from_local(lt_cur)
                if not studio.app.world.has[GlobalTransform](se):
                    _ = studio.app.world.insert[GlobalTransform](se, gt_cur.copy())
                if not studio.app.world.has[PrevGlobalTransform](se):
                    _ = studio.app.world.insert[PrevGlobalTransform](se, PrevGlobalTransform(gt_cur^))
                if si == 0 and not studio.app.world.has[PrefabInstanceComponent](se):
                    _ = studio.app.world.insert[PrefabInstanceComponent](se, PrefabInstanceComponent(pf.name, pf_ref.copy(), 0))
            eids_json += "]"

            var root_eid = Int(spawned[0].index)
            studio._sync_ecs_and_physics()
            studio._record_world_tx(
                TX_SPAWN_ENTITY, root_eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "MCP Spawn Prefab " + pf.name
            )
            return (
                False,
                '{"ok":true,"entity_id":' + String(root_eid)
                + ',"entity_ids":' + eids_json
                + ',"name":' + json_quote(pf.name)
                + ',"prefab_path":' + json_quote(rel_pf)
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 23. physics.trigger_events
        if tool_name == "physics.trigger_events":
            if studio.pie.mode == PIE_STOPPED:
                return (True, '{"ok":false,"error":"physics.trigger_events requires an active PIE session (PIE is stopped)"}')
            var filter_eid = -1
            if args_node >= 0:
                if doc.nodes[args_node].kind != 5:
                    return (True, '{"ok":false,"error":"arguments must be a JSON object"}')
                var eid_node = doc.object_get(args_node, "entity_id")
                if eid_node >= 0:
                    var parsed_eid = _parse_strict_json_int(doc, eid_node)
                    if not parsed_eid[0] or not studio.is_alive_id(parsed_eid[1]):
                        return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
                    filter_eid = parsed_eid[1]

            studio._capture_pie_trigger_events()
            if self.trigger_event_cursor > studio._pie_trigger_buffer.total_seq:
                self.trigger_event_cursor = 0
            var evs = studio._pie_trigger_buffer.read_since(self.trigger_event_cursor)
            var evs_json = String("[")
            var cnt = 0
            for i in range(len(evs)):
                ref ev = evs[i]
                var trig_eid = ev.trigger_entity_id
                var body_eid = ev.entity_id
                if filter_eid >= 0 and trig_eid != filter_eid and body_eid != filter_eid:
                    continue
                var kind_s = String("unknown")
                if ev.kind == TRIGGER_ENTER:
                    kind_s = "enter"
                elif ev.kind == TRIGGER_STAY:
                    kind_s = "stay"
                elif ev.kind == TRIGGER_EXIT:
                    kind_s = "exit"
                if cnt > 0:
                    evs_json += ","
                evs_json += (
                    '{"kind":' + json_quote(kind_s)
                    + ',"trigger_id":' + String(ev.trigger_id)
                    + ',"body_id":' + String(ev.body_id)
                    + ',"trigger_entity_id":' + String(trig_eid)
                    + ',"entity_id":' + String(body_eid)
                    + ',"point":' + _fmt_vec3_json(ev.point) + "}"
                )
                cnt += 1
            evs_json += "]"
            return (False, '{"ok":true,"count":' + String(cnt) + ',"events":' + evs_json + "}")

        # 24. anim.set_state
        if tool_name == "anim.set_state":
            if studio.pie.mode == PIE_STOPPED:
                return (True, '{"ok":false,"error":"anim.set_state requires an active PIE session (PIE is stopped)"}')
            if args_node < 0 or doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments object is required"}')
            var eid_node = doc.object_get(args_node, "entity_id")
            var parsed_eid = _parse_strict_json_int(doc, eid_node)
            if not parsed_eid[0]:
                return (True, '{"ok":false,"error":"invalid entity_id"}')
            var eid = parsed_eid[1]
            var ent = studio.resolve_entity(eid)
            if not ent.valid():
                return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
            var state = _first_str_arg(doc, args_node, "state", "state_name", "clip")
            if state.byte_length() == 0:
                return (True, '{"ok":false,"error":"non-empty state string is required"}')

            var spd_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "speed"), Float32(1.0))
            if not spd_res[0]:
                return (True, '{"ok":false,"error":"speed must be a finite number"}')
            var pl_node = doc.object_get(args_node, "playing")
            if pl_node >= 0 and doc.nodes[pl_node].kind != 1:
                return (True, '{"ok":false,"error":"playing must be a boolean"}')
            var lp_node = doc.object_get(args_node, "loop")
            if lp_node >= 0 and doc.nodes[lp_node].kind != 1:
                return (True, '{"ok":false,"error":"loop must be a boolean"}')
            var playing = doc.boolean(pl_node, True)
            var loop = doc.boolean(lp_node, True)

            if not studio.app.world.has[AnimatorComponent](ent):
                _ = studio.app.world.insert[AnimatorComponent](
                    ent,
                    AnimatorComponent(clip_name=state, playing=playing, loop=loop, speed=spd_res[1]),
                )
            var clip_idx = -1
            var ac_opt = studio.app.world.get_ptr_mut[AnimatorComponent](ent)
            if ac_opt:
                ref ac = ac_opt.value()[unsafe_offset=0]
                ac.clip_name = state
                ac.playing = playing
                ac.loop = loop
                ac.speed = spd_res[1]
                ac.time = Float32(0.0)
                var ac_cache = studio.app.resources.get_ptr[AnimAssetCache]()
                if ac_cache:
                    ref cache = ac_cache.value()[unsafe_offset=0]
                    var st_low = FlintStudioState._ascii_lower(state)
                    var matched_graph_state = False
                    if ac.graph_id != 0:
                        var gi = cache.find_graph(ac.graph_id)
                        if gi >= 0:
                            for si in range(len(cache.graphs[gi].states)):
                                var sname = cache.graphs[gi].states[si].name
                                if sname == state or FlintStudioState._ascii_lower(sname) == st_low:
                                    ac.animator.set_manual_state(si)
                                    matched_graph_state = True
                                    break
                    if not matched_graph_state and ac.animator.configured():
                        for si in range(len(ac.animator.graph.states)):
                            var sname = ac.animator.graph.states[si].name
                            if sname == state or FlintStudioState._ascii_lower(sname) == st_low:
                                ac.animator.set_manual_state(si)
                                matched_graph_state = True
                                break
                    if not matched_graph_state:
                        ac.animator.clear_manual_state()
                    var sk_opt = studio.app.world.get_ptr[SkeletonComponent](ent)
                    if sk_opt and sk_opt.value()[unsafe_offset=0].model_id != 0:
                        var mi = cache.find_model(sk_opt.value()[unsafe_offset=0].model_id)
                        if mi >= 0:
                            ref mdl = cache.models[mi]
                            for ci in range(len(mdl.animations)):
                                var cname = mdl.animations[ci].name
                                if cname == state or FlintStudioState._ascii_lower(cname) == st_low:
                                    ac.clip_index = ci
                                    break
                clip_idx = ac.clip_index
            studio._sync_compat_view()
            return (
                False,
                '{"ok":true,"entity_id":' + String(eid)
                + ',"state":' + json_quote(state)
                + ',"playing":' + ("true" if playing else "false")
                + ',"clip_index":' + String(clip_idx) + "}",
            )

        # 25. audio.play
        if tool_name == "audio.play":
            if studio.pie.mode == PIE_STOPPED:
                return (True, '{"ok":false,"error":"audio.play requires an active PIE session (PIE is stopped)"}')
            if args_node < 0 or doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments object is required"}')
            var raw_path = _first_str_arg(doc, args_node, "asset_path", "path", "sound")
            if raw_path.byte_length() == 0:
                raw_path = _first_str_arg(doc, args_node, "clip")
            if raw_path.byte_length() == 0:
                return (True, '{"ok":false,"error":"asset_path is required"}')
            var abs_path: String
            var rel_path: String
            try:
                var san = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_path, allow_root_dir=False)
                abs_path = san[0]
                rel_path = san[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

            var st = _lstat_mode_uid(abs_path)
            if not st[0] or (st[1] & _S_IFMT) != UInt32(0o100000):
                return (True, '{"ok":false,"error":"audio file does not exist or is not a regular file"}')
            var lower_rel = FlintStudioState._ascii_lower(rel_path)
            if not (lower_rel.endswith(".wav") or lower_rel.endswith(".qoa")):
                return (True, '{"ok":false,"error":"audio.play supports only .wav and .qoa files"}')

            var vol_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "volume"), Float32(1.0))
            if not vol_res[0]:
                return (True, '{"ok":false,"error":"volume must be a finite number"}')
            var pch_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "pitch"), Float32(1.0))
            if not pch_res[0]:
                return (True, '{"ok":false,"error":"pitch must be a finite number"}')
            var lp_node = doc.object_get(args_node, "looping")
            if lp_node >= 0 and doc.nodes[lp_node].kind != 1:
                return (True, '{"ok":false,"error":"looping must be a boolean"}')
            var looping = doc.boolean(lp_node, False)
            var pos_node = doc.object_get(args_node, "position")
            var pos_res = _parse_vec3_arg(doc, pos_node, Vec3())
            if not pos_res[0]:
                return (True, '{"ok":false,"error":"position must be a 3-element finite numeric array"}')

            var aud_opt = studio.app.resources.get_ptr_mut[AudioServer]()
            if not aud_opt:
                return (True, '{"ok":false,"error":"AudioServer resource unavailable"}')
            ref aud_srv = aud_opt.value()[unsafe_offset=0]
            var aid = aud_srv.load_audio_cached(abs_path)
            if aid < 0:
                return (True, '{"ok":false,"error":"failed to decode audio file"}')
            var vol = max(Float32(0.0), min(Float32(4.0), vol_res[1]))
            var pch = max(Float32(0.1), min(Float32(4.0), pch_res[1]))
            var h = (
                aud_srv.play_3d(aid, pos_res[1], Vec3(), vol, pch, BUS_SFX, looping)
                if pos_node >= 0
                else aud_srv.play_2d(aid, vol, pch, Float32(0.0), BUS_SFX, looping)
            )
            return (
                False,
                '{"ok":true,"asset_path":' + json_quote(rel_path)
                + ',"asset_id":' + String(aid)
                + ',"slot":' + String(Int(h.slot))
                + ',"generation":' + String(Int(h.generation)) + "}",
            )

        # 26. nav.query_path
        if tool_name == "nav.query_path":
            if studio.pie.mode == PIE_STOPPED:
                return (True, '{"ok":false,"error":"nav.query_path requires an active PIE session (PIE is stopped)"}')
            if args_node < 0 or doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments object is required"}')
            var start_node = doc.object_get(args_node, "start")
            var goal_node = doc.object_get(args_node, "goal")
            if start_node < 0 or goal_node < 0:
                return (True, '{"ok":false,"error":"start and goal 3-element numeric arrays are required"}')
            var start_res = _parse_vec3_arg(doc, start_node, Vec3())
            var goal_res = _parse_vec3_arg(doc, goal_node, Vec3())
            if not start_res[0] or not goal_res[0]:
                return (True, '{"ok":false,"error":"start and goal must be 3-element finite numeric arrays"}')
            var sr_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "search_radius"), Float32(10.0))
            if not sr_res[0] or sr_res[1] <= Float32(0.0):
                return (True, '{"ok":false,"error":"search_radius must be a positive finite number"}')

            var nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
            if not nav_opt or not nav_opt.value()[unsafe_offset=0].baked or nav_opt.value()[unsafe_offset=0].navmesh.poly_count() == 0:
                _ = studio.bake_navmesh()
                nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
            if not nav_opt:
                return (True, '{"ok":false,"error":"NavPluginStateResource unavailable"}')

            ref nav_state = nav_opt.value()[unsafe_offset=0]
            var path = nav_state.navmesh.find_path(start_res[1], goal_res[1], max(Float32(0.1), sr_res[1]))
            var wps_json = String("[")
            for wi in range(len(path.waypoints)):
                if wi > 0:
                    wps_json += ","
                wps_json += _fmt_vec3_json(path.waypoints[wi])
            wps_json += "]"
            return (
                False,
                '{"ok":true,"found":' + ("true" if path.found else "false")
                + ',"total_length":' + _fmt_json_f64(Float64(path.total_length))
                + ',"poly_count":' + String(nav_state.navmesh.poly_count())
                + ',"waypoints":' + wps_json + "}",
            )

        # 27. project.package
        if tool_name == "project.package":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"project.package requires PIE to be stopped (PIE is active)"}')
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')

            var raw_out = String("dist/package")
            var out_node = doc.object_get(args_node, "output_dir") if args_node >= 0 else -1
            if out_node < 0 and args_node >= 0:
                out_node = doc.object_get(args_node, "out_dir")
            if out_node >= 0:
                if doc.nodes[out_node].kind != 3:
                    return (True, '{"ok":false,"error":"output_dir must be a string"}')
                raw_out = doc.text(out_node, "")
                if raw_out.byte_length() == 0:
                    return (True, '{"ok":false,"error":"output_dir must be non-empty"}')

            var abs_out: String
            var rel_out: String
            try:
                var san = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_out, allow_root_dir=False)
                abs_out = san[0]
                rel_out = san[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_dir: " + String(e)) + "}")

            var ls = _lstat_mode_uid(abs_out)
            if ls[0] and (ls[1] & _S_IFMT) != _S_IFDIR:
                return (True, '{"ok":false,"error":"output_dir exists and is not a directory"}')

            var profile = String("")
            var prof_node = doc.object_get(args_node, "profile") if args_node >= 0 else -1
            if prof_node >= 0:
                if doc.nodes[prof_node].kind != 3:
                    return (True, '{"ok":false,"error":"profile must be a string"}')
                profile = doc.text(prof_node, "")
                if profile.byte_length() > 0 and not FlintStudioState._is_valid_profile_name(profile):
                    return (True, '{"ok":false,"error":"invalid profile name"}')

            var loose_assets = False
            var loose_node = doc.object_get(args_node, "loose_assets") if args_node >= 0 else -1
            if loose_node >= 0:
                if doc.nodes[loose_node].kind != 1:
                    return (True, '{"ok":false,"error":"loose_assets must be a boolean"}')
                loose_assets = doc.boolean(loose_node, False)

            var target = String("")
            var tgt_node = doc.object_get(args_node, "target") if args_node >= 0 else -1
            if tgt_node >= 0:
                if doc.nodes[tgt_node].kind != 3:
                    return (True, '{"ok":false,"error":"target must be a string"}')
                target = doc.text(tgt_node, "")
                if target.byte_length() > 0:
                    if profile.byte_length() > 0:
                        return (True, '{"ok":false,"error":"cannot specify both profile and target"}')
                    if _has_forbidden_path_bytes(target) or target.startswith("-") or target.startswith("/") or target.find("..") >= 0:
                        return (True, '{"ok":false,"error":"invalid target"}')
                    var is_shorthand = (
                        target == "spark"
                        or target == "world"
                        or target == "studio"
                        or target == "cycles"
                        or target == "kms"
                        or target == "kms3d"
                    )
                    if not is_shorthand:
                        try:
                            _ = _sanitize_workspace_rel_and_abs(self.workspace_root, target, allow_root_dir=False)
                        except e:
                            return (True, '{"ok":false,"error":' + json_quote("invalid target: " + String(e)) + "}")

            var extra = (
                ',"profile":' + json_quote(profile)
                + ',"loose_assets":' + ("true" if loose_assets else "false")
            )
            if self.active_client_key != 0:
                # Socket clients: same `tools/flint.sh package` run, in the background.
                var proj = studio.project_root if studio.project_root.byte_length() > 0 else env_value("FLINT_STUDIO_PROJECT")
                while proj.byte_length() > 1 and proj.endswith("/"):
                    var proj_trim = String(proj[byte = 0 : proj.byte_length() - 1])
                    proj = proj_trim^
                if proj.byte_length() == 0 or not is_directory(proj):
                    return (True, '{"ok":false,"error":"no valid project_root is open"}')
                if target.byte_length() == 0 and file_size(proj + "/flint.toml") < 0:
                    return (True, '{"ok":false,"error":' + json_quote("project flint.toml not found in " + proj) + "}")
                var launcher = _resolve_flint_launcher_path()
                if launcher.byte_length() == 0:
                    return (True, '{"ok":false,"error":"could not locate tools/flint.sh launcher"}')
                var pargv = List[String]()
                pargv.append("/bin/bash")
                pargv.append(launcher)
                pargv.append("package")
                pargv.append("--out")
                pargv.append(abs_out)
                if profile.byte_length() > 0:
                    pargv.append("--profile")
                    pargv.append(profile)
                if loose_assets:
                    pargv.append("--loose-assets")
                if target.byte_length() > 0:
                    pargv.append("--target")
                    pargv.append(target)
                return self._start_async_job(
                    MCP_PENDING_PACKAGE, JOB_KIND_TASK, "project.package", pargv, proj, rel_out, abs_out, extra
                )

            var res = studio.package_project(
                output_dir=abs_out,
                profile=profile,
                loose_assets=loose_assets,
                target=target,
            )
            if not res[0]:
                return (True, '{"ok":false,"error":' + json_quote(res[1]) + "}")
            return (False, self._package_result_json(studio, abs_out, rel_out, extra))

        # 28. code.build_hot_reload
        if tool_name == "code.build_hot_reload":
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')

            var reload_only = False
            if args_node >= 0:
                var ro_node = doc.object_get(args_node, "reload_only")
                if ro_node >= 0:
                    if doc.nodes[ro_node].kind != 1:
                        return (True, '{"ok":false,"error":"reload_only must be a boolean"}')
                    reload_only = doc.boolean(ro_node, False)

            var raw_entry = _first_str_arg(doc, args_node, "entry_path", "entry", "source_path")
            if raw_entry.byte_length() == 0:
                raw_entry = String("src/gameplay.mojo")
            var raw_so = _first_str_arg(doc, args_node, "output_so", "so_path", "output_path")
            if raw_so.byte_length() == 0:
                raw_so = String("build/gameplay.so")

            var abs_entry: String
            var abs_so: String
            var rel_so: String
            try:
                abs_entry = _sanitize_workspace_rel_and_abs(
                    self.workspace_root, raw_entry, allow_root_dir=False
                )[0]
                var so_san = _sanitize_workspace_rel_and_abs(
                    self.workspace_root, raw_so, allow_root_dir=False
                )
                abs_so = so_san[0]
                rel_so = so_san[1]
            except e:
                return (
                    True,
                    '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}",
                )
            # Only build products are written or loaded: a `.so` under `build/`, compiled from a `.mojo`
            # source. Anything else would let a tool call overwrite workspace files (or the toolchain)
            # with compiler output, or `dlopen` an arbitrary library.
            if not rel_so.startswith("build/") or not rel_so.endswith(".so"):
                return (True, '{"ok":false,"error":"output_so must be a .so file under build/"}')
            if not reload_only and not raw_entry.endswith(".mojo"):
                return (True, '{"ok":false,"error":"entry_path must be a .mojo source file"}')

            var opt_level = _first_str_arg(doc, args_node, "opt_level")
            if opt_level.byte_length() == 0:
                opt_level = String("-O1")
            if opt_level != "-O0" and opt_level != "-O1" and opt_level != "-O2" and opt_level != "-O3":
                return (True, '{"ok":false,"error":"opt_level must be one of -O0, -O1, -O2, -O3"}')

            var compiled = False
            var build_ok = True
            var build_output = String("")
            var build_diags = List[Diagnostic]()

            if not reload_only:
                if file_size(abs_entry) <= 0:
                    return (
                        True,
                        '{"ok":false,"compiled":false,"reloaded":false,"error":'
                        + json_quote("entry file not found: " + raw_entry)
                        + "}",
                    )
                var so_parent = parent_directory(abs_so)
                if so_parent.byte_length() > 0 and so_parent != ".":
                    _ = make_dirs(so_parent)
                # The compiler job starts in the downstream project. Resolve the
                # engine checkout in the Studio process before handing paths to it.
                var launcher = _resolve_flint_launcher_path()
                var engine_root = parent_directory(parent_directory(launcher)) if launcher else String(".")
                var engine_src = _realpath_existing(engine_root + "/src")
                if not engine_src[0] or not is_directory(engine_src[1] + "/flint"):
                    engine_src = _realpath_existing("src")
                # The agent may only *name* the toolchain: any other `compiler` value would let a tool call
                # exec an arbitrary binary (`make`, `/usr/bin/env`, ...). The real binary comes from the
                # user's environment (`FLINT_MOJO_BIN`) or the workspace / engine pixi env.
                var req_compiler = _first_str_arg(doc, args_node, "compiler")
                if req_compiler.byte_length() > 0 and req_compiler != "mojo":
                    return (True, '{"ok":false,"error":"compiler must be \\"mojo\\" (other executables are not allowed)"}')
                var compiler = env_now("FLINT_MOJO_BIN")
                if compiler.byte_length() == 0:
                    var ws_mojo = self.workspace_root + "/.pixi/envs/default/bin/mojo"
                    var engine_mojo = _realpath_existing(engine_root + "/.pixi/envs/default/bin/mojo")
                    var cwd_mojo = _realpath_existing(".pixi/envs/default/bin/mojo")
                    if self.workspace_root.byte_length() > 0 and file_size(ws_mojo) > 0:
                        compiler = ws_mojo
                    elif engine_mojo[0]:
                        compiler = engine_mojo[1]
                    elif cwd_mojo[0]:
                        compiler = cwd_mojo[1]
                    else:
                        compiler = String("mojo")
                if _has_forbidden_path_bytes(compiler):
                    return (True, '{"ok":false,"error":"invalid compiler path"}')

                var inc = List[String]()
                var proj_root = self.workspace_root
                try:
                    proj_root = _resolve_workspace_root(self.workspace_root)[0]
                except:
                    pass
                inc.append(proj_root + "/src")
                if engine_src[0] and is_directory(engine_src[1] + "/flint") and proj_root + "/src" != engine_src[1]:
                    inc.append(engine_src[1])

                # Socket clients default to an async build: the UI thread must not stall for a whole
                # compile. The call returns a `build_id`; `code.build_status` finishes the reload.
                # A socket client can never ask for a blocking build: `async:false` would freeze the
                # editor for the whole compile. Only the in-process / stdio client may build inline.
                var want_async = self.active_client_key != 0
                if args_node >= 0 and self.active_client_key == 0:
                    var as_node = doc.object_get(args_node, "async")
                    if as_node >= 0:
                        if doc.nodes[as_node].kind != 1:
                            return (True, '{"ok":false,"error":"async must be a boolean"}')
                        want_async = doc.boolean(as_node, want_async)
                if want_async:
                    if len(self.pending_build_ids) >= MCP_MAX_PENDING_BUILDS:
                        return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"too many builds in flight; poll code.build_status first"}')
                    var ajid = self.build_jobs.start_gameplay_so_build(
                        proj_root, abs_entry, abs_so, inc, compiler=compiler, opt_flag=opt_level, werror=True
                    )
                    if ajid < 0:
                        return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"failed to start mojo build"}')
                    self.pending_build_ids.append(ajid)
                    self.pending_build_rel_so.append(rel_so)
                    self.pending_build_abs_so.append(abs_so)
                    self.pending_build_deadline.append(get_time() + MCP_ASYNC_BUILD_TIMEOUT_SEC)
                    self.pending_build_owner.append(self.active_client_key)
                    self.pending_build_kind.append(MCP_PENDING_GAMEPLAY_BUILD)
                    self.pending_build_extra.append(String(""))
                    return (
                        False,
                        '{"ok":true,"pending":true,"build_id":' + String(ajid)
                        + ',"so_path":' + json_quote(rel_so) + ',"poll":"code.build_status"}',
                    )
                var runner = JobRunner()
                var jid = runner.start_gameplay_so_build(
                    proj_root, abs_entry, abs_so, inc, compiler=compiler, opt_flag=opt_level, werror=True
                )
                if jid < 0:
                    return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"failed to start mojo build"}')
                var deadline = get_time() + 60.0
                var finished = False
                while get_time() < deadline:
                    var done_ids = runner.poll_all()
                    if len(done_ids) > 0:
                        finished = True
                        break
                    _ = external_call["usleep", Int32](UInt32(10000))
                if not finished:
                    _ = runner.cancel(jid)
                    return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"gameplay.so build timed out after 60s"}')
                var jidx = runner.find_index(jid)
                if jidx >= 0:
                    build_ok = runner.jobs[jidx].state == JOB_SUCCEEDED
                    build_output = runner.jobs[jidx].output_text()
                    build_diags = runner.jobs[jidx].diagnostics.copy()
                compiled = build_ok
                self.diagnostics_store.replace_source(DIAG_SRC_BUILD, build_diags)

            return self._finish_gameplay_build(studio, compiled, build_ok, build_output, build_diags, rel_so, abs_so)

        # 28b. code.build_status (async `code.build_hot_reload`)
        if tool_name == "code.build_status":
            var bid_parsed = _parse_strict_json_int(doc, doc.object_get(args_node, "build_id") if args_node >= 0 else -1)
            if not bid_parsed[0]:
                return (True, '{"ok":false,"error":"build_id must be an integer"}')
            var bid = bid_parsed[1]
            # A build belongs to the client that started it: others see it as unknown.
            var done_res = self.finished_build_results.get(bid, String(""))
            if done_res.byte_length() > 0 and self.finished_build_owner.get(bid, -1) == self.active_client_key:
                return (self.finished_build_failed.get(bid, False), done_res)
            var pi = -1
            for k in range(len(self.pending_build_ids)):
                if self.pending_build_ids[k] == bid and self.pending_build_owner[k] == self.active_client_key:
                    pi = k
            if pi < 0:
                return (True, '{"ok":false,"error":"unknown build_id","build_id":' + String(bid) + "}")
            _ = self.build_jobs.poll_all()
            var bj = self.build_jobs.find_index(bid)
            var running = bj >= 0 and self.build_jobs.jobs[bj].is_running()
            if running and get_time() < self.pending_build_deadline[pi]:
                return (
                    False,
                    '{"ok":true,"pending":true,"build_id":' + String(bid)
                    + ',"elapsed_s":' + _fmt_json_f64(self.build_jobs.jobs[bj].elapsed_sec()) + "}",
                )
            var rel_so_b = self.pending_build_rel_so[pi]
            var abs_so_b = self.pending_build_abs_so[pi]
            var kind_b = self.pending_build_kind[pi]
            var extra_b = self.pending_build_extra[pi]
            self._pop_pending(pi)
            var res: Tuple[Bool, String]
            if running:
                # Cancel is non-blocking; `tick_builds` keeps reaping the group until it is gone.
                _ = self.build_jobs.cancel(bid)
                res = (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"job timed out"}')
            elif bj < 0:
                res = (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"build job lost"}')
            elif kind_b == MCP_PENDING_PACKAGE:
                var p_ok = self.build_jobs.jobs[bj].state == JOB_SUCCEEDED
                if p_ok and file_size(abs_so_b + "/run.sh") > 0:
                    res = (False, self._package_result_json(studio, abs_so_b, rel_so_b, extra_b))
                else:
                    var p_out = self.build_jobs.jobs[bj].output_text()
                    var p_tail = String(p_out[byte = max(0, p_out.byte_length() - 2048) : p_out.byte_length()]) if p_out.byte_length() > 0 else String("")
                    var p_msg = "package failed (exit " + String(self.build_jobs.jobs[bj].exit_code) + ")" if not p_ok else String("package finished without executable run.sh")
                    res = (True, '{"ok":false,"error":' + json_quote(p_msg) + ',"log_tail":' + json_quote(p_tail) + "}")
            elif kind_b == MCP_PENDING_COOK:
                var c_ok = self.build_jobs.jobs[bj].state == JOB_SUCCEEDED
                var c_out = self.build_jobs.jobs[bj].output_text()
                var c_tail = String(c_out[byte = max(0, c_out.byte_length() - 2048) : c_out.byte_length()]) if c_out.byte_length() > 0 else String("")
                if c_ok:
                    _ = assets.mount_flpk(abs_so_b)
                var c_rep = _extract_cook_report_fields(c_out)
                res = (
                    not c_ok,
                    '{"ok":' + ("true" if c_ok else "false")
                    + ',"cook_report":{"ok":' + ("true" if c_ok else "false") + c_rep
                    + ',"output_flpk":' + json_quote(rel_so_b) + ',"log_tail":' + json_quote(c_tail) + "}"
                    + ',"mounted_archives":' + String(len(assets.mounts)) + "}",
                )
            else:
                var b_ok = self.build_jobs.jobs[bj].state == JOB_SUCCEEDED
                var b_out = self.build_jobs.jobs[bj].output_text()
                var b_diags = self.build_jobs.jobs[bj].diagnostics.copy()
                self.diagnostics_store.replace_source(DIAG_SRC_BUILD, b_diags)
                res = self._finish_gameplay_build(studio, b_ok, b_ok, b_out, b_diags, rel_so_b, abs_so_b)
            self._remember_build_result(bid, res[0], res[1])
            # The result is remembered above; the finished job (and its output buffer) goes now.
            if not running:
                _ = self.build_jobs.remove(bid)
            return res

        # 29. code.diagnostics
        if tool_name == "code.diagnostics":
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')
            var file_filter = _first_str_arg(doc, args_node, "file", "path")
            var sev_filter = _first_str_arg(doc, args_node, "severity")
            var max_items = 100
            if args_node >= 0:
                var mn = doc.object_get(args_node, "max_items")
                if mn >= 0:
                    var mi = _parse_strict_json_int(doc, mn)
                    if not mi[0] or mi[1] <= 0:
                        return (True, '{"ok":false,"error":"max_items must be a positive integer"}')
                    max_items = min(500, mi[1])

            var pf = ProblemFilter()
            if sev_filter == "error":
                pf.warnings = False
                pf.infos = False
            elif sev_filter == "warning":
                pf.errors = False
                pf.infos = False
            elif sev_filter == "info" or sev_filter == "note":
                pf.errors = False
                pf.warnings = False
            var matched = self.diagnostics_store.query(pf, file_filter)

            var items_json = String("[")
            var emitted = 0
            var errs = 0
            var warns = 0
            for i in range(len(matched)):
                ref d = matched[i]
                if file_filter.byte_length() > 0 and d.path != file_filter and not d.path.endswith(file_filter):
                    continue
                if d.severity == DIAG_ERROR:
                    errs += 1
                elif d.severity == DIAG_WARNING:
                    warns += 1
                if emitted < max_items:
                    if emitted > 0:
                        items_json += ","
                    var notes_json = String("[")
                    for ni in range(len(d.notes)):
                        if ni > 0:
                            notes_json += ","
                        notes_json += json_quote(d.notes[ni])
                    notes_json += "]"
                    items_json += (
                        '{"source":'
                        + json_quote(source_label(d.source))
                        + ',"severity":'
                        + json_quote(severity_label(d.severity))
                        + ',"path":'
                        + json_quote(d.path)
                        + ',"line":'
                        + String(d.line)
                        + ',"col":'
                        + String(d.col)
                        + ',"message":'
                        + json_quote(d.message)
                        + ',"notes":'
                        + notes_json
                        + "}"
                    )
                    emitted += 1
            items_json += "]"
            return (
                False,
                '{"ok":true,"errors":'
                + String(errs)
                + ',"warnings":'
                + String(warns)
                + ',"total":'
                + String(emitted)
                + ',"items":'
                + items_json
                + "}",
            )

        # 30. nav.bake
        if tool_name == "nav.bake":
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')
            var poly_count = studio.bake_navmesh()
            return (
                False,
                '{"ok":true,"polygon_count":'
                + String(poly_count)
                + ',"state_hash":'
                + json_quote(String(studio.state_hash()))
                + "}",
            )

        # 31. scene.set_mood
        if tool_name == "scene.set_mood":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"scene.set_mood requires PIE to be stopped (PIE is active)"}')
            var raw_mood = Self._first_str_arg5(doc, args_node, "mood", "preset", "name")
            if raw_mood.byte_length() == 0:
                return (True, '{"ok":false,"error":"mood preset name must be non-empty"}')
            var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var prev_cam_pos = studio.cam_pos
            var prev_cam_target = studio.cam_target
            var prev_fov = studio.fov_y_deg
            var prev_env = studio.art_env.copy()

            if not studio.apply_mood_preset(raw_mood, update_ecs=True):
                return (True, '{"ok":false,"error":' + json_quote("unknown mood preset: " + raw_mood) + "}")

            if record_undo:
                var aff = List[Int]()
                Self._record_art_tx(
                    studio,
                    -1,
                    aff^,
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    prev_cam_pos,
                    prev_cam_target,
                    prev_fov,
                    prev_env^,
                    "Set Mood " + studio.art_env.mood_name,
                )
            return (
                False,
                '{"ok":true,"mood":' + json_quote(studio.art_env.mood_name)
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 32. render.set_atmosphere
        if tool_name == "render.set_atmosphere":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"render.set_atmosphere requires PIE to be stopped (PIE is active)"}')
            var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var prev_cam_pos = studio.cam_pos
            var prev_cam_target = studio.cam_target
            var prev_fov = studio.fov_y_deg
            var prev_env = studio.art_env.copy()

            var next_env = studio.art_env.copy()
            next_env.has_override = True

            var az_node = Self._first_arg_node(doc, args_node, "sun_azimuth", "sun_azimuth_deg", "azimuth")
            var el_node = Self._first_arg_node(doc, args_node, "sun_elevation", "sun_elevation_deg", "elevation")
            if az_node >= 0 or el_node >= 0:
                var cur_d = next_env.sun_dir.normalized()
                var rad_to_deg = Float32(57.29577951308232)
                var cur_el = Float32(25.0)
                var cur_az = Float32(45.0)
                if cur_d.length_squared() > Float32(1.0e-8):
                    if isfinite(cur_d.y):
                        cur_el = max(
                            Float32(-85.0),
                            min(
                                Float32(89.5),
                                det_asin(max(Float32(-1.0), min(Float32(1.0), cur_d.y))) * rad_to_deg,
                            ),
                        )
                    var horiz2 = cur_d.x * cur_d.x + cur_d.z * cur_d.z
                    if horiz2 > Float32(1.0e-10) and isfinite(cur_d.x) and isfinite(cur_d.z):
                        cur_az = det_atan2(cur_d.z, cur_d.x) * rad_to_deg
                        if cur_az < Float32(0.0):
                            cur_az += Float32(360.0)
                var az_r = _parse_finite_f32_arg(doc, az_node, cur_az)
                var el_r = _parse_finite_f32_arg(doc, el_node, cur_el)
                if not (az_r[0] and el_r[0]):
                    return (True, '{"ok":false,"error":"invalid sun_azimuth or sun_elevation"}')
                var deg_to_rad = Float32(0.017453292519943295)
                var az_rad = az_r[1] * deg_to_rad
                var el_rad = max(Float32(-85.0), min(Float32(89.5), el_r[1])) * deg_to_rad
                next_env.sun_dir = Vec3(
                    det_cos(el_rad) * det_cos(az_rad),
                    det_sin(el_rad),
                    det_cos(el_rad) * det_sin(az_rad),
                ).normalized()
                next_env.use_custom_sky_dome = False

            var si_node = Self._first_arg_node(doc, args_node, "sun_intensity", "intensity")
            var sc_node = Self._first_arg_node(doc, args_node, "sun_color")
            if si_node >= 0 or sc_node >= 0:
                var base_sc = Vec3(1.0, 0.96, 0.88)
                if sc_node >= 0:
                    var scr = _parse_vec3_arg(doc, sc_node, base_sc)
                    if not scr[0] or scr[1].x < Float32(0.0) or scr[1].y < Float32(0.0) or scr[1].z < Float32(0.0):
                        return (True, '{"ok":false,"error":"invalid sun_color"}')
                    base_sc = scr[1]
                elif next_env.sun_radiance.length_squared() > Float32(1.0e-6):
                    var m_comp = max(Float32(1.0e-4), max(next_env.sun_radiance.x, max(next_env.sun_radiance.y, next_env.sun_radiance.z)))
                    base_sc = next_env.sun_radiance * (Float32(1.0) / m_comp)
                var def_si = Float32(3.2)
                if si_node < 0:
                    var cur_mag = max(next_env.sun_radiance.x, max(next_env.sun_radiance.y, next_env.sun_radiance.z))
                    if isfinite(cur_mag) and cur_mag > Float32(1.0e-6):
                        def_si = cur_mag
                var sir = _parse_finite_f32_arg(doc, si_node, def_si)
                if not sir[0] or sir[1] < Float32(0.0):
                    return (True, '{"ok":false,"error":"sun_intensity must be non-negative"}')
                next_env.sun_radiance = base_sc * sir[1]
                next_env.solar_intensity = max(Float32(0.05), sir[1] * Float32(1.8))

            var fog_node = Self._first_arg_node(doc, args_node, "fog_density", "density", "fog")
            if fog_node >= 0:
                var fr = _parse_finite_f32_arg(doc, fog_node, next_env.fog_density)
                if not fr[0] or fr[1] < Float32(0.0):
                    return (True, '{"ok":false,"error":"fog_density must be non-negative"}')
                next_env.fog_density = min(Float32(2.0), fr[1])
                next_env.enable_froxel_fog = next_env.fog_density > Float32(0.0)

            var fhf_node = Self._first_arg_node(doc, args_node, "fog_height_falloff")
            if fhf_node >= 0:
                var fhfr = _parse_finite_f32_arg(doc, fhf_node, next_env.fog_height_falloff)
                if not fhfr[0] or fhfr[1] < Float32(0.0):
                    return (True, '{"ok":false,"error":"fog_height_falloff must be non-negative"}')
                next_env.fog_height_falloff = fhfr[1]

            var fal_node = Self._first_arg_node(doc, args_node, "fog_albedo")
            if fal_node >= 0:
                var falr = _parse_vec3_arg(doc, fal_node, next_env.fog_albedo)
                if not falr[0]:
                    return (True, '{"ok":false,"error":"invalid fog_albedo"}')
                next_env.fog_albedo = Vec3(
                    max(Float32(0.0), min(Float32(1.0), falr[1].x)),
                    max(Float32(0.0), min(Float32(1.0), falr[1].y)),
                    max(Float32(0.0), min(Float32(1.0), falr[1].z)),
                )

            var exp_node = Self._first_arg_node(doc, args_node, "exposure")
            if exp_node >= 0:
                var er = _parse_finite_f32_arg(doc, exp_node, next_env.exposure)
                if not er[0] or er[1] <= Float32(0.0):
                    return (True, '{"ok":false,"error":"exposure must be positive"}')
                next_env.exposure = max(Float32(0.05), min(Float32(16.0), er[1]))

            var ibl_node = Self._first_arg_node(doc, args_node, "ibl_intensity", "ambient_intensity")
            if ibl_node >= 0:
                var ir = _parse_finite_f32_arg(doc, ibl_node, next_env.ibl_intensity)
                if not ir[0] or ir[1] < Float32(0.0):
                    return (True, '{"ok":false,"error":"ibl_intensity must be non-negative"}')
                next_env.ibl_intensity = min(Float32(10.0), ir[1])

            var blm_node = Self._first_arg_node(doc, args_node, "bloom_intensity", "bloom")
            if blm_node >= 0:
                var br = _parse_finite_f32_arg(doc, blm_node, next_env.bloom_intensity)
                if not br[0] or br[1] < Float32(0.0):
                    return (True, '{"ok":false,"error":"bloom_intensity must be non-negative"}')
                next_env.bloom_intensity = min(Float32(4.0), br[1])

            var trb_node = Self._first_arg_node(doc, args_node, "turbidity")
            if trb_node >= 0:
                var tr = _parse_finite_f32_arg(doc, trb_node, next_env.turbidity)
                if not tr[0] or tr[1] < Float32(0.5):
                    return (True, '{"ok":false,"error":"turbidity must be >= 0.5"}')
                next_env.turbidity = min(Float32(20.0), tr[1])
                next_env.use_custom_sky_dome = False

            var cld_node = Self._first_arg_node(doc, args_node, "cloud_coverage")
            if cld_node >= 0:
                var cr = _parse_finite_f32_arg(doc, cld_node, next_env.cloud_coverage)
                if not cr[0] or cr[1] < Float32(0.0) or cr[1] > Float32(1.0):
                    return (True, '{"ok":false,"error":"cloud_coverage must be in [0, 1]"}')
                next_env.cloud_coverage = cr[1]

            var st_node = Self._first_arg_node(doc, args_node, "star_intensity")
            if st_node >= 0:
                var str_r = _parse_finite_f32_arg(doc, st_node, next_env.star_intensity)
                if not str_r[0] or str_r[1] < Float32(0.0):
                    return (True, '{"ok":false,"error":"star_intensity must be non-negative"}')
                next_env.star_intensity = str_r[1]

            var aer_node = Self._first_arg_node(doc, args_node, "aerial_perspective")
            if aer_node >= 0:
                if doc.nodes[aer_node].kind != 1:
                    return (True, '{"ok":false,"error":"aerial_perspective must be boolean"}')
                next_env.enable_aerial = doc.boolean(aer_node, True)

            var rn_node = Self._first_arg_node(doc, args_node, "rain_intensity")
            if rn_node >= 0:
                var rnr = _parse_finite_f32_arg(doc, rn_node, next_env.rain_intensity)
                if not rnr[0] or rnr[1] < Float32(0.0):
                    return (True, '{"ok":false,"error":"rain_intensity must be non-negative"}')
                next_env.rain_intensity = min(Float32(4.0), rnr[1])
                next_env.enable_gpu_rain = next_env.rain_intensity > Float32(0.0)

            var wet_node = Self._first_arg_node(doc, args_node, "wetness")
            if wet_node >= 0:
                var wr = _parse_finite_f32_arg(doc, wet_node, next_env.weather_wetness)
                if not wr[0] or wr[1] < Float32(0.0):
                    return (True, '{"ok":false,"error":"wetness must be non-negative"}')
                next_env.weather_wetness = min(Float32(1.0), wr[1])

            var s_dir = next_env.sun_dir
            var s_rad = next_env.sun_radiance
            var s_ibl = next_env.ibl_intensity
            var s_exp = next_env.exposure
            var s_turb = next_env.turbidity
            studio.art_env = next_env^
            studio._upsert_environment_component(s_dir, s_rad, s_ibl, s_exp, s_turb)
            studio.apply_art_env_to_renderer()
            studio.invalidate_capture_cache()

            if record_undo:
                var aff = List[Int]()
                Self._record_art_tx(
                    studio,
                    -1,
                    aff^,
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    prev_cam_pos,
                    prev_cam_target,
                    prev_fov,
                    prev_env^,
                    "Set Atmosphere",
                )
            return (
                False,
                '{"ok":true,"exposure":' + _fmt_json_f64(Float64(studio.art_env.exposure))
                + ',"fog_density":' + _fmt_json_f64(Float64(studio.art_env.fog_density))
                + ',"cloud_coverage":' + _fmt_json_f64(Float64(studio.art_env.cloud_coverage))
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 33. procedural.create_mesh
        if tool_name == "procedural.create_mesh":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"procedural.create_mesh requires PIE to be stopped (PIE is active)"}')
            var raw_shape = Self._first_str_arg5(doc, args_node, "shape", "primitive", "preset", "kind", "type")
            var shape = String(raw_shape.strip()).lower()
            if (
                shape != "box"
                and shape != "sphere"
                and shape != "icosahedron"
                and shape != "cylinder"
                and shape != "cone"
                and shape != "torus"
                and shape != "torus_knot"
                and shape != "capsule"
                and shape != "disc"
                and shape != "grid"
            ):
                return (True, '{"ok":false,"error":' + json_quote("unknown procedural shape: " + raw_shape) + "}")

            var ent_name = Self._first_str_arg5(doc, args_node, "name", "entity_name")
            if ent_name.byte_length() == 0:
                ent_name = "Proc_" + shape

            var pos_node = Self._first_arg_node(doc, args_node, "position", "pos")
            var rot_node = Self._first_arg_node(doc, args_node, "rotation")
            var scl_node = Self._first_arg_node(doc, args_node, "scale")
            var sz_node = Self._first_arg_node(doc, args_node, "size", "extents")
            var rad_node = Self._first_arg_node(doc, args_node, "radius")
            var min_rad_node = Self._first_arg_node(doc, args_node, "minor_radius")
            var hgt_node = Self._first_arg_node(doc, args_node, "height")
            var seg_node = Self._first_arg_node(doc, args_node, "segments")
            var bev_node = Self._first_arg_node(doc, args_node, "bevel")
            var sm_node = Self._first_arg_node(doc, args_node, "smooth")

            var p_res = _parse_vec3_arg(doc, pos_node, Vec3(0.0, 0.0, 0.0))
            var r_res = _parse_quat_arg(doc, rot_node, Quat(0.0, 0.0, 0.0, 1.0))
            var s_res = _parse_vec3_arg(doc, scl_node, Vec3(1.0, 1.0, 1.0))
            var sz_res = Self._parse_size_or_vec3(doc, sz_node, Vec3(1.0, 1.0, 1.0))
            if not (p_res[0] and r_res[0] and s_res[0] and sz_res[0]):
                return (True, '{"ok":false,"error":"invalid position/rotation/scale/size argument"}')
            if s_res[1].x <= Float32(0.0) or s_res[1].y <= Float32(0.0) or s_res[1].z <= Float32(0.0):
                return (True, '{"ok":false,"error":"scale components must be positive"}')

            var rad_r = _parse_finite_f32_arg(doc, rad_node, Float32(0.6) if shape == "torus" or shape == "torus_knot" else Float32(0.5))
            var min_rad_r = _parse_finite_f32_arg(doc, min_rad_node, Float32(0.22))
            var hgt_r = _parse_finite_f32_arg(doc, hgt_node, Float32(1.2))
            var bev_r = _parse_finite_f32_arg(doc, bev_node, Float32(0.0))
            if not (rad_r[0] and min_rad_r[0] and hgt_r[0] and bev_r[0]):
                return (True, '{"ok":false,"error":"invalid non-finite dimension argument"}')
            if rad_r[1] <= Float32(0.0) or min_rad_r[1] <= Float32(0.0) or hgt_r[1] <= Float32(0.0) or bev_r[1] < Float32(0.0):
                return (True, '{"ok":false,"error":"mesh dimensions must be positive"}')

            var segs = 24
            if seg_node >= 0:
                var si = _parse_strict_json_int(doc, seg_node)
                if not si[0] or si[1] < 3:
                    return (True, '{"ok":false,"error":"segments must be an integer >= 3"}')
                segs = min(128, si[1])
            var smooth = True
            if sm_node >= 0:
                if doc.nodes[sm_node].kind != 1:
                    return (True, '{"ok":false,"error":"smooth must be boolean"}')
                smooth = doc.boolean(sm_node, True)

            var mat_name = Self._first_str_arg5(doc, args_node, "material", "material_name")
            var bc_node = Self._first_arg_node(doc, args_node, "base_color", "color")
            var bc_res = _parse_vec3_arg(doc, bc_node, Vec3(0.78, 0.80, 0.84))
            var rg_res = _parse_finite_f32_arg(doc, Self._first_arg_node(doc, args_node, "roughness"), Float32(0.42))
            var mt_res = _parse_finite_f32_arg(doc, Self._first_arg_node(doc, args_node, "metallic"), Float32(0.08))
            if not (bc_res[0] and rg_res[0] and mt_res[0]):
                return (True, '{"ok":false,"error":"invalid material scalar/color argument"}')
            var spawn_in_scene = doc.boolean(doc.object_get(args_node, "spawn_in_scene"), True)

            var has_named_mat = mat_name.byte_length() > 0
            var resolved_mat_id = -1
            var resolved_col = Vec3(
                max(Float32(0.0), min(Float32(1.0), bc_res[1].x)),
                max(Float32(0.0), min(Float32(1.0), bc_res[1].y)),
                max(Float32(0.0), min(Float32(1.0), bc_res[1].z)),
            )
            var resolved_rgh = max(Float32(0.04), min(Float32(1.0), rg_res[1]))
            var resolved_met = max(Float32(0.0), min(Float32(1.0), mt_res[1]))
            var resolved_emissive = Vec3()
            var resolved_opacity = Float32(1.0)
            var resolved_cc = Float32(0.0)
            var resolved_is_cel = False

            if has_named_mat:
                var cm_opt = studio.proc_materials.get(mat_name)
                if not cm_opt:
                    return (True, '{"ok":false,"error":' + json_quote("unknown procedural material: " + mat_name) + "}")
                ref cm = cm_opt.value()
                resolved_mat_id = cm.mat_id
                resolved_col = cm.stage_mat.asset.base_color
                resolved_rgh = cm.stage_mat.asset.roughness
                resolved_met = cm.stage_mat.asset.metallic
                resolved_emissive = cm.stage_mat.asset.emissive
                resolved_opacity = cm.stage_mat.asset.opacity
                resolved_cc = cm.stage_mat.asset.clearcoat
                resolved_is_cel = cm.stage_mat.kind == STAGE_MAT_CEL

            var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
            if not rend_opt:
                return (True, '{"ok":false,"error":"ScalableRenderer unavailable"}')
            ref renderer = rend_opt.value()[unsafe_offset=0]

            if resolved_mat_id < 0:
                var ma = MaterialAsset(base_color=resolved_col, roughness=resolved_rgh, metallic=resolved_met)
                resolved_mat_id = renderer.register_material(ma)

            var eff_sz = sz_res[1]
            if sz_node < 0 and rad_node >= 0:
                eff_sz = Vec3(rad_r[1] * Float32(2.0), rad_r[1] * Float32(2.0), rad_r[1] * Float32(2.0))

            var mesh_key = (
                "pm#" + shape
                + "#" + String(eff_sz.x) + "," + String(eff_sz.y) + "," + String(eff_sz.z)
                + "#" + String(rad_r[1]) + "," + String(min_rad_r[1]) + "," + String(hgt_r[1])
                + "#" + String(segs) + "," + String(bev_r[1]) + "," + ("1" if smooth else "0")
            )
            var mesh_id = -1
            for ci in range(len(self.proc_mesh_cache_keys)):
                if self.proc_mesh_cache_keys[ci] == mesh_key:
                    mesh_id = self.proc_mesh_cache_mesh_ids[ci]
                    break

            var v_cnt = 0
            var t_cnt = 0
            var he = Vec3(Float32(0.5), Float32(0.5), Float32(0.5))
            if mesh_id >= 0 and mesh_id < len(renderer.cpu_meshes):
                ref cm = renderer.cpu_meshes[mesh_id]
                v_cnt = cm.vertex_count()
                t_cnt = cm.triangle_count()
                var hr = max(Float32(0.15), cm.bounds_radius * Float32(0.7))
                he = Vec3(hr, hr, hr)
            else:
                var mesh: NativeMesh
                if shape == "box":
                    mesh = proc_box(eff_sz.x, eff_sz.y, eff_sz.z, bevel=bev_r[1], smooth=smooth)
                elif shape == "sphere":
                    mesh = proc_sphere(rad_r[1], segs=segs, smooth=smooth)
                elif shape == "icosahedron":
                    mesh = proc_icosahedron(rad_r[1], detail=max(0, min(4, segs // 8)), smooth=smooth)
                elif shape == "cylinder":
                    mesh = proc_cylinder(rad_r[1], rad_r[1], hgt_r[1], segs=segs, smooth=smooth)
                elif shape == "cone":
                    mesh = proc_cone(rad_r[1], hgt_r[1], segs=segs, smooth=smooth)
                elif shape == "torus":
                    mesh = proc_torus(rad_r[1], min_rad_r[1], segs=segs, sides=max(8, min(48, segs // 2)), smooth=smooth)
                elif shape == "torus_knot":
                    mesh = proc_torus_knot(
                        p=2, q=3, major_r=rad_r[1], minor_r=min_rad_r[1], segs=max(48, segs * 2), sides=12, smooth=smooth
                    )
                elif shape == "capsule":
                    mesh = proc_capsule(rad_r[1], hgt_r[1], segs=segs, smooth=smooth)
                elif shape == "disc":
                    mesh = proc_disc(rad_r[1], segs=segs, smooth=smooth)
                else:
                    mesh = proc_grid(eff_sz.x, eff_sz.z, nx=max(2, min(64, segs)), nz=max(2, min(64, segs)), smooth=smooth)
                mesh.ensure_bounds()
                v_cnt = mesh.vertex_count()
                t_cnt = mesh.triangle_count()
                if v_cnt > 0:
                    var min_x = mesh.positions[0]; var max_x = mesh.positions[0]
                    var min_y = mesh.positions[1]; var max_y = mesh.positions[1]
                    var min_z = mesh.positions[2]; var max_z = mesh.positions[2]
                    for vi in range(1, v_cnt):
                        var px = mesh.positions[vi * 3 + 0]
                        var py = mesh.positions[vi * 3 + 1]
                        var pz = mesh.positions[vi * 3 + 2]
                        if px < min_x: min_x = px
                        if px > max_x: max_x = px
                        if py < min_y: min_y = py
                        if py > max_y: max_y = py
                        if pz < min_z: min_z = pz
                        if pz > max_z: max_z = pz
                    he = Vec3(
                        max(Float32(0.05), (max_x - min_x) * Float32(0.5)),
                        max(Float32(0.05), (max_y - min_y) * Float32(0.5)),
                        max(Float32(0.05), (max_z - min_z) * Float32(0.5)),
                    )
                mesh_id = renderer.register_mesh(mesh, resolved_mat_id, build_lods=False)
                if len(self.proc_mesh_cache_keys) < 64:
                    self.proc_mesh_cache_keys.append(mesh_key)
                    self.proc_mesh_cache_mesh_ids.append(mesh_id)
                    self.proc_mesh_cache_mat_ids.append(resolved_mat_id)

            var spawned_eid = -1
            var spawned_ed_id = UInt64(0)
            if spawn_in_scene:
                var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
                var prev_ids = studio.selected_entity_ids.copy()
                var prev_primary = studio.selected_entity_id
                var prev_anchor = studio.selection_anchor_id

                spawned_eid = studio.spawn_entity(
                    name=ent_name,
                    position=p_res[1],
                    rotation=r_res[1],
                    scale=s_res[1],
                    collider_kind=COLLIDER_BOX,
                    collider_half_extents=he,
                    mass=Float32(0.0),
                    base_color=resolved_col,
                    roughness=resolved_rgh,
                    metallic=resolved_met,
                    mesh_id=mesh_id,
                    record_undo=False,
                )
                var se = studio.resolve_entity(spawned_eid)
                if se.valid():
                    var mr_opt = studio.app.world.get_ptr_mut[MeshRendererComponent](se)
                    if mr_opt:
                        mr_opt.value()[].mesh_id = mesh_id
                        mr_opt.value()[].material_id = resolved_mat_id
                    var mo_opt = studio.app.world.get_ptr_mut[MaterialOverrideComponent](se)
                    if mo_opt:
                        mo_opt.value()[].base_color = resolved_col
                        mo_opt.value()[].roughness = resolved_rgh
                        mo_opt.value()[].metallic = resolved_met
                        mo_opt.value()[].emissive = resolved_emissive
                        mo_opt.value()[].opacity = resolved_opacity
                        mo_opt.value()[].clearcoat = resolved_cc
                        mo_opt.value()[].enabled = False
                    var st_opt = studio.app.world.get_ptr_mut[StudioStyleComponent](se)
                    if st_opt:
                        st_opt.value()[].shading_mode = SHADING_NPR_CEL if resolved_is_cel else SHADING_PBR
                studio._sync_compat_view()
                studio.invalidate_capture_cache()
                spawned_ed_id = studio.editor_id_of(spawned_eid)
                if record_undo:
                    var aff = List[Int]()
                    aff.append(spawned_eid)
                    studio._record_world_tx(
                        TX_SPAWN_ENTITY,
                        spawned_eid,
                        aff^,
                        before_blob^,
                        prev_ids,
                        prev_primary,
                        prev_anchor,
                        "Create Mesh " + shape,
                    )

            return (
                False,
                '{"ok":true,"entity_id":' + String(spawned_eid)
                + ',"editor_id":' + String(spawned_ed_id)
                + ',"name":' + json_quote(ent_name)
                + ',"shape":' + json_quote(shape)
                + ',"mesh_id":' + String(mesh_id)
                + ',"material_id":' + String(resolved_mat_id)
                + ',"vertex_count":' + String(v_cnt)
                + ',"triangle_count":' + String(t_cnt)
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 34. material.create_procedural
        if tool_name == "material.create_procedural":
            var raw_preset = Self._first_str_arg5(doc, args_node, "preset", "pattern", "kind", "type")
            var preset = String(raw_preset.strip()).lower()
            var is_tex_pat = (
                preset == "wood_grain"
                or preset == "wood"
                or preset == "weathered_stone"
                or preset == "stone"
                or preset == "brushed_metal"
                or preset == "metal"
                or preset == "marble"
                or preset == "brick"
                or preset == "checker"
                or preset == "fbm"
                or preset == "ridged"
                or preset == "voronoi"
                or preset == "worley"
                or preset == "simplex"
                or preset == "simplex2d"
                or preset == "simplex3d"
                or preset == "gradient"
                or preset == "foliage"
            )
            var is_domain_mat = (
                preset == "pbr"
                or preset == "emissive"
                or preset == "glass"
                or preset == "frosted_glass"
                or preset == "toon"
                or preset == "cel"
                or preset == "subsurface"
                or preset == "sss"
                or preset == "iridescent"
                or preset == "clearcoat"
                or preset == "clay"
            )
            if not (is_tex_pat or is_domain_mat):
                return (True, '{"ok":false,"error":' + json_quote("unknown procedural material preset: " + raw_preset) + "}")

            var mat_name = Self._first_str_arg5(doc, args_node, "name", "id", "material_name")
            var col_node = Self._first_arg_node(doc, args_node, "color", "base_color")
            var col2_node = Self._first_arg_node(doc, args_node, "secondary_color")
            var rgh_node = Self._first_arg_node(doc, args_node, "roughness")
            var met_node = Self._first_arg_node(doc, args_node, "metallic")
            var op_node = Self._first_arg_node(doc, args_node, "opacity")
            var emi_vec_node = Self._first_arg_node(doc, args_node, "emissive")
            var emi_node = Self._first_arg_node(doc, args_node, "emissive_intensity", "intensity")
            var ior_node = Self._first_arg_node(doc, args_node, "ior")
            var thk_node = Self._first_arg_node(doc, args_node, "thickness")
            var cc_node = Self._first_arg_node(doc, args_node, "clearcoat")
            var sss_node = Self._first_arg_node(doc, args_node, "subsurface")
            var ts_node = Self._first_arg_node(doc, args_node, "tex_size")
            var sd_node = Self._first_arg_node(doc, args_node, "seed")
            var eid_node = Self._first_arg_node(doc, args_node, "entity_id")

            var target_eid = -1
            if eid_node >= 0:
                if studio.pie.mode != PIE_STOPPED:
                    return (True, '{"ok":false,"error":"material.create_procedural with entity_id requires PIE to be stopped"}')
                var eid_p = _parse_strict_json_int(doc, eid_node)
                if not eid_p[0] or not studio.is_alive_id(eid_p[1]):
                    return (True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
                target_eid = eid_p[1]

            var def_col = Vec3(0.75, 0.72, 0.68)
            var def_rgh = Float32(0.45)
            var def_met = Float32(0.0)
            if preset == "wood_grain" or preset == "wood":
                def_col = Vec3(0.68, 0.44, 0.24)
                def_rgh = Float32(0.55)
            elif preset == "weathered_stone" or preset == "stone":
                def_col = Vec3(0.48, 0.49, 0.46)
                def_rgh = Float32(0.82)
            elif preset == "brushed_metal" or preset == "metal":
                def_col = Vec3(0.82, 0.72, 0.46)
                def_rgh = Float32(0.24)
                def_met = Float32(0.92)
            elif preset == "marble":
                def_col = Vec3(0.88, 0.87, 0.85)
                def_rgh = Float32(0.22)
            elif preset == "brick":
                def_col = Vec3(0.66, 0.29, 0.22)
                def_rgh = Float32(0.78)
            elif preset == "foliage":
                def_col = Vec3(0.24, 0.56, 0.22)
                def_rgh = Float32(0.64)
            elif preset == "emissive":
                def_col = Vec3(1.0, 0.72, 0.28)
            elif preset == "glass":
                def_col = Vec3(0.90, 0.97, 1.0)
                def_rgh = Float32(0.04)
            elif preset == "frosted_glass":
                def_col = Vec3(0.84, 0.93, 0.98)
                def_rgh = Float32(0.28)

            var col_r = _parse_vec3_arg(doc, col_node, def_col)
            var col2_r = _parse_vec3_arg(doc, col2_node, Vec3(0.22, 0.26, 0.32))
            var rgh_r = _parse_finite_f32_arg(doc, rgh_node, def_rgh)
            var met_r = _parse_finite_f32_arg(doc, met_node, def_met)
            var op_r = _parse_finite_f32_arg(doc, op_node, Float32(0.10))
            var emi_r = _parse_finite_f32_arg(doc, emi_node, Float32(4.5))
            var has_emi_vec = False
            var emi_vec = Vec3(0.0, 0.0, 0.0)
            if emi_vec_node >= 0:
                if doc.nodes[emi_vec_node].kind == 4:
                    var evr = _parse_vec3_arg(doc, emi_vec_node, Vec3(0.0, 0.0, 0.0))
                    if not evr[0] or evr[1].x < Float32(0.0) or evr[1].y < Float32(0.0) or evr[1].z < Float32(0.0):
                        return (True, '{"ok":false,"error":"invalid emissive Vec3 in material.create_procedural"}')
                    has_emi_vec = True
                    emi_vec = evr[1]
                elif doc.nodes[emi_vec_node].kind == 2 and emi_node < 0:
                    emi_r = _parse_finite_f32_arg(doc, emi_vec_node, Float32(4.5))
                else:
                    return (True, '{"ok":false,"error":"invalid emissive parameter in material.create_procedural"}')
            var ior_r = _parse_finite_f32_arg(doc, ior_node, Float32(1.5))
            var thk_r = _parse_finite_f32_arg(doc, thk_node, Float32(0.45))
            var cc_r = _parse_finite_f32_arg(doc, cc_node, Float32(1.0))
            var sss_r = _parse_finite_f32_arg(doc, sss_node, Float32(0.65))
            if not (col_r[0] and col2_r[0] and rgh_r[0] and met_r[0] and op_r[0] and emi_r[0] and ior_r[0] and thk_r[0] and cc_r[0] and sss_r[0]):
                return (True, '{"ok":false,"error":"invalid numeric/color parameter in material.create_procedural"}')

            var eff_col = Vec3(
                max(Float32(0.0), min(Float32(1.0), col_r[1].x)),
                max(Float32(0.0), min(Float32(1.0), col_r[1].y)),
                max(Float32(0.0), min(Float32(1.0), col_r[1].z)),
            )
            var eff_col2 = Vec3(
                max(Float32(0.0), min(Float32(1.0), col2_r[1].x)),
                max(Float32(0.0), min(Float32(1.0), col2_r[1].y)),
                max(Float32(0.0), min(Float32(1.0), col2_r[1].z)),
            )
            var eff_rgh = max(Float32(0.02), min(Float32(1.0), rgh_r[1]))
            var eff_met = max(Float32(0.0), min(Float32(1.0), met_r[1]))
            var tex_sz = max(32, min(512, doc.integer(ts_node, 128)))
            var seed = doc.integer(sd_node, 0)

            var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
            if not rend_opt:
                return (True, '{"ok":false,"error":"ScalableRenderer unavailable"}')
            ref renderer = rend_opt.value()[unsafe_offset=0]

            var sm: StageMaterial
            var tex_uploaded_gpu = False
            if is_tex_pat:
                var canvas = TexCanvas(tex_sz, tex_sz)
                var c_u32 = Self._color_vec3_to_argb(eff_col)
                var c_dark = Self._color_vec3_to_argb(eff_col * Float32(0.45))
                var c_alt = Self._color_vec3_to_argb(eff_col2)
                if preset == "wood_grain" or preset == "wood":
                    canvas.wood_grain(scale=Float32(6.0), rings=Float32(12.0), seed=seed, color_light=c_u32, color_dark=c_dark)
                elif preset == "marble":
                    canvas.marble(scale=Float32(5.0), octaves=4, seed=seed, color_base=c_u32, color_vein=c_alt)
                elif preset == "brick":
                    canvas.brick(rows=6, cols=4, mortar=Float32(0.08), brick_color=c_u32, mortar_color=c_alt, seed=seed)
                elif preset == "checker":
                    canvas.checker(cell_px=max(4, tex_sz // 8), c0=c_u32, c1=c_alt)
                elif preset == "ridged" or preset == "weathered_stone" or preset == "stone":
                    canvas.ridged(scale=Float32(5.0), octaves=4, seed=seed)
                    var n_px = len(canvas.pixels)
                    for pi in range(n_px):
                        var lum = Float32(canvas.pixels[pi] & UInt32(0xFF)) / Float32(255.0)
                        var tint = eff_col * (Float32(0.55) + lum * Float32(0.65))
                        canvas.pixels[pi] = Self._color_vec3_to_argb(tint)
                elif preset == "brushed_metal" or preset == "metal":
                    canvas.simplex2d(scale=Float32(24.0), seed=seed)
                    var n_px = len(canvas.pixels)
                    for pi in range(n_px):
                        var row_v = Float32((pi // tex_sz) & 3) * Float32(0.04)
                        var lum = Float32(canvas.pixels[pi] & UInt32(0xFF)) / Float32(255.0)
                        var tint = eff_col * (Float32(0.75) + lum * Float32(0.30) + row_v)
                        canvas.pixels[pi] = Self._color_vec3_to_argb(tint)
                elif preset == "voronoi":
                    canvas.voronoi(scale=Float32(6.0), seed=seed)
                elif preset == "worley":
                    canvas.worley(scale=Float32(6.0), seed=seed)
                elif preset == "simplex" or preset == "simplex2d":
                    canvas.simplex2d(scale=Float32(4.0), seed=seed)
                elif preset == "simplex3d":
                    canvas.simplex3d(scale=Float32(4.0), seed=seed)
                elif preset == "gradient":
                    canvas.gradient(color_a=eff_col, color_b=eff_col2)
                elif preset == "foliage":
                    canvas.fbm(scale=Float32(8.0), octaves=4, seed=seed)
                    var n_px = len(canvas.pixels)
                    for pi in range(n_px):
                        var lum = Float32(canvas.pixels[pi] & UInt32(0xFF)) / Float32(255.0)
                        var tint = eff_col * (Float32(0.55) + lum * Float32(0.65))
                        canvas.pixels[pi] = Self._color_vec3_to_argb(tint)
                else:
                    canvas.fbm(scale=Float32(4.5), octaves=4, seed=seed)
                var pbr = bake_pbr_maps(
                    canvas,
                    strength=Float32(2.0),
                    roughness_base=eff_rgh,
                    roughness_range=Float32(0.22),
                    metallic=eff_met,
                )
                sm = mat_pbr(
                    color=eff_col,
                    roughness=eff_rgh,
                    metallic=eff_met,
                    albedo_tex=canvas,
                    normal_tex=pbr.normal,
                    rough_tex=pbr.orm,
                )
                if renderer.uses_vulkan() and renderer.gpu_slot[0]._has_bindless_capacity(3, 255):
                    var s_alb = canvas.upload_albedo(renderer)
                    var s_nrm = pbr.normal.upload_normal(renderer)
                    var s_orm = pbr.orm.upload_orm(renderer)
                    if s_alb >= 0:
                        sm.asset.set_albedo_slot(s_alb)
                    if s_nrm >= 0:
                        sm.asset.set_normal_slot(s_nrm)
                    if s_orm >= 0:
                        sm.asset.set_orm_slot(s_orm)
                    tex_uploaded_gpu = True
            elif preset == "pbr":
                var pbr_cc = max(Float32(0.0), min(Float32(1.0), cc_r[1])) if cc_node >= 0 else Float32(0.0)
                var pbr_op = max(Float32(0.0), min(Float32(1.0), op_r[1])) if op_node >= 0 else Float32(1.0)
                sm = mat_pbr(
                    color=eff_col,
                    roughness=eff_rgh,
                    metallic=eff_met,
                    clearcoat=pbr_cc,
                    opacity=pbr_op,
                )
                tex_uploaded_gpu = True
            elif preset == "emissive":
                if has_emi_vec:
                    sm = mat_emissive(color=eff_col, intensity=Float32(1.0))
                    sm.asset.emissive = Vec3(
                        max(Float32(0.0), min(Float32(1.0e6), emi_vec.x)),
                        max(Float32(0.0), min(Float32(1.0e6), emi_vec.y)),
                        max(Float32(0.0), min(Float32(1.0e6), emi_vec.z)),
                    )
                else:
                    sm = mat_emissive(color=eff_col, intensity=max(Float32(0.0), emi_r[1]))
                tex_uploaded_gpu = True
            elif preset == "glass" or preset == "frosted_glass":
                var op_v = (
                    max(Float32(0.0), min(Float32(1.0), op_r[1]))
                    if op_node >= 0
                    else (Float32(0.22) if preset == "frosted_glass" else Float32(0.10))
                )
                sm = mat_glass(tint=eff_col, roughness=eff_rgh, ior=ior_r[1], thickness=thk_r[1], opacity=op_v)
                tex_uploaded_gpu = True
            elif preset == "toon" or preset == "cel":
                sm = mat_toon(color=eff_col, roughness=eff_rgh)
                tex_uploaded_gpu = True
            elif preset == "subsurface" or preset == "sss":
                sm = mat_subsurface(color=eff_col, strength=sss_r[1], roughness=eff_rgh)
                tex_uploaded_gpu = True
            elif preset == "iridescent":
                sm = mat_iridescent(color=eff_col, roughness=eff_rgh, metallic=eff_met)
                tex_uploaded_gpu = True
            elif preset == "clearcoat":
                sm = mat_clearcoat(color=eff_col, roughness=eff_rgh, clearcoat=cc_r[1], metallic=eff_met)
                tex_uploaded_gpu = True
            else:
                sm = mat_clay(color=eff_col, roughness=eff_rgh)
                tex_uploaded_gpu = True

            var mat_id: Int
            if sm.kind == STAGE_MAT_GLASS:
                mat_id = renderer.register_glass_material(sm.asset, sm.glass_params)
            elif sm.kind == STAGE_MAT_CEL:
                mat_id = renderer.register_cel_material(sm.asset, sm.cel_params)
            else:
                mat_id = renderer.register_material(sm.asset)
            sm.mat_id = mat_id

            if mat_name.byte_length() == 0:
                mat_name = "proc_mat_" + String(mat_id)
            studio.proc_materials[mat_name] = StudioCachedProcMaterial(
                mat_name, preset, mat_id, sm, tex_uploaded_gpu
            )

            if target_eid >= 0:
                var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
                var prev_ids = studio.selected_entity_ids.copy()
                var prev_primary = studio.selected_entity_id
                var prev_anchor = studio.selection_anchor_id
                var se = studio.resolve_entity(target_eid)
                if se.valid():
                    var mr_opt = studio.app.world.get_ptr_mut[MeshRendererComponent](se)
                    if mr_opt:
                        mr_opt.value()[].material_id = mat_id
                    var mo_opt = studio.app.world.get_ptr_mut[MaterialOverrideComponent](se)
                    if mo_opt:
                        mo_opt.value()[].base_color = sm.asset.base_color
                        mo_opt.value()[].roughness = sm.asset.roughness
                        mo_opt.value()[].metallic = sm.asset.metallic
                        mo_opt.value()[].emissive = sm.asset.emissive
                        mo_opt.value()[].opacity = sm.asset.opacity
                        mo_opt.value()[].clearcoat = sm.asset.clearcoat
                        mo_opt.value()[].enabled = False
                    var st_opt = studio.app.world.get_ptr_mut[StudioStyleComponent](se)
                    if st_opt:
                        st_opt.value()[].shading_mode = SHADING_NPR_CEL if sm.kind == STAGE_MAT_CEL else SHADING_PBR
                studio._sync_compat_view()
                if record_undo:
                    var aff = List[Int]()
                    aff.append(target_eid)
                    studio._record_world_tx(
                        TX_PATCH_ENTITY,
                        target_eid,
                        aff^,
                        before_blob^,
                        prev_ids,
                        prev_primary,
                        prev_anchor,
                        "Assign Procedural Material " + mat_name,
                    )

            studio.invalidate_capture_cache()
            return (
                False,
                '{"ok":true,"name":' + json_quote(mat_name)
                + ',"preset":' + json_quote(preset)
                + ',"material_id":' + String(mat_id)
                + ',"entity_id":' + String(target_eid)
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 35. light.spawn
        if tool_name == "light.spawn":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"light.spawn requires PIE to be stopped (PIE is active)"}')
            var kind_node = Self._first_arg_node(doc, args_node, "kind", "type", "light_type")
            var kind = String("point")
            if kind_node >= 0:
                if doc.nodes[kind_node].kind != 3:
                    return (True, '{"ok":false,"error":"light kind must be a string (point, spot, sun)"}')
                kind = String(doc.text(kind_node, "").strip()).lower()
            if kind != "point" and kind != "spot" and kind != "sun" and kind != "directional":
                return (True, '{"ok":false,"error":' + json_quote("unknown light kind: " + kind) + "}")

            var pos_node = Self._first_arg_node(doc, args_node, "position", "pos")
            var tgt_node = Self._first_arg_node(doc, args_node, "target")
            var dir_node = Self._first_arg_node(doc, args_node, "direction")
            var col_node = Self._first_arg_node(doc, args_node, "color")
            var int_node = Self._first_arg_node(doc, args_node, "intensity")
            var rad_node = Self._first_arg_node(doc, args_node, "radius", "range")
            var in_node = Self._first_arg_node(doc, args_node, "inner_deg")
            var out_node = Self._first_arg_node(doc, args_node, "outer_deg", "cone_angle")
            var lname = Self._first_str_arg5(doc, args_node, "name")

            var p_res = _parse_vec3_arg(doc, pos_node, Vec3(0.0, 3.0, 0.0))
            var t_res = _parse_vec3_arg(doc, tgt_node, Vec3(0.0, 0.0, 0.0))
            var d_res = _parse_vec3_arg(doc, dir_node, Vec3(0.0, -1.0, 0.0))
            var c_res = _parse_vec3_arg(doc, col_node, Vec3(1.0, 0.95, 0.88))
            var i_res = _parse_finite_f32_arg(doc, int_node, Float32(12.0))
            var r_res = _parse_finite_f32_arg(doc, rad_node, Float32(12.0))
            var in_res = _parse_finite_f32_arg(doc, in_node, Float32(20.0))
            var out_res = _parse_finite_f32_arg(doc, out_node, Float32(35.0))
            if not (p_res[0] and t_res[0] and d_res[0] and c_res[0] and i_res[0] and r_res[0] and in_res[0] and out_res[0]):
                return (True, '{"ok":false,"error":"invalid numeric/vector argument in light.spawn"}')
            if i_res[1] < Float32(0.0):
                return (True, '{"ok":false,"error":"light intensity must be non-negative"}')
            if (kind == "point" or kind == "spot") and r_res[1] <= Float32(0.0):
                return (True, '{"ok":false,"error":"light radius must be positive"}')
            if c_res[1].x < Float32(0.0) or c_res[1].y < Float32(0.0) or c_res[1].z < Float32(0.0):
                return (True, '{"ok":false,"error":"light color components must be non-negative"}')

            var radiance = c_res[1] * i_res[1]
            if kind == "sun" or kind == "directional":
                var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
                var prev_ids = studio.selected_entity_ids.copy()
                var prev_primary = studio.selected_entity_id
                var prev_anchor = studio.selection_anchor_id
                var prev_cam_pos = studio.cam_pos
                var prev_cam_target = studio.cam_target
                var prev_fov = studio.fov_y_deg
                var prev_env = studio.art_env.copy()

                var sdir = d_res[1]
                if dir_node < 0 and (tgt_node >= 0 or pos_node >= 0):
                    var dv = p_res[1] - t_res[1]
                    if dv.length_squared() > Float32(1.0e-8):
                        sdir = dv
                if sdir.length_squared() <= Float32(1.0e-8):
                    sdir = Vec3(0.45, 0.55, 0.65)
                sdir = sdir.normalized()
                studio.art_env.has_override = True
                studio.art_env.sun_dir = sdir
                studio.art_env.sun_radiance = radiance
                studio.art_env.use_custom_sky_dome = False
                studio._upsert_environment_component(
                    sdir, radiance, studio.art_env.ibl_intensity, studio.art_env.exposure, studio.art_env.turbidity
                )
                studio.apply_art_env_to_renderer()
                studio.invalidate_capture_cache()
                if record_undo:
                    var aff = List[Int]()
                    Self._record_art_tx(
                        studio,
                        -1,
                        aff^,
                        before_blob^,
                        prev_ids,
                        prev_primary,
                        prev_anchor,
                        prev_cam_pos,
                        prev_cam_target,
                        prev_fov,
                        prev_env^,
                        "Spawn Sun Light",
                    )
                return (
                    False,
                    '{"ok":true,"kind":"sun","entity_id":-1,"undo_depth":' + String(len(studio.undo_stack))
                    + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
                )

            var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id

            var e = studio.app.world.spawn_empty()
            studio.bump_scene_version()
            var eid = Int(e.index)
            if lname.byte_length() == 0:
                lname = ("SpotLight_" if kind == "spot" else "PointLight_") + String(eid)
            var lt = LocalTransform(p_res[1], Quat.identity(), Vec3(1.0, 1.0, 1.0))
            var gt = GlobalTransform.from_local(lt)
            _ = studio.app.world.insert[LocalTransform](e, lt)
            _ = studio.app.world.insert[GlobalTransform](e, gt.copy())
            _ = studio.app.world.insert[PrevGlobalTransform](e, PrevGlobalTransform(gt^))
            _ = studio.app.world.insert[StudioEntityMetaComponent](
                e,
                StudioEntityMetaComponent(
                    name=lname,
                    collider_kind=COLLIDER_NONE,
                    collider_half_extents=Vec3(0.25, 0.25, 0.25),
                ),
            )
            _ = studio.app.world.insert[StudioStyleComponent](e, StudioStyleComponent())
            if kind == "spot":
                var sdir = d_res[1]
                if tgt_node >= 0:
                    var tv = t_res[1] - p_res[1]
                    if tv.length_squared() > Float32(1.0e-8):
                        sdir = tv
                if sdir.length_squared() <= Float32(1.0e-8):
                    sdir = Vec3(0.0, -1.0, 0.0)
                sdir = sdir.normalized()
                var out_d = max(Float32(1.0), min(Float32(89.0), out_res[1]))
                var in_d = max(Float32(1.0), min(out_d, in_res[1]))
                _ = studio.app.world.insert[SpotLightComponent](
                    e,
                    SpotLightComponent(
                        radiance=radiance,
                        range=r_res[1],
                        inner_deg=in_d,
                        outer_deg=out_d,
                        direction=sdir,
                        enabled=True,
                    ),
                )
            else:
                _ = studio.app.world.insert[PointLightComponent](
                    e, PointLightComponent(radiance=radiance, radius=r_res[1], enabled=True)
                )
            studio._sync_ecs_and_physics()
            studio._sync_compat_view()
            studio.invalidate_capture_cache()
            if record_undo:
                var aff = List[Int]()
                aff.append(eid)
                studio._record_world_tx(
                    TX_SPAWN_ENTITY,
                    eid,
                    aff^,
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    "Spawn " + lname,
                )
            return (
                False,
                '{"ok":true,"kind":' + json_quote(kind)
                + ',"entity_id":' + String(eid)
                + ',"editor_id":' + String(studio.editor_id_of(eid))
                + ',"name":' + json_quote(lname)
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 36. camera.set_view
        if tool_name == "camera.set_view":
            var eye_node = Self._first_arg_node(doc, args_node, "eye", "position", "pos")
            var tgt_node = Self._first_arg_node(doc, args_node, "target", "look_at", "center")
            var fov_node = Self._first_arg_node(doc, args_node, "fov_deg", "fov")

            var eye_r = _parse_vec3_arg(doc, eye_node, studio.cam_pos)
            var tgt_r = _parse_vec3_arg(doc, tgt_node, studio.cam_target)
            var fov_r = _parse_finite_f32_arg(doc, fov_node, studio.fov_y_deg)
            if not (eye_r[0] and tgt_r[0] and fov_r[0]):
                return (True, '{"ok":false,"error":"invalid eye/target/fov_deg argument"}')
            if (tgt_r[1] - eye_r[1]).length_squared() <= Float32(1.0e-8):
                return (True, '{"ok":false,"error":"camera eye and target must not be coincident"}')
            if fov_r[1] < Float32(10.0) or fov_r[1] > Float32(150.0):
                return (True, '{"ok":false,"error":"fov_deg must be in [10, 150]"}')

            var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var prev_cam_pos = studio.cam_pos
            var prev_cam_target = studio.cam_target
            var prev_fov = studio.fov_y_deg
            var prev_env = studio.art_env.copy()

            studio.fov_y_deg = fov_r[1]
            studio.look_at(eye_r[1], tgt_r[1])
            studio._sync_art_camera_to_render_plugin()
            studio.invalidate_capture_cache()

            if record_undo:
                var aff = List[Int]()
                Self._record_art_tx(
                    studio,
                    -1,
                    aff^,
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    prev_cam_pos,
                    prev_cam_target,
                    prev_fov,
                    prev_env^,
                    "Set Camera View",
                )
            return (
                False,
                '{"ok":true,"eye":' + _fmt_vec3_json(studio.cam_pos)
                + ',"target":' + _fmt_vec3_json(studio.cam_target)
                + ',"fov_deg":' + _fmt_json_f64(Float64(studio.fov_y_deg))
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        # 37. scene.batch_apply (single EditorTransaction, atomic rollback on failure, single approval gate)
        if tool_name == "scene.batch_apply":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"scene.batch_apply requires PIE to be stopped (PIE is active)"}')
            var ops_node = Self._first_arg_node(doc, args_node, "ops", "operations", "actions", "commands", "steps")
            if ops_node < 0 or doc.nodes[ops_node].kind != 4:
                return (True, '{"ok":false,"error":"ops (or operations) array is required"}')
            var n_ops = doc.array_size(ops_node)
            if n_ops <= 0 or n_ops > 512:
                return (True, '{"ok":false,"error":"ops array must contain 1..512 operations"}')
            var batch_label = Self._first_str_arg5(doc, args_node, "label")
            if batch_label.byte_length() == 0:
                batch_label = "Batch Apply (" + String(n_ops) + " ops)"

            var before_blob = studio._capture_world_blob()
            if len(before_blob) == 0:
                return (True, '{"ok":false,"error":"failed to snapshot world state for batch transaction"}')
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var prev_cam_pos = studio.cam_pos
            var prev_cam_target = studio.cam_target
            var prev_fov = studio.fov_y_deg
            var prev_env = studio.art_env.copy()
            var prev_proc_mats = _copy_proc_mat_dict(studio.proc_materials)

            var created_eids = List[Int]()
            var affected_eids = List[Int]()
            studio._suppress_undo_record = True
            var failed_idx = -1
            var failed_tool = String("")
            var failed_err = String("")

            for oi in range(n_ops):
                var op_node = doc.at(ops_node, oi)
                if op_node < 0 or doc.nodes[op_node].kind != 5:
                    failed_idx = oi
                    failed_err = "batch operation entry must be a JSON object"
                    break
                var op_tool = Self._first_str_arg5(doc, op_node, "tool", "name")
                if op_tool.byte_length() == 0:
                    failed_idx = oi
                    failed_err = "batch operation missing tool name"
                    break
                failed_tool = op_tool
                if not mcp_tool_allowed_in_batch(op_tool):
                    failed_idx = oi
                    failed_err = "tool not in scene.batch_apply allowlist: " + op_tool
                    break
                var op_args_node = Self._first_arg_node(doc, op_node, "arguments", "args", "params")
                if op_args_node >= 0 and doc.nodes[op_args_node].kind != 5:
                    failed_idx = oi
                    failed_err = "batch operation arguments must be a JSON object"
                    break
                var sub_res = self._dispatch_tool_call_inner(
                    op_tool,
                    doc,
                    op_args_node,
                    studio,
                    assets,
                    pool,
                    has_renderer,
                    ren_ptr,
                    record_undo=False,
                )
                if sub_res[0]:
                    failed_idx = oi
                    failed_err = sub_res[1]
                    var sb_bytes = List[UInt8](capacity=sub_res[1].byte_length())
                    for b in sub_res[1].as_bytes():
                        sb_bytes.append(b)
                    var edoc = parse_json(sb_bytes)
                    if edoc.valid and edoc.root >= 0:
                        var emsg = edoc.text(edoc.object_get(edoc.root, "error"), "")
                        if emsg.byte_length() > 0:
                            failed_err = emsg
                    break
                if sub_res[1].byte_length() > 0:
                    var rb = List[UInt8](capacity=sub_res[1].byte_length())
                    for b in sub_res[1].as_bytes():
                        rb.append(b)
                    var rdoc = parse_json(rb)
                    if rdoc.valid and rdoc.root >= 0 and rdoc.nodes[rdoc.root].kind == 5:
                        var eid_n = rdoc.object_get(rdoc.root, "entity_id")
                        if eid_n >= 0 and rdoc.nodes[eid_n].kind == 2:
                            var ce = rdoc.integer(eid_n, -1)
                            if ce >= 0:
                                created_eids.append(ce)
                                affected_eids.append(ce)
                        var seid_n = rdoc.object_get(rdoc.root, "spawned_entity_id")
                        if seid_n >= 0 and rdoc.nodes[seid_n].kind == 2:
                            var se = rdoc.integer(seid_n, -1)
                            if se >= 0:
                                created_eids.append(se)
                                affected_eids.append(se)

            studio._suppress_undo_record = False

            if failed_idx >= 0:
                _ = studio._restore_world_blob(before_blob)
                studio._restore_selection(prev_ids, prev_primary, prev_anchor)
                studio.fov_y_deg = prev_fov
                studio.look_at(prev_cam_pos, prev_cam_target)
                studio.art_env = prev_env^
                studio.apply_art_env_to_renderer()
                studio._sync_art_camera_to_render_plugin()
                studio.proc_materials = prev_proc_mats^
                studio._sync_compat_view()
                studio.invalidate_capture_cache()
                return (
                    True,
                    '{"ok":false,"error":' + json_quote(failed_err)
                    + ',"failed_index":' + String(failed_idx)
                    + ',"failed_tool":' + json_quote(failed_tool)
                    + ',"rolled_back":true'
                    + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
                )

            var primary_id = affected_eids[0] if len(affected_eids) > 0 else -1
            Self._record_art_tx(
                studio,
                primary_id,
                affected_eids^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                prev_cam_pos,
                prev_cam_target,
                prev_fov,
                prev_env^,
                batch_label,
            )
            studio.invalidate_capture_cache()

            var eids_json = String("[")
            for ei in range(len(created_eids)):
                if ei > 0:
                    eids_json += ","
                eids_json += String(created_eids[ei])
            eids_json += "]"
            return (
                False,
                '{"ok":true,"applied":' + String(n_ops)
                + ',"entity_ids":' + eids_json
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )

        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    def _handle_request_bytes(
        mut self,
        raw: List[UInt8],
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        self.requests_handled += 1
        var doc = parse_json(raw)
        if doc.valid and doc.root >= 0 and doc.nodes[doc.root].kind == 4:
            return _jsonrpc_err("null", JSONRPC_PARSE_ERROR, "Parse error: JSON-RPC batches are not supported; send one object per message")
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            return _jsonrpc_err("null", JSONRPC_PARSE_ERROR, "Parse error: invalid JSON object")

        var jv = doc.text(doc.object_get(doc.root, "jsonrpc"), "")
        var method_node = doc.object_get(doc.root, "method")
        var id_node = doc.object_get(doc.root, "id")
        var has_id = id_node >= 0
        var id_raw = _json_raw_id(doc, id_node)

        if jv != "2.0" or method_node < 0 or doc.nodes[method_node].kind != 3:
            return _jsonrpc_err(id_raw, JSONRPC_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")

        var method = doc.text(method_node)

        # Enforce optional `auth_token` on `initialize` and all requests!
        if self.auth_token.byte_length() > 0:
            var supplied_tok = Self._extract_auth_token(doc)
            if method == "initialize":
                if not _const_time_str_eq(supplied_tok, self.auth_token):
                    if not has_id:
                        return String()
                    return _jsonrpc_err(id_raw, MCP_ERR_UNAUTHORIZED, "Unauthorized: invalid or missing auth_token")
                self.session_authenticated = True
            else:
                if not self.session_authenticated:
                    if supplied_tok.byte_length() > 0 and _const_time_str_eq(supplied_tok, self.auth_token):
                        self.session_authenticated = True
                    else:
                        if not has_id:
                            return String()
                        return _jsonrpc_err(id_raw, MCP_ERR_UNAUTHORIZED, "Unauthorized: session not authenticated")

        # Lifecycle: socket clients (and the stdio loop) must `initialize` before anything but `ping`.
        if (
            (self.active_client_key != 0 or self.require_initialize)
            and not self.initialized
            and method != "initialize"
            and method != "ping"
        ):
            if not has_id:
                return String()
            return _jsonrpc_err(id_raw, MCP_ERR_NOT_INITIALIZED, "Server not initialized: send initialize first")

        # Notifications (`id` omitted) produce no response frame per JSON-RPC 2.0 / MCP spec
        if not has_id:
            if method == "notifications/initialized":
                self.initialized = True
            return String()

        if method == "initialize":
            self.initialized = True
            var params_node = doc.object_get(doc.root, "params")
            var want_ver = String("")
            if params_node >= 0:
                var ci = doc.object_get(params_node, "clientInfo")
                if ci >= 0:
                    self.client_name = doc.text(doc.object_get(ci, "name"), "mcp-client")
                var pv = doc.object_get(params_node, "protocolVersion")
                if pv >= 0 and doc.nodes[pv].kind == 3:
                    want_ver = doc.text(pv)
            self.protocol_version = negotiate_mcp_protocol_version(want_ver)
            # The tool list is static, so no `notifications/tools/list_changed` is ever sent.
            var init_res = (
                '{"protocolVersion":' + json_quote(self.protocol_version)
                + ',"capabilities":{"tools":{"listChanged":false}}'
                + ',"serverInfo":{"name":"flint-engine-mcp-v2","version":"5.0.0","build":'
                + json_quote(build_stamp()) + "}}"
            )
            return _jsonrpc_ok(id_raw, init_res)

        if method == "ping":
            return _jsonrpc_ok(id_raw, "{}")

        if method == "tools/list":
            return _jsonrpc_ok(id_raw, _mcp_tools_list_json(self._structured()))

        if method == "tools/call":
            var params_node = doc.object_get(doc.root, "params")
            if params_node < 0 or doc.nodes[params_node].kind != 5:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "tools/call requires params object")
            var tname = doc.text(doc.object_get(params_node, "name"), "")
            if tname.byte_length() == 0:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "tools/call missing tool name")
            var args_node = doc.object_get(params_node, "arguments")
            var args_str = json_text(doc, args_node) if args_node >= 0 else String("{}")
            # Stable identity: `editor_id` (never reused) resolves to the current slot and wins over a
            # legacy integer `entity_id`, which may point at a different entity after a slot is reused.
            var ed_node = doc.object_get(args_node, "editor_id") if args_node >= 0 else -1
            if ed_node >= 0:
                var ed_parsed = _parse_strict_json_int(doc, ed_node)
                if not ed_parsed[0] or ed_parsed[1] <= 0:
                    return _jsonrpc_ok(id_raw, _mcp_tool_result('{"ok":false,"error":"editor_id must be a positive integer"}', is_error=True, structured=self._structured()))
                var slot = studio.slot_for_editor_id(UInt64(ed_parsed[1]))
                if slot < 0:
                    return _jsonrpc_ok(
                        id_raw,
                        _mcp_tool_result(
                            '{"ok":false,"error":"unknown editor_id","editor_id":' + String(ed_parsed[1]) + "}",
                            is_error=True,
                            structured=self._structured(),
                        ),
                    )
                var inner = args_str
                var ib = inner.as_bytes()
                var body = String("")
                if len(ib) >= 2:
                    body = String(unsafe_from_utf8=ib[1 : len(ib) - 1])
                var sep = "," if body.strip().byte_length() > 0 else ""
                # Keys are looked up first-match, so the resolved slot goes in front of any old `entity_id`.
                var new_args = '{"entity_id":' + String(slot) + sep + body + "}"
                var new_req = (
                    '{"jsonrpc":"2.0","id":0,"method":"tools/call","params":{"name":'
                    + json_quote(tname) + ',"arguments":' + new_args + "}}"
                )
                var nb = List[UInt8](capacity=new_req.byte_length())
                for b in new_req.as_bytes():
                    nb.append(b)
                var ndoc = parse_json(nb)
                if not ndoc.valid:
                    return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "could not rewrite arguments for editor_id")
                var np = ndoc.object_get(ndoc.root, "params")
                var na = ndoc.object_get(np, "arguments")
                return self._finish_tool_call(id_raw, tname, new_args, ndoc, na, studio, assets, pool, has_renderer, ren_ptr)
            return self._finish_tool_call(id_raw, tname, args_str, doc, args_node, studio, assets, pool, has_renderer, ren_ptr)

        return _jsonrpc_err(id_raw, JSONRPC_METHOD_NOT_FOUND, "Method not found: " + method)

    def _finish_tool_call(
        mut self,
        id_raw: String,
        tname: String,
        args_str: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        var mutating = mcp_tool_is_mutating(tname) or (
            tname == "render.capture_viewport"
            and _capture_writes_outside_scratch(self.workspace_root, doc, args_node)
        )
        var ev_seq = self.next_event_seq
        self.next_event_seq += 1

        # The agent retrying a call the user approved (Studio already ran it): hand back that result.
        if not self._gate_bypass:
            var replayed = self._take_replayed_result(Self.call_fingerprint(self.active_client_key, tname, args_str))
            if replayed[0]:
                return _jsonrpc_ok(id_raw, _mcp_tool_result(replayed[1], is_error=False, structured=self._structured()))

        # `code.build_status` only finishes a build the gate already let through.
        var gate_ok = tname == "code.build_status" or self._consume_gate_allowance(tname, mutating, args_str)
        if not gate_ok:
            var blocked_json = (
                '{"ok":false,"approval_required":true,"gate_seq":'
                + String(ev_seq)
                + ',"tool":'
                + json_quote(tname)
                + ',"message":"Tool call requires user approval in Studio Agent Mission Control"}'
            )
            var bev = McpToolEvent(
                seq=ev_seq,
                tool_name=tname,
                params_json=args_str,
                result_json=blocked_json,
                elapsed_ms=0.0,
                ok=False,
                is_mutating=mutating,
                blocked_by_gate=True,
            )
            bev.affected_entities = _extract_affected_entities(doc, args_node, "")
            self._record_tool_event(bev^)
            return _jsonrpc_ok(id_raw, _mcp_tool_result(blocked_json, is_error=True, structured=self._structured()))

        var t0 = get_time()
        # Undo entries made by this call are tagged with the calling agent (Phase 6 origin): socket
        # clients map to their own agent session, the in-process / stdio client to -1 ("external").
        var prev_origin = studio._active_tx_agent_id
        studio._active_tx_agent_id = (
            Int(studio.agent_for_mcp_client(self.active_client_key, self.client_name)) if self.active_client_key != 0 else -1
        )
        var outcome = self._dispatch_tool_call(
            tname, doc, args_node, studio, assets, pool, has_renderer, ren_ptr
        )
        studio._active_tx_agent_id = prev_origin
        self._last_outcome_json = outcome[1]
        self._last_outcome_failed = outcome[0]
        var elapsed_ms = max(0.0, (get_time() - t0) * 1000.0)
        var ev = McpToolEvent(
            seq=ev_seq,
            tool_name=tname,
            params_json=args_str,
            result_json=outcome[1],
            elapsed_ms=elapsed_ms,
            ok=not outcome[0],
            is_mutating=mutating,
            blocked_by_gate=False,
        )
        ev.replay_step_id = self._replay_step_id
        ev.affected_entities = _extract_affected_entities(doc, args_node, outcome[1])
        self._record_tool_event(ev^)
        return _jsonrpc_ok(id_raw, _mcp_tool_result(outcome[1], is_error=outcome[0], structured=self._structured()))

    def handle_jsonrpc(
        mut self,
        req_json: String,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> String:
        var raw = List[UInt8](capacity=req_json.byte_length())
        for b in req_json.as_bytes():
            raw.append(b)
        return self._handle_request_bytes(raw, studio, assets, pool, False, 0)

    def handle_jsonrpc_with_renderer(
        mut self,
        req_json: String,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        mut ren: FlintAaaVulkanRenderer,
    ) -> String:
        var raw = List[UInt8](capacity=req_json.byte_length())
        for b in req_json.as_bytes():
            raw.append(b)
        return self._handle_request_bytes(raw, studio, assets, pool, True, Int(Pointer(to=ren)))

    def serve_stdio_loop(
        mut self,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> Int:
        """Runs a blocking MCP `stdio` server reading bounded `Content-Length` or newline JSON-RPC from `stdin` (fd 0).
        Like socket clients, the stdio client must `initialize` first: anything but `ping` before it gets
        `MCP_ERR_NOT_INITIALIZED` (-32002)."""
        self.require_initialize = True
        var stream_buf = List[UInt8]()
        var scratch = List[UInt8](length=8192, fill=0)
        var answered = 0
        var rx_off = 0
        var rx_hint = 0
        while True:
            var space = (MAX_MCP_MESSAGE_BYTES + 1) - (len(stream_buf) - rx_off)
            var ask = min(8192, max(1, space))
            var n = Int(external_call["read", Int64](Int32(0), scratch.unsafe_ptr(), Int64(ask)))
            if n < 0:
                if last_errno() == _EINTR:
                    continue
                break
            if n == 0:
                break
            for i in range(n):
                stream_buf.append(scratch[i])

            var fatal_err = False
            while True:
                var frame = parse_mcp_frame_at(stream_buf, rx_off, rx_hint)
                if frame.protocol_error:
                    var err_resp = _jsonrpc_err("null", frame.error_code, frame.error_message)
                    var err_bytes = encode_mcp_frame(err_resp, use_content_length=frame.used_content_length)
                    _ = send_span_bounded(1, Span(err_bytes), timeout_ms=2000, is_socket=False)
                    if frame.recoverable:
                        continue
                    fatal_err = True
                    break
                if not frame.has_frame:
                    break
                var resp = self._handle_request_bytes(frame.payload, studio, assets, pool, False, 0)
                if resp.byte_length() > 0:
                    var out_bytes = encode_mcp_frame(resp, use_content_length=frame.used_content_length)
                    if not send_span_bounded(1, Span(out_bytes), timeout_ms=2000, is_socket=False):
                        fatal_err = True
                        break
                    answered += 1
            rx_hint -= rx_off
            _compact_rx(stream_buf, rx_off)
            rx_off = 0
            if rx_hint < 0:
                rx_hint = 0
            if fatal_err:
                break
        return answered


# ============================================================================
# 5. Persistent Non-Blocking Unix Domain Socket Server (`FlintMcpUnixListener`)
# ============================================================================

def _build_sockaddr_un(path: String) -> List[UInt8]:
    var addr = List[UInt8](length=110, fill=0)
    addr[0] = UInt8(1)
    addr[1] = UInt8(0)
    var pb = path.as_bytes()
    var lim = min(107, len(pb))
    for i in range(lim):
        addr[2 + i] = pb[i]
    return addr^


@no_inline
def _bind_unix(fd: Int32, addr: List[UInt8]) -> Int32:
    return external_call["bind", Int32](fd, addr.unsafe_ptr(), UInt32(110))


@no_inline
def _connect_unix(fd: Int32, addr: List[UInt8]) -> Int32:
    return external_call["connect", Int32](fd, addr.unsafe_ptr(), UInt32(110))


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
    var addr = _build_sockaddr_un(path)
    var rc = _connect_unix(Int32(fd), addr)
    var err = last_errno()
    close_fd(fd)
    return rc == 0 or err == Int32(11) or err == Int32(115)  # EAGAIN (backlog full), EINPROGRESS


def _peer_pid(cfd: Int) -> Int:
    """`SO_PEERCRED` pid of a connected `AF_UNIX` peer, or -1."""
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
    """Verifies `SO_PEERCRED` (`SOL_SOCKET=1, SO_PEERCRED=17`, 12-byte `struct ucred { pid, uid, gid }`)
    on accepted Linux `AF_UNIX` client `cfd`, rejecting any peer where `peer_uid != getuid()`."""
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
        if target_sock.byte_length() == 0 or target_sock.byte_length() > 107 or _has_forbidden_path_bytes(target_sock):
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
            if pid_sock.byte_length() > 107:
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

    def _poll_internal(
        mut self,
        mut mcp: McpServerV2,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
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
            var cfd = Int(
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
            self.client_authed.append(mcp.auth_token.byte_length() == 0)
            self.client_conn_ids.append(self.next_conn_id)
            self.client_rx_off.append(0)
            self.client_rx_hint.append(0)
            self.client_tx_bufs.append(List[UInt8]())
            self.client_tx_off.append(0)
            self.client_eof_at.append(0.0)
            mcp.set_client_peer_pid(self.next_conn_id, _peer_pid(cfd))
            self.next_conn_id += 1

        # Socket frames swap their own auth flag in; the in-process / stdio client's flag is put back after.
        var key0_auth = mcp.session_authenticated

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
                    mcp.select_client(self.client_conn_ids[ci])
                    mcp.session_authenticated = self.client_authed[ci]
                    var resp = mcp._handle_request_bytes(frame.payload, studio, assets, pool, has_renderer, ren_ptr)
                    self.client_authed[ci] = mcp.session_authenticated
                    mcp.select_client(0)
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
                mcp.forget_client(self.client_conn_ids[i])
                self._drop_client(i)
                if resume_at > i:
                    resume_at -= 1
            i -= 1
        self.rr_cursor = resume_at if budget_hit else 0
        mcp.session_authenticated = key0_auth

        return processed

    def poll_once(
        mut self,
        mut mcp: McpServerV2,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> Int:
        return self._poll_internal(mcp, studio, assets, pool, False, 0, 0, 0.0)

    def poll_once_with_renderer(
        mut self,
        mut mcp: McpServerV2,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        mut ren: FlintAaaVulkanRenderer,
        max_frames: Int = 4,
        max_budget_sec: Float64 = 0.012,
    ) -> Int:
        return self._poll_internal(mcp, studio, assets, pool, True, Int(Pointer(to=ren)), max_frames, max_budget_sec)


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
                external_call["recv", Int64](Int32(self.fd), scratch.unsafe_ptr(), Int64(16384), Int32(0x40))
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


def run_mcp_connect_stdio(sock_path: String) -> Int:
    """Pure-Mojo `stdio <-> AF_UNIX` MCP proxy (`flint-studio --mcp-connect <sock>`).

    Connects stdin/stdout directly to a live Studio `FlintMcpUnixListener` socket so
    in-Studio ACP agents can invoke live Studio MCP v2 tools with zero Python wrappers
    and automatic `SO_PEERCRED` UID authentication.

    Both directions are queued and moved only when `poll` says the destination can take bytes,
    so a slow reader on one side never stalls the other. On stdin EOF the bridge half-closes
    the socket (`shutdown(SHUT_WR)`) and keeps delivering Studio's replies until Studio closes.
    """
    var target = sock_path if sock_path.byte_length() > 0 else default_mcp_socket_path()
    if target.byte_length() == 0 or target.byte_length() > 107 or _has_forbidden_path_bytes(target):
        return 1

    var sock_fd = Int(external_call["socket", Int32](_AF_UNIX, _SOCK_STREAM | _SOCK_CLOEXEC, Int32(0)))
    if sock_fd < 0:
        return 1
    var addr = _build_sockaddr_un(target)
    if _connect_unix(Int32(sock_fd), addr) != 0:
        close_fd(sock_fd)
        return 1
    # F_GETFL = 3, F_SETFL = 4, O_NONBLOCK = 0o4000 (same value on x86-64 and aarch64).
    var fl = external_call["fcntl", Int32](Int32(sock_fd), Int32(3), Int32(0))
    if fl >= 0:
        _ = external_call["fcntl", Int32](Int32(sock_fd), Int32(4), fl | Int32(0o4000))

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
                for i in range(n0):
                    up.append(scratch[i])
            elif n0 == 0:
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
