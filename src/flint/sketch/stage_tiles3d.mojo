"""OGC 3D Tiles 1.1, Virtual Mesh & Paged Terrain Streaming Helpers (`flint.sketch.stage_tiles3d`).

Extracted from `flint.sketch.stage` to keep `stage.mojo` modular and focused.
"""
from std.collections import Dict, List
from std.ffi import external_call
from std.math import abs, isfinite, max, min, sqrt
from std.memory import bitcast
from std.sys.info import CompilationTarget
from flint.anim.pose import decompose_trs
from flint.assets.city_gis import (
    Frustum6,
    I3dmInstance,
    SUBTREE_SCHEME_OCTREE,
    SUBTREE_SCHEME_QUADTREE,
    TILESET_BV_BOX,
    TILESET_REFINE_ADD,
    TILESET_REFINE_REPLACE,
    TileBatchMetadata,
    TilesetNode,
    TilesetTree,
    ecef_to_enu_pos,
    load_3dtiles_tileset,
    morton_2d,
    morton_3d,
    parse_3dtiles_subtree,
    parse_b3dm_glb_payload,
    parse_b3dm_glb_payload_ex,
    parse_b3dm_glb_payload_with_origin,
    parse_b3dm_glb_payload_with_origin_ex,
    parse_cmpt_payload,
    parse_i3dm_payload,
    resolve_3dtiles_uri,
    select_3dtiles_sse_culled,
    select_3dtiles_sse_report_culled,
    tileset_ecef_transform_to_enu_mat4,
)
from flint.assets.glb_native import parse_native_glb
from flint.assets.jpeg import decode_image_auto
from flint.assets.json import JsonDocument, parse_json
from flint.assets.model import NativeMesh, NativeModel
from flint.core.jobs import JobPool
from flint.core.math import Mat4, Quat, Vec3
from flint.core.serial import fnv64
from flint.ecs.world import Entity, NULL_ENTITY, World
from flint.net.ws_transport import (
    TLS_CONTENT_APPLICATION_DATA,
    Tls13Session,
    tls13_build_client_finished,
    tls13_build_client_hello,
    tls13_process_server_hello,
    tls13_unwrap_record,
    tls13_wrap_record,
)
from flint.physics.world import PhysicsWorld
from flint.platform.os import (
    close_fd,
    file_size,
    get_time,
    make_dirs,
    parent_directory,
    read_bytes,
    write_file_durable,
)
from flint.procedural.terrain_graph import (
    PagedTerrainAtlas,
    PagedTerrainStreamer,
    build_cdlod_geomorph_surface_shader,
)
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS
from flint.render.material_graph import (
    MAT_FLAG_ALPHA_BLEND,
    MAT_FLAG_ALPHA_MASKED,
    MaterialAsset,
)
from flint.render.plugin import MeshRendererComponent
from flint.render.render_world import ScalableRenderer
from flint.render.surface_shader import SurfaceShader
from flint.render.virtual_mesh_stream import (
    AsyncTileStreamer,
    DecodedTilePayload,
    VirtualCamera,
    VirtualMeshStreamer,
)
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    despawn_recursive,
    set_parent,
)
from flint.sketch._models import node_transform


struct StageStreamingStats(Copyable, Movable):
    var tileset_count: Int
    var virtual_mesh_count: Int
    var resident_tile_count: Int
    var resident_cluster_count: Int
    var total_tile_loads: Int
    var total_tile_evictions: Int
    var total_cluster_loads: Int
    var total_cluster_evictions: Int
    var bytes_resident: Int
    var active_draw_meshes: Int
    var last_cut_frame: Int

    def __init__(out self):
        self.tileset_count = 0
        self.virtual_mesh_count = 0
        self.resident_tile_count = 0
        self.resident_cluster_count = 0
        self.total_tile_loads = 0
        self.total_tile_evictions = 0
        self.total_cluster_loads = 0
        self.total_cluster_evictions = 0
        self.bytes_resident = 0
        self.active_draw_meshes = 0
        self.last_cut_frame = 0


@fieldwise_init
struct _ResidentTilePickRecord(Copyable, ImplicitlyCopyable, Movable):
    var entity: Entity
    var mesh_id: Int
    var child_meta_idx: Int
    var fixed_batch_id: Int  # >= 0 for i3dm instances; -1 to look up per-vertex `_BATCHID`


struct TileFeaturePickHit(Copyable, Movable):
    """Result of picking a 3D Tiles 1.1 feature by screen pixel `(x, y)` or world ray."""

    var hit: Bool
    var tileset_handle: Int
    var node_id: Int
    var tile_uri: String
    var child_index: Int
    var batch_id: Int
    var distance_m: Float32
    var world_pos: Vec3
    var properties_json: String
    var entity: Entity

    def __init__(out self):
        self.hit = False
        self.tileset_handle = -1
        self.node_id = -1
        self.tile_uri = ""
        self.child_index = 0
        self.batch_id = -1
        self.distance_m = Float32(0.0)
        self.world_pos = Vec3()
        self.properties_json = "{}"
        self.entity = NULL_ENTITY


struct _ResidentTileGpu(Copyable, Movable):
    var node_id: Int
    var uri: String
    var entity_handles: List[Entity]
    var mesh_ids: List[Int]
    var material_ids: List[Int]
    var bindless_slots: List[Int]
    var byte_size: Int
    var last_used_frame: Int
    var metadata: TileBatchMetadata
    var child_metadata: List[TileBatchMetadata]
    var pick_records: List[_ResidentTilePickRecord]
    var i3dm_instance_count: Int

    def __init__(out self, node_id: Int = -1, uri: String = "", byte_size: Int = 0, last_used_frame: Int = 0):
        self.node_id = node_id
        self.uri = uri
        self.entity_handles = List[Entity]()
        self.mesh_ids = List[Int]()
        self.material_ids = List[Int]()
        self.bindless_slots = List[Int]()
        self.byte_size = byte_size
        self.last_used_frame = last_used_frame
        self.metadata = TileBatchMetadata()
        self.child_metadata = List[TileBatchMetadata]()
        self.pick_records = List[_ResidentTilePickRecord]()
        self.i3dm_instance_count = 0


struct _TileHttpCache(Copyable, Movable):
    """In-memory + on-disk cache for Pure-Mojo HTTP/1.1 + TLS 1.3 `206 Partial Content` 3D Tiles fetches (#067)."""

    var cache_dir: String
    var tls_peer_pubkey: List[UInt8]
    var mem_keys: List[String]
    var mem_paths: List[String]
    var mem_bytes: List[List[UInt8]]
    var mem_status_codes: List[Int]
    var http_fetches: Int
    var cache_hits: Int
    var range_206_hits: Int

    def __init__(out self, cache_dir: String = "", tls_peer_pubkey: List[UInt8] = List[UInt8]()):
        self.tls_peer_pubkey = tls_peer_pubkey.copy()
        if cache_dir.byte_length() > 0:
            self.cache_dir = cache_dir
        else:
            var pid = Int(external_call["getpid", Int32]())
            self.cache_dir = "/tmp/flint_3dtiles_http_cache_" + String(pid)
        self.mem_keys = List[String]()
        self.mem_paths = List[String]()
        self.mem_bytes = List[List[UInt8]]()
        self.mem_status_codes = List[Int]()
        self.http_fetches = 0
        self.cache_hits = 0
        self.range_206_hits = 0

    def __init__(out self, *, copy: Self):
        self.cache_dir = copy.cache_dir
        self.tls_peer_pubkey = copy.tls_peer_pubkey.copy()
        self.mem_keys = copy.mem_keys.copy()
        self.mem_paths = copy.mem_paths.copy()
        self.mem_bytes = List[List[UInt8]](capacity=len(copy.mem_bytes))
        for i in range(len(copy.mem_bytes)):
            self.mem_bytes.append(copy.mem_bytes[i].copy())
        self.mem_status_codes = copy.mem_status_codes.copy()
        self.http_fetches = copy.http_fetches
        self.cache_hits = copy.cache_hits
        self.range_206_hits = copy.range_206_hits


def _http_is_remote_uri(uri: String) -> Bool:
    return uri.startswith("http://") or uri.startswith("https://")


def _http_parent_url(url: String) -> String:
    var b = url.as_bytes()
    var n = len(b)
    var scheme_end = url.find("://").or_else(-1)
    var min_slash = (scheme_end + 3) if scheme_end >= 0 else 0
    var q_pos = url.find("?").or_else(-1)
    var end_i = q_pos if q_pos >= 0 else n
    var last_slash = -1
    for i in range(end_i - 1, min_slash - 1, -1):
        if b[i] == 47:  # '/'
            last_slash = i
            break
    if last_slash >= min_slash:
        return String(url[byte=0 : last_slash + 1])
    if end_i > 0:
        return String(url[byte=0:end_i]) + "/"
    return url


def _http_resolve_url(base_url: String, rel: String) -> String:
    if _http_is_remote_uri(rel):
        return rel
    if rel.startswith("/"):
        var scheme_end = base_url.find("://").or_else(-1)
        if scheme_end >= 0:
            var after = scheme_end + 3
            var bb = base_url.as_bytes()
            var host_end = len(bb)
            for i in range(after, len(bb)):
                if bb[i] == 47:
                    host_end = i
                    break
            return String(base_url[byte=0:host_end]) + rel
    var parent = base_url if base_url.endswith("/") else _http_parent_url(base_url)
    var r = rel
    while r.startswith("./"):
        var next_r = String(r[byte=2 : r.byte_length()])
        r = next_r^
    return parent + r


def _http_ascii_lower(s: String) -> String:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        var c = sb[i]
        if c >= 65 and c <= 90:
            out.append(c + 32)
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


def _http_trim(s: String) -> String:
    var sb = s.as_bytes()
    var a = 0
    var b = len(sb)
    while a < b and (sb[a] == 32 or sb[a] == 9 or sb[a] == 13 or sb[a] == 10):
        a += 1
    while b > a and (sb[b - 1] == 32 or sb[b - 1] == 9 or sb[b - 1] == 13 or sb[b - 1] == 10):
        b -= 1
    return String(s[byte=a:b])


def _http_parse_int(s: String, default_val: Int = -1) -> Int:
    var t = _http_trim(s)
    var tb = t.as_bytes()
    if len(tb) == 0:
        return default_val
    var v = 0
    var any_d = False
    for i in range(len(tb)):
        var c = tb[i]
        if c >= 48 and c <= 57:
            v = v * 10 + Int(c - 48)
            any_d = True
        else:
            break
    return v if any_d else default_val


def _http_parse_hex(s: String) -> Int:
    var t = _http_trim(s)
    var tb = t.as_bytes()
    var v = 0
    var any_d = False
    for i in range(len(tb)):
        var c = tb[i]
        if c >= 48 and c <= 57:
            v = (v << 4) | Int(c - 48)
            any_d = True
        elif c >= 97 and c <= 102:
            v = (v << 4) | Int(c - 87)
            any_d = True
        elif c >= 65 and c <= 70:
            v = (v << 4) | Int(c - 55)
            any_d = True
        else:
            break
    return v if any_d else -1


def _http_url_ext(url: String) -> String:
    var path_end = url.byte_length()
    var q = url.find("?").or_else(-1)
    if q >= 0 and q < path_end:
        path_end = q
    var h = url.find("#").or_else(-1)
    if h >= 0 and h < path_end:
        path_end = h
    var pb = url.as_bytes()
    var dot = -1
    var slash = -1
    for i in range(path_end - 1, -1, -1):
        if pb[i] == 47:
            slash = i
            break
        if pb[i] == 46 and dot < 0:
            dot = i
    if dot > slash and dot >= 0 and path_end - dot <= 12:
        return String(url[byte=dot:path_end])
    return ".bin"


def _http_hex_u64(v: UInt64) -> String:
    var digits = "0123456789abcdef".as_bytes()
    var out = List[UInt8](capacity=16)
    for shift in range(15, -1, -1):
        out.append(digits[Int((v >> UInt64(shift * 4)) & UInt64(0xF))])
    return String(unsafe_from_utf8=out)


def _parse_http_url(url: String) -> Tuple[Bool, Bool, String, Int, String]:
    """Parses `http://` or `https://` URL into `(ok, is_https, host, port, path)`."""
    var is_https: Bool
    var rest: String
    if url.startswith("https://"):
        is_https = True
        rest = String(url[byte=8 : url.byte_length()])
    elif url.startswith("http://"):
        is_https = False
        rest = String(url[byte=7 : url.byte_length()])
    else:
        return (False, False, String(), 0, String())
    var rb = rest.as_bytes()
    var slash_i = len(rb)
    for i in range(len(rb)):
        if rb[i] == 47:  # '/'
            slash_i = i
            break
    var authority = String(rest[byte=0:slash_i])
    var path = String(rest[byte=slash_i : len(rb)]) if slash_i < len(rb) else String("/")
    if authority.byte_length() == 0:
        return (False, is_https, String(), 0, String())
    var host = authority
    var port = 443 if is_https else 80
    var ab = authority.as_bytes()
    if ab[0] == 91:  # '[' IPv6 literal
        var close_b = authority.find("]").or_else(-1)
        if close_b < 0:
            return (False, is_https, String(), 0, String())
        host = String(authority[byte=1:close_b])
        if close_b + 1 < len(ab) and ab[close_b + 1] == 58:
            var p = _http_parse_int(String(authority[byte=close_b + 2 : len(ab)]), -1)
            if p <= 0 or p > 65535:
                return (False, is_https, String(), 0, String())
            port = p
    else:
        var colon_i = -1
        for i in range(len(ab) - 1, -1, -1):
            if ab[i] == 58:
                colon_i = i
                break
        if colon_i >= 0:
            host = String(authority[byte=0:colon_i])
            var p = _http_parse_int(String(authority[byte=colon_i + 1 : len(ab)]), -1)
            if p <= 0 or p > 65535:
                return (False, is_https, String(), 0, String())
            port = p
    return (host.byte_length() > 0, is_https, host, port, path)


def _tcp_parse_ipv4(host: String) -> Tuple[Bool, UInt32]:
    if host == "localhost":
        return (True, (UInt32(127) << 24) | UInt32(1))
    var hb = host.as_bytes()
    var parts = Array[Int, 4](fill=0)
    var p_idx = 0
    var cur = 0
    var digits = 0
    for i in range(len(hb)):
        var c = hb[i]
        if c == 46:  # '.'
            if digits == 0 or cur > 255 or p_idx >= 3:
                return (False, UInt32(0))
            parts[p_idx] = cur
            p_idx += 1
            cur = 0
            digits = 0
        elif c >= 48 and c <= 57:
            cur = cur * 10 + Int(c - 48)
            digits += 1
            if cur > 255:
                return (False, UInt32(0))
        else:
            return (False, UInt32(0))
    if digits == 0 or p_idx != 3:
        return (False, UInt32(0))
    parts[3] = cur
    var ip = (
        (UInt32(parts[0]) << 24)
        | (UInt32(parts[1]) << 16)
        | (UInt32(parts[2]) << 8)
        | UInt32(parts[3])
    )
    return (True, ip)


def _tcp_connect_host(host: String, port: Int, timeout_ms: Int = 3000) -> Int:
    """Opens a blocking Pure-Mojo TCP socket to `host:port` with send/recv timeouts."""
    comptime if CompilationTarget.is_linux():
        comptime AF_INET: Int32 = 2
        comptime SOCK_STREAM: Int32 = 1
        comptime SOL_SOCKET: Int32 = 1
        comptime SO_RCVTIMEO: Int32 = 20
        comptime SO_SNDTIMEO: Int32 = 21

        var tv = List[Int64](length=2, fill=Int64(0))
        tv[0] = Int64(max(1, timeout_ms // 1000))
        tv[1] = Int64((max(0, timeout_ms % 1000)) * 1000)

        var ip4 = _tcp_parse_ipv4(host)
        if ip4[0]:
            var fd = Int(external_call["socket", Int32](AF_INET, SOCK_STREAM, Int32(0)))
            if fd < 0:
                return -1
            _ = external_call["setsockopt", Int32](Int32(fd), SOL_SOCKET, SO_RCVTIMEO, tv.unsafe_ptr(), UInt32(16))
            _ = external_call["setsockopt", Int32](Int32(fd), SOL_SOCKET, SO_SNDTIMEO, tv.unsafe_ptr(), UInt32(16))
            var sa = List[UInt8](length=16, fill=UInt8(0))
            sa[0] = UInt8(2)  # AF_INET little-endian
            sa[1] = UInt8(0)
            sa[2] = UInt8((port >> 8) & 0xFF)
            sa[3] = UInt8(port & 0xFF)
            sa[4] = UInt8((ip4[1] >> 24) & UInt32(0xFF))
            sa[5] = UInt8((ip4[1] >> 16) & UInt32(0xFF))
            sa[6] = UInt8((ip4[1] >> 8) & UInt32(0xFF))
            sa[7] = UInt8(ip4[1] & UInt32(0xFF))
            var rc = external_call["connect", Int32](Int32(fd), sa.unsafe_ptr(), UInt32(16))
            _ = len(sa)
            _ = len(tv)
            if rc != Int32(0):
                close_fd(fd)
                return -1
            return fd

        # DNS fallback via POSIX getaddrinfo(3) on Linux x86_64/aarch64
        var host_z = host
        var port_z = String(port)
        var hints = List[UInt8](length=48, fill=UInt8(0))
        # ai_family = AF_INET(2) at offset 4, ai_socktype = SOCK_STREAM(1) at offset 8
        hints[4] = UInt8(2)
        hints[8] = UInt8(1)
        var res_slot = List[Int](length=1, fill=0)
        var gai = external_call["getaddrinfo", Int32](
            host_z.as_c_string_span(),
            port_z.as_c_string_span(),
            hints.unsafe_ptr(),
            res_slot.unsafe_ptr(),
        )
        _ = len(hints)
        if gai != Int32(0) or res_slot[0] == 0:
            return -1
        var cur_ai = res_slot[0]
        var connected_fd = -1
        while cur_ai != 0:
            var ai_i32 = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=cur_ai)
            var fam = ai_i32[unsafe_offset=1]
            var stype = ai_i32[unsafe_offset=2]
            var proto = ai_i32[unsafe_offset=3]
            var addrlen = UInt32(ai_i32[unsafe_offset=4])
            var ai_i64 = Pointer[Int, ImmAnyOrigin](unsafe_from_address=cur_ai)
            var ai_addr = ai_i64[unsafe_offset=3]  # offset 24 on 64-bit Linux
            var ai_next = ai_i64[unsafe_offset=5]  # offset 40 on 64-bit Linux
            if ai_addr != 0 and addrlen > UInt32(0) and Int(addrlen) <= 128:
                var fd = Int(external_call["socket", Int32](fam, stype, proto))
                if fd >= 0:
                    _ = external_call["setsockopt", Int32](Int32(fd), SOL_SOCKET, SO_RCVTIMEO, tv.unsafe_ptr(), UInt32(16))
                    _ = external_call["setsockopt", Int32](Int32(fd), SOL_SOCKET, SO_SNDTIMEO, tv.unsafe_ptr(), UInt32(16))
                    var sa_buf = List[UInt8](capacity=Int(addrlen))
                    var src_p = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=ai_addr)
                    for bi in range(Int(addrlen)):
                        sa_buf.append(src_p[unsafe_offset=bi])
                    var rc = external_call["connect", Int32](Int32(fd), sa_buf.unsafe_ptr(), addrlen)
                    _ = len(sa_buf)
                    if rc == Int32(0):
                        connected_fd = fd
                        break
                    close_fd(fd)
            cur_ai = ai_next
        external_call["freeaddrinfo", NoneType](res_slot[0])
        _ = len(tv)
        return connected_fd
    else:
        return -1


def _tcp_send_all(fd: Int, data: List[UInt8]) -> Bool:
    var total = len(data)
    if total == 0:
        return True
    var sent = 0
    while sent < total:
        var n = Int(
            external_call["send", Int64](
                Int32(fd),
                data.unsafe_ptr().unsafe_offset(sent),
                Int64(total - sent),
                Int32(0x4000),  # MSG_NOSIGNAL
            )
        )
        if n <= 0:
            _ = len(data)
            return False
        sent += n
    _ = len(data)
    return True


def _tcp_recv_exact(fd: Int, n_bytes: Int) -> Tuple[Bool, List[UInt8]]:
    var out = List[UInt8](length=max(0, n_bytes), fill=UInt8(0))
    if n_bytes <= 0:
        return (True, out^)
    var got = 0
    while got < n_bytes:
        var n = Int(
            external_call["recv", Int64](
                Int32(fd),
                out.unsafe_ptr().unsafe_offset(got),
                Int64(n_bytes - got),
                Int32(0),
            )
        )
        if n <= 0:
            return (False, List[UInt8]())
        got += n
    return (True, out^)


def _tcp_recv_all_eof(fd: Int, max_bytes: Int = 32 * 1024 * 1024) -> List[UInt8]:
    var out = List[UInt8]()
    var chunk = List[UInt8](length=16384, fill=UInt8(0))
    while len(out) < max_bytes:
        var want = min(16384, max_bytes - len(out))
        var n = Int(external_call["recv", Int64](Int32(fd), chunk.unsafe_ptr(), Int64(want), Int32(0)))
        if n <= 0:
            break
        for i in range(n):
            out.append(chunk[i])
    _ = len(chunk)
    return out^


def _tcp_recv_tls_record(fd: Int) -> Tuple[Bool, UInt8, List[UInt8]]:
    var hdr = _tcp_recv_exact(fd, 5)
    if not hdr[0] or len(hdr[1]) < 5:
        return (False, UInt8(0), List[UInt8]())
    var rtype = hdr[1][0]
    var rlen = (Int(hdr[1][3]) << 8) | Int(hdr[1][4])
    if rlen < 0 or rlen > 18432:
        return (False, rtype, List[UInt8]())
    var body = _tcp_recv_exact(fd, rlen)
    if not body[0]:
        return (False, rtype, List[UInt8]())
    var rec = List[UInt8](capacity=5 + rlen)
    for i in range(5):
        rec.append(hdr[1][i])
    for i in range(rlen):
        rec.append(body[1][i])
    return (True, rtype, rec^)


def _decode_http_chunked(body: List[UInt8]) -> List[UInt8]:
    var out = List[UInt8]()
    var i = 0
    var n = len(body)
    while i < n:
        var line_end = -1
        for j in range(i, n - 1):
            if body[j] == 13 and body[j + 1] == 10:
                line_end = j
                break
        if line_end < 0:
            break
        var sz_bytes = List[UInt8](capacity=line_end - i)
        for j in range(i, line_end):
            if body[j] == 59:  # ';' chunk extension
                break
            sz_bytes.append(body[j])
        var chunk_sz = _http_parse_hex(String(unsafe_from_utf8=sz_bytes))
        if chunk_sz <= 0:
            break
        var data_start = line_end + 2
        var data_end = min(n, data_start + chunk_sz)
        for j in range(data_start, data_end):
            out.append(body[j])
        i = data_end
        if i + 1 < n and body[i] == 13 and body[i + 1] == 10:
            i += 2
    return out^


def _parse_http11_response(raw: List[UInt8]) -> Tuple[Bool, Int, List[UInt8], Int, Int]:
    """Parses HTTP/1.1 response headers & body (`200 OK` / `206 Partial Content`, Content-Length,
    chunked transfer encoding, and Content-Range)."""
    var n = len(raw)
    var hdr_end = -1
    for i in range(n - 3):
        if raw[i] == 13 and raw[i + 1] == 10 and raw[i + 2] == 13 and raw[i + 3] == 10:
            hdr_end = i
            break
    if hdr_end < 12:
        return (False, 0, List[UInt8](), 0, -1)
    var hdr_bytes = List[UInt8](capacity=hdr_end)
    for i in range(hdr_end):
        hdr_bytes.append(raw[i])
    var hdr_str = String(unsafe_from_utf8=hdr_bytes)
    var lines = hdr_str.split("\r\n")
    if len(lines) == 0:
        return (False, 0, List[UInt8](), 0, -1)
    var status_line = String(lines[0])
    var sp1 = status_line.find(" ").or_else(-1)
    if sp1 < 0:
        return (False, 0, List[UInt8](), 0, -1)
    var status_code = _http_parse_int(String(status_line[byte=sp1 + 1 : status_line.byte_length()]), 0)
    var content_len = -1
    var is_chunked = False
    var range_start = 0
    var range_total = -1
    for li in range(1, len(lines)):
        var line = String(lines[li])
        var col = line.find(":").or_else(-1)
        if col <= 0:
            continue
        var k = _http_ascii_lower(_http_trim(String(line[byte=0:col])))
        var v = _http_trim(String(line[byte=col + 1 : line.byte_length()]))
        if k == "content-length":
            content_len = _http_parse_int(v, -1)
        elif k == "transfer-encoding":
            if _http_ascii_lower(v).find("chunked").or_else(-1) >= 0:
                is_chunked = True
        elif k == "content-range":
            # e.g. `bytes 0-511/1024`
            var vl = _http_ascii_lower(v)
            var bs = vl.find("bytes ").or_else(-1)
            if bs >= 0:
                var rest = String(vl[byte=bs + 6 : vl.byte_length()])
                var dash = rest.find("-").or_else(-1)
                var sl = rest.find("/").or_else(-1)
                if dash > 0:
                    range_start = max(0, _http_parse_int(String(rest[byte=0:dash]), 0))
                if sl >= 0 and sl + 1 < rest.byte_length():
                    range_total = _http_parse_int(String(rest[byte=sl + 1 : rest.byte_length()]), -1)

    var body_off = hdr_end + 4
    var raw_body_len = max(0, n - body_off)
    if content_len >= 0 and not is_chunked and content_len < raw_body_len:
        raw_body_len = content_len
    var body = List[UInt8](capacity=raw_body_len)
    for i in range(raw_body_len):
        body.append(raw[body_off + i])
    if is_chunked:
        body = _decode_http_chunked(body)
    return (status_code > 0, status_code, body^, range_start, range_total)


def _fetch_3dtiles_http_range(
    url: String,
    byte_start: Int,
    byte_end: Int,
    mut cache: _TileHttpCache,
) -> Tuple[Bool, Int, String, List[UInt8]]:
    """Pure-Mojo HTTP/1.1 + `Tls13Session` `206 Partial Content` / `200 OK` 3D Tiles range fetcher (#067).

    Supports `http://` and `https://`, `Range: bytes=start-end`, in-memory + disk tile caching,
    and executes `AsyncTileStreamer.planned_http_requests` for remote `.json`/`.subtree`/`.b3dm`/`.i3dm`.
    """
    var eff_start = max(0, byte_start)
    var eff_end = byte_end
    var cache_key = url + "|" + String(eff_start) + "|" + String(eff_end)
    if len(cache.tls_peer_pubkey) > 0:
        # Reject a downgrade and keep cached bytes scoped to their trusted identity.
        if not url.startswith("https://") or len(cache.tls_peer_pubkey) != 32:
            return (False, 0, String(), List[UInt8]())
        cache_key += "|ed25519"
        for b in cache.tls_peer_pubkey:
            cache_key += ":" + String(Int(b))

    # 1. In-memory cache hit
    for i in range(len(cache.mem_keys)):
        if cache.mem_keys[i] == cache_key:
            cache.cache_hits += 1
            return (True, cache.mem_status_codes[i], cache.mem_paths[i], cache.mem_bytes[i].copy())

    # 2. On-disk cache hit (preserving `.b3dm`/`.i3dm`/`.subtree`/`.json` extension for decoders)
    var key_bytes = List[UInt8](capacity=cache_key.byte_length())
    for kb in cache_key.as_bytes():
        key_bytes.append(kb)
    var key_hash = fnv64(key_bytes)
    var ext = _http_url_ext(url)
    var disk_path = cache.cache_dir + "/t3d_" + _http_hex_u64(key_hash) + ext
    var disk_bytes = read_bytes(disk_path)
    if len(disk_bytes) > 0:
        cache.cache_hits += 1
        var st_code = 206 if (eff_start > 0 or eff_end >= 0) else 200
        cache.mem_keys.append(cache_key)
        cache.mem_paths.append(disk_path)
        cache.mem_bytes.append(disk_bytes.copy())
        cache.mem_status_codes.append(st_code)
        return (True, st_code, disk_path, disk_bytes^)

    # 3. Parse URL and open Pure-Mojo TCP socket
    var parsed = _parse_http_url(url)
    if not parsed[0]:
        return (False, 0, String(), List[UInt8]())
    var is_https = parsed[1]
    var host = parsed[2]
    var port = parsed[3]
    var path = parsed[4]

    var fd = _tcp_connect_host(host, port, 3000)
    if fd < 0:
        return (False, 0, String(), List[UInt8]())

    var host_hdr = host
    if (is_https and port != 443) or (not is_https and port != 80):
        host_hdr = host + ":" + String(port)
    var req_str = (
        "GET " + path + " HTTP/1.1\r\n"
        + "Host: " + host_hdr + "\r\n"
        + "User-Agent: Flint3DTiles/1.1\r\n"
        + "Connection: close\r\n"
    )
    var want_range = eff_start > 0 or eff_end >= 0
    if want_range:
        if eff_end >= eff_start:
            req_str += "Range: bytes=" + String(eff_start) + "-" + String(eff_end) + "\r\n"
        else:
            req_str += "Range: bytes=" + String(eff_start) + "-\r\n"
    req_str += "\r\n"

    var req_bytes = List[UInt8](capacity=req_str.byte_length())
    for b in req_str.as_bytes():
        req_bytes.append(b)

    var resp_raw = List[UInt8]()
    if is_https:
        var tls = Tls13Session(is_server=False)
        if len(cache.tls_peer_pubkey) > 0 and not tls.set_expected_peer_pubkey(cache.tls_peer_pubkey):
            close_fd(fd)
            return (False, 0, String(), List[UInt8]())
        var ch = tls13_build_client_hello(tls, host)
        if not _tcp_send_all(fd, ch):
            close_fd(fd)
            return (False, 0, String(), List[UInt8]())
        # Read TLS 1.3 server flight: ServerHello (type 22), optional CCS (type 20), encrypted flight (type 23)
        var r1 = _tcp_recv_tls_record(fd)
        if not r1[0] or r1[1] != UInt8(22):
            close_fd(fd)
            return (False, 0, String(), List[UInt8]())
        var r2 = _tcp_recv_tls_record(fd)
        if r2[0] and r2[1] == UInt8(20):
            r2 = _tcp_recv_tls_record(fd)
        if not r2[0] or r2[1] != TLS_CONTENT_APPLICATION_DATA:
            close_fd(fd)
            return (False, 0, String(), List[UInt8]())
        var server_flight = List[UInt8](capacity=len(r1[2]) + len(r2[2]))
        for i in range(len(r1[2])):
            server_flight.append(r1[2][i])
        for i in range(len(r2[2])):
            server_flight.append(r2[2][i])
        if not tls13_process_server_hello(tls, server_flight):
            close_fd(fd)
            return (False, 0, String(), List[UInt8]())
        var cfin = tls13_build_client_finished(tls)
        if not _tcp_send_all(fd, cfin):
            close_fd(fd)
            return (False, 0, String(), List[UInt8]())
        var wrapped_req = tls13_wrap_record(tls, TLS_CONTENT_APPLICATION_DATA, req_bytes)
        if not _tcp_send_all(fd, wrapped_req):
            close_fd(fd)
            return (False, 0, String(), List[UInt8]())
        # Decrypt TLS application-data records until EOF or TLS close_notify alert
        while len(resp_raw) < 32 * 1024 * 1024:
            var rec = _tcp_recv_tls_record(fd)
            if not rec[0]:
                break
            if rec[1] == UInt8(20):
                continue
            if rec[1] != TLS_CONTENT_APPLICATION_DATA:
                break
            var unw = tls13_unwrap_record(tls, rec[2])
            if not unw[0]:
                break
            if unw[1] == UInt8(21):  # TLS Alert (e.g. close_notify)
                break
            if unw[1] == TLS_CONTENT_APPLICATION_DATA:
                for i in range(len(unw[2])):
                    resp_raw.append(unw[2][i])
    else:
        if not _tcp_send_all(fd, req_bytes):
            close_fd(fd)
            return (False, 0, String(), List[UInt8]())
        resp_raw = _tcp_recv_all_eof(fd)
    close_fd(fd)

    var parsed_resp = _parse_http11_response(resp_raw)
    if not parsed_resp[0]:
        return (False, 0, String(), List[UInt8]())
    var status_code = parsed_resp[1]
    if status_code != 200 and status_code != 206:
        return (False, status_code, String(), List[UInt8]())

    var body = parsed_resp[2].copy()
    if status_code == 206:
        cache.range_206_hits += 1
    elif want_range:
        # Server ignored Range header and returned 200 OK; honor exact requested slice
        var b_lo = min(len(body), eff_start)
        var b_hi = min(len(body), eff_end + 1) if eff_end >= eff_start else len(body)
        var sliced = List[UInt8](capacity=max(0, b_hi - b_lo))
        for i in range(b_lo, b_hi):
            sliced.append(body[i])
        body = sliced^

    _ = make_dirs(cache.cache_dir)
    _ = write_file_durable(disk_path, body, sync=False)
    cache.http_fetches += 1
    cache.mem_keys.append(cache_key)
    cache.mem_paths.append(disk_path)
    cache.mem_bytes.append(body.copy())
    cache.mem_status_codes.append(status_code)
    return (True, status_code, disk_path, body^)


struct _TilesetStreamEntry(Copyable, Movable):
    var handle_id: Int
    var tileset_path: String
    var sse_threshold_px: Float32
    var max_resident_tiles: Int
    var tree: TilesetTree
    var anchor_entity: Entity
    var resident_mask: List[Bool]
    var resident_tiles: List[_ResidentTileGpu]
    var async_streamer: AsyncTileStreamer
    var http_cache: _TileHttpCache
    var total_loads: Int
    var total_evictions: Int
    var bytes_resident: Int
    var dirty: Bool

    def __init__(
        out self,
        handle_id: Int,
        tileset_path: String,
        sse_threshold_px: Float32,
        max_resident_tiles: Int,
        var tree: TilesetTree,
        anchor_entity: Entity,
        http_cache: _TileHttpCache = _TileHttpCache(),
    ):
        self.handle_id = handle_id
        self.tileset_path = tileset_path
        self.sse_threshold_px = sse_threshold_px
        self.max_resident_tiles = max(1, max_resident_tiles)
        var n_nodes = len(tree.nodes)
        self.tree = tree^
        self.anchor_entity = anchor_entity
        self.resident_mask = List[Bool](length=n_nodes, fill=False)
        self.resident_tiles = List[_ResidentTileGpu]()
        self.async_streamer = AsyncTileStreamer(max_commits_per_frame=2, worker_threads=2)
        self.http_cache = http_cache.copy()
        self.total_loads = 0
        self.total_evictions = 0
        self.bytes_resident = 0
        self.dirty = True


@fieldwise_init
struct _ResidentClusterEntity(Copyable, Movable):
    var toc_idx: Int
    var mesh_id: Int
    var entity: Entity


struct _VirtualMeshStreamEntry(Copyable, Movable):
    var handle_id: Int
    var flvm_path: String
    var budget_bytes: Int
    var error_threshold_px: Float32
    var mat_id: Int
    var anchor_entity: Entity
    var streamer: VirtualMeshStreamer
    var active_entities: List[_ResidentClusterEntity]
    var dirty: Bool

    def __init__(
        out self,
        handle_id: Int,
        flvm_path: String,
        budget_bytes: Int,
        error_threshold_px: Float32,
        mat_id: Int,
        anchor_entity: Entity,
        var streamer: VirtualMeshStreamer,
    ):
        self.handle_id = handle_id
        self.flvm_path = flvm_path
        self.budget_bytes = budget_bytes
        self.error_threshold_px = error_threshold_px
        self.mat_id = mat_id
        self.anchor_entity = anchor_entity
        self.streamer = streamer^
        self.active_entities = List[_ResidentClusterEntity]()
        self.dirty = True


@fieldwise_init
struct _ResidentTerrainTile(Copyable, ImplicitlyCopyable, Movable):
    var tile_x: Int
    var tile_z: Int
    var span_tiles: Int
    var lod_level: Int
    var morph_factor: Float32
    var mesh_id: Int
    var mat_id: Int
    var shader_id: Int
    var entity: Entity
    var phys_body_slot: Int
    var has_collider: Bool


struct _PagedTerrainStreamEntry(Movable):
    var handle: Int
    var mat_id: Int
    var base_asset: MaterialAsset
    var cdlod_shader: SurfaceShader
    var cdlod_spv: List[UInt32]
    var cdlod_spv_rt: List[UInt32]
    var cdlod_wpo_spv: List[UInt32]
    var cdlod_glsl: String
    var cdlod_wgsl: String
    var shared_mat_id: Int
    var shared_shader_id: Int
    var gpu_morph_uniform_pushes: Int
    var skirt_depth: Float32
    var atlas: PagedTerrainAtlas
    var streamer: PagedTerrainStreamer
    var active_tiles: List[_ResidentTerrainTile]
    var dirty: Bool

    def __init__(
        out self,
        handle: Int,
        mat_id: Int,
        var atlas: PagedTerrainAtlas,
        var streamer: PagedTerrainStreamer,
        skirt_depth: Float32 = Float32(3.0),
        base_asset: MaterialAsset = MaterialAsset(base_color=Vec3(0.45, 0.42, 0.36), roughness=0.86, metallic=0.0),
    ):
        self.handle = handle
        self.mat_id = mat_id
        self.base_asset = base_asset.copy()
        var cdlod_shader = build_cdlod_geomorph_surface_shader(
            shader_name="cdlod_gpu_shared_" + String(handle)
        )
        self.cdlod_spv = cdlod_shader.compile_spirv(enable_ray_query=False, use_tile_list=True)
        self.cdlod_spv_rt = cdlod_shader.compile_spirv(enable_ray_query=True, use_tile_list=True)
        self.cdlod_wpo_spv = cdlod_shader.compile_spirv_wpo_vertex()
        self.cdlod_glsl = cdlod_shader.compile_glsl_es300(include_version_header=False)
        self.cdlod_wgsl = cdlod_shader.compile_wgsl()
        self.cdlod_shader = cdlod_shader^
        self.shared_mat_id = -1
        self.shared_shader_id = -1
        self.gpu_morph_uniform_pushes = 0
        self.skirt_depth = skirt_depth
        self.atlas = atlas^
        self.streamer = streamer^
        self.active_tiles = List[_ResidentTerrainTile]()
        self.dirty = True




def _collect_unique_slot(mut dst: List[Int], slot: Int):
    if slot < 0 or slot >= AAA_MAX_BINDLESS:
        return
    for i in range(len(dst)):
        if dst[i] == slot:
            return
    dst.append(slot)


def _collect_unique_id(mut dst: List[Int], id_val: Int):
    if id_val < 0:
        return
    for i in range(len(dst)):
        if dst[i] == id_val:
            return
    dst.append(id_val)


def _evict_resident_tile(
    mut ts: _TilesetStreamEntry,
    idx: Int,
    mut world: World,
    mut renderer: ScalableRenderer,
):
    if idx < 0 or idx >= len(ts.resident_tiles):
        return
    var tile = ts.resident_tiles.pop(idx)
    for ei in range(len(tile.entity_handles)):
        var e = tile.entity_handles[ei]
        if world.is_alive(e):
            _ = despawn_recursive(world, e)
    for mi in range(len(tile.mesh_ids)):
        _ = renderer.remove_mesh(tile.mesh_ids[mi])
    for mi in range(len(tile.material_ids)):
        _ = renderer.remove_material(tile.material_ids[mi])
    for si in range(len(tile.bindless_slots)):
        _ = renderer.evict_bindless_texture_slot(tile.bindless_slots[si])
    if tile.node_id >= 0 and tile.node_id < len(ts.resident_mask):
        ts.resident_mask[tile.node_id] = False
    ts.bytes_resident = max(0, ts.bytes_resident - tile.byte_size)
    ts.total_evictions += 1


def _tile_root_local_transform(ts: _TilesetStreamEntry, nid: Int, applied_rtc: Bool) -> LocalTransform:
    if nid < 0 or nid >= len(ts.tree.nodes):
        return LocalTransform()
    ref node = ts.tree.nodes[nid]
    if applied_rtc or len(node.transform_f64) != 16:
        return LocalTransform()
    ref tf = node.transform_f64
    if ts.tree.has_geo_origin:
        var tx = tf[12]
        var ty = tf[13]
        var tz = tf[14]
        if sqrt(tx * tx + ty * ty + tz * tz) > 1.0e6:
            var m_enu = tileset_ecef_transform_to_enu_mat4(
                tf, ts.tree.origin_lat, ts.tree.origin_lon, ts.tree.origin_alt
            )
            var trs_enu = decompose_trs(m_enu)
            return LocalTransform(trs_enu[0], trs_enu[1], trs_enu[2])
    var m = Mat4()
    for i in range(16):
        m.values[i] = Float32(tf[i])
    var trs = decompose_trs(m)
    return LocalTransform(trs[0], trs[1], trs[2])


def _t3d_replace_str(s: String, needle: String, repl: String) -> String:
    var nlen = needle.byte_length()
    var slen = s.byte_length()
    if nlen == 0 or slen == 0:
        return s
    var out = String("")
    var cur = 0
    while cur < slen:
        var pos = s.find(needle, cur).or_else(-1)
        if pos < 0:
            out += String(s[byte=cur:slen])
            break
        out += String(s[byte=cur:pos])
        out += repl
        cur = pos + nlen
    return out^


def _t3d_expand_uri_template(tmpl: String, level: Int, x: Int, y: Int, z: Int) -> String:
    var u = _t3d_replace_str(tmpl, "{level}", String(level))
    u = _t3d_replace_str(u, "{x}", String(x))
    u = _t3d_replace_str(u, "{y}", String(y))
    u = _t3d_replace_str(u, "{z}", String(z))
    return u^


def _t3d_read_u32_le(data: List[UInt8], off: Int) -> Int:
    if off < 0 or off + 4 > len(data):
        return 0
    return (
        Int(data[off])
        | (Int(data[off + 1]) << 8)
        | (Int(data[off + 2]) << 16)
        | (Int(data[off + 3]) << 24)
    )


def _t3d_read_f32_le(data: List[UInt8], off: Int) -> Float32:
    if off < 0 or off + 4 > len(data):
        return Float32(0.0)
    var u = (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << UInt32(8))
        | (UInt32(data[off + 2]) << UInt32(16))
        | (UInt32(data[off + 3]) << UInt32(24))
    )
    return bitcast[DType.float32](u)


def _t3d_quat_from_up_right(up_raw: Vec3, right_raw: Vec3) -> Quat:
    var u = up_raw.normalized()
    var r = right_raw.normalized()
    if u.length_squared() < Float32(1e-6) or r.length_squared() < Float32(1e-6):
        return Quat.identity()
    var f = r.cross(u).normalized()
    if f.length_squared() < Float32(1e-6):
        return Quat.identity()
    r = u.cross(f).normalized()
    # Rotation matrix columns = (r, u, f)
    var m00 = r.x; var m01 = u.x; var m02 = f.x
    var m10 = r.y; var m11 = u.y; var m12 = f.y
    var m20 = r.z; var m21 = u.z; var m22 = f.z
    var tr = m00 + m11 + m22
    var qx: Float32; var qy: Float32; var qz: Float32; var qw: Float32
    if tr > Float32(0.0):
        var s = sqrt(tr + Float32(1.0)) * Float32(2.0)
        qw = Float32(0.25) * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        var s = sqrt(max(Float32(1e-8), Float32(1.0) + m00 - m11 - m22)) * Float32(2.0)
        qw = (m21 - m12) / s
        qx = Float32(0.25) * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        var s = sqrt(max(Float32(1e-8), Float32(1.0) + m11 - m00 - m22)) * Float32(2.0)
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = Float32(0.25) * s
        qz = (m12 + m21) / s
    else:
        var s = sqrt(max(Float32(1e-8), Float32(1.0) + m22 - m00 - m11)) * Float32(2.0)
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = Float32(0.25) * s
    var inv_l = Float32(1.0) / max(Float32(1e-8), sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    return Quat(qx * inv_l, qy * inv_l, qz * inv_l, qw * inv_l)


def _i3dm_extract_orientations(data: List[UInt8], inst_count: Int) -> List[Quat]:
    """Parses optional `NORMAL_UP` + `NORMAL_RIGHT` per-instance orientations from an `.i3dm` Feature Table."""
    var rots = List[Quat](length=max(0, inst_count), fill=Quat.identity())
    if inst_count <= 0 or len(data) < 32:
        return rots^
    if not (data[0] == 105 and data[1] == 51 and data[2] == 100 and data[3] == 109):  # "i3dm"
        return rots^
    var ft_json_len = _t3d_read_u32_le(data, 12)
    var ft_bin_len = _t3d_read_u32_le(data, 16)
    if ft_json_len <= 0 or 32 + ft_json_len > len(data):
        return rots^
    var ft_json = List[UInt8](capacity=ft_json_len)
    for i in range(ft_json_len):
        ft_json.append(data[32 + i])
    var doc = parse_json(ft_json)
    if not doc.valid:
        return rots^
    var bin_start = 32 + ft_json_len
    var up_n = doc.object_get(doc.root, "NORMAL_UP")
    var rt_n = doc.object_get(doc.root, "NORMAL_RIGHT")
    if up_n < 0 or rt_n < 0:
        return rots^
    var up_bo = doc.integer(doc.object_get(up_n, "byteOffset"), -1)
    var rt_bo = doc.integer(doc.object_get(rt_n, "byteOffset"), -1)
    if up_bo >= 0 and rt_bo >= 0:
        for i in range(inst_count):
            var uo = bin_start + up_bo + i * 12
            var ro = bin_start + rt_bo + i * 12
            if uo + 12 <= bin_start + ft_bin_len and ro + 12 <= bin_start + ft_bin_len and uo + 12 <= len(data) and ro + 12 <= len(data):
                var u = Vec3(_t3d_read_f32_le(data, uo), _t3d_read_f32_le(data, uo + 4), _t3d_read_f32_le(data, uo + 8))
                var r = Vec3(_t3d_read_f32_le(data, ro), _t3d_read_f32_le(data, ro + 4), _t3d_read_f32_le(data, ro + 8))
                rots[i] = _t3d_quat_from_up_right(u, r)
    return rots^


def _t3d_set_node_aabb(mut nd: TilesetNode, bmin: Vec3, bmax: Vec3):
    nd.enu_aabb_min = bmin
    nd.enu_aabb_max = bmax
    var c = (bmin + bmax) * Float32(0.5)
    var he = (bmax - bmin) * Float32(0.5)
    nd.enu_center = c
    nd.enu_radius = max(Float32(0.05), he.length())
    nd.enu_obb_hx = Vec3(he.x, Float32(0.0), Float32(0.0))
    nd.enu_obb_hy = Vec3(Float32(0.0), he.y, Float32(0.0))
    nd.enu_obb_hz = Vec3(Float32(0.0), Float32(0.0), he.z)
    nd.bv_kind = TILESET_BV_BOX
    nd.bounds_valid = True


def _t3d_expand_subtree_recursive(
    mut tree: TilesetTree,
    parent_nid: Int,
    base_dir: String,
    subtree_tmpl: String,
    content_tmpl: String,
    scheme: Int,
    subtree_levels: Int,
    avail_levels: Int,
    root_level: Int,
    root_x: Int,
    root_y: Int,
    root_z: Int,
    root_min: Vec3,
    root_max: Vec3,
    root_err: Float64,
    depth_guard: Int,
    mut http_cache: _TileHttpCache,
):
    if depth_guard > 8 or root_level >= avail_levels:
        return
    var sub_rel = _t3d_expand_uri_template(subtree_tmpl, root_level, root_x, root_y, root_z)
    var is_remote_base = _http_is_remote_uri(base_dir)
    var sub_uri = _http_resolve_url(base_dir, sub_rel) if is_remote_base else resolve_3dtiles_uri(base_dir, sub_rel)
    var sub_bytes = List[UInt8]()
    if _http_is_remote_uri(sub_uri):
        var fetched = _fetch_3dtiles_http_range(sub_uri, 0, -1, http_cache)
        if fetched[0]:
            sub_bytes = fetched[3].copy()
    else:
        sub_bytes = read_bytes(sub_uri)
    if len(sub_bytes) == 0:
        return
    var sub = parse_3dtiles_subtree(sub_bytes, scheme, subtree_levels)
    if not sub.valid:
        return

    var span = root_max - root_min
    var lvl_limit = min(subtree_levels, max(1, avail_levels - root_level))
    for lvl in range(lvl_limit):
        var dim = 1 << lvl
        var g_lvl = root_level + lvl
        var inv_d = Float32(1.0) / Float32(dim)
        var bx = root_x << lvl
        var by = root_y << lvl
        var bz = root_z << lvl
        var err_lvl = root_err / Float64(1 << lvl)
        if scheme == SUBTREE_SCHEME_OCTREE:
            for z in range(dim):
                for y in range(dim):
                    for x in range(dim):
                        var m = morton_3d(x, y, z)
                        if sub.is_content_available(lvl, m):
                            var rel_u = _t3d_expand_uri_template(content_tmpl, g_lvl, bx + x, by + y, bz + z)
                            var res_u = _http_resolve_url(base_dir, rel_u) if is_remote_base else resolve_3dtiles_uri(base_dir, rel_u)
                            var cid = len(tree.nodes)
                            var cn = TilesetNode(cid, parent_nid, tree.nodes[parent_nid].depth + 1 + lvl)
                            cn.refine = TILESET_REFINE_ADD
                            cn.has_explicit_refine = True
                            cn.geometric_error = err_lvl
                            cn.raw_uri = rel_u
                            cn.resolved_uri = res_u
                            cn.has_content = True
                            var cmin = Vec3(
                                root_min.x + span.x * (Float32(x) * inv_d),
                                root_min.y + span.y * (Float32(y) * inv_d),
                                root_min.z + span.z * (Float32(z) * inv_d),
                            )
                            var cmax = Vec3(
                                root_min.x + span.x * (Float32(x + 1) * inv_d),
                                root_min.y + span.y * (Float32(y + 1) * inv_d),
                                root_min.z + span.z * (Float32(z + 1) * inv_d),
                            )
                            _t3d_set_node_aabb(cn, cmin, cmax)
                            tree.nodes.append(cn^)
                            tree.nodes[parent_nid].children.append(cid)
        else:
            for y in range(dim):
                for x in range(dim):
                    var m = morton_2d(x, y)
                    if sub.is_content_available(lvl, m):
                        var rel_u = _t3d_expand_uri_template(content_tmpl, g_lvl, bx + x, by + y, bz)
                        var res_u = _http_resolve_url(base_dir, rel_u) if is_remote_base else resolve_3dtiles_uri(base_dir, rel_u)
                        var cid = len(tree.nodes)
                        var cn = TilesetNode(cid, parent_nid, tree.nodes[parent_nid].depth + 1 + lvl)
                        cn.refine = TILESET_REFINE_ADD
                        cn.has_explicit_refine = True
                        cn.geometric_error = err_lvl
                        cn.raw_uri = rel_u
                        cn.resolved_uri = res_u
                        cn.has_content = True
                        var cmin = Vec3(
                            root_min.x + span.x * (Float32(x) * inv_d),
                            root_min.y,
                            root_min.z + span.z * (Float32(y) * inv_d),
                        )
                        var cmax = Vec3(
                            root_min.x + span.x * (Float32(x + 1) * inv_d),
                            root_max.y,
                            root_min.z + span.z * (Float32(y + 1) * inv_d),
                        )
                        _t3d_set_node_aabb(cn, cmin, cmax)
                        tree.nodes.append(cn^)
                        tree.nodes[parent_nid].children.append(cid)

    # Recursively expand available child subtrees at `root_level + subtree_levels`
    var next_level = root_level + subtree_levels
    if next_level < avail_levels and len(sub.child_subtree_availability) > 0:
        var cdim = 1 << subtree_levels
        var inv_cd = Float32(1.0) / Float32(cdim)
        var nbx = root_x << subtree_levels
        var nby = root_y << subtree_levels
        var nbz = root_z << subtree_levels
        var next_err = root_err / Float64(cdim)
        if scheme == SUBTREE_SCHEME_OCTREE:
            for z in range(cdim):
                for y in range(cdim):
                    for x in range(cdim):
                        var cm = morton_3d(x, y, z)
                        if cm >= 0 and cm < len(sub.child_subtree_availability) and sub.child_subtree_availability[cm]:
                            var cmin = Vec3(
                                root_min.x + span.x * (Float32(x) * inv_cd),
                                root_min.y + span.y * (Float32(y) * inv_cd),
                                root_min.z + span.z * (Float32(z) * inv_cd),
                            )
                            var cmax = Vec3(
                                root_min.x + span.x * (Float32(x + 1) * inv_cd),
                                root_min.y + span.y * (Float32(y + 1) * inv_cd),
                                root_min.z + span.z * (Float32(z + 1) * inv_cd),
                            )
                            _t3d_expand_subtree_recursive(
                                tree, parent_nid, base_dir, subtree_tmpl, content_tmpl, scheme,
                                subtree_levels, avail_levels, next_level, nbx + x, nby + y, nbz + z,
                                cmin, cmax, next_err, depth_guard + 1, http_cache,
                            )
        else:
            for y in range(cdim):
                for x in range(cdim):
                    var cm = morton_2d(x, y)
                    if cm >= 0 and cm < len(sub.child_subtree_availability) and sub.child_subtree_availability[cm]:
                        var cmin = Vec3(
                            root_min.x + span.x * (Float32(x) * inv_cd),
                            root_min.y,
                            root_min.z + span.z * (Float32(y) * inv_cd),
                        )
                        var cmax = Vec3(
                            root_min.x + span.x * (Float32(x + 1) * inv_cd),
                            root_max.y,
                            root_min.z + span.z * (Float32(y + 1) * inv_cd),
                        )
                        _t3d_expand_subtree_recursive(
                            tree, parent_nid, base_dir, subtree_tmpl, content_tmpl, scheme,
                            subtree_levels, avail_levels, next_level, nbx + x, nby + y, nbz,
                            cmin, cmax, next_err, depth_guard + 1, http_cache,
                        )


def _t3d_walk_json_for_v11(
    doc: JsonDocument,
    jnode: Int,
    nid: Int,
    base_dir: String,
    mut tree: TilesetTree,
    mut http_cache: _TileHttpCache,
):
    if jnode < 0 or nid < 0 or nid >= len(tree.nodes):
        return
    var is_remote_base = _http_is_remote_uri(base_dir)

    # 1. OGC 3D Tiles 1.1 `contents[]` array support
    var contents_arr = doc.object_get(jnode, "contents")
    var content_uris = List[String]()
    if contents_arr >= 0:
        for ci in range(doc.array_size(contents_arr)):
            var co = doc.at(contents_arr, ci)
            var u = doc.text(doc.object_get(co, "uri"), "")
            if u.byte_length() == 0:
                u = doc.text(doc.object_get(co, "url"), "")
            if u.byte_length() > 0:
                content_uris.append(u^)
    if len(content_uris) == 0:
        var c_obj = doc.object_get(jnode, "content")
        if c_obj >= 0:
            var u = doc.text(doc.object_get(c_obj, "uri"), "")
            if u.byte_length() == 0:
                u = doc.text(doc.object_get(c_obj, "url"), "")
            if u.byte_length() > 0:
                content_uris.append(u^)

    # 2. OGC 3D Tiles 1.1 `implicitTiling` (`.subtree` binary/JSON availability + quadtree/octree URI expansion)
    var imp_obj = doc.object_get(jnode, "implicitTiling")
    if imp_obj >= 0 and len(content_uris) > 0:
        var scheme_str = doc.text(doc.object_get(imp_obj, "subdivisionScheme"), "QUADTREE")
        var scheme = SUBTREE_SCHEME_OCTREE if scheme_str == "OCTREE" else SUBTREE_SCHEME_QUADTREE
        var sub_levels = max(1, doc.integer(doc.object_get(imp_obj, "subtreeLevels"), 2))
        var avail_levels = max(sub_levels, doc.integer(doc.object_get(imp_obj, "availableLevels"), sub_levels))
        var sub_obj = doc.object_get(imp_obj, "subtrees")
        var sub_tmpl = doc.text(doc.object_get(sub_obj, "uri"), "") if sub_obj >= 0 else ""
        if sub_tmpl.byte_length() > 0:
            # Clear template placeholder URI on container node so SSE descends into real expanded child tiles
            if tree.nodes[nid].raw_uri.find("{").or_else(-1) >= 0:
                tree.nodes[nid].has_content = False
                tree.nodes[nid].resolved_uri = ""
                tree.nodes[nid].refine = TILESET_REFINE_ADD
            var bmin = tree.nodes[nid].enu_aabb_min if tree.nodes[nid].bounds_valid else Vec3(-50.0, 0.0, -50.0)
            var bmax = tree.nodes[nid].enu_aabb_max if tree.nodes[nid].bounds_valid else Vec3(50.0, 50.0, 50.0)
            var gerr = max(1.0, tree.nodes[nid].geometric_error)
            for ci in range(len(content_uris)):
                _t3d_expand_subtree_recursive(
                    tree, nid, base_dir, sub_tmpl, content_uris[ci], scheme,
                    sub_levels, avail_levels, 0, 0, 0, 0, bmin, bmax, gerr, 0, http_cache,
                )
    elif len(content_uris) > 0 and contents_arr >= 0:
        # Explicit multi-content `contents[]` array: attach index 0 to node (if empty) & remaining as additive children
        var start_ci = 0
        if not tree.nodes[nid].has_content:
            tree.nodes[nid].raw_uri = content_uris[0]
            tree.nodes[nid].resolved_uri = _http_resolve_url(base_dir, content_uris[0]) if is_remote_base else resolve_3dtiles_uri(base_dir, content_uris[0])
            tree.nodes[nid].has_content = True
            start_ci = 1
        var bmin = tree.nodes[nid].enu_aabb_min
        var bmax = tree.nodes[nid].enu_aabb_max
        var bvalid = tree.nodes[nid].bounds_valid
        var gerr = tree.nodes[nid].geometric_error
        var ndepth = tree.nodes[nid].depth
        var tf_copy = tree.nodes[nid].transform_f64.copy()
        for ci in range(start_ci, len(content_uris)):
            var rel_u = content_uris[ci]
            var res_u = _http_resolve_url(base_dir, rel_u) if is_remote_base else resolve_3dtiles_uri(base_dir, rel_u)
            if res_u == tree.nodes[nid].resolved_uri:
                continue
            var cid = len(tree.nodes)
            var cn = TilesetNode(cid, nid, ndepth + 1)
            cn.refine = TILESET_REFINE_ADD
            cn.has_explicit_refine = True
            cn.geometric_error = max(0.0, gerr * 0.5)
            cn.raw_uri = rel_u
            cn.resolved_uri = res_u
            cn.has_content = True
            cn.transform_f64 = tf_copy.copy()
            if bvalid:
                _t3d_set_node_aabb(cn, bmin, bmax)
            tree.nodes.append(cn^)
            tree.nodes[nid].children.append(cid)

    # Walk matching explicit JSON children in lockstep with parsed `tree.nodes[nid].children`
    var ch_arr = doc.object_get(jnode, "children")
    if ch_arr >= 0:
        var n_jch = doc.array_size(ch_arr)
        var orig_children = tree.nodes[nid].children.copy()
        var n_walk = min(n_jch, len(orig_children))
        for ci in range(n_walk):
            _t3d_walk_json_for_v11(doc, doc.at(ch_arr, ci), orig_children[ci], base_dir, tree, http_cache)


def _expand_3dtiles_1_1_features(
    tileset_path: String,
    mut tree: TilesetTree,
    mut http_cache: _TileHttpCache,
    local_json_path: String = "",
):
    """Expands OGC 3D Tiles 1.1 `implicitTiling` (`.subtree`) and `contents[]` arrays into `tree`."""
    if not tree.valid or tree.root < 0 or len(tree.nodes) == 0:
        return
    var raw = List[UInt8]()
    if local_json_path.byte_length() > 0:
        raw = read_bytes(local_json_path)
    elif _http_is_remote_uri(tileset_path):
        var fetched = _fetch_3dtiles_http_range(tileset_path, 0, -1, http_cache)
        if fetched[0]:
            raw = fetched[3].copy()
    else:
        raw = read_bytes(tileset_path)
    if len(raw) == 0:
        return
    var doc = parse_json(raw)
    if not doc.valid:
        return
    var root_j = doc.object_get(doc.root, "root")
    if root_j < 0:
        return
    var base_dir = _http_parent_url(tileset_path) if _http_is_remote_uri(tileset_path) else parent_directory(tileset_path)
    _t3d_walk_json_for_v11(doc, root_j, tree.root, base_dir, tree, http_cache)


def _ray_tri_intersect_stage(
    ro: Vec3, rd: Vec3, v0: Vec3, v1: Vec3, v2: Vec3
) -> Tuple[Bool, Float32]:
    var e1 = v1 - v0
    var e2 = v2 - v0
    var h = rd.cross(e2)
    var a = e1.dot(h)
    if abs(a) < Float32(1e-7):
        return (False, Float32(0.0))
    var f = Float32(1.0) / a
    var s = ro - v0
    var u = f * s.dot(h)
    if u < Float32(0.0) or u > Float32(1.0):
        return (False, Float32(0.0))
    var q = s.cross(e1)
    var v = f * rd.dot(q)
    if v < Float32(0.0) or u + v > Float32(1.0):
        return (False, Float32(0.0))
    var t = f * e2.dot(q)
    if t <= Float32(1e-4):
        return (False, Float32(0.0))
    return (True, t)


def _transform_point_m4(m: Mat4, p: Vec3) -> Vec3:
    return Vec3(
        m.values[0] * p.x + m.values[4] * p.y + m.values[8] * p.z + m.values[12],
        m.values[1] * p.x + m.values[5] * p.y + m.values[9] * p.z + m.values[13],
        m.values[2] * p.x + m.values[6] * p.y + m.values[10] * p.z + m.values[14],
    )


def _commit_decoded_tile_to_gpu(
    mut ts: _TilesetStreamEntry,
    decoded: DecodedTilePayload,
    cut_frame: Int,
    mut world: World,
    mut renderer: ScalableRenderer,
) -> Bool:
    """Commits an already-decoded `DecodedTilePayload` onto the main-thread GPU renderer & ECS world,
    propagating `.i3dm` per-instance transforms into live ECS instanced entities and retaining ALL
    `.cmpt` child `TileBatchMetadata` tables & `_BATCHID` pick records."""
    var nid = decoded.node_id
    if not decoded.ok or nid < 0 or nid >= len(ts.tree.nodes):
        return False
    if nid < len(ts.resident_mask) and ts.resident_mask[nid]:
        return True
    var uri = decoded.uri
    var applied_rtc = decoded.applied_rtc

    # Detect `.i3dm` or `.cmpt` payloads so we propagate full per-instance transforms & ALL child batch tables
    var raw_bytes = List[UInt8]()
    var has_raw = False
    if uri.byte_length() > 0:
        raw_bytes = read_bytes(uri)
        has_raw = len(raw_bytes) >= 16

    var is_i3dm = (
        has_raw
        and raw_bytes[0] == 105
        and raw_bytes[1] == 51
        and raw_bytes[2] == 100
        and raw_bytes[3] == 109
    )
    var is_cmpt = (
        has_raw
        and raw_bytes[0] == 99
        and raw_bytes[1] == 109
        and raw_bytes[2] == 112
        and raw_bytes[3] == 116
    )

    var tile = _ResidentTileGpu(nid, uri, decoded.byte_size, cut_frame)
    var root_lt = _tile_root_local_transform(ts, nid, applied_rtc)
    var root_ent = world.spawn()
    var root_gt = GlobalTransform.from_local(root_lt)
    _ = world.insert[LocalTransform](root_ent, root_lt)
    _ = world.insert[GlobalTransform](root_ent, root_gt.copy())
    tile.entity_handles.append(root_ent)

    if is_i3dm:
        var parsed_i = parse_i3dm_payload(raw_bytes, uri)
        if not parsed_i[0] or len(parsed_i[1].meshes) == 0:
            _ = despawn_recursive(world, root_ent)
            return False
        ref proto_mdl = parsed_i[1]
        ref insts = parsed_i[2]
        var rots = _i3dm_extract_orientations(raw_bytes, len(insts))
        var uploaded = renderer.upload_native_model(proto_mdl, build_lods=True)
        if len(uploaded.mesh_entries) == 0:
            for mi in range(len(uploaded.material_ids)):
                _ = renderer.remove_material(uploaded.material_ids[mi])
            _ = despawn_recursive(world, root_ent)
            return False
        tile.metadata = parsed_i[3].copy()
        tile.child_metadata.append(parsed_i[3].copy())
        tile.i3dm_instance_count = len(insts)
        for i in range(len(uploaded.mesh_entries)):
            if uploaded.mesh_entries[i].mesh_id >= 0:
                _collect_unique_id(tile.mesh_ids, uploaded.mesh_entries[i].mesh_id)
        for i in range(len(uploaded.albedo_bindless_slots)):
            _collect_unique_slot(tile.bindless_slots, uploaded.albedo_bindless_slots[i])
        for i in range(len(uploaded.normal_bindless_slots)):
            _collect_unique_slot(tile.bindless_slots, uploaded.normal_bindless_slots[i])
        for i in range(len(uploaded.orm_bindless_slots)):
            _collect_unique_slot(tile.bindless_slots, uploaded.orm_bindless_slots[i])
        for i in range(len(uploaded.emissive_bindless_slots)):
            _collect_unique_slot(tile.bindless_slots, uploaded.emissive_bindless_slots[i])
        for i in range(len(uploaded.material_ids)):
            var mid = uploaded.material_ids[i]
            _collect_unique_id(tile.material_ids, mid)
        var n_spawn = max(1, len(insts))
        for ii in range(n_spawn):
            var pos = insts[ii].position if ii < len(insts) else Vec3()
            var sc = insts[ii].scale if ii < len(insts) else Vec3(1.0, 1.0, 1.0)
            var rot = rots[ii] if ii < len(rots) else Quat.identity()
            var bid = insts[ii].batch_id if ii < len(insts) else ii
            var ilt = LocalTransform(pos, rot, sc)
            var igt = root_gt.compose_child(ilt)
            for mi in range(len(uploaded.mesh_entries)):
                var mesh_id = uploaded.mesh_entries[mi].mesh_id
                var mat_id = uploaded.material_ids[mi] if mi < len(uploaded.material_ids) else 0
                if mesh_id < 0:
                    continue
                var ie = world.spawn()
                _ = world.insert[LocalTransform](ie, ilt)
                _ = world.insert[GlobalTransform](ie, igt.copy())
                _ = set_parent(world, ie, root_ent)
                _ = world.insert[MeshRendererComponent](
                    ie, MeshRendererComponent(mesh_id=mesh_id, material_id=mat_id, cast_shadows=True, visible=True)
                )
                tile.entity_handles.append(ie)
                tile.pick_records.append(_ResidentTilePickRecord(ie, mesh_id, 0, bid))
        ts.resident_mask[nid] = True
        ts.bytes_resident += tile.byte_size
        ts.total_loads += 1
        ts.resident_tiles.append(tile^)
        return True

    if is_cmpt:
        var parsed_c = parse_cmpt_payload(raw_bytes, uri)
        if not parsed_c[0] or len(parsed_c[1]) == 0:
            _ = despawn_recursive(world, root_ent)
            return False
        ref child_mdls = parsed_c[1]
        ref child_metas = parsed_c[2]
        for ci in range(len(child_metas)):
            tile.child_metadata.append(child_metas[ci].copy())
        if len(child_metas) > 0:
            tile.metadata = child_metas[0].copy()
        var any_uploaded = False
        for ci in range(len(child_mdls)):
            ref cmdl = child_mdls[ci]
            if len(cmdl.meshes) == 0:
                continue
            var uploaded = renderer.upload_native_model(cmdl, build_lods=True)
            if len(uploaded.mesh_entries) == 0:
                for mi in range(len(uploaded.material_ids)):
                    _ = renderer.remove_material(uploaded.material_ids[mi])
                continue
            any_uploaded = True
            for i in range(len(uploaded.mesh_entries)):
                if uploaded.mesh_entries[i].mesh_id >= 0:
                    _collect_unique_id(tile.mesh_ids, uploaded.mesh_entries[i].mesh_id)
            for i in range(len(uploaded.albedo_bindless_slots)):
                _collect_unique_slot(tile.bindless_slots, uploaded.albedo_bindless_slots[i])
            for i in range(len(uploaded.normal_bindless_slots)):
                _collect_unique_slot(tile.bindless_slots, uploaded.normal_bindless_slots[i])
            for i in range(len(uploaded.orm_bindless_slots)):
                _collect_unique_slot(tile.bindless_slots, uploaded.orm_bindless_slots[i])
            for i in range(len(uploaded.emissive_bindless_slots)):
                _collect_unique_slot(tile.bindless_slots, uploaded.emissive_bindless_slots[i])
            for i in range(len(uploaded.material_ids)):
                _collect_unique_id(tile.material_ids, uploaded.material_ids[i])
            var meta_idx = ci if ci < len(tile.child_metadata) else 0
            for mi in range(len(uploaded.mesh_entries)):
                var mesh_id = uploaded.mesh_entries[mi].mesh_id
                var mat_id = uploaded.material_ids[mi] if mi < len(uploaded.material_ids) else 0
                if mesh_id < 0:
                    continue
                var pe = world.spawn()
                _ = world.insert[LocalTransform](pe, LocalTransform())
                _ = world.insert[GlobalTransform](pe, root_gt.copy())
                _ = set_parent(world, pe, root_ent)
                _ = world.insert[MeshRendererComponent](
                    pe, MeshRendererComponent(mesh_id=mesh_id, material_id=mat_id, cast_shadows=True, visible=True)
                )
                tile.entity_handles.append(pe)
                tile.pick_records.append(_ResidentTilePickRecord(pe, mesh_id, meta_idx, -1))
        if not any_uploaded:
            _ = despawn_recursive(world, root_ent)
            return False
        ts.resident_mask[nid] = True
        ts.bytes_resident += tile.byte_size
        ts.total_loads += 1
        ts.resident_tiles.append(tile^)
        return True

    if len(decoded.model.meshes) == 0:
        _ = despawn_recursive(world, root_ent)
        return False
    var mdl = decoded.model.copy()
    var uploaded = renderer.upload_native_model(mdl, build_lods=True)
    if len(uploaded.mesh_entries) == 0:
        for mi in range(len(uploaded.material_ids)):
            _ = renderer.remove_material(uploaded.material_ids[mi])
        _ = despawn_recursive(world, root_ent)
        return False

    tile.metadata = decoded.metadata.copy()
    tile.child_metadata.append(decoded.metadata.copy())
    for i in range(len(uploaded.mesh_entries)):
        if uploaded.mesh_entries[i].mesh_id >= 0:
            _collect_unique_id(tile.mesh_ids, uploaded.mesh_entries[i].mesh_id)
    for i in range(len(uploaded.albedo_bindless_slots)):
        _collect_unique_slot(tile.bindless_slots, uploaded.albedo_bindless_slots[i])
    for i in range(len(uploaded.normal_bindless_slots)):
        _collect_unique_slot(tile.bindless_slots, uploaded.normal_bindless_slots[i])
    for i in range(len(uploaded.orm_bindless_slots)):
        _collect_unique_slot(tile.bindless_slots, uploaded.orm_bindless_slots[i])
    for i in range(len(uploaded.emissive_bindless_slots)):
        _collect_unique_slot(tile.bindless_slots, uploaded.emissive_bindless_slots[i])
    for i in range(len(uploaded.material_ids)):
        var mid = uploaded.material_ids[i]
        _collect_unique_id(tile.material_ids, mid)
        if mid >= 0 and mid < len(renderer.materials):
            ref ma = renderer.materials[mid]
            _collect_unique_slot(tile.bindless_slots, Int(ma.albedo_slot))
            _collect_unique_slot(tile.bindless_slots, Int(ma.normal_slot))
            _collect_unique_slot(tile.bindless_slots, Int(ma.orm_slot))
            _collect_unique_slot(tile.bindless_slots, Int(ma.emissive_slot))

    if len(mdl.nodes) > 0 and len(mdl.topo_order) > 0:
        var node_ents = List[Entity](length=len(mdl.nodes), fill=NULL_ENTITY)
        var node_gts = List[GlobalTransform](length=len(mdl.nodes), fill=root_gt.copy())
        for ti in range(len(mdl.topo_order)):
            var ni = mdl.topo_order[ti]
            ref mnode = mdl.nodes[ni]
            var p_idx = mdl.parents[ni] if ni < len(mdl.parents) else -1
            var p_ent = root_ent
            var p_gt = root_gt.copy()
            if p_idx >= 0 and p_idx < len(node_ents) and not node_ents[p_idx].is_null():
                p_ent = node_ents[p_idx]
                p_gt = node_gts[p_idx].copy()
            var nlt = node_transform(mnode)
            var ngt = p_gt.compose_child(nlt)
            var ne = world.spawn()
            _ = world.insert[LocalTransform](ne, nlt)
            _ = world.insert[GlobalTransform](ne, ngt.copy())
            _ = set_parent(world, ne, p_ent)
            node_ents[ni] = ne
            node_gts[ni] = ngt.copy()
            tile.entity_handles.append(ne)
            for p in range(len(mnode.mesh_indices)):
                var mi = mnode.mesh_indices[p]
                if mi < 0 or mi >= len(uploaded.mesh_entries) or mi >= len(uploaded.material_ids):
                    continue
                var mesh_id = uploaded.mesh_entries[mi].mesh_id
                var mat_id = uploaded.material_ids[mi]
                if mesh_id < 0:
                    continue
                var prim_ent = ne
                if p > 0:
                    prim_ent = world.spawn()
                    _ = world.insert[LocalTransform](prim_ent, LocalTransform())
                    _ = world.insert[GlobalTransform](prim_ent, ngt.copy())
                    _ = set_parent(world, prim_ent, ne)
                    tile.entity_handles.append(prim_ent)
                _ = world.insert[MeshRendererComponent](
                    prim_ent, MeshRendererComponent(mesh_id=mesh_id, material_id=mat_id, cast_shadows=True, visible=True)
                )
                tile.pick_records.append(_ResidentTilePickRecord(prim_ent, mesh_id, 0, -1))
    else:
        for mi in range(len(uploaded.mesh_entries)):
            var mesh_id = uploaded.mesh_entries[mi].mesh_id
            var mat_id = uploaded.material_ids[mi] if mi < len(uploaded.material_ids) else 0
            if mesh_id < 0:
                continue
            var pe = world.spawn()
            _ = world.insert[LocalTransform](pe, LocalTransform())
            _ = world.insert[GlobalTransform](pe, root_gt.copy())
            _ = set_parent(world, pe, root_ent)
            _ = world.insert[MeshRendererComponent](
                pe, MeshRendererComponent(mesh_id=mesh_id, material_id=mat_id, cast_shadows=True, visible=True)
            )
            tile.entity_handles.append(pe)
            tile.pick_records.append(_ResidentTilePickRecord(pe, mesh_id, 0, -1))

    ts.resident_mask[nid] = True
    ts.bytes_resident += tile.byte_size
    ts.total_loads += 1
    ts.resident_tiles.append(tile^)
    return True


def _load_and_spawn_tile(
    mut ts: _TilesetStreamEntry,
    nid: Int,
    cut_frame: Int,
    mut world: World,
    mut renderer: ScalableRenderer,
) -> Bool:
    if nid < 0 or nid >= len(ts.tree.nodes):
        return False
    var uri = ts.tree.nodes[nid].resolved_uri
    if uri.byte_length() == 0:
        return False
    ts.async_streamer.enqueue_tile(nid, uri)
    _ = ts.async_streamer.dispatch_decode_jobs(
        ts.tree.has_geo_origin, ts.tree.origin_lat, ts.tree.origin_lon, ts.tree.origin_alt
    )
    var commits = ts.async_streamer.pop_frame_budgeted_commits()
    var ok = False
    for ci in range(len(commits)):
        if _commit_decoded_tile_to_gpu(ts, commits[ci], cut_frame, world, renderer):
            if commits[ci].node_id == nid:
                ok = True
    return ok


def _update_tileset_stream(
    mut ts: _TilesetStreamEntry,
    cam_pos: Vec3,
    cam_tgt: Vec3,
    fov_y_rad: Float32,
    aspect: Float32,
    vp_h: Int,
    cut_frame: Int,
    mut world: World,
    mut renderer: ScalableRenderer,
):
    if not ts.tree.valid:
        return
    var far_dist = max(Float32(50000.0), (cam_pos - cam_tgt).length() * Float32(4.0))
    var frustum = Frustum6.from_camera(
        cam_pos,
        cam_tgt,
        Vec3(0.0, 1.0, 0.0),
        fov_y_rad,
        max(Float32(0.25), aspect),
        Float32(0.2),
        far_dist,
    )
    var ideal = select_3dtiles_sse_culled(ts.tree, cam_pos, frustum, fov_y_rad, vp_h, ts.sse_threshold_px)

    # Prioritize ideal SSE selections by highest SSE (tie-break closest distance) and cap to max_resident_tiles
    var n_act = len(ideal)
    var order = List[Int](capacity=n_act)
    for i in range(n_act):
        order.append(i)
    for i in range(1, n_act):
        var key_i = order[i]
        var j = i - 1
        while j >= 0:
            ref a = ideal[order[j]]
            ref b = ideal[key_i]
            if b.sse_px > a.sse_px or (b.sse_px == a.sse_px and b.distance_m < a.distance_m):
                order[j + 1] = order[j]
                j -= 1
            else:
                break
        order[j + 1] = key_i

    var cap = max(1, ts.max_resident_tiles)
    var n_nodes = len(ts.tree.nodes)
    var in_ideal = List[Bool](length=n_nodes, fill=False)
    var ideal_unique = List[Int]()
    var node_sse = List[Float32](length=n_nodes, fill=Float32(0.0))
    for i in range(n_act):
        var nid = ideal[order[i]].node_id
        if nid >= 0 and nid < n_nodes:
            if ideal[order[i]].sse_px > node_sse[nid]:
                node_sse[nid] = ideal[order[i]].sse_px
            if not in_ideal[nid]:
                in_ideal[nid] = True
                ideal_unique.append(nid)

    var desired = List[Int]()
    var in_desired = List[Bool](length=n_nodes, fill=False)
    for i in range(min(cap, len(ideal_unique))):
        var nid = ideal_unique[i]
        desired.append(nid)
        in_desired[nid] = True

    # If cap truncated ideal selections, never split a REPLACE sibling group: collapse
    # partial REPLACE descendants back to their renderable REPLACE fallback parent.
    # Also collapse the lowest-SSE multi-descendant REPLACE group in `desired` when
    # empty-content REPLACE containers otherwise starve uncovered subtrees.
    if len(ideal_unique) > cap and n_nodes > 0:
        var changed = True
        var iters = 0
        var max_iters = n_nodes * 2 + 16
        while changed and iters < max_iters:
            changed = False
            iters += 1
            for ii in range(len(ideal_unique)):
                var u = ideal_unique[ii]
                var covered = in_desired[u]
                if not covered:
                    var walk = ts.tree.nodes[u].parent
                    var w_steps = 0
                    while walk >= 0 and walk < n_nodes and w_steps < n_nodes:
                        if in_desired[walk] and ts.tree.nodes[walk].refine == TILESET_REFINE_REPLACE:
                            covered = True
                            break
                        walk = ts.tree.nodes[walk].parent
                        w_steps += 1
                if covered:
                    continue

                var fb = ts.tree.nodes[u].parent
                var fb_steps = 0
                while fb >= 0 and fb < n_nodes and fb_steps < n_nodes:
                    ref fnode = ts.tree.nodes[fb]
                    if (
                        fnode.refine == TILESET_REFINE_REPLACE
                        and fnode.has_content
                        and not fnode.is_external_tileset
                    ):
                        var has_desc = False
                        for di in range(len(desired)):
                            var dp = ts.tree.nodes[desired[di]].parent
                            var d_steps = 0
                            while dp >= 0 and dp < n_nodes and d_steps < n_nodes:
                                if dp == fb:
                                    has_desc = True
                                    break
                                dp = ts.tree.nodes[dp].parent
                                d_steps += 1
                            if has_desc:
                                break
                        if has_desc:
                            var max_desc_sse = node_sse[fb]
                            for di in range(len(desired) - 1, -1, -1):
                                var d = desired[di]
                                var is_desc = False
                                var dp = ts.tree.nodes[d].parent
                                var d_steps = 0
                                while dp >= 0 and dp < n_nodes and d_steps < n_nodes:
                                    if dp == fb:
                                        is_desc = True
                                        break
                                    dp = ts.tree.nodes[dp].parent
                                    d_steps += 1
                                if is_desc:
                                    if node_sse[d] > max_desc_sse:
                                        max_desc_sse = node_sse[d]
                                    in_desired[d] = False
                                    _ = desired.pop(di)
                            node_sse[fb] = max_desc_sse
                            if not in_desired[fb]:
                                desired.append(fb)
                                in_desired[fb] = True
                            changed = True
                            break
                    fb = fnode.parent
                    fb_steps += 1
                if changed:
                    break

                # No renderable REPLACE ancestor of `u` currently has descendants in `desired`.
                # Find the lowest renderable REPLACE ancestor of `u` (or `u` itself) to cover `u`'s subtree.
                var target_fb = u
                var anc = ts.tree.nodes[u].parent
                var a_steps = 0
                while anc >= 0 and anc < n_nodes and a_steps < n_nodes:
                    ref anode = ts.tree.nodes[anc]
                    if (
                        anode.refine == TILESET_REFINE_REPLACE
                        and anode.has_content
                        and not anode.is_external_tileset
                    ):
                        target_fb = anc
                        break
                    anc = anode.parent
                    a_steps += 1

                if len(desired) >= cap:
                    var desc_counts = List[Int](length=n_nodes, fill=0)
                    var group_max_sse = List[Float32](length=n_nodes, fill=Float32(-1.0))
                    for di in range(len(desired)):
                        var d = desired[di]
                        var d_sse = node_sse[d]
                        var dp = ts.tree.nodes[d].parent
                        var d_steps = 0
                        while dp >= 0 and dp < n_nodes and d_steps < n_nodes:
                            ref pnode = ts.tree.nodes[dp]
                            if (
                                pnode.refine == TILESET_REFINE_REPLACE
                                and pnode.has_content
                                and not pnode.is_external_tileset
                                and not in_desired[dp]
                            ):
                                desc_counts[dp] += 1
                                if d_sse > group_max_sse[dp]:
                                    group_max_sse[dp] = d_sse
                            dp = pnode.parent
                            d_steps += 1

                    var col_fb = -1
                    var best_sse = Float32(1.0e30)
                    var best_depth = -1
                    for nid in range(n_nodes):
                        if desc_counts[nid] >= 2:
                            var gsse = group_max_sse[nid]
                            var gdepth = ts.tree.nodes[nid].depth
                            if (
                                col_fb < 0
                                or gsse < best_sse
                                or (gsse == best_sse and gdepth > best_depth)
                            ):
                                col_fb = nid
                                best_sse = gsse
                                best_depth = gdepth

                    if col_fb >= 0:
                        var max_col_sse = node_sse[col_fb]
                        for di in range(len(desired) - 1, -1, -1):
                            var d = desired[di]
                            var is_desc = False
                            var dp = ts.tree.nodes[d].parent
                            var d_steps = 0
                            while dp >= 0 and dp < n_nodes and d_steps < n_nodes:
                                if dp == col_fb:
                                    is_desc = True
                                    break
                                dp = ts.tree.nodes[dp].parent
                                d_steps += 1
                            if is_desc:
                                if node_sse[d] > max_col_sse:
                                    max_col_sse = node_sse[d]
                                in_desired[d] = False
                                _ = desired.pop(di)
                        node_sse[col_fb] = max_col_sse
                        if not in_desired[col_fb]:
                            desired.append(col_fb)
                            in_desired[col_fb] = True
                        changed = True

                if len(desired) < cap and not in_desired[target_fb]:
                    if node_sse[u] > node_sse[target_fb]:
                        node_sse[target_fb] = node_sse[u]
                    desired.append(target_fb)
                    in_desired[target_fb] = True
                    changed = True

                if changed:
                    break

    var ancestor_mask = List[Bool](length=n_nodes, fill=False)
    for di in range(len(desired)):
        var p = ts.tree.nodes[desired[di]].parent
        while p >= 0 and p < len(ancestor_mask) and not ancestor_mask[p]:
            ancestor_mask[p] = True
            p = ts.tree.nodes[p].parent

    # Touch retained desired tiles & enqueue missing desired tiles for parallel JobPool decode.
    for di in range(len(desired)):
        var nid = desired[di]
        var found = False
        for ri in range(len(ts.resident_tiles)):
            if ts.resident_tiles[ri].node_id == nid:
                ts.resident_tiles[ri].last_used_frame = cut_frame
                found = True
                break
        if found:
            continue
        if nid >= 0 and nid < len(ts.tree.nodes):
            ts.async_streamer.enqueue_tile(nid, ts.tree.nodes[nid].resolved_uri, node_sse[nid])

    # Execute planned remote HTTP/HTTPS byte-range tile fetches via Pure-Mojo HTTP/1.1 + Tls13Session (#067)
    if len(ts.async_streamer.planned_http_requests) > 0:
        var planned = ts.async_streamer.planned_http_requests.copy()
        ts.async_streamer.planned_http_requests.clear()
        for pi in range(len(planned)):
            ref req = planned[pi]
            var fetched = _fetch_3dtiles_http_range(req.url, req.byte_start, req.byte_end, ts.http_cache)
            if fetched[0] and fetched[2].byte_length() > 0:
                ts.async_streamer.enqueue_tile(req.node_id, fetched[2], req.priority_sse)

    # Run parallel JobPool worker decode off the main thread, then commit frame-budgeted GPU uploads.
    _ = ts.async_streamer.dispatch_decode_jobs(
        ts.tree.has_geo_origin, ts.tree.origin_lat, ts.tree.origin_lon, ts.tree.origin_alt
    )
    var ready_commits = ts.async_streamer.pop_frame_budgeted_commits()
    for ci in range(len(ready_commits)):
        var nid = ready_commits[ci].node_id
        var still_desired = False
        for di in range(len(desired)):
            if desired[di] == nid:
                still_desired = True
                break
        if not still_desired:
            continue
        while len(ts.resident_tiles) >= cap and len(ts.resident_tiles) > 0:
            var ev_i = -1
            for ri in range(len(ts.resident_tiles)):
                var r_nid = ts.resident_tiles[ri].node_id
                var in_des = False
                for k in range(len(desired)):
                    if desired[k] == r_nid:
                        in_des = True
                        break
                var is_anc = r_nid >= 0 and r_nid < len(ancestor_mask) and ancestor_mask[r_nid]
                if not in_des and not is_anc:
                    ev_i = ri
                    break
            if ev_i < 0:
                break
            _evict_resident_tile(ts, ev_i, world, renderer)
        _ = _commit_decoded_tile_to_gpu(ts, ready_commits[ci], cut_frame, world, renderer)

    # Re-evaluate frustum-culled residency-aware cut (retaining ghost-bypass fallbacks if any desired child failed/exceeded cap)
    var report = select_3dtiles_sse_report_culled(
        ts.tree, cam_pos, frustum, fov_y_rad, vp_h, ts.sse_threshold_px, ts.resident_mask
    )
    for ri in range(len(ts.resident_tiles) - 1, -1, -1):
        var nid = ts.resident_tiles[ri].node_id
        var keep = False
        for di in range(len(desired)):
            if desired[di] == nid:
                keep = True
                break
        if not keep:
            for ai in range(len(report.active)):
                if report.active[ai].node_id == nid and report.active[ai].is_fallback:
                    keep = True
                    break
        if not keep:
            _evict_resident_tile(ts, ri, world, renderer)

    # Enforce strict max_resident_tiles cap after fallback evaluation.
    # Prioritize keeping report.active (especially is_fallback=True) over desired tiles
    # that were popped from report.active due to an incomplete REPLACE sibling group.
    while len(ts.resident_tiles) > cap and len(ts.resident_tiles) > 0:
        var ev_i = -1
        var best_tier = 99
        var lru_f = 1 << 60
        for ri in range(len(ts.resident_tiles)):
            var r_nid = ts.resident_tiles[ri].node_id
            var in_des = False
            for k in range(len(desired)):
                if desired[k] == r_nid:
                    in_des = True
                    break
            var in_act = False
            var is_fb = False
            for ai in range(len(report.active)):
                if report.active[ai].node_id == r_nid:
                    in_act = True
                    if report.active[ai].is_fallback:
                        is_fb = True
            var tier = 0
            if is_fb:
                tier = 3
            elif in_act:
                tier = 2
            elif in_des:
                tier = 1
            if tier < best_tier or (tier == best_tier and ts.resident_tiles[ri].last_used_frame < lru_f):
                best_tier = tier
                lru_f = ts.resident_tiles[ri].last_used_frame
                ev_i = ri
        if ev_i < 0:
            ev_i = 0
        _evict_resident_tile(ts, ev_i, world, renderer)

    # Drive entity visibility strictly from report.active so popped incomplete REPLACE
    # siblings are hidden while their fallback parent is active.
    for ri in range(len(ts.resident_tiles)):
        var r_nid = ts.resident_tiles[ri].node_id
        var in_act = False
        for ai in range(len(report.active)):
            if report.active[ai].node_id == r_nid:
                in_act = True
                break
        for ei in range(len(ts.resident_tiles[ri].entity_handles)):
            var e = ts.resident_tiles[ri].entity_handles[ei]
            if world.is_alive(e):
                var mr_opt = world.get_ptr_mut[MeshRendererComponent](e)
                if mr_opt:
                    mr_opt.value()[].visible = in_act
    ts.dirty = False


def _update_virtual_mesh_stream(
    mut vm: _VirtualMeshStreamEntry,
    cam_pos: Vec3,
    fov_y_rad: Float32,
    vp_h: Int,
    mut world: World,
    mut renderer: ScalableRenderer,
):
    var vcam = VirtualCamera(cam_pos, fov_y_rad, vp_h, vm.error_threshold_px)
    var prev_loads = vm.streamer.total_loads
    var cut = vm.streamer.update_from_file(vm.flvm_path, vcam, renderer, vm.mat_id)
    var uploaded = vm.streamer.total_loads - prev_loads

    # Despawn entities for clusters no longer in streamer.last_draw_*
    for ai in range(len(vm.active_entities) - 1, -1, -1):
        var ti = vm.active_entities[ai].toc_idx
        var mid = vm.active_entities[ai].mesh_id
        var keep = False
        for di in range(len(vm.streamer.last_draw_toc_indices)):
            if vm.streamer.last_draw_toc_indices[di] == ti and vm.streamer.last_draw_mesh_ids[di] == mid:
                keep = True
                break
        if not keep:
            var e = vm.active_entities[ai].entity
            if world.is_alive(e):
                _ = despawn_recursive(world, e)
            _ = vm.active_entities.pop(ai)

    # Spawn entities for newly active clusters
    for di in range(len(vm.streamer.last_draw_toc_indices)):
        var ti = vm.streamer.last_draw_toc_indices[di]
        var mid = vm.streamer.last_draw_mesh_ids[di]
        if mid < 0:
            continue
        var exists = False
        for ai in range(len(vm.active_entities)):
            if vm.active_entities[ai].toc_idx == ti and vm.active_entities[ai].mesh_id == mid:
                if world.is_alive(vm.active_entities[ai].entity):
                    exists = True
                    break
        if not exists:
            var mat_id = vm.streamer.cluster_mat_ids[ti] if ti < len(vm.streamer.cluster_mat_ids) else vm.mat_id
            var e = world.spawn()
            _ = world.insert[LocalTransform](e, LocalTransform())
            _ = world.insert[GlobalTransform](e, GlobalTransform.from_local(LocalTransform()))
            _ = world.insert[MeshRendererComponent](
                e, MeshRendererComponent(mesh_id=mid, material_id=mat_id, cast_shadows=True, visible=True)
            )
            vm.active_entities.append(_ResidentClusterEntity(ti, mid, e))
    vm.dirty = uploaded > 0 and len(cut.missing_toc_indices) > 0


def _apply_tile_instance_morph(mut world: World, entity: Entity, morph: Float32):
    """Per-tile CDLOD geomorph factor hook; wired to `MeshRendererComponent.instance_param` (#077)."""
    if not world.is_alive(entity):
        return
    var mrc_opt = world.get_ptr_mut[MeshRendererComponent](entity)
    if mrc_opt:
        mrc_opt.value()[unsafe_offset=0].instance_param = morph


def _update_paged_terrain_stream(
    mut pt: _PagedTerrainStreamEntry,
    cam_pos: Vec3,
    mut world: World,
    mut renderer: ScalableRenderer,
    mut phys: PhysicsWorld,
):
    """Per-frame camera-driven CDLOD tile streaming: spawns/despawns per-tile render entities,
    reclaims evicted GPU meshes via `renderer.remove_mesh`, updates per-tile `morph_factor`,
    and syncs AOI `HeightfieldCollider` bodies with `PhysicsWorld` (#077)."""
    _ = pt.streamer.update(pt.atlas, cam_pos, pt.skirt_depth)

    # 1. Despawn evicted tiles, reclaim their GPU meshes & remove their PhysicsWorld heightfield bodies
    for ai in range(len(pt.active_tiles) - 1, -1, -1):
        var rt = pt.active_tiles[ai]
        var keep = False
        for ei in range(len(pt.streamer.entries)):
            ref se = pt.streamer.entries[ei]
            if se.tile_x == rt.tile_x and se.tile_z == rt.tile_z and se.span_tiles == rt.span_tiles:
                keep = True
                break
        if not keep:
            if world.is_alive(rt.entity):
                _ = despawn_recursive(world, rt.entity)
            if rt.mesh_id >= 0:
                _ = renderer.remove_mesh(rt.mesh_id)
            if rt.has_collider and rt.phys_body_slot >= 0:
                phys.remove_body(rt.phys_body_slot)
            _ = pt.active_tiles.pop(ai)

    # 2. Register ONE shared CDLOD GPU WPO geomorph surface shader per `_PagedTerrainStreamEntry` (#077)
    #    Using `register_surface_shader_material` compiles & binds the `MODEL_VERTEX` WPO SPIR-V
    #    (`compile_spirv_wpo_vertex`) alongside opaque VisBuffer SPIR-V/GLSL/WGSL so Vulkan builds
    #    live `surface_shader_wpo_pipes` & `surface_shader_wpo_shadow_pipes`.
    if pt.shared_shader_id < 0 and len(pt.streamer.entries) > 0:
        var shared_shader = pt.cdlod_shader.with_params(pt.streamer.entries[0].morph_params)
        var reg = renderer.register_surface_shader_material(shared_shader, pt.base_asset)
        if reg[0] >= 0 and reg[1] >= 0:
            pt.shared_mat_id = reg[0]
            pt.shared_shader_id = reg[1]
            var reg_wpo = renderer.get_surface_shader_wpo_spirv(reg[1])
            if len(reg_wpo) > 0:
                pt.cdlod_wpo_spv = reg_wpo^

    # 3. Spawn newly streamed tiles or update per-tile LOD/morph & sync AOI HeightfieldColliders
    for ei in range(len(pt.streamer.entries)):
        ref se = pt.streamer.entries[ei]
        var found_idx = -1
        for ai in range(len(pt.active_tiles)):
            if (
                pt.active_tiles[ai].tile_x == se.tile_x
                and pt.active_tiles[ai].tile_z == se.tile_z
                and pt.active_tiles[ai].span_tiles == se.span_tiles
            ):
                found_idx = ai
                break
        if found_idx < 0:
            if se.mesh.vertex_count() < 3 or se.mesh.triangle_count() <= 0:
                continue
            var tile_mat_id = pt.shared_mat_id if pt.shared_mat_id >= 0 else max(0, pt.mat_id)
            var tile_shader_id = pt.shared_shader_id
            var mid = renderer.register_mesh(se.mesh.copy(), tile_mat_id, build_lods=False)
            if mid < 0:
                continue
            var e = world.spawn()
            _ = world.insert[LocalTransform](e, LocalTransform())
            _ = world.insert[GlobalTransform](e, GlobalTransform.from_local(LocalTransform()))
            _ = world.insert[MeshRendererComponent](
                e, MeshRendererComponent(mesh_id=mid, material_id=tile_mat_id, cast_shadows=True, visible=True)
            )
            _apply_tile_instance_morph(world, e, se.morph_factor)
            if tile_shader_id >= 0:
                pt.gpu_morph_uniform_pushes += 1
            var body_slot = -1
            if se.has_collider:
                body_slot = phys.add_heightfield(se.collider)
            pt.active_tiles.append(
                _ResidentTerrainTile(
                    se.tile_x,
                    se.tile_z,
                    se.span_tiles,
                    se.lod_level,
                    se.morph_factor,
                    mid,
                    tile_mat_id,
                    tile_shader_id,
                    e,
                    body_slot,
                    se.has_collider,
                )
            )
        else:
            ref rt = pt.active_tiles[found_idx]
            if rt.lod_level != se.lod_level and se.mesh.vertex_count() >= 3 and se.mesh.triangle_count() > 0:
                var new_mid = renderer.register_mesh(se.mesh.copy(), max(0, rt.mat_id), build_lods=False)
                if new_mid >= 0 and world.is_alive(rt.entity):
                    var old_mid = rt.mesh_id
                    var mrc_opt = world.get_ptr_mut[MeshRendererComponent](rt.entity)
                    if mrc_opt:
                        mrc_opt.value()[unsafe_offset=0].mesh_id = new_mid
                    if old_mid >= 0 and old_mid != new_mid:
                        _ = renderer.remove_mesh(old_mid)
                    rt.mesh_id = new_mid
                    rt.lod_level = se.lod_level
                    rt.morph_factor = se.morph_factor
                    _apply_tile_instance_morph(world, rt.entity, se.morph_factor)
                    if rt.shader_id >= 0:
                        pt.gpu_morph_uniform_pushes += 1
            elif abs(rt.morph_factor - se.morph_factor) > Float32(0.005):
                # Morph-only delta updates per-tile instance morph factor (zero shared UBO clobber & zero CPU re-upload!)
                rt.morph_factor = se.morph_factor
                _apply_tile_instance_morph(world, rt.entity, se.morph_factor)
                if rt.shader_id >= 0:
                    pt.gpu_morph_uniform_pushes += 1
            if se.has_collider and not rt.has_collider:
                rt.phys_body_slot = phys.add_heightfield(se.collider)
                rt.has_collider = True
            elif not se.has_collider and rt.has_collider:
                if rt.phys_body_slot >= 0:
                    phys.remove_body(rt.phys_body_slot)
                rt.phys_body_slot = -1
                rt.has_collider = False
    pt.dirty = False




def pick_3dtiles_feature_ray_impl(
    tilesets: List[_TilesetStreamEntry],
    world: World,
    ren: ScalableRenderer,
    ray_origin: Vec3,
    ray_dir: Vec3,
) -> TileFeaturePickHit:
    """Ray-picks all visible resident 3D Tiles entities, resolving `_BATCHID` & `.cmpt`/`.i3dm` metadata."""
    var best = TileFeaturePickHit()
    var rd = ray_dir.normalized()
    if rd.length_squared() < Float32(1e-6):
        return best^
    var best_t = Float32(1.0e30)
    for ti in range(len(tilesets)):
        ref ts = tilesets[ti]
        for ri in range(len(ts.resident_tiles)):
            ref rtile = ts.resident_tiles[ri]
            for pi in range(len(rtile.pick_records)):
                var rec = rtile.pick_records[pi]
                if rec.mesh_id < 0 or rec.mesh_id >= len(ren.cpu_meshes):
                    continue
                if not world.is_alive(rec.entity):
                    continue
                var mr_opt = world.get_ptr[MeshRendererComponent](rec.entity)
                if mr_opt and not mr_opt.value()[unsafe_offset=0].visible:
                    continue
                var gt_opt = world.get_ptr[GlobalTransform](rec.entity)
                var mat = gt_opt.value()[unsafe_offset=0].matrix.copy() if gt_opt else Mat4()
                ref mesh = ren.cpu_meshes[rec.mesh_id]
                var nv = mesh.vertex_count()
                var n_tris = len(mesh.indices) // 3
                for tri_i in range(n_tris):
                    var i0 = mesh.indices[tri_i * 3]
                    var i1 = mesh.indices[tri_i * 3 + 1]
                    var i2 = mesh.indices[tri_i * 3 + 2]
                    if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= nv or i1 >= nv or i2 >= nv:
                        continue
                    var v0 = _transform_point_m4(mat, Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2]))
                    var v1 = _transform_point_m4(mat, Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2]))
                    var v2 = _transform_point_m4(mat, Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2]))
                    var hit_r = _ray_tri_intersect_stage(ray_origin, rd, v0, v1, v2)
                    if hit_r[0] and hit_r[1] < best_t:
                        best_t = hit_r[1]
                        best.hit = True
                        best.tileset_handle = ts.handle_id
                        best.node_id = rtile.node_id
                        best.tile_uri = rtile.uri
                        best.child_index = rec.child_meta_idx
                        best.distance_m = best_t
                        best.world_pos = ray_origin + rd * best_t
                        best.entity = rec.entity
                        var bid = rec.fixed_batch_id
                        if rec.child_meta_idx >= 0 and rec.child_meta_idx < len(rtile.child_metadata):
                            ref meta = rtile.child_metadata[rec.child_meta_idx]
                            if bid < 0:
                                bid = meta.batch_id_for_vertex(i0)
                                if bid < 0 and meta.feature_count > 0:
                                    bid = 0
                            best.batch_id = bid
                            best.properties_json = meta.query_feature_all_json(bid) if bid >= 0 else "{}"
                        else:
                            if bid < 0:
                                bid = rtile.metadata.batch_id_for_vertex(i0)
                                if bid < 0 and rtile.metadata.feature_count > 0:
                                    bid = 0
                            best.batch_id = bid
                            best.properties_json = rtile.metadata.query_feature_all_json(bid) if bid >= 0 else "{}"
    return best^
