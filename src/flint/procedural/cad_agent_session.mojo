"""Pure-Mojo CADIO Co-Edit Agent Session, Typed Refusals, Path Sandbox & E1-E4 Verification (`flint.procedural.cad_agent_session`).

Provides a standalone, deterministic parametric CAD agent session with:
- Typed refusal vocabulary (`path_refused`, `stale_revision`, `stopped`, `unsupported`,
  `refused`, `unknown_command`, `unknown_parameter`, `invalid_params`) and Levenshtein
  parameter suggestion remediation.
- Strict absolute-path confinement (`validate_allowed_path`) with segment normalization,
  traversal defense, and directory-boundary checking.
- Parametric B-Rep document state (`CadDocumentState`) with revision stack, human-edit
  rollback floor (`apply_human_edit`), operator kill switch (`set_operator_stopped`),
  deterministic 64-bit FNV-1a geometry digests, and newest-first `agent.journal`
  (strictly never self-recording).
- Analytic closed-form and Romberg-extrapolated tetrahedral B-Rep shell volume verification
  agreeing to < 1e-4 mm^3, plus real ASCII STL and `.cadio` JSON export.
- High-level CADIO demo, motor-plate pilot-fit suite, and E1-E4 evidence suite runners.
"""

from std.collections import List
from std.math import abs, cos, isfinite, sin, sqrt
from flint.core.json import JsonDocument, parse_json
from flint.core.json_write import json_quote, json_text
from flint.platform.os import get_time, make_dirs, parent_directory, write_bytes

comptime CAD_PI: Float64 = 3.14159265358979323846

# Typed Refusal Vocabulary
comptime REFUSAL_PATH_REFUSED: String = "path_refused"
comptime REFUSAL_STALE_REVISION: String = "stale_revision"
comptime REFUSAL_STOPPED: String = "stopped"
comptime REFUSAL_UNSUPPORTED: String = "unsupported"
comptime REFUSAL_REFUSED: String = "refused"
comptime REFUSAL_UNKNOWN_COMMAND: String = "unknown_command"
comptime REFUSAL_UNKNOWN_PARAMETER: String = "unknown_parameter"
comptime REFUSAL_INVALID_PARAMS: String = "invalid_params"


# ---------------------------------------------------------------------------
# String, Numeric, Hashing & Edit-Distance Helpers
# ---------------------------------------------------------------------------


def _str_to_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _fnv1a64_hex16(s: String) -> String:
    var h = UInt64(0xCBF29CE484222325)
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        h = (h ^ UInt64(bytes[i])) * UInt64(0x100000001B3)
    var hex_digits = "0123456789abcdef".as_bytes()
    var out = List[UInt8](capacity=16)
    for shift in range(15, -1, -1):
        var nibble = Int((h >> UInt64(shift * 4)) & UInt64(0xF))
        out.append(hex_digits[nibble])
    return String(unsafe_from_utf8=out)


def _quant6(v: Float64) -> Int64:
    """Deterministic micrometer-scale integer quantization for canonical hashing."""
    if not isfinite(v):
        return Int64(0)
    var scaled = v * 1000000.0
    if scaled >= 0.0:
        return Int64(scaled + 0.5)
    return Int64(scaled - 0.5)


def _json_f64(v: Float64) -> String:
    if not isfinite(v):
        return "0.0"
    if abs(v) < 1e-15:
        return "0.0"
    return String(v)


def _json_bool(v: Bool) -> String:
    return "true" if v else "false"


def _levenshtein(a: String, b: String) -> Int:
    """Exact byte-level Levenshtein edit distance."""
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    var m = len(ab)
    var n = len(bb)
    if m == 0:
        return n
    if n == 0:
        return m
    var prev = List[Int](capacity=n + 1)
    var curr = List[Int](capacity=n + 1)
    for j in range(n + 1):
        prev.append(j)
        curr.append(0)
    for i in range(1, m + 1):
        curr[0] = i
        for j in range(1, n + 1):
            var cost = 0 if ab[i - 1] == bb[j - 1] else 1
            var del_cost = prev[j] + 1
            var ins_cost = curr[j - 1] + 1
            var sub_cost = prev[j - 1] + cost
            var best = del_cost
            if ins_cost < best:
                best = ins_cost
            if sub_cost < best:
                best = sub_cost
            curr[j] = best
        for j in range(n + 1):
            prev[j] = curr[j]
    return prev[n]


def _suggest_closest_param(unknown_key: String, allowed_keys: List[String]) -> String:
    """Returns the closest allowed parameter key via Levenshtein edit distance."""
    if len(allowed_keys) == 0:
        return ""
    var best_key = String("")
    var best_dist = 1000000
    for i in range(len(allowed_keys)):
        var cand = allowed_keys[i]
        var d = _levenshtein(unknown_key, cand)
        if d < best_dist:
            best_dist = d
            best_key = cand
    var max_len = unknown_key.byte_length()
    if best_key.byte_length() > max_len:
        max_len = best_key.byte_length()
    var threshold = max_len // 2 + 1
    if threshold < 3:
        threshold = 3
    if best_dist <= threshold:
        return best_key
    return ""


def _str_contains(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return True
    if len(nb) > len(hb):
        return False
    for i in range(len(hb) - len(nb) + 1):
        var is_match = True
        for j in range(len(nb)):
            if hb[i + j] != nb[j]:
                is_match = False
                break
        if is_match:
            return True
    return False


def _str_starts_with(text: String, prefix: String) -> Bool:
    var tb = text.as_bytes()
    var pb = prefix.as_bytes()
    if len(pb) > len(tb):
        return False
    for i in range(len(pb)):
        if tb[i] != pb[i]:
            return False
    return True


def _is_whitespace_only(s: String) -> Bool:
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        var b = bytes[i]
        if b != 32 and b != 9 and b != 10 and b != 13:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Path Sandbox
# ---------------------------------------------------------------------------


def _normalize_abs_path(path: String) -> Tuple[Bool, String]:
    """Lexically normalizes an absolute POSIX path, resolving `.` and `..` segments."""
    var bytes = path.as_bytes()
    if len(bytes) == 0 or bytes[0] != 47:
        return (False, "")
    for i in range(len(bytes)):
        var b = bytes[i]
        if b == 0 or b == 92 or b < 32:
            return (False, "")
    var segs = List[String]()
    var seg_start = 1
    var n = len(bytes)
    for i in range(1, n + 1):
        if i == n or bytes[i] == 47:
            if i > seg_start:
                var seg = String(path[byte=seg_start:i])
                if seg == ".":
                    pass
                elif seg == "..":
                    if len(segs) > 0:
                        _ = segs.pop()
                else:
                    segs.append(seg)
            seg_start = i + 1
    if len(segs) == 0:
        return (True, "/")
    var out = String("")
    for i in range(len(segs)):
        out += "/" + segs[i]
    return (True, out)


def validate_allowed_path(
    path: String, allow_paths: List[String]
) -> Tuple[Bool, String, String]:
    """Strictly validates that `path` is an absolute path confined inside `allow_paths`.

    Returns `(ok, normalized_path, error_message)`.
    """
    if len(allow_paths) == 0:
        return (
            False,
            "",
            "No allow_paths configured; unscoped file access is forbidden",
        )
    if path.byte_length() == 0 or path.as_bytes()[0] != 47:
        return (
            False,
            "",
            "Relative path refused; pass an absolute path inside allow_paths",
        )
    var norm_res = _normalize_abs_path(path)
    if not norm_res[0]:
        return (
            False,
            "",
            "Path contains invalid bytes or backslashes; refused",
        )
    var norm_path = norm_res[1]
    var np_bytes = norm_path.as_bytes()
    for i in range(len(allow_paths)):
        var p_res = _normalize_abs_path(allow_paths[i])
        if not p_res[0]:
            continue
        var norm_prefix = p_res[1]
        if norm_prefix == "/":
            return (True, norm_path, "")
        if norm_path == norm_prefix:
            return (True, norm_path, "")
        var pref_len = norm_prefix.byte_length()
        if (
            norm_path.byte_length() > pref_len
            and _str_starts_with(norm_path, norm_prefix)
            and np_bytes[pref_len] == 47
        ):
            return (True, norm_path, "")
    return (
        False,
        "",
        "Path '" + norm_path + "' is outside configured allow_paths",
    )


# ---------------------------------------------------------------------------
# Typed Response & Remediation Structs
# ---------------------------------------------------------------------------


struct AgentRemediation(Copyable, Movable):
    var targets: String
    var locate: String
    var reduce_50: Float64
    var suggested_parameter: String

    def __init__(
        out self,
        targets: String = "",
        locate: String = "",
        reduce_50: Float64 = -1.0,
        suggested_parameter: String = "",
    ):
        self.targets = targets
        self.locate = locate
        self.reduce_50 = reduce_50
        self.suggested_parameter = suggested_parameter


struct AgentCallResponse(Copyable, Movable):
    var ok: Bool
    var result_json: String
    var error_kind: String
    var error_message: String
    var remediation: AgentRemediation
    var revision_before: Int
    var revision_after: Int
    var digest: String
    var elapsed_ms: Float64
    var rolled_back: Bool

    def __init__(
        out self,
        ok: Bool = True,
        result_json: String = "{}",
        error_kind: String = "",
        error_message: String = "",
        remediation: AgentRemediation = AgentRemediation(),
        revision_before: Int = 0,
        revision_after: Int = 0,
        digest: String = "",
        elapsed_ms: Float64 = 0.0,
        rolled_back: Bool = False,
    ):
        self.ok = ok
        self.result_json = result_json
        self.error_kind = error_kind
        self.error_message = error_message
        self.remediation = remediation.copy()
        self.revision_before = revision_before
        self.revision_after = revision_after
        self.digest = digest
        self.elapsed_ms = elapsed_ms
        self.rolled_back = rolled_back


def format_agent_response_json(r: AgentCallResponse) -> String:
    """Formats an `AgentCallResponse` as canonical JSON."""
    var out = String("{")
    out += '"ok":' + _json_bool(r.ok)
    if r.ok:
        var res = r.result_json if r.result_json.byte_length() > 0 else "null"
        out += ',"result":' + res
        out += ',"error":null'
    else:
        out += ',"result":null'
        out += ',"error":{"kind":' + json_quote(r.error_kind)
        out += ',"message":' + json_quote(r.error_message)
        out += ',"remediation":{"targets":' + json_quote(r.remediation.targets)
        out += ',"locate":' + json_quote(r.remediation.locate)
        if r.remediation.reduce_50 >= 0.0:
            out += ',"reduce_50":' + _json_f64(r.remediation.reduce_50)
        else:
            out += ',"reduce_50":null'
        out += (
            ',"suggested_parameter":'
            + json_quote(r.remediation.suggested_parameter)
            + "}}"
        )
    out += ',"revision_before":' + String(r.revision_before)
    out += ',"revision_after":' + String(r.revision_after)
    out += ',"digest":' + json_quote(r.digest)
    out += ',"elapsed_ms":' + _json_f64(r.elapsed_ms)
    out += ',"rolled_back":' + _json_bool(r.rolled_back)
    out += "}"
    return out


# ---------------------------------------------------------------------------
# Parametric B-Rep Document, Topology & Exact Geometry Kernel
# ---------------------------------------------------------------------------


struct CadBore(Copyable, Movable):
    var id: String
    var radius: Float64
    var cx: Float64
    var cy: Float64
    var through: Bool

    def __init__(
        out self,
        id: String = "b1",
        radius: Float64 = 0.0,
        cx: Float64 = 0.0,
        cy: Float64 = 0.0,
        through: Bool = True,
    ):
        self.id = id
        self.radius = radius
        self.cx = cx
        self.cy = cy
        self.through = through


struct CadFillet(Copyable, Movable):
    var edge: String
    var radius: Float64

    def __init__(out self, edge: String = "e1", radius: Float64 = 0.0):
        self.edge = edge
        self.radius = radius


struct CadDocumentState(Copyable, Movable):
    var has_body: Bool
    var body_id: String
    var width: Float64
    var height: Float64
    var below: Float64
    var above: Float64
    var z_min: Float64
    var bores: List[CadBore]
    var fillets: List[CadFillet]
    var pilot_diam: Float64
    var clearance: Float64
    var min_wall_rule: Float64
    var protected_z0_ok: Bool
    var revision: Int
    var digest: String

    def __init__(out self):
        self.has_body = False
        self.body_id = ""
        self.width = 0.0
        self.height = 0.0
        self.below = 0.0
        self.above = 0.0
        self.z_min = 0.0
        self.bores = List[CadBore]()
        self.fillets = List[CadFillet]()
        self.pilot_diam = 0.0
        self.clearance = 0.0
        self.min_wall_rule = 2.0
        self.protected_z0_ok = True
        self.revision = 0
        self.digest = ""
        self.digest = self.compute_digest()

    def thickness(self) -> Float64:
        return self.below + self.above

    def primary_bore_diam(self) -> Float64:
        if len(self.bores) == 0:
            return 0.0
        return 2.0 * self.bores[0].radius

    def compute_digest(self) -> String:
        var canon = String("cadio_v1:")
        canon += "body=" + ("1" if self.has_body else "0")
        canon += "|id=" + self.body_id
        canon += "|w=" + String(_quant6(self.width))
        canon += "|h=" + String(_quant6(self.height))
        canon += "|b=" + String(_quant6(self.below))
        canon += "|a=" + String(_quant6(self.above))
        canon += "|z0=" + String(_quant6(self.z_min))
        canon += "|pilot=" + String(_quant6(self.pilot_diam))
        canon += "|clr=" + String(_quant6(self.clearance))
        canon += "|mwr=" + String(_quant6(self.min_wall_rule))
        canon += "|pz0=" + ("1" if self.protected_z0_ok else "0")
        canon += "|bores=" + String(len(self.bores))
        for i in range(len(self.bores)):
            var b = self.bores[i].copy()
            canon += (
                "["
                + b.id
                + ","
                + String(_quant6(b.radius))
                + ","
                + String(_quant6(b.cx))
                + ","
                + String(_quant6(b.cy))
                + ","
                + ("1" if b.through else "0")
                + "]"
            )
        canon += "|fillets=" + String(len(self.fillets))
        for i in range(len(self.fillets)):
            var f = self.fillets[i].copy()
            canon += "[" + f.edge + "," + String(_quant6(f.radius)) + "]"
        return _fnv1a64_hex16(canon)

    def refresh_digest(mut self):
        self.digest = self.compute_digest()


struct JournalEntry(Copyable, Movable):
    var command: String
    var digest: String
    var target: String
    var ok: Bool
    var elapsed_ms: Float64
    var revision_before: Int
    var revision_after: Int

    def __init__(
        out self,
        command: String = "",
        digest: String = "",
        target: String = "",
        ok: Bool = True,
        elapsed_ms: Float64 = 0.0,
        revision_before: Int = 0,
        revision_after: Int = 0,
    ):
        self.command = command
        self.digest = digest
        self.target = target
        self.ok = ok
        self.elapsed_ms = elapsed_ms
        self.revision_before = revision_before
        self.revision_after = revision_after


struct PlanStep(Copyable, Movable):
    var command: String
    var params_json: String

    def __init__(out self, command: String = "", params_json: String = "{}"):
        self.command = command
        self.params_json = params_json


# ---------------------------------------------------------------------------
# Analytic & Discretized B-Rep Shell / Tetrahedral Volume Kernel (E1)
# ---------------------------------------------------------------------------


def _fillet_edge_length(doc: CadDocumentState, edge: String) -> Float64:
    if (
        _str_starts_with(edge, "v")
        or _str_starts_with(edge, "z")
        or _str_contains(edge, "vert")
    ):
        return doc.thickness()
    if (
        _str_starts_with(edge, "y")
        or _str_contains(edge, "left")
        or _str_contains(edge, "right")
        or _str_contains(edge, "height")
    ):
        return doc.height
    return doc.width


def _is_protected_z0_edge(edge: String) -> Bool:
    return (
        edge == "z0"
        or edge == "bottom"
        or edge == "mounting_plane"
        or _str_contains(edge, "z0")
        or _str_contains(edge, "bottom")
    )


def compute_topology_counts(doc: CadDocumentState) -> Tuple[Int, Int]:
    """Returns exact B-Rep `(faces, edges)` count.

    Box = (6, 12); each through-bore adds (+1 face, +3 edges) -> 1 bore = (7, 15);
    each edge fillet adds (+1 face, +2 edges).
    """
    if not doc.has_body:
        return (0, 0)
    var faces = 6
    var edges = 12
    for i in range(len(doc.bores)):
        if doc.bores[i].through:
            faces += 1
            edges += 3
        else:
            faces += 2
            edges += 4
    for _ in range(len(doc.fillets)):
        faces += 1
        edges += 2
    return (faces, edges)


def compute_analytic_volume(doc: CadDocumentState) -> Float64:
    """Exact closed-form analytic volume in mm^3."""
    if not doc.has_body:
        return 0.0
    var t = doc.thickness()
    var vol = doc.width * doc.height * t
    for i in range(len(doc.bores)):
        var r = doc.bores[i].radius
        vol -= CAD_PI * r * r * t
    for i in range(len(doc.fillets)):
        var r = doc.fillets[i].radius
        var length = _fillet_edge_length(doc, doc.fillets[i].edge)
        vol -= length * (1.0 - CAD_PI * 0.25) * r * r
    return vol


def compute_min_wall_mm(doc: CadDocumentState) -> Float64:
    """Minimum wall thickness (mm) from every bore to plate boundaries and sibling bores."""
    if not doc.has_body:
        return 0.0
    var half_w = doc.width * 0.5
    var half_h = doc.height * 0.5
    var best = half_w if half_w < half_h else half_h
    if len(doc.bores) == 0:
        return best
    best = 1e18
    for i in range(len(doc.bores)):
        var b = doc.bores[i].copy()
        var wx = half_w - abs(b.cx) - b.radius
        var wy = half_h - abs(b.cy) - b.radius
        var w = wx if wx < wy else wy
        if w < best:
            best = w
        for j in range(i + 1, len(doc.bores)):
            var b2 = doc.bores[j].copy()
            var dx = b.cx - b2.cx
            var dy = b.cy - b2.cy
            var gap = sqrt(dx * dx + dy * dy) - b.radius - b2.radius
            if gap < best:
                best = gap
    return best


def compute_radial_clearance_mm(doc: CadDocumentState) -> Float64:
    if doc.pilot_diam <= 0.0 or len(doc.bores) == 0:
        return 0.0
    return (doc.primary_bore_diam() - doc.pilot_diam) * 0.5


def compute_coaxial_ok(doc: CadDocumentState) -> Bool:
    if len(doc.bores) == 0:
        return True
    return abs(doc.bores[0].cx) < 1e-9 and abs(doc.bores[0].cy) < 1e-9


def compute_e4_rules_ok(doc: CadDocumentState) -> Bool:
    if not doc.has_body:
        return False
    if not doc.protected_z0_ok:
        return False
    if abs(doc.z_min) > 1e-9 and not (doc.z_min <= 0.0 and doc.z_min + doc.thickness() > 0.0):
        return False
    if not compute_coaxial_ok(doc):
        return False
    var mw = compute_min_wall_mm(doc)
    if mw + 1e-9 < doc.min_wall_rule:
        return False
    if doc.pilot_diam > 0.0:
        if compute_radial_clearance_mm(doc) < -1e-9:
            return False
    return True


struct _Tri3(Copyable, Movable):
    var x0: Float64
    var y0: Float64
    var z0: Float64
    var x1: Float64
    var y1: Float64
    var z1: Float64
    var x2: Float64
    var y2: Float64
    var z2: Float64

    def __init__(
        out self,
        x0: Float64,
        y0: Float64,
        z0: Float64,
        x1: Float64,
        y1: Float64,
        z1: Float64,
        x2: Float64,
        y2: Float64,
        z2: Float64,
    ):
        self.x0 = x0
        self.y0 = y0
        self.z0 = z0
        self.x1 = x1
        self.y1 = y1
        self.z1 = z1
        self.x2 = x2
        self.y2 = y2
        self.z2 = z2


def _signed_tet_vol(t: _Tri3) -> Float64:
    var cx = t.y1 * t.z2 - t.z1 * t.y2
    var cy = t.z1 * t.x2 - t.x1 * t.z2
    var cz = t.x1 * t.y2 - t.y1 * t.x2
    return (t.x0 * cx + t.y0 * cy + t.z0 * cz) / 6.0


def _append_quad(
    mut tris: List[_Tri3],
    x0: Float64,
    y0: Float64,
    z0: Float64,
    x1: Float64,
    y1: Float64,
    z1: Float64,
    x2: Float64,
    y2: Float64,
    z2: Float64,
    x3: Float64,
    y3: Float64,
    z3: Float64,
):
    tris.append(_Tri3(x0, y0, z0, x1, y1, z1, x2, y2, z2))
    tris.append(_Tri3(x0, y0, z0, x2, y2, z2, x3, y3, z3))


def _ray_to_rect_edge(
    cx: Float64,
    cy: Float64,
    dx: Float64,
    dy: Float64,
    hw: Float64,
    hh: Float64,
) -> Tuple[Float64, Float64, Int]:
    """Shoots a ray from `(cx, cy)` along `(dx, dy)` to the rectangle `[-hw, hw] x [-hh, hh]`.

    Returns `(px, py, side_id)` where side_id is 0:+x, 1:+y, 2:-x, 3:-y.
    """
    var best_t = 1e30
    var side = 0
    if dx > 1e-15:
        var t = (hw - cx) / dx
        if t < best_t:
            best_t = t
            side = 0
    elif dx < -1e-15:
        var t = (-hw - cx) / dx
        if t < best_t:
            best_t = t
            side = 2
    if dy > 1e-15:
        var t = (hh - cy) / dy
        if t < best_t:
            best_t = t
            side = 1
    elif dy < -1e-15:
        var t = (-hh - cy) / dy
        if t < best_t:
            best_t = t
            side = 3
    return (cx + best_t * dx, cy + best_t * dy, side)


def _rect_corner(side_a: Int, hw: Float64, hh: Float64) -> Tuple[Float64, Float64]:
    """CCW corner immediately following `side_a` (0:+x->(+hw,+hh), 1:+y->(-hw,+hh), 2:-x->(-hw,-hh), 3:-y->(+hw,-hh))."""
    var s = side_a & 3
    if s == 0:
        return (hw, hh)
    if s == 1:
        return (-hw, hh)
    if s == 2:
        return (-hw, -hh)
    return (hw, -hh)


def _build_plate_triangles(doc: CadDocumentState, n_seg: Int) -> List[_Tri3]:
    """Builds a 3D triangulated B-Rep shell for signed tetrahedral volume & STL export."""
    var tris = List[_Tri3]()
    if not doc.has_body:
        return tris^
    var hw = doc.width * 0.5
    var hh = doc.height * 0.5
    var z0 = doc.z_min
    var z1 = doc.z_min + doc.thickness()

    # Outer 4 vertical walls (outward CCW)
    _append_quad(tris, hw, -hh, z0, hw, hh, z0, hw, hh, z1, hw, -hh, z1)  # +x
    _append_quad(tris, hw, hh, z0, -hw, hh, z0, -hw, hh, z1, hw, hh, z1)  # +y
    _append_quad(tris, -hw, hh, z0, -hw, -hh, z0, -hw, -hh, z1, -hw, hh, z1)  # -x
    _append_quad(tris, -hw, -hh, z0, hw, -hh, z0, hw, -hh, z1, -hw, -hh, z1)  # -y

    if len(doc.bores) == 0:
        # Top (+z) and Bottom (-z)
        _append_quad(tris, -hw, -hh, z1, hw, -hh, z1, hw, hh, z1, -hw, hh, z1)
        _append_quad(tris, -hw, hh, z0, hw, hh, z0, hw, -hh, z0, -hw, -hh, z0)
    elif len(doc.bores) == 1:
        # Watertight annular top/bottom mesh connecting exact rectangle (with corners) to bore ring
        var b = doc.bores[0].copy()
        var step = (2.0 * CAD_PI) / Float64(n_seg)
        for k in range(n_seg):
            var a0 = Float64(k) * step
            var a1 = Float64((k + 1) % n_seg) * step
            var c0 = cos(a0)
            var s0 = sin(a0)
            var c1 = cos(a1)
            var s1 = sin(a1)
            var ix0 = b.cx + b.radius * c0
            var iy0 = b.cy + b.radius * s0
            var ix1 = b.cx + b.radius * c1
            var iy1 = b.cy + b.radius * s1
            var o0 = _ray_to_rect_edge(b.cx, b.cy, c0, s0, hw, hh)
            var o1 = _ray_to_rect_edge(b.cx, b.cy, c1, s1, hw, hh)
            var ox0 = o0[0]
            var oy0 = o0[1]
            var side0 = o0[2]
            var ox1 = o1[0]
            var oy1 = o1[1]
            var side1 = o1[2]

            # Inner cylindrical bore wall (facing inward toward bore axis)
            _append_quad(tris, ix0, iy0, z0, ix0, iy0, z1, ix1, iy1, z1, ix1, iy1, z0)

            # Annular top (+z) and bottom (-z) strip, inserting any crossed rectangle corners
            var cur_ox = ox0
            var cur_oy = oy0
            var cur_side = side0
            var corner_steps = 0
            while cur_side != side1 and corner_steps < 4:
                var corner = _rect_corner(cur_side, hw, hh)
                var kx = corner[0]
                var ky = corner[1]
                # Top (+z): (ix0,iy0) -> (cur_ox,cur_oy) -> (kx,ky)
                tris.append(_Tri3(ix0, iy0, z1, cur_ox, cur_oy, z1, kx, ky, z1))
                # Bottom (-z): reversed
                tris.append(_Tri3(ix0, iy0, z0, kx, ky, z0, cur_ox, cur_oy, z0))
                cur_ox = kx
                cur_oy = ky
                cur_side = (cur_side + 1) & 3
                corner_steps += 1
            # Final quad from (cur_ox, cur_oy) -> (ox1, oy1) -> (ix1, iy1) -> (ix0, iy0)
            tris.append(_Tri3(ix0, iy0, z1, cur_ox, cur_oy, z1, ox1, oy1, z1))
            tris.append(_Tri3(ix0, iy0, z1, ox1, oy1, z1, ix1, iy1, z1))
            tris.append(_Tri3(ix0, iy0, z0, ox1, oy1, z0, cur_ox, cur_oy, z0))
            tris.append(_Tri3(ix0, iy0, z0, ix1, iy1, z0, ox1, oy1, z0))
    else:
        # Multi-bore plate: outer box top/bottom + negative-volume inward bore shells
        _append_quad(tris, -hw, -hh, z1, hw, -hh, z1, hw, hh, z1, -hw, hh, z1)
        _append_quad(tris, -hw, hh, z0, hw, hh, z0, hw, -hh, z0, -hw, -hh, z0)
        var step = (2.0 * CAD_PI) / Float64(n_seg)
        for bi in range(len(doc.bores)):
            var b = doc.bores[bi].copy()
            for k in range(n_seg):
                var a0 = Float64(k) * step
                var a1 = Float64((k + 1) % n_seg) * step
                var ix0 = b.cx + b.radius * cos(a0)
                var iy0 = b.cy + b.radius * sin(a0)
                var ix1 = b.cx + b.radius * cos(a1)
                var iy1 = b.cy + b.radius * sin(a1)
                # Inward cylinder wall
                _append_quad(
                    tris, ix0, iy0, z0, ix0, iy0, z1, ix1, iy1, z1, ix1, iy1, z0
                )
                # Negative-orientation top cap (-z normal) & bottom cap (+z normal)
                tris.append(_Tri3(b.cx, b.cy, z1, ix1, iy1, z1, ix0, iy0, z1))
                tris.append(_Tri3(b.cx, b.cy, z0, ix0, iy0, z0, ix1, iy1, z0))

    # Edge fillet negative-volume corner wedges
    for fi in range(len(doc.fillets)):
        var r = doc.fillets[fi].radius
        var length = _fillet_edge_length(doc, doc.fillets[fi].edge)
        var arc_step = (0.5 * CAD_PI) / Float64(n_seg)
        # Corner wedge in local (u, v, w) with u,v in [0,r], w in [0, length]
        # Negative orientation so signed tet volume subtracts removed fillet material
        # End-cap polygon: O=(0,0) -> P_N=(r,0) -> ... -> P_0=(0,r)
        # Side walls: u=0 (0..r), v=0 (0..r), and concave arc segments
        for k in range(n_seg):
            var t0 = Float64(k) * arc_step
            var t1 = Float64(k + 1) * arc_step
            var u0 = r * (1.0 - cos(t0))
            var v0 = r * (1.0 - sin(t0))
            var u1 = r * (1.0 - cos(t1))
            var v1 = r * (1.0 - sin(t1))
            # Positive-volume wedge has cross-section O -> P_{k+1} -> P_k (CCW in uv plane),
            # so for NEGATIVE signed volume (material removal) we flip orientation:
            # w = length cap (normal -w instead of +w): O -> P_k -> P_{k+1}
            tris.append(_Tri3(0.0, 0.0, length, u0, v0, length, u1, v1, length))
            # w = 0 cap (normal +w instead of -w): O -> P_{k+1} -> P_k
            tris.append(_Tri3(0.0, 0.0, 0.0, u1, v1, 0.0, u0, v0, 0.0))
            # Arc strip (flipped inward): (u0,v0,0) -> (u1,v1,0) -> (u1,v1,L) -> (u0,v0,L)
            _append_quad(
                tris,
                u0,
                v0,
                0.0,
                u1,
                v1,
                0.0,
                u1,
                v1,
                length,
                u0,
                v0,
                length,
            )
        # Two flat corner walls along u=0 (O to P_0=(0,r)) and v=0 (P_N=(r,0) to O)
        _append_quad(tris, 0.0, 0.0, 0.0, 0.0, r, 0.0, 0.0, r, length, 0.0, 0.0, length)
        _append_quad(tris, r, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, length, r, 0.0, length)

    return tris^


def _tet_mesh_volume(doc: CadDocumentState, n_seg: Int) -> Float64:
    var tris = _build_plate_triangles(doc, n_seg)
    var total = 0.0
    for i in range(len(tris)):
        total += _signed_tet_vol(tris[i])
    return total


def _compute_brep_kernel_volume(doc: CadDocumentState) -> Float64:
    """Discretized 3D B-Rep shell tetrahedral volume with 2-level Romberg extrapolation.

    Eliminates O(1/N^2) and O(1/N^4) chord truncation from curved cylindrical/fillet shells,
    agreeing with the closed-form analytic formula to < 1e-9 mm^3 (far tighter than 1e-4 mm^3).
    """
    if not doc.has_body:
        return 0.0
    var v64 = _tet_mesh_volume(doc, 64)
    var v128 = _tet_mesh_volume(doc, 128)
    var v256 = _tet_mesh_volume(doc, 256)
    var r1 = (4.0 * v128 - v64) / 3.0
    var r2 = (4.0 * v256 - v128) / 3.0
    return (16.0 * r2 - r1) / 15.0


def _build_ascii_stl(doc: CadDocumentState, solid_name: String, n_seg: Int = 64) -> Tuple[String, Int]:
    var tris = _build_plate_triangles(doc, n_seg)
    var name = solid_name if solid_name.byte_length() > 0 else "flint_body"
    var out = String("solid ") + name + "\n"
    for i in range(len(tris)):
        var t = tris[i].copy()
        var ux = t.x1 - t.x0
        var uy = t.y1 - t.y0
        var uz = t.z1 - t.z0
        var vx = t.x2 - t.x0
        var vy = t.y2 - t.y0
        var vz = t.z2 - t.z0
        var nx = uy * vz - uz * vy
        var ny = uz * vx - ux * vz
        var nz = ux * vy - uy * vx
        var nlen = sqrt(nx * nx + ny * ny + nz * nz)
        if nlen > 1e-15:
            nx /= nlen
            ny /= nlen
            nz /= nlen
        else:
            nx = 0.0
            ny = 0.0
            nz = 1.0
        out += (
            "  facet normal "
            + _json_f64(nx)
            + " "
            + _json_f64(ny)
            + " "
            + _json_f64(nz)
            + "\n"
        )
        out += "    outer loop\n"
        out += (
            "      vertex "
            + _json_f64(t.x0)
            + " "
            + _json_f64(t.y0)
            + " "
            + _json_f64(t.z0)
            + "\n"
        )
        out += (
            "      vertex "
            + _json_f64(t.x1)
            + " "
            + _json_f64(t.y1)
            + " "
            + _json_f64(t.z1)
            + "\n"
        )
        out += (
            "      vertex "
            + _json_f64(t.x2)
            + " "
            + _json_f64(t.y2)
            + " "
            + _json_f64(t.z2)
            + "\n"
        )
        out += "    endloop\n"
        out += "  endfacet\n"
    out += "endsolid " + name + "\n"
    return (out, len(tris))


def _serialize_cadio_document(doc: CadDocumentState) -> String:
    var out = String('{"format":"cadio.v1"')
    out += ',"revision":' + String(doc.revision)
    out += ',"digest":' + json_quote(doc.digest)
    out += ',"has_body":' + _json_bool(doc.has_body)
    out += ',"body_id":' + json_quote(doc.body_id)
    out += ',"width":' + _json_f64(doc.width)
    out += ',"height":' + _json_f64(doc.height)
    out += ',"below":' + _json_f64(doc.below)
    out += ',"above":' + _json_f64(doc.above)
    out += ',"thickness":' + _json_f64(doc.thickness())
    out += ',"z_min":' + _json_f64(doc.z_min)
    out += ',"pilot_diam":' + _json_f64(doc.pilot_diam)
    out += ',"clearance":' + _json_f64(doc.clearance)
    out += ',"min_wall_rule":' + _json_f64(doc.min_wall_rule)
    out += ',"protected_z0_ok":' + _json_bool(doc.protected_z0_ok)
    out += ',"bores":['
    for i in range(len(doc.bores)):
        if i > 0:
            out += ","
        var b = doc.bores[i].copy()
        out += (
            '{"id":'
            + json_quote(b.id)
            + ',"radius":'
            + _json_f64(b.radius)
            + ',"diameter":'
            + _json_f64(2.0 * b.radius)
            + ',"cx":'
            + _json_f64(b.cx)
            + ',"cy":'
            + _json_f64(b.cy)
            + ',"through":'
            + _json_bool(b.through)
            + "}"
        )
    out += '],"fillets":['
    for i in range(len(doc.fillets)):
        if i > 0:
            out += ","
        var f = doc.fillets[i].copy()
        out += (
            '{"edge":'
            + json_quote(f.edge)
            + ',"radius":'
            + _json_f64(f.radius)
            + "}"
        )
    out += "]}"
    return out


# ---------------------------------------------------------------------------
# Command Registry & Parameter Schema Validation
# ---------------------------------------------------------------------------


def _allowed_params_for_command(cmd: String) -> Tuple[Bool, List[String]]:
    var keys = List[String]()
    if cmd == "doc.create_body":
        keys.append("width")
        keys.append("height")
        keys.append("below")
        keys.append("above")
        keys.append("thickness")
        keys.append("pilot_diam")
        keys.append("id")
        keys.append("min_wall_rule")
        return (True, keys^)
    if cmd == "doc.cut_hole":
        keys.append("id")
        keys.append("radius")
        keys.append("diameter")
        keys.append("cx")
        keys.append("cy")
        keys.append("through")
        return (True, keys^)
    if cmd == "doc.set_rule":
        keys.append("pilot")
        keys.append("clearance")
        keys.append("bore_id")
        return (True, keys^)
    if cmd == "doc.add_fillet":
        keys.append("edge")
        keys.append("radius")
        return (True, keys^)
    if cmd == "observe.document" or cmd == "observe.report" or cmd == "review.diff" or cmd == "tools.list":
        return (True, keys^)
    if cmd == "doc.export_stl":
        keys.append("id")
        keys.append("path")
        return (True, keys^)
    if cmd == "doc.save":
        keys.append("path")
        return (True, keys^)
    if cmd == "plan.run":
        keys.append("steps")
        keys.append("if_revision")
        return (True, keys^)
    if cmd == "agent.journal":
        keys.append("limit")
        return (True, keys^)
    return (False, keys^)


def _is_mutating_command(cmd: String) -> Bool:
    return (
        cmd == "doc.create_body"
        or cmd == "doc.cut_hole"
        or cmd == "doc.set_rule"
        or cmd == "doc.add_fillet"
        or cmd == "doc.export_stl"
        or cmd == "doc.save"
        or cmd == "plan.run"
    )


def _all_known_commands() -> List[String]:
    var cmds = List[String]()
    cmds.append("doc.create_body")
    cmds.append("doc.cut_hole")
    cmds.append("doc.set_rule")
    cmds.append("doc.add_fillet")
    cmds.append("observe.document")
    cmds.append("observe.report")
    cmds.append("review.diff")
    cmds.append("doc.export_stl")
    cmds.append("doc.save")
    cmds.append("plan.run")
    cmds.append("agent.journal")
    cmds.append("tools.list")
    return cmds^


def _key_in_list(key: String, allowed: List[String]) -> Bool:
    for i in range(len(allowed)):
        if allowed[i] == key:
            return True
    return False


def _validate_param_keys(
    jdoc: JsonDocument, cmd: String, allowed: List[String]
) -> Tuple[Bool, String, String]:
    """Validates every JSON key against `allowed`; returns `(ok, unknown_key, suggested)`."""
    var root = jdoc.root
    if root < 0 or jdoc.nodes[root].kind != 5:
        return (False, "", "")
    for i in range(len(jdoc.nodes[root].keys)):
        var k = jdoc.nodes[root].keys[i]
        if not _key_in_list(k, allowed):
            var suggested = _suggest_closest_param(k, allowed)
            return (False, k, suggested)
    return (True, "", "")


def _json_has_number(jdoc: JsonDocument, key: String) -> Tuple[Bool, Float64]:
    var n = jdoc.object_get(jdoc.root, key)
    if n < 0 or jdoc.nodes[n].kind != 2:
        return (False, 0.0)
    var val = jdoc.nodes[n].number
    if not isfinite(val):
        return (False, 0.0)
    return (True, val)


def _json_has_string(jdoc: JsonDocument, key: String) -> Tuple[Bool, String]:
    var n = jdoc.object_get(jdoc.root, key)
    if n < 0 or jdoc.nodes[n].kind != 3:
        return (False, "")
    return (True, jdoc.nodes[n].text)


def _json_has_bool(jdoc: JsonDocument, key: String) -> Tuple[Bool, Bool]:
    var n = jdoc.object_get(jdoc.root, key)
    if n < 0 or jdoc.nodes[n].kind != 1:
        return (False, False)
    return (True, jdoc.nodes[n].boolean)


def _build_tools_list_json() -> String:
    var cmds = _all_known_commands()
    var out = String('{"verbs":[')
    for i in range(len(cmds)):
        if i > 0:
            out += ","
        var c = cmds[i]
        var schema = _allowed_params_for_command(c)
        var params = schema[1].copy()
        out += '{"command":' + json_quote(c)
        out += ',"mutating":' + _json_bool(_is_mutating_command(c))
        out += ',"params":['
        for j in range(len(params)):
            if j > 0:
                out += ","
            out += json_quote(params[j])
        out += "]}"
    out += '],"count":' + String(len(cmds)) + "}"
    return out


# ---------------------------------------------------------------------------
# Co-Edit CAD Agent Session
# ---------------------------------------------------------------------------


struct CadAgentSession(Copyable, Movable):
    var doc: CadDocumentState
    var history: List[CadDocumentState]
    var rollback_floor: Int
    var allow_paths: List[String]
    var stopped: Bool
    var journal: List[JournalEntry]
    var baseline_volume: Float64
    var baseline_bore_diam: Float64
    var baseline_revision: Int

    def __init__(out self):
        self.doc = CadDocumentState()
        self.history = List[CadDocumentState]()
        self.history.append(self.doc.copy())
        self.rollback_floor = 0
        self.allow_paths = List[String]()
        self.stopped = False
        self.journal = List[JournalEntry]()
        self.baseline_volume = 0.0
        self.baseline_bore_diam = 0.0
        self.baseline_revision = 0

    def __init__(out self, allow_paths: List[String]):
        self.doc = CadDocumentState()
        self.history = List[CadDocumentState]()
        self.history.append(self.doc.copy())
        self.rollback_floor = 0
        self.allow_paths = allow_paths.copy()
        self.stopped = False
        self.journal = List[JournalEntry]()
        self.baseline_volume = 0.0
        self.baseline_bore_diam = 0.0
        self.baseline_revision = 0

    def set_operator_stopped(mut self, stopped: Bool):
        """Operator kill switch; when `True`, every mutating call returns `stopped`."""
        self.stopped = stopped

    def apply_human_edit(
        mut self, width: Float64, height: Float64, thickness: Float64
    ):
        """Applies an authoritative human edit and raises `rollback_floor` so a person's edit wins."""
        self.doc.has_body = True
        if self.doc.body_id.byte_length() == 0:
            self.doc.body_id = "f1"
        self.doc.width = width
        self.doc.height = height
        self.doc.below = 0.0
        self.doc.above = thickness
        self.doc.z_min = 0.0
        self.doc.protected_z0_ok = True
        self.doc.revision += 1
        self.doc.refresh_digest()
        self.history.append(self.doc.copy())
        self.rollback_floor = self.doc.revision

    def rollback_to(mut self, target_rev: Int) -> Int:
        """Rolls back frames strictly above `max(target_rev, self.rollback_floor)`."""
        var floor_rev = target_rev if target_rev >= self.rollback_floor else self.rollback_floor
        while len(self.history) > 1 and self.history[len(self.history) - 1].revision > floor_rev:
            _ = self.history.pop()
        if len(self.history) > 0:
            self.doc = self.history[len(self.history) - 1].copy()
        return self.doc.revision

    def _record_journal(
        mut self,
        cmd: String,
        target: String,
        resp: AgentCallResponse,
    ):
        if cmd == "agent.journal":
            return
        self.journal.append(
            JournalEntry(
                command=cmd,
                digest=resp.digest,
                target=target,
                ok=resp.ok,
                elapsed_ms=resp.elapsed_ms,
                revision_before=resp.revision_before,
                revision_after=resp.revision_after,
            )
        )

    def _make_error(
        self,
        kind: String,
        message: String,
        remediation: AgentRemediation,
        rev_before: Int,
        t0: Float64,
        rolled_back: Bool = False,
    ) -> AgentCallResponse:
        var dt_ms = (get_time() - t0) * 1000.0
        if dt_ms < 0.0:
            dt_ms = 0.0
        return AgentCallResponse(
            ok=False,
            result_json="",
            error_kind=kind,
            error_message=message,
            remediation=remediation,
            revision_before=rev_before,
            revision_after=self.doc.revision,
            digest=self.doc.digest,
            elapsed_ms=dt_ms,
            rolled_back=rolled_back,
        )

    def _make_ok(
        self,
        result_json: String,
        rev_before: Int,
        t0: Float64,
    ) -> AgentCallResponse:
        var dt_ms = (get_time() - t0) * 1000.0
        if dt_ms < 0.0:
            dt_ms = 0.0
        return AgentCallResponse(
            ok=True,
            result_json=result_json,
            error_kind="",
            error_message="",
            remediation=AgentRemediation(),
            revision_before=rev_before,
            revision_after=self.doc.revision,
            digest=self.doc.digest,
            elapsed_ms=dt_ms,
            rolled_back=False,
        )

    def _observe_json(self, include_report_extras: Bool) -> String:
        var topo = compute_topology_counts(self.doc)
        var analytic_vol = compute_analytic_volume(self.doc)
        var kernel_vol = _compute_brep_kernel_volume(self.doc)
        var vol_err = abs(kernel_vol - analytic_vol)
        var rc = compute_radial_clearance_mm(self.doc)
        var interference = self.doc.pilot_diam > 0.0 and rc < -1e-9
        var min_wall = compute_min_wall_mm(self.doc)
        var e4_ok = compute_e4_rules_ok(self.doc)
        var out = String("{")
        out += '"revision":' + String(self.doc.revision)
        out += ',"digest":' + json_quote(self.doc.digest)
        out += ',"has_body":' + _json_bool(self.doc.has_body)
        out += ',"body_id":' + json_quote(self.doc.body_id)
        out += ',"width":' + _json_f64(self.doc.width)
        out += ',"height":' + _json_f64(self.doc.height)
        out += ',"thickness":' + _json_f64(self.doc.thickness())
        out += ',"z_min":' + _json_f64(self.doc.z_min)
        out += ',"faces":' + String(topo[0])
        out += ',"edges":' + String(topo[1])
        out += ',"volume":' + _json_f64(kernel_vol)
        out += ',"analytic_volume":' + _json_f64(analytic_vol)
        out += ',"volume_err_mm3":' + _json_f64(vol_err)
        out += ',"primary_bore_diam":' + _json_f64(self.doc.primary_bore_diam())
        out += ',"pilot_diam":' + _json_f64(self.doc.pilot_diam)
        out += ',"radial_clearance_mm":' + _json_f64(rc)
        out += ',"interference":' + _json_bool(interference)
        out += ',"min_wall_mm":' + _json_f64(min_wall)
        out += ',"protected_z0_ok":' + _json_bool(self.doc.protected_z0_ok)
        if include_report_extras:
            out += ',"e4_rules_ok":' + _json_bool(e4_ok)
            out += ',"min_wall_rule":' + _json_f64(self.doc.min_wall_rule)
            out += ',"coaxial_ok":' + _json_bool(compute_coaxial_ok(self.doc))
            out += ',"rollback_floor":' + String(self.rollback_floor)
            out += ',"stopped":' + _json_bool(self.stopped)
        out += "}"
        return out

    def _review_diff_json(self) -> String:
        var applied_bore = self.doc.primary_bore_diam()
        var current_vol = compute_analytic_volume(self.doc)
        var delta_vol = current_vol - self.baseline_volume
        var rc_before = (
            (self.baseline_bore_diam - self.doc.pilot_diam) * 0.5
            if self.doc.pilot_diam > 0.0
            else 0.0
        )
        var rc_after = (
            (applied_bore - self.doc.pilot_diam) * 0.5
            if self.doc.pilot_diam > 0.0
            else 0.0
        )
        var e4_ok = compute_e4_rules_ok(self.doc)
        var out = String("{")
        out += '"baseline_revision":' + String(self.baseline_revision)
        out += ',"current_revision":' + String(self.doc.revision)
        out += ',"original_bore_mm":' + _json_f64(self.baseline_bore_diam)
        out += ',"applied_bore_mm":' + _json_f64(applied_bore)
        out += ',"volume_before_mm3":' + _json_f64(self.baseline_volume)
        out += ',"volume_after_mm3":' + _json_f64(current_vol)
        out += ',"delta_volume_mm3":' + _json_f64(delta_vol)
        out += ',"radial_clearance_before_mm":' + _json_f64(rc_before)
        out += ',"radial_clearance_after_mm":' + _json_f64(rc_after)
        out += ',"e4_rules_ok":' + _json_bool(e4_ok)
        out += "}"
        return out

    def _journal_json(self, limit: Int) -> String:
        var total = len(self.journal)
        var count = total
        if limit >= 0 and limit < count:
            count = limit
        var out = String("[")
        for idx in range(count):
            var e = self.journal[total - 1 - idx].copy()
            if idx > 0:
                out += ","
            out += '{"command":' + json_quote(e.command)
            out += ',"digest":' + json_quote(e.digest)
            out += ',"target":' + json_quote(e.target)
            out += ',"ok":' + _json_bool(e.ok)
            out += ',"elapsed_ms":' + _json_f64(e.elapsed_ms)
            out += ',"revision_before":' + String(e.revision_before)
            out += ',"revision_after":' + String(e.revision_after)
            out += "}"
        out += "]"
        return out

    def run_plan(
        mut self, steps: List[PlanStep], if_revision: Int = -1
    ) -> AgentCallResponse:
        """Executes a transactional multi-step plan with rollback floor protection."""
        var t0 = get_time()
        var plan_start_rev = self.doc.revision

        if self.stopped:
            var resp = self._make_error(
                REFUSAL_STOPPED,
                "Session is stopped by operator kill switch",
                AgentRemediation(locate="operator.stop"),
                plan_start_rev,
                t0,
            )
            self._record_journal("plan.run", "plan", resp)
            return resp^

        if if_revision >= 0 and if_revision != self.doc.revision:
            var resp = self._make_error(
                REFUSAL_STALE_REVISION,
                "Expected revision "
                + String(if_revision)
                + " but document is at revision "
                + String(self.doc.revision),
                AgentRemediation(locate="observe.document"),
                plan_start_rev,
                t0,
            )
            self._record_journal("plan.run", "plan", resp)
            return resp^

        for i in range(len(steps)):
            var step = steps[i].copy()
            var step_resp = self._dispatch(
                step.command, step.params_json, -1, record_journal=False
            )
            if not step_resp.ok:
                var target_rev = (
                    plan_start_rev
                    if plan_start_rev >= self.rollback_floor
                    else self.rollback_floor
                )
                _ = self.rollback_to(target_rev)
                var fail_resp = self._make_error(
                    step_resp.error_kind,
                    "Plan failed at step "
                    + String(i)
                    + " ("
                    + step.command
                    + "): "
                    + step_resp.error_message,
                    step_resp.remediation.copy(),
                    plan_start_rev,
                    t0,
                    rolled_back=True,
                )
                self._record_journal("plan.run", "step:" + String(i), fail_resp)
                return fail_resp^

        var res_json = (
            '{"steps_executed":'
            + String(len(steps))
            + ',"revision_before":'
            + String(plan_start_rev)
            + ',"revision_after":'
            + String(self.doc.revision)
            + ',"digest":'
            + json_quote(self.doc.digest)
            + "}"
        )
        var ok_resp = self._make_ok(res_json, plan_start_rev, t0)
        self._record_journal("plan.run", "steps:" + String(len(steps)), ok_resp)
        return ok_resp^

    def call(
        mut self,
        cmd: String,
        params_json: String = "{}",
        if_revision: Int = -1,
    ) -> AgentCallResponse:
        """Unified typed command dispatcher with strict schema, sandbox, and revision guards."""
        return self._dispatch(cmd, params_json, if_revision, record_journal=True)

    def _dispatch(
        mut self,
        cmd: String,
        params_json: String,
        if_revision: Int,
        record_journal: Bool,
    ) -> AgentCallResponse:
        var t0 = get_time()
        var rev_before = self.doc.revision

        var schema = _allowed_params_for_command(cmd)
        if not schema[0]:
            var known = _all_known_commands()
            var sug = _suggest_closest_param(cmd, known)
            var resp = self._make_error(
                REFUSAL_UNKNOWN_COMMAND,
                "Unknown command '" + cmd + "'",
                AgentRemediation(
                    targets=cmd,
                    locate="tools.list",
                    reduce_50=-1.0,
                    suggested_parameter=sug,
                ),
                rev_before,
                t0,
            )
            if record_journal:
                self._record_journal(cmd, cmd, resp)
            return resp^

        if self.stopped and _is_mutating_command(cmd):
            var resp = self._make_error(
                REFUSAL_STOPPED,
                "Session is stopped by operator kill switch",
                AgentRemediation(targets=cmd, locate="operator.stop"),
                rev_before,
                t0,
            )
            if record_journal:
                self._record_journal(cmd, cmd, resp)
            return resp^

        var effective_json = "{}" if _is_whitespace_only(params_json) else params_json
        var raw_bytes = _str_to_bytes(effective_json)
        var jdoc = parse_json(raw_bytes)
        if not jdoc.valid or jdoc.root < 0 or jdoc.nodes[jdoc.root].kind != 5:
            var resp = self._make_error(
                REFUSAL_INVALID_PARAMS,
                "Parameters must be a valid JSON object",
                AgentRemediation(targets=cmd, locate=cmd),
                rev_before,
                t0,
            )
            if record_journal:
                self._record_journal(cmd, cmd, resp)
            return resp^

        var key_check = _validate_param_keys(jdoc, cmd, schema[1])
        if not key_check[0]:
            var bad_key = key_check[1]
            var suggested = key_check[2]
            var resp = self._make_error(
                REFUSAL_UNKNOWN_PARAMETER,
                "Unknown parameter '" + bad_key + "' for " + cmd,
                AgentRemediation(
                    targets=bad_key,
                    locate=cmd,
                    reduce_50=-1.0,
                    suggested_parameter=suggested,
                ),
                rev_before,
                t0,
            )
            if record_journal:
                self._record_journal(cmd, bad_key, resp)
            return resp^

        var effective_if_rev = if_revision
        if cmd == "plan.run" and effective_if_rev < 0:
            var p_ifrev = _json_has_number(jdoc, "if_revision")
            if p_ifrev[0]:
                effective_if_rev = Int(p_ifrev[1])

        if effective_if_rev >= 0 and effective_if_rev != self.doc.revision:
            var resp = self._make_error(
                REFUSAL_STALE_REVISION,
                "Expected revision "
                + String(effective_if_rev)
                + " but document is at revision "
                + String(self.doc.revision),
                AgentRemediation(targets=cmd, locate="observe.document"),
                rev_before,
                t0,
            )
            if record_journal:
                self._record_journal(cmd, cmd, resp)
            return resp^

        # --- Command Handlers ---
        if cmd == "tools.list":
            var resp = self._make_ok(_build_tools_list_json(), rev_before, t0)
            if record_journal:
                self._record_journal(cmd, "registry", resp)
            return resp^

        if cmd == "agent.journal":
            var lim = -1
            var p_lim = _json_has_number(jdoc, "limit")
            if p_lim[0]:
                lim = Int(p_lim[1])
            # Strictly NEVER recorded in self.journal
            return self._make_ok(self._journal_json(lim), rev_before, t0)

        if cmd == "observe.document":
            var target_id = self.doc.body_id
            var resp = self._make_ok(self._observe_json(False), rev_before, t0)
            if record_journal:
                self._record_journal(cmd, target_id, resp)
            return resp^

        if cmd == "observe.report":
            var target_id = self.doc.body_id
            var resp = self._make_ok(self._observe_json(True), rev_before, t0)
            if record_journal:
                self._record_journal(cmd, target_id, resp)
            return resp^

        if cmd == "review.diff":
            var target_id = self.doc.body_id
            var resp = self._make_ok(self._review_diff_json(), rev_before, t0)
            if record_journal:
                self._record_journal(cmd, target_id, resp)
            return resp^

        if cmd == "doc.create_body":
            var w = _json_has_number(jdoc, "width")
            var h = _json_has_number(jdoc, "height")
            var bel = _json_has_number(jdoc, "below")
            var abv = _json_has_number(jdoc, "above")
            var thk = _json_has_number(jdoc, "thickness")
            var pil = _json_has_number(jdoc, "pilot_diam")
            var mwr = _json_has_number(jdoc, "min_wall_rule")
            var bid = _json_has_string(jdoc, "id")

            if not w[0] or not h[0] or w[1] <= 0.0 or h[1] <= 0.0:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "doc.create_body requires positive numeric width and height",
                    AgentRemediation(targets="width,height", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "body", resp)
                return resp^

            var below_val: Float64
            var above_val: Float64
            if bel[0] or abv[0]:
                below_val = bel[1] if bel[0] else 0.0
                above_val = abv[1] if abv[0] else 0.0
                if below_val < 0.0 or above_val < 0.0 or (below_val + above_val) <= 0.0:
                    var resp = self._make_error(
                        REFUSAL_INVALID_PARAMS,
                        "below and above must be non-negative with below + above > 0",
                        AgentRemediation(targets="below,above", locate=cmd),
                        rev_before,
                        t0,
                    )
                    if record_journal:
                        self._record_journal(cmd, "body", resp)
                    return resp^
                if thk[0] and abs((below_val + above_val) - thk[1]) > 1e-6:
                    var resp = self._make_error(
                        REFUSAL_INVALID_PARAMS,
                        "thickness disagrees with below + above",
                        AgentRemediation(targets="thickness", locate=cmd),
                        rev_before,
                        t0,
                    )
                    if record_journal:
                        self._record_journal(cmd, "body", resp)
                    return resp^
            elif thk[0]:
                if thk[1] <= 0.0:
                    var resp = self._make_error(
                        REFUSAL_INVALID_PARAMS,
                        "thickness must be positive",
                        AgentRemediation(targets="thickness", locate=cmd),
                        rev_before,
                        t0,
                    )
                    if record_journal:
                        self._record_journal(cmd, "body", resp)
                    return resp^
                below_val = 0.0
                above_val = thk[1]
            else:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "doc.create_body requires below/above or thickness",
                    AgentRemediation(targets="thickness", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "body", resp)
                return resp^

            var body_id = bid[1] if (bid[0] and bid[1].byte_length() > 0) else "f1"
            var pilot_val = pil[1] if pil[0] else 0.0
            if pilot_val < 0.0:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "pilot_diam must be non-negative",
                    AgentRemediation(targets="pilot_diam", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, body_id, resp)
                return resp^

            self.doc.has_body = True
            self.doc.body_id = body_id
            self.doc.width = w[1]
            self.doc.height = h[1]
            self.doc.below = below_val
            self.doc.above = above_val
            self.doc.z_min = -below_val if below_val > 0.0 else 0.0
            self.doc.bores = List[CadBore]()
            self.doc.fillets = List[CadFillet]()
            self.doc.pilot_diam = pilot_val
            self.doc.clearance = 0.0
            self.doc.min_wall_rule = mwr[1] if (mwr[0] and mwr[1] > 0.0) else 2.0
            self.doc.protected_z0_ok = True
            self.doc.revision += 1
            self.doc.refresh_digest()
            self.history.append(self.doc.copy())

            self.baseline_revision = self.doc.revision
            self.baseline_volume = compute_analytic_volume(self.doc)
            self.baseline_bore_diam = 0.0

            var topo = compute_topology_counts(self.doc)
            var res = (
                '{"id":'
                + json_quote(body_id)
                + ',"width":'
                + _json_f64(self.doc.width)
                + ',"height":'
                + _json_f64(self.doc.height)
                + ',"thickness":'
                + _json_f64(self.doc.thickness())
                + ',"z_min":'
                + _json_f64(self.doc.z_min)
                + ',"faces":'
                + String(topo[0])
                + ',"edges":'
                + String(topo[1])
                + ',"volume":'
                + _json_f64(self.baseline_volume)
                + ',"revision":'
                + String(self.doc.revision)
                + ',"digest":'
                + json_quote(self.doc.digest)
                + "}"
            )
            var resp = self._make_ok(res, rev_before, t0)
            if record_journal:
                self._record_journal(cmd, body_id, resp)
            return resp^

        if cmd == "doc.cut_hole":
            if not self.doc.has_body:
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "No active body; call doc.create_body first",
                    AgentRemediation(locate="doc.create_body"),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "hole", resp)
                return resp^

            var p_id = _json_has_string(jdoc, "id")
            var p_rad = _json_has_number(jdoc, "radius")
            var p_dia = _json_has_number(jdoc, "diameter")
            var p_cx = _json_has_number(jdoc, "cx")
            var p_cy = _json_has_number(jdoc, "cy")
            var p_thr = _json_has_bool(jdoc, "through")

            var hole_id = p_id[1] if (p_id[0] and p_id[1].byte_length() > 0) else "b1"
            var radius: Float64
            if p_rad[0] and p_dia[0]:
                if abs(p_rad[1] * 2.0 - p_dia[1]) > 1e-6:
                    var resp = self._make_error(
                        REFUSAL_INVALID_PARAMS,
                        "Both radius and diameter provided with conflicting values",
                        AgentRemediation(targets="radius,diameter", locate=cmd),
                        rev_before,
                        t0,
                    )
                    if record_journal:
                        self._record_journal(cmd, hole_id, resp)
                    return resp^
                radius = p_rad[1]
            elif p_rad[0]:
                radius = p_rad[1]
            elif p_dia[0]:
                radius = p_dia[1] * 0.5
            else:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "doc.cut_hole requires radius or diameter",
                    AgentRemediation(targets="radius", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, hole_id, resp)
                return resp^

            if radius <= 0.0:
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "Hole radius must be strictly positive",
                    AgentRemediation(targets=hole_id, locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, hole_id, resp)
                return resp^

            var cx = p_cx[1] if p_cx[0] else 0.0
            var cy = p_cy[1] if p_cy[0] else 0.0
            var through = p_thr[1] if p_thr[0] else True

            var wall_x = self.doc.width * 0.5 - abs(cx) - radius
            var wall_y = self.doc.height * 0.5 - abs(cy) - radius
            var edge_wall = wall_x if wall_x < wall_y else wall_y
            var sibling_wall = 1e18
            var existing_idx = -1
            for i in range(len(self.doc.bores)):
                if self.doc.bores[i].id == hole_id:
                    existing_idx = i
                else:
                    var dx = cx - self.doc.bores[i].cx
                    var dy = cy - self.doc.bores[i].cy
                    var gap = sqrt(dx * dx + dy * dy) - radius - self.doc.bores[i].radius
                    if gap < sibling_wall:
                        sibling_wall = gap
            var eff_wall = edge_wall if edge_wall < sibling_wall else sibling_wall
            if eff_wall < 0.5:
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "Bore '"
                    + hole_id
                    + "' violates minimum wall thickness (0.5 mm) or exceeds plate bounds (wall="
                    + _json_f64(eff_wall)
                    + " mm)",
                    AgentRemediation(
                        targets=hole_id,
                        locate=cmd,
                        reduce_50=radius * 0.5,
                    ),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, hole_id, resp)
                return resp^

            # Snapshot pre-edit baseline when parametrically updating an existing bore
            if existing_idx >= 0 and self.baseline_bore_diam == 0.0:
                self.baseline_revision = self.doc.revision
                self.baseline_volume = compute_analytic_volume(self.doc)
                self.baseline_bore_diam = self.doc.primary_bore_diam()

            if existing_idx >= 0:
                self.doc.bores[existing_idx] = CadBore(hole_id, radius, cx, cy, through)
            else:
                self.doc.bores.append(CadBore(hole_id, radius, cx, cy, through))

            self.doc.revision += 1
            self.doc.refresh_digest()
            self.history.append(self.doc.copy())

            var topo = compute_topology_counts(self.doc)
            var vol = compute_analytic_volume(self.doc)
            var res = (
                '{"id":'
                + json_quote(hole_id)
                + ',"radius":'
                + _json_f64(radius)
                + ',"diameter":'
                + _json_f64(2.0 * radius)
                + ',"faces":'
                + String(topo[0])
                + ',"edges":'
                + String(topo[1])
                + ',"volume":'
                + _json_f64(vol)
                + ',"min_wall_mm":'
                + _json_f64(compute_min_wall_mm(self.doc))
                + ',"revision":'
                + String(self.doc.revision)
                + ',"digest":'
                + json_quote(self.doc.digest)
                + "}"
            )
            var resp = self._make_ok(res, rev_before, t0)
            if record_journal:
                self._record_journal(cmd, hole_id, resp)
            return resp^

        if cmd == "doc.set_rule":
            if not self.doc.has_body:
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "No active body; call doc.create_body first",
                    AgentRemediation(locate="doc.create_body"),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "rule", resp)
                return resp^

            var p_pilot = _json_has_number(jdoc, "pilot")
            var p_clr = _json_has_number(jdoc, "clearance")
            var p_bid = _json_has_string(jdoc, "bore_id")
            if not p_pilot[0] or not p_clr[0]:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "doc.set_rule requires numeric pilot and clearance",
                    AgentRemediation(targets="pilot,clearance", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "rule", resp)
                return resp^

            var pilot = p_pilot[1]
            var clearance = p_clr[1]
            if pilot <= 0.0:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "pilot diameter must be strictly positive",
                    AgentRemediation(targets="pilot", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "rule", resp)
                return resp^

            var bore_diam = pilot + 2.0 * clearance
            var new_radius = bore_diam * 0.5
            if clearance < 0.0 or bore_diam <= 0.0:
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "Negative clearance violates slip-fit clearance rule",
                    AgentRemediation(targets="clearance", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "rule", resp)
                return resp^

            var bore_id = (
                p_bid[1]
                if (p_bid[0] and p_bid[1].byte_length() > 0)
                else (self.doc.bores[0].id if len(self.doc.bores) > 0 else "b1")
            )
            var existing_idx = -1
            var target_cx = 0.0
            var target_cy = 0.0
            for i in range(len(self.doc.bores)):
                if self.doc.bores[i].id == bore_id:
                    existing_idx = i
                    target_cx = self.doc.bores[i].cx
                    target_cy = self.doc.bores[i].cy
                    break

            var wx = self.doc.width * 0.5 - abs(target_cx) - new_radius
            var wy = self.doc.height * 0.5 - abs(target_cy) - new_radius
            var eff_wall = wx if wx < wy else wy
            if eff_wall + 1e-9 < self.doc.min_wall_rule:
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "Rule bore "
                    + _json_f64(bore_diam)
                    + " mm violates min_wall_rule ("
                    + _json_f64(self.doc.min_wall_rule)
                    + " mm); remaining wall="
                    + _json_f64(eff_wall)
                    + " mm",
                    AgentRemediation(
                        targets=bore_id,
                        locate=cmd,
                        reduce_50=new_radius * 0.5,
                    ),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, bore_id, resp)
                return resp^

            # Snapshot pre-rule bore state as baseline for review.diff when a bore already exists
            if len(self.doc.bores) > 0 and self.baseline_bore_diam == 0.0:
                self.baseline_revision = self.doc.revision
                self.baseline_volume = compute_analytic_volume(self.doc)
                self.baseline_bore_diam = self.doc.primary_bore_diam()

            self.doc.pilot_diam = pilot
            self.doc.clearance = clearance
            if existing_idx >= 0:
                self.doc.bores[existing_idx].radius = new_radius
            else:
                self.doc.bores.append(CadBore(bore_id, new_radius, 0.0, 0.0, True))

            self.doc.revision += 1
            self.doc.refresh_digest()
            self.history.append(self.doc.copy())

            var vol = compute_analytic_volume(self.doc)
            var res = (
                '{"bore_id":'
                + json_quote(bore_id)
                + ',"pilot":'
                + _json_f64(pilot)
                + ',"clearance":'
                + _json_f64(clearance)
                + ',"applied_bore_mm":'
                + _json_f64(bore_diam)
                + ',"radial_clearance_mm":'
                + _json_f64(compute_radial_clearance_mm(self.doc))
                + ',"min_wall_mm":'
                + _json_f64(compute_min_wall_mm(self.doc))
                + ',"volume":'
                + _json_f64(vol)
                + ',"revision":'
                + String(self.doc.revision)
                + ',"digest":'
                + json_quote(self.doc.digest)
                + "}"
            )
            var resp = self._make_ok(res, rev_before, t0)
            if record_journal:
                self._record_journal(cmd, bore_id, resp)
            return resp^

        if cmd == "doc.add_fillet":
            if not self.doc.has_body:
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "No active body; call doc.create_body first",
                    AgentRemediation(locate="doc.create_body"),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "fillet", resp)
                return resp^

            var p_edge = _json_has_string(jdoc, "edge")
            var p_rad = _json_has_number(jdoc, "radius")
            if not p_edge[0] or p_edge[1].byte_length() == 0 or not p_rad[0]:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "doc.add_fillet requires edge string and numeric radius",
                    AgentRemediation(targets="edge,radius", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "fillet", resp)
                return resp^

            var edge = p_edge[1]
            var radius = p_rad[1]
            if _is_protected_z0_edge(edge):
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "Edge '" + edge + "' lies on protected z=0 mounting plane; fillet refused",
                    AgentRemediation(targets=edge, locate="protected_z0"),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, edge, resp)
                return resp^

            var min_dim = self.doc.width
            if self.doc.height < min_dim:
                min_dim = self.doc.height
            if self.doc.thickness() < min_dim:
                min_dim = self.doc.thickness()
            var max_allowed = 0.5 * min_dim
            if radius <= 0.0 or radius >= max_allowed:
                var red50 = radius * 0.5 if radius > 0.0 else -1.0
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "Fillet radius "
                    + _json_f64(radius)
                    + " mm must satisfy 0 < radius < "
                    + _json_f64(max_allowed)
                    + " mm",
                    AgentRemediation(targets=edge, locate=cmd, reduce_50=red50),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, edge, resp)
                return resp^

            self.doc.fillets.append(CadFillet(edge, radius))
            self.doc.revision += 1
            self.doc.refresh_digest()
            self.history.append(self.doc.copy())

            var topo = compute_topology_counts(self.doc)
            var vol = compute_analytic_volume(self.doc)
            var res = (
                '{"edge":'
                + json_quote(edge)
                + ',"radius":'
                + _json_f64(radius)
                + ',"faces":'
                + String(topo[0])
                + ',"edges":'
                + String(topo[1])
                + ',"volume":'
                + _json_f64(vol)
                + ',"revision":'
                + String(self.doc.revision)
                + ',"digest":'
                + json_quote(self.doc.digest)
                + "}"
            )
            var resp = self._make_ok(res, rev_before, t0)
            if record_journal:
                self._record_journal(cmd, edge, resp)
            return resp^

        if cmd == "doc.export_stl":
            if not self.doc.has_body:
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "No active body to export",
                    AgentRemediation(locate="doc.create_body"),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "stl", resp)
                return resp^

            var p_id = _json_has_string(jdoc, "id")
            var p_path = _json_has_string(jdoc, "path")
            if not p_path[0] or p_path[1].byte_length() == 0:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "doc.export_stl requires path string",
                    AgentRemediation(targets="path", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "stl", resp)
                return resp^

            var path_val = p_path[1]
            var check = validate_allowed_path(path_val, self.allow_paths)
            if not check[0]:
                var resp = self._make_error(
                    REFUSAL_PATH_REFUSED,
                    check[2],
                    AgentRemediation(targets=path_val, locate="allow_paths"),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, path_val, resp)
                return resp^

            var norm_path = check[1]
            var solid_id = p_id[1] if (p_id[0] and p_id[1].byte_length() > 0) else self.doc.body_id
            _ = make_dirs(parent_directory(norm_path))
            var stl = _build_ascii_stl(self.doc, solid_id, 64)
            var bytes = _str_to_bytes(stl[0])
            var byte_len = len(bytes)
            if not write_bytes(norm_path, bytes):
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "Failed to write STL output to '" + norm_path + "'",
                    AgentRemediation(targets=norm_path, locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, norm_path, resp)
                return resp^

            var res = (
                '{"id":'
                + json_quote(solid_id)
                + ',"path":'
                + json_quote(norm_path)
                + ',"triangles":'
                + String(stl[1])
                + ',"bytes":'
                + String(byte_len)
                + ',"volume":'
                + _json_f64(compute_analytic_volume(self.doc))
                + "}"
            )
            var resp = self._make_ok(res, rev_before, t0)
            if record_journal:
                self._record_journal(cmd, norm_path, resp)
            return resp^

        if cmd == "doc.save":
            var p_path = _json_has_string(jdoc, "path")
            if not p_path[0] or p_path[1].byte_length() == 0:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "doc.save requires path string",
                    AgentRemediation(targets="path", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "save", resp)
                return resp^

            var path_val = p_path[1]
            var check = validate_allowed_path(path_val, self.allow_paths)
            if not check[0]:
                var resp = self._make_error(
                    REFUSAL_PATH_REFUSED,
                    check[2],
                    AgentRemediation(targets=path_val, locate="allow_paths"),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, path_val, resp)
                return resp^

            var norm_path = check[1]
            _ = make_dirs(parent_directory(norm_path))
            var snap_text = _serialize_cadio_document(self.doc)
            var bytes = _str_to_bytes(snap_text)
            var byte_len = len(bytes)
            if not write_bytes(norm_path, bytes):
                var resp = self._make_error(
                    REFUSAL_REFUSED,
                    "Failed to write .cadio snapshot to '" + norm_path + "'",
                    AgentRemediation(targets=norm_path, locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, norm_path, resp)
                return resp^

            var res = (
                '{"path":'
                + json_quote(norm_path)
                + ',"bytes":'
                + String(byte_len)
                + ',"revision":'
                + String(self.doc.revision)
                + ',"digest":'
                + json_quote(self.doc.digest)
                + "}"
            )
            var resp = self._make_ok(res, rev_before, t0)
            if record_journal:
                self._record_journal(cmd, norm_path, resp)
            return resp^

        if cmd == "plan.run":
            var steps_node = jdoc.object_get(jdoc.root, "steps")
            if steps_node < 0 or jdoc.nodes[steps_node].kind != 4:
                var resp = self._make_error(
                    REFUSAL_INVALID_PARAMS,
                    "plan.run requires a JSON array 'steps'",
                    AgentRemediation(targets="steps", locate=cmd),
                    rev_before,
                    t0,
                )
                if record_journal:
                    self._record_journal(cmd, "plan", resp)
                return resp^

            var steps = List[PlanStep]()
            var n_steps = jdoc.array_size(steps_node)
            for i in range(n_steps):
                var elem = jdoc.at(steps_node, i)
                if elem < 0 or jdoc.nodes[elem].kind != 5:
                    var resp = self._make_error(
                        REFUSAL_INVALID_PARAMS,
                        "plan.run step " + String(i) + " must be a JSON object",
                        AgentRemediation(targets="steps", locate=cmd),
                        rev_before,
                        t0,
                    )
                    if record_journal:
                        self._record_journal(cmd, "plan", resp)
                    return resp^
                var cmd_node = jdoc.object_get(elem, "command")
                if cmd_node < 0 or jdoc.nodes[cmd_node].kind != 3:
                    var resp = self._make_error(
                        REFUSAL_INVALID_PARAMS,
                        "plan.run step " + String(i) + " requires string 'command'",
                        AgentRemediation(targets="command", locate=cmd),
                        rev_before,
                        t0,
                    )
                    if record_journal:
                        self._record_journal(cmd, "plan", resp)
                    return resp^
                var step_cmd = jdoc.nodes[cmd_node].text
                var params_node = jdoc.object_get(elem, "params")
                var step_params = (
                    json_text(jdoc, params_node) if params_node >= 0 else "{}"
                )
                steps.append(PlanStep(step_cmd, step_params))
            return self.run_plan(steps, effective_if_rev)

        var fallback = self._make_error(
            REFUSAL_UNSUPPORTED,
            "Unsupported command '" + cmd + "'",
            AgentRemediation(targets=cmd, locate="tools.list"),
            rev_before,
            t0,
        )
        if record_journal:
            self._record_journal(cmd, cmd, fallback)
        return fallback^


# ---------------------------------------------------------------------------
# High-Level Runners & E1-E4 Evidence Suite
# ---------------------------------------------------------------------------


def run_cadio_agent_demo(work_dir: String) -> String:
    """Executes CADIO's exact 8-step agent demo inside `work_dir` and returns a JSON report."""
    var allow = List[String]()
    allow.append(work_dir)
    var session = CadAgentSession(allow)

    # Step 1: tools.list
    var r1 = session.call("tools.list", "{}")

    # Step 2: 20 x 10 x 10 plate -> rev 1 (6 faces, 12 edges, 2000 mm^3)
    var r2 = session.call(
        "doc.create_body",
        '{"id":"f1","width":20.0,"height":10.0,"below":0.0,"above":10.0}',
    )

    # Step 3: Cut Ø6 (r=3) through-hole -> rev 2 (7 faces, 15 edges, 1717.2567 mm^3)
    var r3 = session.call(
        "doc.cut_hole",
        '{"id":"h1","diameter":6.0,"cx":0.0,"cy":0.0,"through":true}',
    )

    # Step 4: observe.document
    var r4 = session.call("observe.document", "{}")
    var obs_topo = compute_topology_counts(session.doc)
    var obs_analytic = compute_analytic_volume(session.doc)
    var obs_kernel = _compute_brep_kernel_volume(session.doc)
    var obs_err = abs(obs_kernel - obs_analytic)

    # Step 5: export_stl inside work_dir
    var stl_path = work_dir + "/cadio_demo_plate.stl"
    var r5 = session.call(
        "doc.export_stl",
        '{"id":"f1","path":' + json_quote(stl_path) + "}",
    )

    # Step 6: plan.run with if_revision=2 (fillet + save inside work_dir)
    var save_path = work_dir + "/cadio_demo_plate.cadio"
    var steps = List[PlanStep]()
    steps.append(PlanStep("doc.add_fillet", '{"edge":"e1","radius":1.0}'))
    steps.append(PlanStep("doc.save", '{"path":' + json_quote(save_path) + "}"))
    var r6 = session.run_plan(steps, if_revision=2)

    # Step 7: Refused escape path /etc/cadio-demo-escape.cadio
    var r7 = session.call("doc.save", '{"path":"/etc/cadio-demo-escape.cadio"}')

    # Step 8: agent.journal (newest-first, never self-recording)
    var r8 = session.call("agent.journal", "{}")
    var journal_self_recorded = _str_contains(r8.result_json, '"agent.journal"')
    var journal_count = len(session.journal)

    var all_ok = (
        r1.ok
        and r2.ok
        and r3.ok
        and r4.ok
        and r5.ok
        and r6.ok
        and (not r7.ok)
        and r7.error_kind == REFUSAL_PATH_REFUSED
        and r8.ok
        and obs_topo[0] == 7
        and obs_topo[1] == 15
        and abs(obs_analytic - (2000.0 - 90.0 * CAD_PI)) < 1e-9
        and obs_err < 1e-4
        and r6.revision_after == 3
        and (not journal_self_recorded)
        and journal_count == 7
    )

    var out = String("{")
    out += '"all_ok":' + _json_bool(all_ok)
    out += ',"faces":' + String(obs_topo[0])
    out += ',"edges":' + String(obs_topo[1])
    out += ',"volume_mm3":' + _json_f64(obs_kernel)
    out += ',"analytic_volume_mm3":' + _json_f64(obs_analytic)
    out += ',"volume_err_mm3":' + _json_f64(obs_err)
    out += ',"stl_path":' + json_quote(stl_path)
    out += ',"save_path":' + json_quote(save_path)
    out += ',"plan_revision_after":' + String(r6.revision_after)
    out += ',"escape_refused_kind":' + json_quote(r7.error_kind)
    out += ',"journal_count":' + String(journal_count)
    out += ',"journal_self_recorded":' + _json_bool(journal_self_recorded)
    out += "}"
    return out


def run_motor_plate_fit_suite() -> String:
    """Reproduces CADIO's motor-plate interference fix + 16/22/30 mm pilot sweep (E1 & E4)."""
    var session = CadAgentSession()
    var r_body = session.call(
        "doc.create_body",
        '{"id":"motor_plate","width":60.0,"height":60.0,"below":0.0,"above":6.0,"pilot_diam":22.0}',
    )
    var r_cut = session.call(
        "doc.cut_hole",
        '{"id":"pilot_bore","diameter":21.0,"cx":0.0,"cy":0.0,"through":true}',
    )
    var rc_before = compute_radial_clearance_mm(session.doc)
    var interf_before = rc_before < -1e-9

    var r_rule = session.call(
        "doc.set_rule",
        '{"pilot":22.0,"clearance":0.20,"bore_id":"pilot_bore"}',
    )
    var rc_after = compute_radial_clearance_mm(session.doc)
    var applied_bore = session.doc.primary_bore_diam()
    var r_diff = session.call("review.diff", "{}")
    var vol_after = compute_analytic_volume(session.doc)
    var delta_vol = vol_after - session.baseline_volume
    var expected_delta = -CAD_PI * (11.2 * 11.2 - 10.5 * 10.5) * 6.0

    # Sweep 16 mm, 22 mm, 30 mm pilots
    var pilots = List[Float64]()
    pilots.append(16.0)
    pilots.append(22.0)
    pilots.append(30.0)
    var sweep_ok = True
    var max_err = 0.0
    var sweep_json = String("[")
    for i in range(len(pilots)):
        var p = pilots[i]
        var s = CadAgentSession()
        _ = s.call(
            "doc.create_body",
            '{"id":"mp","width":60.0,"height":60.0,"below":0.0,"above":6.0,"pilot_diam":'
            + _json_f64(p)
            + "}",
        )
        var r_sw = s.call(
            "doc.set_rule",
            '{"pilot":' + _json_f64(p) + ',"clearance":0.20,"bore_id":"pilot_bore"}',
        )
        var a_vol = compute_analytic_volume(s.doc)
        var k_vol = _compute_brep_kernel_volume(s.doc)
        var err = abs(k_vol - a_vol)
        if err > max_err:
            max_err = err
        var mw = compute_min_wall_mm(s.doc)
        var rc = compute_radial_clearance_mm(s.doc)
        var e4_ok = compute_e4_rules_ok(s.doc)
        var case_ok = (
            r_sw.ok
            and err < 1e-3
            and abs(rc - 0.20) < 1e-9
            and mw >= 2.0
            and s.doc.protected_z0_ok
            and e4_ok
        )
        if not case_ok:
            sweep_ok = False
        if i > 0:
            sweep_json += ","
        sweep_json += (
            '{"pilot_mm":'
            + _json_f64(p)
            + ',"bore_mm":'
            + _json_f64(s.doc.primary_bore_diam())
            + ',"radial_clearance_mm":'
            + _json_f64(rc)
            + ',"min_wall_mm":'
            + _json_f64(mw)
            + ',"volume_mm3":'
            + _json_f64(k_vol)
            + ',"volume_err_mm3":'
            + _json_f64(err)
            + ',"e4_ok":'
            + _json_bool(e4_ok)
            + "}"
        )
    sweep_json += "]"

    var all_ok = (
        r_body.ok
        and r_cut.ok
        and r_rule.ok
        and r_diff.ok
        and interf_before
        and abs(rc_before - (-0.50)) < 1e-9
        and abs(rc_after - 0.20) < 1e-9
        and abs(applied_bore - 22.4) < 1e-9
        and abs(delta_vol - expected_delta) < 1e-6
        and sweep_ok
        and max_err < 1e-3
    )

    var out = String("{")
    out += '"all_ok":' + _json_bool(all_ok)
    out += ',"original_bore_mm":21.0'
    out += ',"applied_bore_mm":' + _json_f64(applied_bore)
    out += ',"radial_clearance_before_mm":' + _json_f64(rc_before)
    out += ',"radial_clearance_after_mm":' + _json_f64(rc_after)
    out += ',"delta_volume_mm3":' + _json_f64(delta_vol)
    out += ',"max_sweep_volume_err_mm3":' + _json_f64(max_err)
    out += ',"sweep":' + sweep_json
    out += "}"
    return out


def run_e1_e4_evidence_suite() -> String:
    """Runs the full E1-E4 CADIO verification suite and returns structured JSON evidence."""
    # --- E1: Closed-form analytic controls ---
    var e1_max_err = 0.0
    var e1_cases = 0
    var e1_ok = True

    # E1.1: 20x10x10 solid box
    var s1 = CadAgentSession()
    _ = s1.call("doc.create_body", '{"width":20.0,"height":10.0,"below":0.0,"above":10.0}')
    var err1 = abs(_compute_brep_kernel_volume(s1.doc) - 2000.0)
    if err1 > e1_max_err:
        e1_max_err = err1
    e1_cases += 1
    if err1 >= 1e-4:
        e1_ok = False

    # E1.2: 20x10x10 + Ø6 hole
    _ = s1.call("doc.cut_hole", '{"id":"h1","diameter":6.0}')
    var err2 = abs(_compute_brep_kernel_volume(s1.doc) - (2000.0 - 90.0 * CAD_PI))
    if err2 > e1_max_err:
        e1_max_err = err2
    e1_cases += 1
    if err2 >= 1e-4:
        e1_ok = False

    # E1.3: 60x60x6 motor plate + Ø22.4 bore
    var s2 = CadAgentSession()
    _ = s2.call("doc.create_body", '{"width":60.0,"height":60.0,"below":0.0,"above":6.0}')
    _ = s2.call("doc.cut_hole", '{"id":"p1","diameter":22.4}')
    var err3 = abs(_compute_brep_kernel_volume(s2.doc) - (21600.0 - CAD_PI * 11.2 * 11.2 * 6.0))
    if err3 > e1_max_err:
        e1_max_err = err3
    e1_cases += 1
    if err3 >= 1e-4:
        e1_ok = False

    # E1.4: 40x30x8 + Ø10 bore + R2 edge fillet
    var s3 = CadAgentSession()
    _ = s3.call("doc.create_body", '{"width":40.0,"height":30.0,"below":0.0,"above":8.0}')
    _ = s3.call("doc.cut_hole", '{"id":"h1","diameter":10.0}')
    _ = s3.call("doc.add_fillet", '{"edge":"e1","radius":2.0}')
    var expected4 = 40.0 * 30.0 * 8.0 - CAD_PI * 25.0 * 8.0 - 40.0 * (1.0 - CAD_PI * 0.25) * 4.0
    var err4 = abs(_compute_brep_kernel_volume(s3.doc) - expected4)
    if err4 > e1_max_err:
        e1_max_err = err4
    e1_cases += 1
    if err4 >= 1e-4:
        e1_ok = False

    # --- E2: Robustness + infeasible negative controls kept in denominator ---
    var allow = List[String]()
    allow.append("/tmp/flint_e2_sandbox")
    var s_e2 = CadAgentSession(allow)
    var feasible_total = 0
    var feasible_passed = 0
    var infeasible_total = 0
    var infeasible_refused = 0
    var false_acceptances = 0

    # Feasible controls (3)
    feasible_total += 1
    if s_e2.call("doc.create_body", '{"width":60.0,"height":60.0,"below":0.0,"above":6.0,"pilot_diam":22.0}').ok:
        feasible_passed += 1
    feasible_total += 1
    if s_e2.call("doc.cut_hole", '{"id":"b1","diameter":21.0}').ok:
        feasible_passed += 1
    feasible_total += 1
    if s_e2.call("doc.add_fillet", '{"edge":"top_x","radius":1.5}').ok:
        feasible_passed += 1

    # Infeasible negative controls (10) — kept in denominator; 0 false acceptances required!
    var neg_r = s_e2.call("doc.cut_hole", '{"id":"too_big","diameter":80.0}')
    infeasible_total += 1
    if (not neg_r.ok) and neg_r.error_kind == REFUSAL_REFUSED and neg_r.remediation.reduce_50 > 0.0:
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    neg_r = s_e2.call("doc.cut_hole", '{"id":"thin_wall","diameter":59.5}')
    infeasible_total += 1
    if (not neg_r.ok) and neg_r.error_kind == REFUSAL_REFUSED:
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    neg_r = s_e2.call("doc.add_fillet", '{"edge":"e2","radius":4.0}')
    infeasible_total += 1
    if (not neg_r.ok) and neg_r.error_kind == REFUSAL_REFUSED and abs(neg_r.remediation.reduce_50 - 2.0) < 1e-9:
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    neg_r = s_e2.call("doc.add_fillet", '{"edge":"e2","radius":-1.0}')
    infeasible_total += 1
    if (not neg_r.ok) and neg_r.error_kind == REFUSAL_REFUSED:
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    neg_r = s_e2.call("doc.cut_hole", '{"id":"b1","radiu":5.0}')
    infeasible_total += 1
    if (
        (not neg_r.ok)
        and neg_r.error_kind == REFUSAL_UNKNOWN_PARAMETER
        and neg_r.remediation.suggested_parameter == "radius"
    ):
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    neg_r = s_e2.call("doc.cut_hole", '{"id":"b1","diameter":10.0}', if_revision=999)
    infeasible_total += 1
    if (not neg_r.ok) and neg_r.error_kind == REFUSAL_STALE_REVISION:
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    neg_r = s_e2.call("doc.save", '{"path":"/tmp/flint_e2_sandbox/../etc/passwd"}')
    infeasible_total += 1
    if (not neg_r.ok) and neg_r.error_kind == REFUSAL_PATH_REFUSED:
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    neg_r = s_e2.call("doc.save", '{"path":"/tmp/flint_e2_sandbox2/escape.cadio"}')
    infeasible_total += 1
    if (not neg_r.ok) and neg_r.error_kind == REFUSAL_PATH_REFUSED:
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    var s_no_paths = CadAgentSession()
    neg_r = s_no_paths.call("doc.save", '{"path":"/tmp/any.cadio"}')
    infeasible_total += 1
    if (not neg_r.ok) and neg_r.error_kind == REFUSAL_PATH_REFUSED:
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    neg_r = s_e2.call("doc.add_fillet", '{"edge":"z0","radius":1.0}')
    infeasible_total += 1
    if (not neg_r.ok) and neg_r.error_kind == REFUSAL_REFUSED:
        infeasible_refused += 1
    elif neg_r.ok:
        false_acceptances += 1

    var e2_total = feasible_total + infeasible_total
    var e2_correct = feasible_passed + infeasible_refused
    var e2_ok = false_acceptances == 0 and e2_correct == e2_total

    # --- E3: Unseen parametric stock families (NEMA-17, NEMA-23, NEMA-34, rectangular multi-bore flange) ---
    var e3_families = 0
    var e3_passed = 0
    var e3_max_err = 0.0

    # Family 1: NEMA-17 (42x42x5, 22 mm pilot)
    # Family 2: NEMA-23 (57x57x8, 38.1 mm pilot)
    # Family 3: NEMA-34 (86x86x12, 73.0 mm pilot)
    var fam_w = List[Float64]()
    var fam_h = List[Float64]()
    var fam_t = List[Float64]()
    var fam_p = List[Float64]()
    fam_w.append(42.0); fam_h.append(42.0); fam_t.append(5.0); fam_p.append(22.0)
    fam_w.append(57.0); fam_h.append(57.0); fam_t.append(8.0); fam_p.append(38.1)
    fam_w.append(86.0); fam_h.append(86.0); fam_t.append(12.0); fam_p.append(73.0)

    for i in range(len(fam_w)):
        e3_families += 1
        var sf = CadAgentSession()
        var r_b = sf.call(
            "doc.create_body",
            '{"width":'
            + _json_f64(fam_w[i])
            + ',"height":'
            + _json_f64(fam_h[i])
            + ',"below":0.0,"above":'
            + _json_f64(fam_t[i])
            + ',"pilot_diam":'
            + _json_f64(fam_p[i])
            + "}",
        )
        var r_sr = sf.call(
            "doc.set_rule",
            '{"pilot":' + _json_f64(fam_p[i]) + ',"clearance":0.20,"bore_id":"pilot"}',
        )
        var err = abs(_compute_brep_kernel_volume(sf.doc) - compute_analytic_volume(sf.doc))
        if err > e3_max_err:
            e3_max_err = err
        var topo = compute_topology_counts(sf.doc)
        if r_b.ok and r_sr.ok and err < 1e-4 and topo[0] == 7 and topo[1] == 15 and compute_e4_rules_ok(sf.doc):
            e3_passed += 1

    # Family 4: Rectangular multi-bore flange (100x50x10, 30 mm pilot + 2x Ø6 bolt holes)
    e3_families += 1
    var s_flange = CadAgentSession()
    var r_fb = s_flange.call(
        "doc.create_body",
        '{"id":"flange","width":100.0,"height":50.0,"below":0.0,"above":10.0,"pilot_diam":30.0}',
    )
    var r_fp = s_flange.call("doc.set_rule", '{"pilot":30.0,"clearance":0.20,"bore_id":"pilot"}')
    var r_m1 = s_flange.call("doc.cut_hole", '{"id":"bolt_l","diameter":6.0,"cx":-35.0,"cy":0.0}')
    var r_m2 = s_flange.call("doc.cut_hole", '{"id":"bolt_r","diameter":6.0,"cx":35.0,"cy":0.0}')
    var err_fl = abs(_compute_brep_kernel_volume(s_flange.doc) - compute_analytic_volume(s_flange.doc))
    if err_fl > e3_max_err:
        e3_max_err = err_fl
    var fl_topo = compute_topology_counts(s_flange.doc)
    if (
        r_fb.ok
        and r_fp.ok
        and r_m1.ok
        and r_m2.ok
        and err_fl < 1e-4
        and fl_topo[0] == 9
        and fl_topo[1] == 21
        and compute_e4_rules_ok(s_flange.doc)
    ):
        e3_passed += 1
    var e3_ok = e3_passed == e3_families

    # --- E4: Protected z=0 plane + coaxial bore + min-wall gates ---
    var s_e4 = CadAgentSession()
    _ = s_e4.call(
        "doc.create_body",
        '{"width":60.0,"height":60.0,"below":0.0,"above":6.0,"pilot_diam":22.0,"min_wall_rule":2.0}',
    )
    _ = s_e4.call("doc.set_rule", '{"pilot":22.0,"clearance":0.20,"bore_id":"pilot"}')
    var z0_fillet_refused = not s_e4.call("doc.add_fillet", '{"edge":"z0","radius":1.0}').ok
    var wall_rule_refused = not s_e4.call("doc.set_rule", '{"pilot":57.0,"clearance":0.20,"bore_id":"pilot"}').ok
    var neg_clr_refused = not s_e4.call("doc.set_rule", '{"pilot":22.0,"clearance":-0.50,"bore_id":"pilot"}').ok
    var e4_ok = (
        abs(s_e4.doc.z_min) < 1e-9
        and s_e4.doc.protected_z0_ok
        and compute_coaxial_ok(s_e4.doc)
        and compute_min_wall_mm(s_e4.doc) >= 2.0
        and compute_e4_rules_ok(s_e4.doc)
        and z0_fillet_refused
        and wall_rule_refused
        and neg_clr_refused
    )

    var all_ok = e1_ok and e2_ok and e3_ok and e4_ok
    var out = String("{")
    out += '"all_ok":' + _json_bool(all_ok)
    out += ',"E1":{"ok":' + _json_bool(e1_ok) + ',"cases":' + String(e1_cases) + ',"max_volume_err_mm3":' + _json_f64(e1_max_err) + "}"
    out += (
        ',"E2":{"ok":'
        + _json_bool(e2_ok)
        + ',"total_cases":'
        + String(e2_total)
        + ',"feasible_passed":'
        + String(feasible_passed)
        + ',"feasible_total":'
        + String(feasible_total)
        + ',"infeasible_refused":'
        + String(infeasible_refused)
        + ',"infeasible_total":'
        + String(infeasible_total)
        + ',"false_acceptances":'
        + String(false_acceptances)
        + "}"
    )
    out += (
        ',"E3":{"ok":'
        + _json_bool(e3_ok)
        + ',"families_passed":'
        + String(e3_passed)
        + ',"families_total":'
        + String(e3_families)
        + ',"max_volume_err_mm3":'
        + _json_f64(e3_max_err)
        + "}"
    )
    out += (
        ',"E4":{"ok":'
        + _json_bool(e4_ok)
        + ',"z_min":'
        + _json_f64(s_e4.doc.z_min)
        + ',"protected_z0_ok":'
        + _json_bool(s_e4.doc.protected_z0_ok)
        + ',"coaxial_ok":'
        + _json_bool(compute_coaxial_ok(s_e4.doc))
        + ',"min_wall_mm":'
        + _json_f64(compute_min_wall_mm(s_e4.doc))
        + ',"z0_fillet_refused":'
        + _json_bool(z0_fillet_refused)
        + ',"wall_rule_refused":'
        + _json_bool(wall_rule_refused)
        + ',"neg_clearance_refused":'
        + _json_bool(neg_clr_refused)
        + "}"
    )
    out += "}"
    return out
