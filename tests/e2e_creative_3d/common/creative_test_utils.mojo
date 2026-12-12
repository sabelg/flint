"""Opaque-box Mojo 1.2 helpers for /home/user/flint/tests/e2e_creative_3d/."""

from std.collections import List
from std.ffi import external_call
from std.math import abs, isfinite
from std.time import monotonic
from flint.assets.image import NativeImage, decode_png
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import (
    env_now,
    make_dirs,
    parent_directory,
    read_bytes as os_read_bytes,
    write_bytes as os_write_bytes,
)
from flint.render.image_diff import compare_pixels, compare_with_png


comptime CREATIVE_PNG_MAX_SIZE: Int = 16384
comptime CREATIVE_GOLDEN_TOLERANCE: Int = 4
comptime CREATIVE_GOLDEN_SPREAD_PER_MILLION: Int = 1000
comptime CREATIVE_GOLDEN_FLIP_LIMIT: Float64 = 0.02


def _ensure_parent_dir(path: String):
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)


def _is_safe_tag(tag: String) -> Bool:
    var b = tag.as_bytes()
    if len(b) == 0:
        return False
    for i in range(len(b)):
        var c = b[i]
        var ok = (
            (c >= 48 and c <= 57)     # 0-9
            or (c >= 65 and c <= 90)  # A-Z
            or (c >= 97 and c <= 122) # a-z
            or c == 95                # _
            or c == 45                # -
        )
        if not ok:
            return False
    return True


def _is_safe_tmp_path(path: String) -> Bool:
    var b = path.as_bytes()
    if len(b) == 0:
        return False
    for i in range(len(b)):
        var c = b[i]
        var ok = (
            (c >= 48 and c <= 57)     # 0-9
            or (c >= 65 and c <= 90)  # A-Z
            or (c >= 97 and c <= 122) # a-z
            or c == 95                # _
            or c == 45                # -
            or c == 46                # .
            or c == 47                # /
        )
        if not ok:
            return False
        if i + 1 < len(b) and c == 46 and b[i + 1] == 46:
            return False
    return True


def _resolve_tmp_base() -> String:
    var base = env_now("FLINT_CREATIVE_E2E_TMP")
    if base.byte_length() == 0:
        base = env_now("FLINT_STUDIO_E2E_TMP")
    while base.byte_length() > 1 and base.as_bytes()[base.byte_length() - 1] == 47:
        var trimmed = String(base[byte=0 : base.byte_length() - 1])
        base = trimmed^
    if base.byte_length() > 0 and _is_safe_tmp_path(base):
        return base
    return "/tmp"


def make_tmp_dir(tag: String) raises -> String:
    if not _is_safe_tag(tag):
        raise Error("Unsafe temp directory tag: " + tag)
    var pid = Int(external_call["getpid", Int32]())
    var base = _resolve_tmp_base()
    var path = base + "/flint_e2e_creative_3d_" + String(pid) + "_" + tag
    if not _is_safe_tmp_path(path):
        raise Error("Unsafe temp directory path: " + path)
    var rm_cmd = "rm -rf '" + path + "'"
    _ = external_call["system", Int32](rm_cmd.as_c_string_span())
    if not make_dirs(path):
        raise Error("Failed to create temp directory: " + path)
    return path


def rm_rf_tmp(path: String):
    if (
        env_now("FLINT_CREATIVE_E2E_KEEP_TMP") == "1"
        or env_now("FLINT_STUDIO_E2E_KEEP_TMP") == "1"
    ):
        return
    if not _is_safe_tmp_path(path):
        return
    var base = _resolve_tmp_base()
    var allowed_default = path.startswith("/tmp/flint_e2e_creative_3d_")
    var allowed_env = path.startswith(base + "/flint_e2e_creative_3d_")
    if not allowed_default and not allowed_env:
        return
    var cmd = "rm -rf '" + path + "'"
    _ = external_call["system", Int32](cmd.as_c_string_span())


def write_bytes(path: String, data: List[UInt8]) -> Bool:
    _ensure_parent_dir(path)
    var buf = data.copy()
    return os_write_bytes(path, buf)


def write_text(path: String, text: String) -> Bool:
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_bytes(path, buf)


def read_bytes(path: String) -> List[UInt8]:
    return os_read_bytes(path)


def read_text(path: String) -> String:
    var raw = os_read_bytes(path)
    if len(raw) == 0:
        return String()
    return String(unsafe_from_utf8=raw)


struct CreativeSuiteRunner(Movable):
    var suite_name: String
    var passed: Int
    var failed: Int
    var total: Int
    var start_time_ns: Int

    def __init__(out self, suite_name: String = "e2e_creative_3d"):
        self.suite_name = suite_name
        self.passed = 0
        self.failed = 0
        self.total = 0
        self.start_time_ns = Int(monotonic())

    def pass_case(mut self, name: String):
        self.passed += 1
        self.total += 1
        print("[CASE_PASS] " + name)

    def fail_case(mut self, name: String, reason: String = "assertion failed"):
        self.failed += 1
        self.total += 1
        if reason.byte_length() > 0:
            print("[CASE_FAIL] " + name + ": " + reason)
        else:
            print("[CASE_FAIL] " + name)

    def check(
        mut self, name: String, cond: Bool, reason: String = "assertion failed"
    ) -> Bool:
        if cond:
            self.pass_case(name)
        else:
            self.fail_case(name, reason)
        return cond

    def elapsed_ms(self) -> Float64:
        return Float64(Int(monotonic()) - self.start_time_ns) / 1_000_000.0

    def finish(self) raises:
        print(
            "[SUMMARY] "
            + String(self.passed)
            + "/"
            + String(self.total)
            + " passed ("
            + String(self.failed)
            + " failed)"
        )
        if self.failed > 0 or self.total == 0:
            raise Error(self.suite_name + " failed")


def _fmt_msg(default_msg: String, msg: String) -> String:
    if msg.byte_length() > 0:
        return msg + " (" + default_msg + ")"
    return default_msg


def assert_true(cond: Bool, msg: String = "") raises:
    if not cond:
        raise Error(_fmt_msg("expected True, got False", msg))


def assert_false(cond: Bool, msg: String = "") raises:
    if cond:
        raise Error(_fmt_msg("expected False, got True", msg))


def assert_equal[T: Equatable](actual: T, expected: T, msg: String = "") raises:
    if actual != expected:
        raise Error(_fmt_msg("values are not equal", msg))


def assert_approx(
    actual: Float32,
    expected: Float32,
    eps: Float32 = 0.001,
    msg: String = "",
) raises:
    if (
        not isfinite(actual)
        or not isfinite(expected)
        or not isfinite(eps)
        or eps < 0.0
    ):
        raise Error(
            _fmt_msg(
                "non-finite value or negative eps in assert_approx (actual="
                + String(actual)
                + ", expected="
                + String(expected)
                + ", eps="
                + String(eps)
                + ")",
                msg,
            )
        )
    var diff = abs(actual - expected)
    if not (diff <= eps):
        raise Error(
            _fmt_msg(
                "actual="
                + String(actual)
                + " != expected="
                + String(expected)
                + " within eps="
                + String(eps),
                msg,
            )
        )


def assert_vec3_approx(
    actual: Vec3,
    expected: Vec3,
    eps: Float32 = 0.001,
    msg: String = "",
) raises:
    if (
        not isfinite(actual.x)
        or not isfinite(actual.y)
        or not isfinite(actual.z)
        or not isfinite(expected.x)
        or not isfinite(expected.y)
        or not isfinite(expected.z)
        or not isfinite(eps)
        or eps < 0.0
    ):
        raise Error(
            _fmt_msg(
                "non-finite Vec3 component or negative eps in assert_vec3_approx",
                msg,
            )
        )
    var dx = abs(actual.x - expected.x)
    var dy = abs(actual.y - expected.y)
    var dz = abs(actual.z - expected.z)
    if not (dx <= eps and dy <= eps and dz <= eps):
        raise Error(
            _fmt_msg(
                "Vec3 mismatch (dx="
                + String(dx)
                + ", dy="
                + String(dy)
                + ", dz="
                + String(dz)
                + ", eps="
                + String(eps)
                + ")",
                msg,
            )
        )


def assert_mesh_valid(
    mesh: NativeMesh,
    min_vertices: Int = 3,
    min_triangles: Int = 1,
    require_uvs: Bool = True,
    require_normals: Bool = True,
    msg: String = "",
) raises:
    var n_pos = len(mesh.positions)
    if n_pos == 0 or n_pos % 3 != 0:
        raise Error(
            _fmt_msg(
                "invalid mesh positions length: " + String(n_pos),
                msg,
            )
        )
    var vc = mesh.vertex_count()
    if vc < min_vertices:
        raise Error(
            _fmt_msg(
                "vertex_count " + String(vc) + " < min_vertices " + String(min_vertices),
                msg,
            )
        )
    if require_normals and len(mesh.normals) != vc * 3:
        raise Error(
            _fmt_msg(
                "normals length "
                + String(len(mesh.normals))
                + " != expected "
                + String(vc * 3),
                msg,
            )
        )
    if require_uvs and len(mesh.texcoords) != vc * 2:
        raise Error(
            _fmt_msg(
                "texcoords length "
                + String(len(mesh.texcoords))
                + " != expected "
                + String(vc * 2),
                msg,
            )
        )
    var n_idx = len(mesh.indices)
    if n_idx < min_triangles * 3 or n_idx % 3 != 0:
        raise Error(
            _fmt_msg(
                "indices length "
                + String(n_idx)
                + " invalid for min_triangles="
                + String(min_triangles),
                msg,
            )
        )
    for i in range(n_idx):
        var idx = mesh.indices[i]
        if idx < 0 or idx >= vc:
            raise Error(
                _fmt_msg(
                    "index["
                    + String(i)
                    + "]="
                    + String(idx)
                    + " out of range [0, "
                    + String(vc)
                    + ")",
                    msg,
                )
            )
    for i in range(n_pos):
        if not isfinite(mesh.positions[i]):
            raise Error(
                _fmt_msg("non-finite position float at " + String(i), msg)
            )
    for i in range(len(mesh.normals)):
        if not isfinite(mesh.normals[i]):
            raise Error(
                _fmt_msg("non-finite normal float at " + String(i), msg)
            )
    for i in range(len(mesh.texcoords)):
        if not isfinite(mesh.texcoords[i]):
            raise Error(
                _fmt_msg("non-finite texcoord float at " + String(i), msg)
            )
    if (
        not isfinite(mesh.bounds_center.x)
        or not isfinite(mesh.bounds_center.y)
        or not isfinite(mesh.bounds_center.z)
        or not isfinite(mesh.bounds_radius)
        or mesh.bounds_radius < 0.0
    ):
        raise Error(_fmt_msg("invalid mesh bounds (non-finite or negative radius)", msg))
    if mesh.bounds_verts > 0 and (
        mesh.bounds_verts != n_pos or mesh.bounds_radius <= 0.0
    ):
        raise Error(
            _fmt_msg(
                "stale or zero-radius mesh bounds when bounds_verts="
                + String(mesh.bounds_verts),
                msg,
            )
        )


def assert_png_valid_and_non_blank(
    path: String,
    min_width: Int = 64,
    min_height: Int = 64,
    min_distinct_colors: Int = 4,
    msg: String = "",
) raises -> NativeImage:
    var raw = os_read_bytes(path)
    if len(raw) == 0:
        raise Error(_fmt_msg("PNG file missing or empty: " + path, msg))
    var img = decode_png(raw, maximum_size=CREATIVE_PNG_MAX_SIZE)
    if not img.valid:
        raise Error(_fmt_msg("invalid PNG: " + path, msg))
    if img.width < min_width or img.height < min_height:
        raise Error(
            _fmt_msg(
                "PNG dimensions "
                + String(img.width)
                + "x"
                + String(img.height)
                + " < min "
                + String(min_width)
                + "x"
                + String(min_height)
                + " in "
                + path,
                msg,
            )
        )
    var expected_px = img.width * img.height
    if len(img.pixels) != expected_px or expected_px == 0:
        raise Error(
            _fmt_msg(
                "PNG pixel buffer size mismatch in " + path,
                msg,
            )
        )

    var target_colors = max(1, min_distinct_colors)
    var distinct = List[UInt32](capacity=target_colors)
    var has_non_zero = False
    for i in range(len(img.pixels)):
        var rgb = img.pixels[i] & UInt32(0x00FFFFFF)
        if rgb != 0:
            has_non_zero = True
        var seen = False
        for j in range(len(distinct)):
            if distinct[j] == rgb:
                seen = True
                break
        if not seen:
            distinct.append(rgb)
            if len(distinct) >= target_colors and has_non_zero:
                break

    if not has_non_zero:
        raise Error(
            _fmt_msg("PNG is completely black/blank: " + path, msg)
        )
    if len(distinct) < target_colors:
        raise Error(
            _fmt_msg(
                "PNG has only "
                + String(len(distinct))
                + " distinct RGB color(s) < min "
                + String(target_colors)
                + " in "
                + path,
                msg,
            )
        )
    return img^


def assert_pngs_differ(
    path_a: String,
    path_b: String,
    min_diff_frac: Float64 = 0.001,
    tolerance: Int = 0,
    msg: String = "",
) raises:
    var raw_a = os_read_bytes(path_a)
    if len(raw_a) == 0:
        raise Error(_fmt_msg("PNG file missing or empty: " + path_a, msg))
    var raw_b = os_read_bytes(path_b)
    if len(raw_b) == 0:
        raise Error(_fmt_msg("PNG file missing or empty: " + path_b, msg))

    var img_a = decode_png(raw_a, maximum_size=CREATIVE_PNG_MAX_SIZE)
    if not img_a.valid:
        raise Error(_fmt_msg("invalid PNG: " + path_a, msg))
    var img_b = decode_png(raw_b, maximum_size=CREATIVE_PNG_MAX_SIZE)
    if not img_b.valid:
        raise Error(_fmt_msg("invalid PNG: " + path_b, msg))

    if img_a.width != img_b.width or img_a.height != img_b.height:
        raise Error(
            _fmt_msg(
                "PNG dimension mismatch: "
                + String(img_a.width)
                + "x"
                + String(img_a.height)
                + " vs "
                + String(img_b.width)
                + "x"
                + String(img_b.height),
                msg,
            )
        )

    var diff = compare_pixels(
        img_a.pixels, img_b.pixels, img_a.width, img_a.height, tolerance
    )
    var total_px = max(1, img_a.width * img_a.height)
    var diff_count = diff.over_tolerance if tolerance > 0 else diff.differing
    var frac = Float64(diff_count) / Float64(total_px)
    if frac < min_diff_frac:
        raise Error(
            _fmt_msg(
                "PNG diff fraction "
                + String(frac)
                + " < min_diff_frac "
                + String(min_diff_frac)
                + " ("
                + path_a
                + " vs "
                + path_b
                + ")",
                msg,
            )
        )


def verify_creative_golden(
    actual_pixels: List[UInt32],
    width: Int,
    height: Int,
    reference_png_path: String,
    tolerance: Int = CREATIVE_GOLDEN_TOLERANCE,
    spread_per_million: Int = CREATIVE_GOLDEN_SPREAD_PER_MILLION,
    flip_limit: Float64 = CREATIVE_GOLDEN_FLIP_LIMIT,
) -> Tuple[Bool, String]:
    var diff = compare_with_png(
        actual_pixels, width, height, reference_png_path, tolerance
    )
    return (diff.passes(spread_per_million, flip_limit), diff.summary())
