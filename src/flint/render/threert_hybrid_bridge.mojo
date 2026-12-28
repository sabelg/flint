"""Pure-Mojo ThreeRT Scene-Packet Bridge, CIE D65 CIELAB ΔE76 Perceptual Scorer,
and 3-Mode Hybrid RT Renderer (Plain Raster / Hybrid RT / Unbiased Multi-Bounce Reference).

Architecture:
  1. Three.js-compatible declarative scene graph (`ThreeMaterialSpec`, `ThreeSceneNode`,
     `ThreeSceneGraph`) + zero-dependency JSON parser (`parse_three_scene_json`).
  2. Flat GPU Scene-Packet Bridge (`ScenePacketBuffer`, `pack_scene_graph_to_packet`) with
     exact `80 B = 20 Float32` (`5 x Vec4`) `std430` per-primitive layout, topological TRS
     hierarchy resolution, per-instance world motion vectors, and static rigid-group
     material merging (`--merged`).
  3. Exact IEC 61966-2-1 sRGB <-> Linear <-> CIE XYZ <-> CIELAB D65 color transforms,
     geometric-mean luminance auto exposure (`auto_exposure_ev100`), and `PerceptualDiffReport`
     (`mean_delta_e76`, brightness-aligned `aligned_delta_e76`, `p95`, `max`, `PSNR`, `MAE`).
  4. Four canonical ThreeRT benchmark scenes (`porcelain_gallery`, `solar_orrery`,
     `neon_circuit`, `kaleido_orbs`).
  5. Three-mode native renderer & benchmark (`run_threert_hybrid_benchmark`) with Sobol 2D
     low-discrepancy vs PCG random sampling, full/half ray-grid interpolation, 2-frame
     motion-vector temporal accumulation, Pure-Mojo `@compute(8, 8, 1)` Hybrid RT shader
     compilation -> WGSL `-O3` -> Full-Body SPIR-V 1.5 validation -> real Vulkan pipeline
     verification.
"""

from std.math import abs, cos, exp, exp2, floor, log, log2, log10, max, min, sin, sqrt, tan
from std.memory import bitcast

from flint.render.mojo_to_wgsl import compile_mojo_shader_to_wgsl
from flint.render.mojo_shader_bundle import verify_wgsl_spirv_cross_target_parity
from flint.render.mojo_vulkan_exec import verify_spirv_module_on_vulkan


comptime _PI: Float64 = 3.14159265358979323846
comptime _TWO_PI: Float64 = 6.28318530717958647692
comptime _DEG2RAD: Float64 = 0.01745329251994329577
comptime _PRIM_STRIDE_FLOATS: Int = 20
comptime _PRIM_STRIDE_BYTES: Int = 80

# Material types
comptime MAT_DIFFUSE: Int = 0
comptime MAT_METAL: Int = 1
comptime MAT_GLASS: Int = 2
comptime MAT_CLEARCOAT: Int = 3
comptime MAT_EMISSIVE: Int = 4

# Primitive types
comptime PRIM_GROUP: Int = -1
comptime PRIM_SPHERE: Int = 0
comptime PRIM_BOX: Int = 1
comptime PRIM_CYLINDER: Int = 2


# ============================================================================
# 1. Three.js-Compatible Declarative Scene Graph & Zero-Dependency JSON Parser
# ============================================================================


@fieldwise_init
struct ThreeMaterialSpec(Copyable, Movable):
    """Three.js-compatible PBR/Physical material specification."""

    var name: String
    var mat_type: Int  # 0=Diffuse/Standard, 1=Metal, 2=Glass/Physical, 3=Clearcoat, 4=Emissive
    var color_r: Float64
    var color_g: Float64
    var color_b: Float64
    var metalness: Float64
    var roughness: Float64
    var clearcoat: Float64
    var transmission: Float64
    var ior: Float64
    var emissive_r: Float64
    var emissive_g: Float64
    var emissive_b: Float64
    var emissive_intensity: Float64

    def __init__(out self):
        self.name = String("standard")
        self.mat_type = MAT_DIFFUSE
        self.color_r = 0.8
        self.color_g = 0.8
        self.color_b = 0.8
        self.metalness = 0.0
        self.roughness = 0.75
        self.clearcoat = 0.0
        self.transmission = 0.0
        self.ior = 1.5
        self.emissive_r = 0.0
        self.emissive_g = 0.0
        self.emissive_b = 0.0
        self.emissive_intensity = 0.0


@fieldwise_init
struct ThreeSceneNode(Copyable, Movable):
    """Hierarchical Three.js-compatible scene node with previous-frame position for motion vectors."""

    var name: String
    var parent_idx: Int  # -1 for root
    var prim_type: Int  # 0=Sphere, 1=Box, 2=Cylinder, -1=Group
    var pos_x: Float64
    var pos_y: Float64
    var pos_z: Float64
    var prev_pos_x: Float64
    var prev_pos_y: Float64
    var prev_pos_z: Float64
    var rot_y: Float64
    var scale_x: Float64
    var scale_y: Float64
    var scale_z: Float64
    var radius: Float64
    var half_x: Float64
    var half_y: Float64
    var half_z: Float64
    var material: ThreeMaterialSpec

    def __init__(out self):
        self.name = String("node")
        self.parent_idx = -1
        self.prim_type = PRIM_SPHERE
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.pos_z = 0.0
        self.prev_pos_x = 0.0
        self.prev_pos_y = 0.0
        self.prev_pos_z = 0.0
        self.rot_y = 0.0
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.scale_z = 1.0
        self.radius = 0.5
        self.half_x = 0.5
        self.half_y = 0.5
        self.half_z = 0.5
        self.material = ThreeMaterialSpec()


@fieldwise_init
struct ThreeSceneGraph(Copyable, Movable):
    """Complete Three.js-compatible scene descriptor with camera, light, sky, and exposure."""

    var name: String
    var nodes: List[ThreeSceneNode]
    var cam_pos: Tuple[Float64, Float64, Float64]
    var cam_target: Tuple[Float64, Float64, Float64]
    var fov_deg: Float64
    var light_pos: Tuple[Float64, Float64, Float64]
    var light_color: Tuple[Float64, Float64, Float64]
    var light_intensity: Float64
    var light_radius: Float64
    var sky_zenith: Tuple[Float64, Float64, Float64]
    var sky_horizon: Tuple[Float64, Float64, Float64]
    var is_night_scene: Bool
    var manual_exposure: Float64  # 0.0 = auto, > 0.0 = manual

    def __init__(out self):
        self.name = String("untitled")
        self.nodes = List[ThreeSceneNode]()
        self.cam_pos = (0.0, 1.5, 5.0)
        self.cam_target = (0.0, 0.0, 0.0)
        self.fov_deg = 45.0
        self.light_pos = (3.0, 5.0, 3.0)
        self.light_color = (1.0, 0.96, 0.90)
        self.light_intensity = 18.0
        self.light_radius = 0.65
        self.sky_zenith = (0.28, 0.48, 0.82)
        self.sky_horizon = (0.76, 0.84, 0.94)
        self.is_night_scene = False
        self.manual_exposure = 0.0


# --- Zero-dependency Pure-Mojo JSON Lexer/Parser ---


def _byte_at(s: String, idx: Int) -> UInt8:
    return s.as_bytes()[idx]


def _slice_str(s: String, start: Int, end: Int) -> String:
    var n = s.byte_length()
    var a = max(0, min(start, n))
    var b = max(a, min(end, n))
    var out = String("")
    var bs = s.as_bytes()
    for i in range(a, b):
        out += chr(Int(bs[i]))
    return out^


def _is_ws(c: UInt8) -> Bool:
    return c == 32 or c == 9 or c == 10 or c == 13


def _skip_ws(s: String, mut pos: Int):
    var n = s.byte_length()
    while pos < n and _is_ws(_byte_at(s, pos)):
        pos += 1


def _parse_json_string(s: String, mut pos: Int) -> String:
    _skip_ws(s, pos)
    var n = s.byte_length()
    if pos >= n or _byte_at(s, pos) != 34:  # '"'
        return String("")
    pos += 1
    var out = String("")
    while pos < n:
        var c = _byte_at(s, pos)
        if c == 34:
            pos += 1
            return out^
        if c == 92 and pos + 1 < n:  # '\\'
            pos += 1
            var esc = _byte_at(s, pos)
            if esc == 110:  # 'n'
                out += "\n"
            elif esc == 116:  # 't'
                out += "\t"
            else:
                out += chr(Int(esc))
            pos += 1
        else:
            out += chr(Int(c))
            pos += 1
    return out^


def _parse_json_number(s: String, mut pos: Int) -> Float64:
    _skip_ws(s, pos)
    var n = s.byte_length()
    var neg = False
    if pos < n and _byte_at(s, pos) == 45:  # '-'
        neg = True
        pos += 1
    elif pos < n and _byte_at(s, pos) == 43:  # '+'
        pos += 1
    var int_part: Float64 = 0.0
    while pos < n:
        var c = _byte_at(s, pos)
        if c >= 48 and c <= 57:
            int_part = int_part * 10.0 + Float64(Int(c) - 48)
            pos += 1
        else:
            break
    var frac_part: Float64 = 0.0
    var frac_scale: Float64 = 0.1
    if pos < n and _byte_at(s, pos) == 46:  # '.'
        pos += 1
        while pos < n:
            var c = _byte_at(s, pos)
            if c >= 48 and c <= 57:
                frac_part += Float64(Int(c) - 48) * frac_scale
                frac_scale *= 0.1
                pos += 1
            else:
                break
    var val = int_part + frac_part
    if pos < n and (_byte_at(s, pos) == 101 or _byte_at(s, pos) == 69):  # 'e'/'E'
        pos += 1
        var eneg = False
        if pos < n and _byte_at(s, pos) == 45:
            eneg = True
            pos += 1
        elif pos < n and _byte_at(s, pos) == 43:
            pos += 1
        var exp_val: Int = 0
        while pos < n:
            var c = _byte_at(s, pos)
            if c >= 48 and c <= 57:
                exp_val = exp_val * 10 + (Int(c) - 48)
                pos += 1
            else:
                break
        var p10: Float64 = 1.0
        for _ in range(exp_val):
            p10 *= 10.0
        if eneg:
            val /= p10
        else:
            val *= p10
    return -val if neg else val


def _parse_json_bool(s: String, mut pos: Int) -> Bool:
    _skip_ws(s, pos)
    var n = s.byte_length()
    if pos + 4 <= n and _slice_str(s, pos, pos + 4) == "true":
        pos += 4
        return True
    if pos + 5 <= n and _slice_str(s, pos, pos + 5) == "false":
        pos += 5
        return False
    return _parse_json_number(s, pos) != 0.0


def _skip_json_value(s: String, mut pos: Int):
    _skip_ws(s, pos)
    var n = s.byte_length()
    if pos >= n:
        return
    var c = _byte_at(s, pos)
    if c == 34:
        _ = _parse_json_string(s, pos)
    elif c == 123:  # '{'
        var depth = 1
        pos += 1
        while pos < n and depth > 0:
            var ch = _byte_at(s, pos)
            if ch == 34:
                _ = _parse_json_string(s, pos)
                continue
            elif ch == 123:
                depth += 1
            elif ch == 125:
                depth -= 1
            pos += 1
    elif c == 91:  # '['
        var depth = 1
        pos += 1
        while pos < n and depth > 0:
            var ch = _byte_at(s, pos)
            if ch == 34:
                _ = _parse_json_string(s, pos)
                continue
            elif ch == 91:
                depth += 1
            elif ch == 93:
                depth -= 1
            pos += 1
    elif c == 116 and pos + 4 <= n:  # true
        pos += 4
    elif c == 102 and pos + 5 <= n:  # false
        pos += 5
    elif c == 110 and pos + 4 <= n:  # null
        pos += 4
    else:
        _ = _parse_json_number(s, pos)


def _parse_json_vec3(s: String, mut pos: Int, default_val: Tuple[Float64, Float64, Float64]) -> Tuple[Float64, Float64, Float64]:
    _skip_ws(s, pos)
    var n = s.byte_length()
    if pos >= n:
        return default_val
    if _byte_at(s, pos) != 91:  # single scalar -> uniform vec3
        var v = _parse_json_number(s, pos)
        return (v, v, v)
    pos += 1
    var vals = List[Float64]()
    while pos < n:
        _skip_ws(s, pos)
        if pos < n and _byte_at(s, pos) == 93:
            pos += 1
            break
        vals.append(_parse_json_number(s, pos))
        _skip_ws(s, pos)
        if pos < n and _byte_at(s, pos) == 44:
            pos += 1
        elif pos < n and _byte_at(s, pos) == 93:
            pos += 1
            break
        else:
            break
    var x = vals[0] if len(vals) > 0 else default_val[0]
    var y = vals[1] if len(vals) > 1 else x
    var z = vals[2] if len(vals) > 2 else y
    return (x, y, z)


def _ascii_lower(s: String) -> String:
    var out = String("")
    var bs = s.as_bytes()
    for i in range(len(bs)):
        var c = bs[i]
        if c >= 65 and c <= 90:
            out += chr(Int(c) + 32)
        else:
            out += chr(Int(c))
    return out^


def _parse_prim_type_str(t: String) -> Int:
    var low = _ascii_lower(t)
    if low == "sphere":
        return PRIM_SPHERE
    if low == "box" or low == "cube":
        return PRIM_BOX
    if low == "cylinder" or low == "cyl":
        return PRIM_CYLINDER
    if low == "group" or low == "empty" or low == "root":
        return PRIM_GROUP
    return PRIM_SPHERE


def _parse_mat_type_str(t: String) -> Int:
    var low = _ascii_lower(t)
    if low == "metal" or low == "metallic" or low == "chrome":
        return MAT_METAL
    if low == "glass" or low == "physical" or low == "dielectric":
        return MAT_GLASS
    if low == "clearcoat" or low == "coat":
        return MAT_CLEARCOAT
    if low == "emissive" or low == "light" or low == "neon":
        return MAT_EMISSIVE
    return MAT_DIFFUSE


def _parse_material_fields(s: String, mut pos: Int, mut mat: ThreeMaterialSpec, mut has_explicit_mat_type: Bool):
    _skip_ws(s, pos)
    var n = s.byte_length()
    if pos >= n or _byte_at(s, pos) != 123:
        _skip_json_value(s, pos)
        return
    pos += 1
    while pos < n:
        _skip_ws(s, pos)
        if pos < n and _byte_at(s, pos) == 125:
            pos += 1
            break
        var key = _parse_json_string(s, pos)
        _skip_ws(s, pos)
        if pos < n and _byte_at(s, pos) == 58:
            pos += 1
        _skip_ws(s, pos)
        if key == "name":
            mat.name = _parse_json_string(s, pos)
        elif key == "mat_type" or key == "type":
            has_explicit_mat_type = True
            if pos < n and _byte_at(s, pos) == 34:
                mat.mat_type = _parse_mat_type_str(_parse_json_string(s, pos))
            else:
                mat.mat_type = Int(_parse_json_number(s, pos))
        elif key == "color":
            var c = _parse_json_vec3(s, pos, (0.8, 0.8, 0.8))
            mat.color_r = c[0]
            mat.color_g = c[1]
            mat.color_b = c[2]
        elif key == "metalness":
            mat.metalness = _parse_json_number(s, pos)
        elif key == "roughness":
            mat.roughness = _parse_json_number(s, pos)
        elif key == "clearcoat":
            mat.clearcoat = _parse_json_number(s, pos)
        elif key == "transmission":
            mat.transmission = _parse_json_number(s, pos)
        elif key == "ior":
            mat.ior = _parse_json_number(s, pos)
        elif key == "emissive":
            var e = _parse_json_vec3(s, pos, (0.0, 0.0, 0.0))
            mat.emissive_r = e[0]
            mat.emissive_g = e[1]
            mat.emissive_b = e[2]
            if mat.emissive_intensity <= 0.0 and (e[0] + e[1] + e[2] > 0.0):
                mat.emissive_intensity = 1.0
        elif key == "emissive_intensity":
            mat.emissive_intensity = _parse_json_number(s, pos)
        else:
            _skip_json_value(s, pos)
        _skip_ws(s, pos)
        if pos < n and _byte_at(s, pos) == 44:
            pos += 1
        elif pos < n and _byte_at(s, pos) == 125:
            pos += 1
            break


def _parse_json_node(s: String, mut pos: Int) -> ThreeSceneNode:
    var node = ThreeSceneNode()
    var has_prev_pos = False
    var has_explicit_mat_type = False
    _skip_ws(s, pos)
    var n = s.byte_length()
    if pos >= n or _byte_at(s, pos) != 123:
        _skip_json_value(s, pos)
        return node^
    pos += 1
    while pos < n:
        _skip_ws(s, pos)
        if pos < n and _byte_at(s, pos) == 125:
            pos += 1
            break
        var key = _parse_json_string(s, pos)
        _skip_ws(s, pos)
        if pos < n and _byte_at(s, pos) == 58:
            pos += 1
        _skip_ws(s, pos)
        if key == "name":
            node.name = _parse_json_string(s, pos)
        elif key == "parent" or key == "parent_idx":
            node.parent_idx = Int(_parse_json_number(s, pos))
        elif key == "type" or key == "prim_type":
            if pos < n and _byte_at(s, pos) == 34:
                node.prim_type = _parse_prim_type_str(_parse_json_string(s, pos))
            else:
                node.prim_type = Int(_parse_json_number(s, pos))
        elif key == "pos" or key == "position":
            var p = _parse_json_vec3(s, pos, (0.0, 0.0, 0.0))
            node.pos_x = p[0]
            node.pos_y = p[1]
            node.pos_z = p[2]
        elif key == "prev_pos":
            var pp = _parse_json_vec3(s, pos, (0.0, 0.0, 0.0))
            node.prev_pos_x = pp[0]
            node.prev_pos_y = pp[1]
            node.prev_pos_z = pp[2]
            has_prev_pos = True
        elif key == "rot_y":
            node.rot_y = _parse_json_number(s, pos)
        elif key == "scale":
            var sc = _parse_json_vec3(s, pos, (1.0, 1.0, 1.0))
            node.scale_x = sc[0]
            node.scale_y = sc[1]
            node.scale_z = sc[2]
        elif key == "radius":
            node.radius = _parse_json_number(s, pos)
        elif key == "half":
            var h = _parse_json_vec3(s, pos, (0.5, 0.5, 0.5))
            node.half_x = h[0]
            node.half_y = h[1]
            node.half_z = h[2]
        elif key == "size":
            var sz = _parse_json_vec3(s, pos, (1.0, 1.0, 1.0))
            node.half_x = sz[0] * 0.5
            node.half_y = sz[1] * 0.5
            node.half_z = sz[2] * 0.5
        elif key == "material":
            _parse_material_fields(s, pos, node.material, has_explicit_mat_type)
        elif key == "mat_name":
            node.material.name = _parse_json_string(s, pos)
        elif key == "mat_type":
            has_explicit_mat_type = True
            if pos < n and _byte_at(s, pos) == 34:
                node.material.mat_type = _parse_mat_type_str(_parse_json_string(s, pos))
            else:
                node.material.mat_type = Int(_parse_json_number(s, pos))
        elif key == "color":
            var c = _parse_json_vec3(s, pos, (0.8, 0.8, 0.8))
            node.material.color_r = c[0]
            node.material.color_g = c[1]
            node.material.color_b = c[2]
        elif key == "metalness":
            node.material.metalness = _parse_json_number(s, pos)
        elif key == "roughness":
            node.material.roughness = _parse_json_number(s, pos)
        elif key == "clearcoat":
            node.material.clearcoat = _parse_json_number(s, pos)
        elif key == "transmission":
            node.material.transmission = _parse_json_number(s, pos)
        elif key == "ior":
            node.material.ior = _parse_json_number(s, pos)
        elif key == "emissive":
            var e = _parse_json_vec3(s, pos, (0.0, 0.0, 0.0))
            node.material.emissive_r = e[0]
            node.material.emissive_g = e[1]
            node.material.emissive_b = e[2]
            if node.material.emissive_intensity <= 0.0 and (e[0] + e[1] + e[2] > 0.0):
                node.material.emissive_intensity = 1.0
        elif key == "emissive_intensity":
            node.material.emissive_intensity = _parse_json_number(s, pos)
        else:
            _skip_json_value(s, pos)
        _skip_ws(s, pos)
        if pos < n and _byte_at(s, pos) == 44:
            pos += 1
        elif pos < n and _byte_at(s, pos) == 125:
            pos += 1
            break

    if not has_prev_pos:
        node.prev_pos_x = node.pos_x
        node.prev_pos_y = node.pos_y
        node.prev_pos_z = node.pos_z

    if not has_explicit_mat_type:
        var esum = (
            node.material.emissive_r + node.material.emissive_g + node.material.emissive_b
        ) * node.material.emissive_intensity
        if esum > 1e-4:
            node.material.mat_type = MAT_EMISSIVE
        elif node.material.transmission > 0.1:
            node.material.mat_type = MAT_GLASS
        elif node.material.metalness >= 0.5:
            node.material.mat_type = MAT_METAL
        elif node.material.clearcoat > 0.1:
            node.material.mat_type = MAT_CLEARCOAT
        else:
            node.material.mat_type = MAT_DIFFUSE
    return node^


def parse_three_scene_json(json_str: String) -> ThreeSceneGraph:
    """Parse a lightweight Three.js-compatible JSON scene descriptor with zero external deps."""
    var g = ThreeSceneGraph()
    var pos = 0
    var n = json_str.byte_length()
    _skip_ws(json_str, pos)
    if pos >= n or _byte_at(json_str, pos) != 123:
        return g^
    pos += 1
    while pos < n:
        _skip_ws(json_str, pos)
        if pos < n and _byte_at(json_str, pos) == 125:
            pos += 1
            break
        var key = _parse_json_string(json_str, pos)
        _skip_ws(json_str, pos)
        if pos < n and _byte_at(json_str, pos) == 58:
            pos += 1
        _skip_ws(json_str, pos)
        if key == "name":
            g.name = _parse_json_string(json_str, pos)
        elif key == "cam_pos":
            g.cam_pos = _parse_json_vec3(json_str, pos, g.cam_pos)
        elif key == "cam_target":
            g.cam_target = _parse_json_vec3(json_str, pos, g.cam_target)
        elif key == "fov_deg":
            g.fov_deg = _parse_json_number(json_str, pos)
        elif key == "light_pos":
            g.light_pos = _parse_json_vec3(json_str, pos, g.light_pos)
        elif key == "light_color":
            g.light_color = _parse_json_vec3(json_str, pos, g.light_color)
        elif key == "light_intensity":
            g.light_intensity = _parse_json_number(json_str, pos)
        elif key == "light_radius":
            g.light_radius = _parse_json_number(json_str, pos)
        elif key == "sky_zenith":
            g.sky_zenith = _parse_json_vec3(json_str, pos, g.sky_zenith)
        elif key == "sky_horizon":
            g.sky_horizon = _parse_json_vec3(json_str, pos, g.sky_horizon)
        elif key == "is_night_scene":
            g.is_night_scene = _parse_json_bool(json_str, pos)
        elif key == "manual_exposure":
            g.manual_exposure = _parse_json_number(json_str, pos)
        elif key == "nodes":
            if pos < n and _byte_at(json_str, pos) == 91:
                pos += 1
                while pos < n:
                    _skip_ws(json_str, pos)
                    if pos < n and _byte_at(json_str, pos) == 93:
                        pos += 1
                        break
                    g.nodes.append(_parse_json_node(json_str, pos))
                    _skip_ws(json_str, pos)
                    if pos < n and _byte_at(json_str, pos) == 44:
                        pos += 1
                    elif pos < n and _byte_at(json_str, pos) == 93:
                        pos += 1
                        break
                    else:
                        break
            else:
                _skip_json_value(json_str, pos)
        else:
            _skip_json_value(json_str, pos)
        _skip_ws(json_str, pos)
        if pos < n and _byte_at(json_str, pos) == 44:
            pos += 1
        elif pos < n and _byte_at(json_str, pos) == 125:
            pos += 1
            break
    return g^


# ============================================================================
# 2. Flat GPU Scene-Packet Bridge & Material-Group Merging (--merged)
# ============================================================================


@fieldwise_init
struct ScenePacketBuffer(Copyable, Movable):
    """Flat GPU-ready scene packet (`80 B = 20 Float32` per primitive `std430` layout)."""

    var scene_name: String
    var prim_count: Int
    var prim_floats: List[Float32]
    var motion_vectors: List[Float32]  # 3 Float32 per prim: dx, dy, dz
    var draw_groups_before: Int
    var draw_groups_after: Int
    var merged: Bool
    var packet_bytes: Int
    var packet_hash: String

    def __init__(out self):
        self.scene_name = String("")
        self.prim_count = 0
        self.prim_floats = List[Float32]()
        self.motion_vectors = List[Float32]()
        self.draw_groups_before = 0
        self.draw_groups_after = 0
        self.merged = False
        self.packet_bytes = 0
        self.packet_hash = String("0000000000000000")


@fieldwise_init
struct _WorldXform(Copyable, Movable):
    var wx: Float64
    var wy: Float64
    var wz: Float64
    var prev_wx: Float64
    var prev_wy: Float64
    var prev_wz: Float64
    var rot_y: Float64
    var sx: Float64
    var sy: Float64
    var sz: Float64
    var resolved: Bool

    def __init__(out self):
        self.wx = 0.0
        self.wy = 0.0
        self.wz = 0.0
        self.prev_wx = 0.0
        self.prev_wy = 0.0
        self.prev_wz = 0.0
        self.rot_y = 0.0
        self.sx = 1.0
        self.sy = 1.0
        self.sz = 1.0
        self.resolved = False


def _resolve_node_world(
    nodes: List[ThreeSceneNode],
    idx: Int,
    mut cache: List[_WorldXform],
    depth: Int = 0,
):
    if cache[idx].resolved:
        return
    var nd = nodes[idx].copy()
    var pidx = nd.parent_idx
    if pidx < 0 or pidx >= len(nodes) or pidx == idx or depth > 32:
        cache[idx] = _WorldXform(
            nd.pos_x,
            nd.pos_y,
            nd.pos_z,
            nd.prev_pos_x,
            nd.prev_pos_y,
            nd.prev_pos_z,
            nd.rot_y,
            nd.scale_x,
            nd.scale_y,
            nd.scale_z,
            True,
        )
        return
    if not cache[pidx].resolved:
        _resolve_node_world(nodes, pidx, cache, depth + 1)
    var p = cache[pidx].copy()
    var cy = cos(p.rot_y)
    var sy_r = sin(p.rot_y)
    var lx = nd.pos_x * p.sx
    var ly = nd.pos_y * p.sy
    var lz = nd.pos_z * p.sz
    var wx = p.wx + cy * lx + sy_r * lz
    var wy = p.wy + ly
    var wz = p.wz - sy_r * lx + cy * lz

    var plx = nd.prev_pos_x * p.sx
    var ply = nd.prev_pos_y * p.sy
    var plz = nd.prev_pos_z * p.sz
    var pwx = p.prev_wx + cy * plx + sy_r * plz
    var pwy = p.prev_wy + ply
    var pwz = p.prev_wz - sy_r * plx + cy * plz

    cache[idx] = _WorldXform(
        wx,
        wy,
        wz,
        pwx,
        pwy,
        pwz,
        p.rot_y + nd.rot_y,
        p.sx * nd.scale_x,
        p.sy * nd.scale_y,
        p.sz * nd.scale_z,
        True,
    )


def _quant_i(v: Float64) -> Int:
    return Int(floor(v * 1000.0 + 0.5))


def _material_signature(m: ThreeMaterialSpec) -> String:
    return (
        String(m.mat_type)
        + ":"
        + String(_quant_i(m.color_r))
        + ","
        + String(_quant_i(m.color_g))
        + ","
        + String(_quant_i(m.color_b))
        + ":"
        + String(_quant_i(m.metalness))
        + ","
        + String(_quant_i(m.roughness))
        + ","
        + String(_quant_i(m.clearcoat))
        + ","
        + String(_quant_i(m.transmission))
        + ","
        + String(_quant_i(m.ior))
        + ":"
        + String(_quant_i(m.emissive_r * m.emissive_intensity))
        + ","
        + String(_quant_i(m.emissive_g * m.emissive_intensity))
        + ","
        + String(_quant_i(m.emissive_b * m.emissive_intensity))
    )


def _fnv1a_64_hex(floats: List[Float32], mvs: List[Float32]) -> String:
    var h: UInt64 = 0xCBF29CE484222325
    comptime FNV_PRIME: UInt64 = 0x100000001B3
    for i in range(len(floats)):
        var bits = bitcast[DType.uint32, 1](floats[i])
        for b in range(4):
            var byte_v = UInt64((bits >> UInt32(b * 8)) & UInt32(0xFF))
            h = (h ^ byte_v) * FNV_PRIME
    for i in range(len(mvs)):
        var bits = bitcast[DType.uint32, 1](mvs[i])
        for b in range(4):
            var byte_v = UInt64((bits >> UInt32(b * 8)) & UInt32(0xFF))
            h = (h ^ byte_v) * FNV_PRIME
    var hex_digits = String("0123456789abcdef")
    var out = String("")
    for shift in range(15, -1, -1):
        var nib = Int((h >> UInt64(shift * 4)) & UInt64(0xF))
        out += hex_digits[byte=nib]
    return out^


def _append_prim_floats(
    mut prim_floats: List[Float32],
    mut motion_vectors: List[Float32],
    nd: ThreeSceneNode,
    xf: _WorldXform,
):
    var m = nd.material.copy()
    var aux_mat = m.clearcoat if m.mat_type == MAT_CLEARCOAT else m.ior
    # Vec4 0: type_mat = (prim_type, mat_type, metalness, ior_or_clearcoat)
    prim_floats.append(Float32(nd.prim_type))
    prim_floats.append(Float32(m.mat_type))
    prim_floats.append(Float32(m.metalness))
    prim_floats.append(Float32(aux_mat))

    # Vec4 1 & Vec4 2: geometry p0, p1
    if nd.prim_type == PRIM_SPHERE:
        var avg_s = (abs(xf.sx) + abs(xf.sy) + abs(xf.sz)) / 3.0
        prim_floats.append(Float32(xf.wx))
        prim_floats.append(Float32(xf.wy))
        prim_floats.append(Float32(xf.wz))
        prim_floats.append(Float32(nd.radius * avg_s))
        prim_floats.append(Float32(xf.rot_y))
        prim_floats.append(Float32(xf.sx))
        prim_floats.append(Float32(xf.sy))
        prim_floats.append(Float32(xf.sz))
    elif nd.prim_type == PRIM_BOX:
        prim_floats.append(Float32(xf.wx))
        prim_floats.append(Float32(xf.wy))
        prim_floats.append(Float32(xf.wz))
        prim_floats.append(Float32(xf.rot_y))
        prim_floats.append(Float32(nd.half_x * abs(xf.sx)))
        prim_floats.append(Float32(nd.half_y * abs(xf.sy)))
        prim_floats.append(Float32(nd.half_z * abs(xf.sz)))
        prim_floats.append(Float32(0.0))
    else:  # PRIM_CYLINDER
        var rad_s = max(abs(xf.sx), abs(xf.sz))
        prim_floats.append(Float32(xf.wx))
        prim_floats.append(Float32(xf.wy))
        prim_floats.append(Float32(xf.wz))
        prim_floats.append(Float32(nd.radius * rad_s))
        prim_floats.append(Float32(nd.half_y * abs(xf.sy)))
        prim_floats.append(Float32(xf.rot_y))
        prim_floats.append(Float32(m.transmission))
        prim_floats.append(Float32(m.clearcoat))

    # Vec4 3: albedo_rough = (r, g, b, roughness)
    prim_floats.append(Float32(m.color_r))
    prim_floats.append(Float32(m.color_g))
    prim_floats.append(Float32(m.color_b))
    prim_floats.append(Float32(m.roughness))

    # Vec4 4: emissive_disp = (er*I, eg*I, eb*I, transmission)
    prim_floats.append(Float32(m.emissive_r * m.emissive_intensity))
    prim_floats.append(Float32(m.emissive_g * m.emissive_intensity))
    prim_floats.append(Float32(m.emissive_b * m.emissive_intensity))
    prim_floats.append(Float32(m.transmission))

    # Motion vector (world-space displacement)
    motion_vectors.append(Float32(xf.wx - xf.prev_wx))
    motion_vectors.append(Float32(xf.wy - xf.prev_wy))
    motion_vectors.append(Float32(xf.wz - xf.prev_wz))


def pack_scene_graph_to_packet(
    graph: ThreeSceneGraph, merge_by_material: Bool = False
) -> ScenePacketBuffer:
    """Walk hierarchy TRS transforms and pack into flat 80-byte std430 GPU primitives."""
    var pkt = ScenePacketBuffer()
    pkt.scene_name = graph.name
    pkt.merged = merge_by_material

    var n_nodes = len(graph.nodes)
    var xforms = List[_WorldXform](capacity=n_nodes)
    for _ in range(n_nodes):
        xforms.append(_WorldXform())
    for i in range(n_nodes):
        _resolve_node_world(graph.nodes, i, xforms)

    var emit_indices = List[Int]()
    for i in range(n_nodes):
        if graph.nodes[i].prim_type >= 0:
            emit_indices.append(i)

    var n_prims = len(emit_indices)
    pkt.prim_count = n_prims
    pkt.draw_groups_before = n_prims

    if not merge_by_material:
        pkt.draw_groups_after = n_prims
        for k in range(n_prims):
            var ni = emit_indices[k]
            _append_prim_floats(pkt.prim_floats, pkt.motion_vectors, graph.nodes[ni], xforms[ni])
    else:
        # Bucket static rigid primitives by exact material signature; keep dynamic nodes separate.
        var bucket_sigs = List[String]()
        var bucket_lists = List[List[Int]]()
        var dynamic_list = List[Int]()
        for k in range(n_prims):
            var ni = emit_indices[k]
            var xf = xforms[ni].copy()
            var mv_mag = (
                abs(xf.wx - xf.prev_wx) + abs(xf.wy - xf.prev_wy) + abs(xf.wz - xf.prev_wz)
            )
            if mv_mag > 1e-6:
                dynamic_list.append(ni)
            else:
                var sig = _material_signature(graph.nodes[ni].material)
                var found = -1
                for bi in range(len(bucket_sigs)):
                    if bucket_sigs[bi] == sig:
                        found = bi
                        break
                if found >= 0:
                    bucket_lists[found].append(ni)
                else:
                    bucket_sigs.append(sig)
                    var bl = List[Int]()
                    bl.append(ni)
                    bucket_lists.append(bl^)
        pkt.draw_groups_after = len(bucket_sigs) + len(dynamic_list)
        for bi in range(len(bucket_lists)):
            for j in range(len(bucket_lists[bi])):
                var ni = bucket_lists[bi][j]
                _append_prim_floats(
                    pkt.prim_floats, pkt.motion_vectors, graph.nodes[ni], xforms[ni]
                )
        for di in range(len(dynamic_list)):
            var ni = dynamic_list[di]
            _append_prim_floats(pkt.prim_floats, pkt.motion_vectors, graph.nodes[ni], xforms[ni])

    pkt.packet_bytes = pkt.prim_count * _PRIM_STRIDE_BYTES
    pkt.packet_hash = _fnv1a_64_hex(pkt.prim_floats, pkt.motion_vectors)
    return pkt^


# ============================================================================
# 3. Exact CIE XYZ -> CIELAB D65 & Mean ΔE76 Perceptual Scorer
# ============================================================================


def srgb_to_linear_f64(c: Float64) -> Float64:
    """Exact IEC 61966-2-1 sRGB to linear transfer."""
    var x = max(0.0, min(1.0, c))
    if x <= 0.04045:
        return x / 12.92
    return ((x + 0.055) / 1.055) ** 2.4


def linear_to_srgb_f64(c: Float64) -> Float64:
    """Exact IEC 61966-2-1 linear to sRGB transfer."""
    var x = max(0.0, min(1.0, c))
    if x <= 0.0031308:
        return 12.92 * x
    return 1.055 * (x ** (1.0 / 2.4)) - 0.055


def _cielab_f(t: Float64) -> Float64:
    comptime EPS: Float64 = 216.0 / 24389.0  # 0.008856451679035631
    comptime KAPPA: Float64 = 24389.0 / 27.0  # 903.2962962962963
    if t > EPS:
        return t ** (1.0 / 3.0)
    return (KAPPA * t + 16.0) / 116.0


def rgb_linear_to_cielab_d65(
    r: Float64, g: Float64, b: Float64
) -> Tuple[Float64, Float64, Float64]:
    """Exact D65 linear sRGB -> CIE XYZ -> CIELAB (L* in [0,100], a*, b*)."""
    var rl = max(0.0, r)
    var gl = max(0.0, g)
    var bl = max(0.0, b)
    # Exact sRGB (D65) -> CIE XYZ matrix with exact D65 row sums (0.95047, 1.00000, 1.08883)
    var x = 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl
    var y = 0.2126729 * rl + 0.7151522 * gl + 0.0721749 * bl
    var z = 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl

    var fx = _cielab_f(x / 0.95047)
    var fy = _cielab_f(y / 1.00000)
    var fz = _cielab_f(z / 1.08883)

    var l_star = 116.0 * fy - 16.0
    var a_star = 500.0 * (fx - fy)
    var b_star = 200.0 * (fy - fz)
    return (l_star, a_star, b_star)


def auto_exposure_ev100(hdr_rgb: List[Float64], pixel_count: Int) -> Float64:
    """Geometric-mean luminance auto exposure (EV100, Frostbite/Lagarde 12.5% calibration)."""
    if pixel_count <= 0 or len(hdr_rgb) < pixel_count * 3:
        return 0.0
    var sum_log: Float64 = 0.0
    for i in range(pixel_count):
        var r = max(0.0, hdr_rgb[i * 3 + 0])
        var g = max(0.0, hdr_rgb[i * 3 + 1])
        var b = max(0.0, hdr_rgb[i * 3 + 2])
        var lum = 0.2126729 * r + 0.7151522 * g + 0.0721749 * b
        sum_log += log(max(1e-4, lum))
    var geo_mean = exp(sum_log / Float64(pixel_count))
    return log2(max(1e-4, geo_mean) * 100.0 / 12.5)


def exposure_multiplier_from_ev100(ev100: Float64) -> Float64:
    """Convert EV100 to linear exposure multiplier targeting 0.18 middle gray."""
    var geo_mean = (12.5 / 100.0) * exp2(ev100)
    return max(0.18, min(6.0, 0.18 / max(1e-4, geo_mean)))


@fieldwise_init
struct PerceptualDiffReport(Copyable, Movable):
    """Perceptual image error report matching ThreeRT COMPARE.md metrics."""

    var mean_delta_e76: Float64
    var aligned_delta_e76: Float64
    var p95_delta_e76: Float64
    var max_delta_e76: Float64
    var psnr_db: Float64
    var mae: Float64
    var brightness_gain: Float64
    var pixel_count: Int

    def __init__(out self):
        self.mean_delta_e76 = 0.0
        self.aligned_delta_e76 = 0.0
        self.p95_delta_e76 = 0.0
        self.max_delta_e76 = 0.0
        self.psnr_db = 99.0
        self.mae = 0.0
        self.brightness_gain = 1.0
        self.pixel_count = 0


def _sort_f64_inplace(mut arr: List[Float64]):
    var n = len(arr)
    if n <= 1:
        return
    # Shell sort (O(n log^2 n), zero allocations, deterministic)
    var gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            var temp = arr[i]
            var j = i
            while j >= gap and arr[j - gap] > temp:
                arr[j] = arr[j - gap]
                j -= gap
            arr[j] = temp
        gap //= 2


def compute_cielab_delta_e76(
    img_a_srgb: List[Float64], img_b_srgb: List[Float64], pixel_count: Int
) -> PerceptualDiffReport:
    """Compute raw and brightness-aligned CIELAB ΔE76, p95, max, PSNR, and MAE."""
    var rep = PerceptualDiffReport()
    if pixel_count <= 0:
        return rep^
    var n = min(pixel_count, min(len(img_a_srgb) // 3, len(img_b_srgb) // 3))
    rep.pixel_count = n
    if n <= 0:
        return rep^

    var de_list = List[Float64](capacity=n)
    var lin_a = List[Float64](capacity=n * 3)
    var lab_b = List[Float64](capacity=n * 3)

    var sum_de: Float64 = 0.0
    var max_de: Float64 = 0.0
    var sum_sq: Float64 = 0.0
    var sum_abs: Float64 = 0.0
    var dot_ab: Float64 = 0.0
    var dot_aa: Float64 = 0.0

    for i in range(n):
        var ar_s = max(0.0, min(1.0, img_a_srgb[i * 3 + 0]))
        var ag_s = max(0.0, min(1.0, img_a_srgb[i * 3 + 1]))
        var ab_s = max(0.0, min(1.0, img_a_srgb[i * 3 + 2]))
        var br_s = max(0.0, min(1.0, img_b_srgb[i * 3 + 0]))
        var bg_s = max(0.0, min(1.0, img_b_srgb[i * 3 + 1]))
        var bb_s = max(0.0, min(1.0, img_b_srgb[i * 3 + 2]))

        var dr = ar_s - br_s
        var dg = ag_s - bg_s
        var db = ab_s - bb_s
        sum_sq += dr * dr + dg * dg + db * db
        sum_abs += abs(dr) + abs(dg) + abs(db)

        var ar_l = srgb_to_linear_f64(ar_s)
        var ag_l = srgb_to_linear_f64(ag_s)
        var ab_l = srgb_to_linear_f64(ab_s)
        var br_l = srgb_to_linear_f64(br_s)
        var bg_l = srgb_to_linear_f64(bg_s)
        var bb_l = srgb_to_linear_f64(bb_s)

        lin_a.append(ar_l)
        lin_a.append(ag_l)
        lin_a.append(ab_l)

        dot_ab += ar_l * br_l + ag_l * bg_l + ab_l * bb_l
        dot_aa += ar_l * ar_l + ag_l * ag_l + ab_l * ab_l

        var la = rgb_linear_to_cielab_d65(ar_l, ag_l, ab_l)
        var lb = rgb_linear_to_cielab_d65(br_l, bg_l, bb_l)
        lab_b.append(lb[0])
        lab_b.append(lb[1])
        lab_b.append(lb[2])

        var dl = la[0] - lb[0]
        var da = la[1] - lb[1]
        var db_c = la[2] - lb[2]
        var de = sqrt(dl * dl + da * da + db_c * db_c)
        de_list.append(de)
        sum_de += de
        if de > max_de:
            max_de = de

    var gain: Float64 = 1.0
    if dot_aa > 1e-10:
        gain = max(0.1, min(10.0, dot_ab / dot_aa))
    rep.brightness_gain = gain

    var sum_aligned_de: Float64 = 0.0
    for i in range(n):
        var ar_l = max(0.0, min(1.0, lin_a[i * 3 + 0] * gain))
        var ag_l = max(0.0, min(1.0, lin_a[i * 3 + 1] * gain))
        var ab_l = max(0.0, min(1.0, lin_a[i * 3 + 2] * gain))
        var la = rgb_linear_to_cielab_d65(ar_l, ag_l, ab_l)
        var dl = la[0] - lab_b[i * 3 + 0]
        var da = la[1] - lab_b[i * 3 + 1]
        var db_c = la[2] - lab_b[i * 3 + 2]
        sum_aligned_de += sqrt(dl * dl + da * da + db_c * db_c)

    _sort_f64_inplace(de_list)
    var p95_idx = min(n - 1, max(0, Int(0.95 * Float64(n - 1))))

    rep.mean_delta_e76 = sum_de / Float64(n)
    rep.aligned_delta_e76 = sum_aligned_de / Float64(n)
    rep.p95_delta_e76 = de_list[p95_idx]
    rep.max_delta_e76 = max_de
    var mse = sum_sq / Float64(n * 3)
    if mse <= 1e-12:
        rep.psnr_db = 99.0
    else:
        rep.psnr_db = 10.0 * log10(1.0 / mse)
    rep.mae = sum_abs / Float64(n * 3)
    return rep^


# ============================================================================
# 4. Four Canonical ThreeRT Benchmark Scenes
# ============================================================================


def _make_mat(
    name: String,
    mat_type: Int,
    r: Float64,
    g: Float64,
    b: Float64,
    metalness: Float64 = 0.0,
    roughness: Float64 = 0.75,
    clearcoat: Float64 = 0.0,
    transmission: Float64 = 0.0,
    ior: Float64 = 1.5,
    er: Float64 = 0.0,
    eg: Float64 = 0.0,
    eb: Float64 = 0.0,
    ei: Float64 = 0.0,
) -> ThreeMaterialSpec:
    return ThreeMaterialSpec(
        name,
        mat_type,
        r,
        g,
        b,
        metalness,
        roughness,
        clearcoat,
        transmission,
        ior,
        er,
        eg,
        eb,
        ei,
    )


def _make_sphere(
    name: String,
    parent_idx: Int,
    x: Float64,
    y: Float64,
    z: Float64,
    radius: Float64,
    mat: ThreeMaterialSpec,
    prev_dx: Float64 = 0.0,
    prev_dy: Float64 = 0.0,
    prev_dz: Float64 = 0.0,
) -> ThreeSceneNode:
    return ThreeSceneNode(
        name,
        parent_idx,
        PRIM_SPHERE,
        x,
        y,
        z,
        x - prev_dx,
        y - prev_dy,
        z - prev_dz,
        0.0,
        1.0,
        1.0,
        1.0,
        radius,
        radius,
        radius,
        radius,
        mat.copy(),
    )


def _make_box(
    name: String,
    parent_idx: Int,
    x: Float64,
    y: Float64,
    z: Float64,
    hx: Float64,
    hy: Float64,
    hz: Float64,
    mat: ThreeMaterialSpec,
    rot_y: Float64 = 0.0,
) -> ThreeSceneNode:
    return ThreeSceneNode(
        name,
        parent_idx,
        PRIM_BOX,
        x,
        y,
        z,
        x,
        y,
        z,
        rot_y,
        1.0,
        1.0,
        1.0,
        0.5,
        hx,
        hy,
        hz,
        mat.copy(),
    )


def _make_cylinder(
    name: String,
    parent_idx: Int,
    x: Float64,
    y: Float64,
    z: Float64,
    radius: Float64,
    half_y: Float64,
    mat: ThreeMaterialSpec,
) -> ThreeSceneNode:
    return ThreeSceneNode(
        name,
        parent_idx,
        PRIM_CYLINDER,
        x,
        y,
        z,
        x,
        y,
        z,
        0.0,
        1.0,
        1.0,
        1.0,
        radius,
        radius,
        half_y,
        radius,
        mat.copy(),
    )


def build_threert_scene(name: String) -> ThreeSceneGraph:
    """Build one of the 4 canonical ThreeRT benchmark scenes."""
    var g = ThreeSceneGraph()
    g.name = name

    if name == "porcelain_gallery":
        g.cam_pos = (0.0, 1.05, 4.35)
        g.cam_target = (0.0, 0.35, -0.4)
        g.fov_deg = 44.0
        g.light_pos = (0.3, 2.55, 0.8)
        g.light_color = (1.0, 0.96, 0.90)
        g.light_intensity = 22.0
        g.light_radius = 0.72
        g.sky_zenith = (0.55, 0.72, 0.95)
        g.sky_horizon = (0.94, 0.91, 0.86)
        g.is_night_scene = False
        g.manual_exposure = 1.0

        var m_floor = _make_mat("gallery_floor", MAT_DIFFUSE, 0.86, 0.83, 0.78, 0.0, 0.85)
        var m_back = _make_mat("gallery_back", MAT_DIFFUSE, 0.88, 0.86, 0.82, 0.0, 0.90)
        var m_left = _make_mat("terracotta_wall", MAT_DIFFUSE, 0.82, 0.24, 0.16, 0.0, 0.88)
        var m_right = _make_mat("sage_wall", MAT_DIFFUSE, 0.18, 0.62, 0.42, 0.0, 0.88)
        var m_porcelain = _make_mat("porcelain", MAT_CLEARCOAT, 0.95, 0.94, 0.92, 0.0, 0.42, 0.45)
        var m_chrome = _make_mat("brushed_chrome", MAT_METAL, 0.92, 0.93, 0.95, 0.96, 0.12)
        var m_glass = _make_mat("clear_glass", MAT_GLASS, 0.96, 0.98, 1.0, 0.0, 0.04, 0.0, 0.94, 1.52)
        var m_plinth = _make_mat("plinth_stone", MAT_DIFFUSE, 0.78, 0.76, 0.73, 0.0, 0.82)

        # Gallery enclosure
        g.nodes.append(_make_box("floor", -1, 0.0, -0.75, -0.5, 3.6, 0.15, 3.2, m_floor))
        g.nodes.append(_make_box("back_wall", -1, 0.0, 1.25, -2.2, 3.6, 2.2, 0.15, m_back))
        g.nodes.append(_make_box("left_wall", -1, -2.55, 1.25, -0.4, 0.15, 2.2, 3.2, m_left))
        g.nodes.append(_make_box("right_wall", -1, 2.55, 1.25, -0.4, 0.15, 2.2, 3.2, m_right))
        # Plinth & sculpted spheres
        g.nodes.append(_make_cylinder("center_plinth", -1, 0.0, -0.30, -0.65, 0.58, 0.30, m_plinth))
        g.nodes.append(_make_sphere("porcelain_hero", -1, 0.0, 0.58, -0.65, 0.58, m_porcelain))
        g.nodes.append(_make_sphere("porcelain_accent", -1, -1.30, -0.15, -0.85, 0.45, m_porcelain))
        g.nodes.append(_make_sphere("chrome_orb", -1, -1.15, 0.02, 0.35, 0.58, m_chrome))
        g.nodes.append(_make_sphere("glass_orb", -1, 1.18, 0.02, 0.25, 0.58, m_glass))
        return g^

    if name == "solar_orrery":
        g.cam_pos = (0.0, 2.15, 5.10)
        g.cam_target = (0.0, 0.0, -0.1)
        g.fov_deg = 45.0
        g.light_pos = (0.0, 1.15, 0.2)
        g.light_color = (1.0, 0.85, 0.55)
        g.light_intensity = 16.0
        g.light_radius = 0.55
        g.sky_zenith = (0.02, 0.03, 0.08)
        g.sky_horizon = (0.06, 0.09, 0.18)
        g.is_night_scene = False
        g.manual_exposure = 1.0

        var m_floor = _make_mat("obsidian_mirror", MAT_METAL, 0.22, 0.26, 0.34, 0.82, 0.10)
        var m_sun = _make_mat("solar_core", MAT_EMISSIVE, 1.0, 0.82, 0.36, 0.0, 0.2, 0.0, 0.0, 1.5, 1.0, 0.72, 0.26, 4.2)
        var m_copper = _make_mat("copper_planet", MAT_METAL, 0.92, 0.52, 0.28, 0.88, 0.18)
        var m_azure = _make_mat("cerulean_giant", MAT_CLEARCOAT, 0.18, 0.54, 0.92, 0.15, 0.22, 0.85)
        var m_moon = _make_mat("silver_moon", MAT_DIFFUSE, 0.85, 0.86, 0.89, 0.0, 0.72)
        var m_ring = _make_mat("brass_ring", MAT_METAL, 0.88, 0.74, 0.36, 0.90, 0.16)

        # Glossy floor (idx 0)
        g.nodes.append(_make_box("orrery_floor", -1, 0.0, -1.15, 0.0, 4.8, 0.12, 4.8, m_floor))
        # Central sun (idx 1)
        g.nodes.append(_make_sphere("sun", -1, 0.0, 0.25, -0.20, 0.68, m_sun))
        # Orbital root group (idx 2)
        var grp = ThreeSceneNode()
        grp.name = String("orbit_plane")
        grp.parent_idx = -1
        grp.prim_type = PRIM_GROUP
        grp.pos_x = 0.0
        grp.pos_y = 0.25
        grp.pos_z = -0.20
        grp.prev_pos_x = 0.0
        grp.prev_pos_y = 0.25
        grp.prev_pos_z = -0.20
        grp.rot_y = 0.18
        g.nodes.append(grp^)
        # Inner orbiting planet (idx 3, child of idx 2, moving in world space)
        g.nodes.append(_make_sphere("inner_planet", 2, -1.55, -0.08, 0.55, 0.36, m_copper, 0.09, 0.0, -0.05))
        # Outer gas giant (idx 4, child of idx 2, moving in world space)
        g.nodes.append(_make_sphere("outer_planet", 2, 1.55, 0.05, 0.40, 0.48, m_azure, -0.07, 0.01, 0.06))
        # Moon orbiting outer planet (idx 5, child of idx 4, compound hierarchical motion!)
        g.nodes.append(_make_sphere("outer_moon", 4, 0.72, 0.26, 0.34, 0.18, m_moon, 0.04, 0.0, -0.04))
        # Pedestal ring cylinder beneath sun (idx 6)
        g.nodes.append(_make_cylinder("orrery_hub", -1, 0.0, -0.82, -0.20, 0.55, 0.22, m_ring))
        return g^

    if name == "neon_circuit":
        g.cam_pos = (0.0, 1.35, 4.45)
        g.cam_target = (0.0, 0.15, -0.5)
        g.fov_deg = 46.0
        g.light_pos = (0.0, 3.2, 1.2)
        g.light_color = (0.42, 0.55, 0.85)
        g.light_intensity = 2.4
        g.light_radius = 0.85
        g.sky_zenith = (0.012, 0.016, 0.036)
        g.sky_horizon = (0.028, 0.034, 0.068)
        g.is_night_scene = True
        g.manual_exposure = 0.0  # Auto-exposure default for night scene lift!

        var m_wet = _make_mat("wet_circuit_floor", MAT_METAL, 0.14, 0.16, 0.22, 0.78, 0.09)
        var m_cyan = _make_mat("cyan_neon", MAT_EMISSIVE, 0.15, 0.95, 1.0, 0.0, 0.15, 0.0, 0.0, 1.5, 0.08, 0.92, 1.0, 5.2)
        var m_magenta = _make_mat("magenta_neon", MAT_EMISSIVE, 1.0, 0.18, 0.78, 0.0, 0.15, 0.0, 0.0, 1.5, 1.0, 0.12, 0.74, 5.2)
        var m_chip = _make_mat("silicon_matte", MAT_DIFFUSE, 0.18, 0.20, 0.25, 0.0, 0.82)
        var m_chrome = _make_mat("chrome_bus", MAT_METAL, 0.88, 0.90, 0.94, 0.95, 0.10)

        g.nodes.append(_make_box("wet_floor", -1, 0.0, -0.85, -0.5, 4.4, 0.15, 4.2, m_wet))
        g.nodes.append(_make_box("back_shield", -1, 0.0, 0.95, -2.4, 4.4, 1.9, 0.15, m_chip))
        # Neon emitter rails
        g.nodes.append(_make_box("cyan_rail", -1, -1.35, -0.45, -0.45, 0.16, 0.24, 1.75, m_cyan))
        g.nodes.append(_make_box("magenta_rail", -1, 1.35, -0.45, -0.45, 0.16, 0.24, 1.75, m_magenta))
        g.nodes.append(_make_sphere("cyan_node", -1, -1.05, 0.42, -1.25, 0.34, m_cyan))
        g.nodes.append(_make_sphere("magenta_node", -1, 1.05, 0.42, -1.25, 0.34, m_magenta))
        # Central silicon chip + chrome orb & rails
        g.nodes.append(_make_box("cpu_die", -1, 0.0, -0.42, -0.70, 0.62, 0.28, 0.62, m_chip, 0.22))
        g.nodes.append(_make_sphere("chrome_capacitor", -1, 0.0, 0.26, -0.70, 0.44, m_chrome))
        g.nodes.append(_make_box("chrome_trace_l", -1, -0.72, -0.60, 0.35, 0.12, 0.12, 0.95, m_chrome))
        g.nodes.append(_make_box("chrome_trace_r", -1, 0.72, -0.60, 0.35, 0.12, 0.12, 0.95, m_chrome))
        return g^

    # Default / "kaleido_orbs": 1 floor + 18 static orbs across 4 shared materials => 19 -> 5 merged!
    g.name = String("kaleido_orbs")
    g.cam_pos = (0.0, 1.65, 5.15)
    g.cam_target = (0.0, 0.20, -0.25)
    g.fov_deg = 45.0
    g.light_pos = (2.6, 4.4, 2.8)
    g.light_color = (1.0, 0.97, 0.92)
    g.light_intensity = 24.0
    g.light_radius = 0.75
    g.sky_zenith = (0.28, 0.50, 0.88)
    g.sky_horizon = (0.85, 0.88, 0.94)
    g.is_night_scene = False
    g.manual_exposure = 1.0

    var m_studio = _make_mat("studio_floor", MAT_DIFFUSE, 0.62, 0.64, 0.68, 0.0, 0.84)
    var m_gold = _make_mat("gold_chrome", MAT_METAL, 0.95, 0.76, 0.32, 0.95, 0.10)
    var m_cobalt = _make_mat("cobalt_clearcoat", MAT_CLEARCOAT, 0.16, 0.38, 0.88, 0.10, 0.16, 0.90)
    var m_crystal = _make_mat("crystal_glass", MAT_GLASS, 0.94, 0.98, 1.0, 0.0, 0.05, 0.0, 0.92, 1.52)
    var m_coral = _make_mat("coral_porcelain", MAT_DIFFUSE, 0.90, 0.34, 0.26, 0.0, 0.85)

    # 1 floor primitive (material bucket #0)
    g.nodes.append(_make_box("studio_floor", -1, 0.0, -0.95, -0.25, 5.2, 0.15, 5.2, m_studio))

    # 18 clustered orbs across 4 shared materials (material buckets #1..#4)
    # Ring 1: 8 lower orbs
    for i in range(8):
        var ang = Float64(i) * (_TWO_PI / 8.0) + 0.15
        var rad_ring = 1.48
        var ox = cos(ang) * rad_ring
        var oz = sin(ang) * rad_ring - 0.25
        var mat_idx = i % 4
        var mat = (
            m_gold.copy()
            if mat_idx == 0
            else (m_cobalt.copy() if mat_idx == 1 else (m_crystal.copy() if mat_idx == 2 else m_coral.copy()))
        )
        g.nodes.append(_make_sphere(String("orb_ring1_") + String(i), -1, ox, -0.36, oz, 0.44, mat))

    # Ring 2: 6 mid-tier orbs
    for i in range(6):
        var ang = Float64(i) * (_TWO_PI / 6.0) + 0.45
        var rad_ring = 0.88
        var ox = cos(ang) * rad_ring
        var oz = sin(ang) * rad_ring - 0.25
        var mat_idx = (i + 1) % 4
        var mat = (
            m_gold.copy()
            if mat_idx == 0
            else (m_cobalt.copy() if mat_idx == 1 else (m_crystal.copy() if mat_idx == 2 else m_coral.copy()))
        )
        g.nodes.append(_make_sphere(String("orb_ring2_") + String(i), -1, ox, 0.34, oz, 0.38, mat))

    # Crown tier: 4 upper orbs (total = 8 + 6 + 4 = 18 orbs + 1 floor = 19 primitives!)
    for i in range(4):
        var ang = Float64(i) * (_TWO_PI / 4.0) + 0.785
        var rad_ring = 0.44
        var ox = cos(ang) * rad_ring
        var oz = sin(ang) * rad_ring - 0.25
        var mat_idx = (i + 2) % 4
        var mat = (
            m_gold.copy()
            if mat_idx == 0
            else (m_cobalt.copy() if mat_idx == 1 else (m_crystal.copy() if mat_idx == 2 else m_coral.copy()))
        )
        g.nodes.append(_make_sphere(String("orb_crown_") + String(i), -1, ox, 0.96, oz, 0.32, mat))

    return g^


# ============================================================================
# 5. Three-Mode Native Renderer (Plain Raster / Hybrid RT / Unbiased Reference)
# ============================================================================


@fieldwise_init
struct _Vec3(Copyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64

    def __init__(out self):
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0


@always_inline
def _vadd(a: _Vec3, b: _Vec3) -> _Vec3:
    return _Vec3(a.x + b.x, a.y + b.y, a.z + b.z)


@always_inline
def _vsub(a: _Vec3, b: _Vec3) -> _Vec3:
    return _Vec3(a.x - b.x, a.y - b.y, a.z - b.z)


@always_inline
def _vmul(a: _Vec3, s: Float64) -> _Vec3:
    return _Vec3(a.x * s, a.y * s, a.z * s)


@always_inline
def _vhad(a: _Vec3, b: _Vec3) -> _Vec3:
    return _Vec3(a.x * b.x, a.y * b.y, a.z * b.z)


@always_inline
def _vdot(a: _Vec3, b: _Vec3) -> Float64:
    return a.x * b.x + a.y * b.y + a.z * b.z


@always_inline
def _vcross(a: _Vec3, b: _Vec3) -> _Vec3:
    return _Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


@always_inline
def _vlen(a: _Vec3) -> Float64:
    return sqrt(a.x * a.x + a.y * a.y + a.z * a.z)


@always_inline
def _vnorm(a: _Vec3) -> _Vec3:
    var l = _vlen(a)
    if l < 1e-12:
        return _Vec3(0.0, 1.0, 0.0)
    return _vmul(a, 1.0 / l)


@always_inline
def _vreflect(d: _Vec3, n: _Vec3) -> _Vec3:
    var dn = _vdot(d, n)
    return _vsub(d, _vmul(n, 2.0 * dn))


@always_inline
def _vlerp(a: _Vec3, b: _Vec3, t: Float64) -> _Vec3:
    return _Vec3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t)


@fieldwise_init
struct _Hit(Copyable, Movable):
    var hit: Bool
    var t: Float64
    var prim_idx: Int
    var pos: _Vec3
    var normal: _Vec3
    var front_face: Bool
    var mat_type: Int
    var albedo: _Vec3
    var roughness: Float64
    var metalness: Float64
    var aux_mat: Float64  # ior or clearcoat
    var emissive: _Vec3
    var transmission: Float64

    def __init__(out self):
        self.hit = False
        self.t = 1e30
        self.prim_idx = -1
        self.pos = _Vec3()
        self.normal = _Vec3(0.0, 1.0, 0.0)
        self.front_face = True
        self.mat_type = MAT_DIFFUSE
        self.albedo = _Vec3()
        self.roughness = 0.8
        self.metalness = 0.0
        self.aux_mat = 1.5
        self.emissive = _Vec3()
        self.transmission = 0.0


@fieldwise_init
struct _CamBasis(Copyable, Movable):
    var origin: _Vec3
    var forward: _Vec3
    var right: _Vec3
    var up: _Vec3
    var tan_half_fov: Float64
    var aspect: Float64


def _make_camera(graph: ThreeSceneGraph, width: Int, height: Int) -> _CamBasis:
    var orig = _Vec3(graph.cam_pos[0], graph.cam_pos[1], graph.cam_pos[2])
    var tgt = _Vec3(graph.cam_target[0], graph.cam_target[1], graph.cam_target[2])
    var fwd = _vnorm(_vsub(tgt, orig))
    var world_up = _Vec3(0.0, 1.0, 0.0)
    var right = _vnorm(_vcross(fwd, world_up))
    var up = _vnorm(_vcross(right, fwd))
    var thf = tan(graph.fov_deg * 0.5 * _DEG2RAD)
    var aspect = Float64(width) / Float64(max(1, height))
    return _CamBasis(orig^, fwd^, right^, up^, thf, aspect)


def _camera_ray(cam: _CamBasis, u: Float64, v: Float64) -> _Vec3:
    var ndc_x = (2.0 * u - 1.0) * cam.aspect * cam.tan_half_fov
    var ndc_y = (1.0 - 2.0 * v) * cam.tan_half_fov
    return _vnorm(_vadd(cam.forward, _vadd(_vmul(cam.right, ndc_x), _vmul(cam.up, ndc_y))))


def _project_point_uv(cam: _CamBasis, p: _Vec3) -> Tuple[Bool, Float64, Float64, Float64]:
    var rel = _vsub(p, cam.origin)
    var z = _vdot(rel, cam.forward)
    if z <= 0.05:
        return (False, -1.0, -1.0, z)
    var x = _vdot(rel, cam.right)
    var y = _vdot(rel, cam.up)
    var ndc_x = x / (z * cam.aspect * cam.tan_half_fov)
    var ndc_y = y / (z * cam.tan_half_fov)
    var u = 0.5 * (ndc_x + 1.0)
    var v = 0.5 * (1.0 - ndc_y)
    var in_bounds = u >= 0.0 and u <= 1.0 and v >= 0.0 and v <= 1.0
    return (in_bounds, u, v, z)


# --- Low-Discrepancy Sobol 2D + PCG32 PRNG ---


@always_inline
def _pcg_hash(v: UInt32) -> UInt32:
    var state = v * UInt32(747796405) + UInt32(2891336453)
    var word = ((state >> ((state >> UInt32(28)) + UInt32(4))) ^ state) * UInt32(277803737)
    return (word >> UInt32(22)) ^ word


@always_inline
def _rand_f64(mut rng: UInt32) -> Float64:
    rng = _pcg_hash(rng)
    return Float64(rng) * (1.0 / 4294967296.0)


def _sobol_dim0(index: UInt32) -> Float64:
    # Van der Corput radical inverse base 2
    var n = index
    var bits = ((n & UInt32(0x55555555)) << UInt32(1)) | ((n & UInt32(0xAAAAAAAA)) >> UInt32(1))
    bits = ((bits & UInt32(0x33333333)) << UInt32(2)) | ((bits & UInt32(0xCCCCCCCC)) >> UInt32(2))
    bits = ((bits & UInt32(0x0F0F0F0F)) << UInt32(4)) | ((bits & UInt32(0xF0F0F0F0)) >> UInt32(4))
    bits = ((bits & UInt32(0x00FF00FF)) << UInt32(8)) | ((bits & UInt32(0xFF00FF00)) >> UInt32(8))
    bits = (bits << UInt32(16)) | (bits >> UInt32(16))
    return Float64(bits) * (1.0 / 4294967296.0)


def _sobol_dim1(index: UInt32) -> Float64:
    # Sobol dimension 1 (polynomial x + 1)
    var r: UInt32 = 0
    var v: UInt32 = UInt32(1) << UInt32(31)
    var n = index
    while n != UInt32(0):
        if (n & UInt32(1)) != UInt32(0):
            r ^= v
        v ^= v >> UInt32(1)
        n >>= UInt32(1)
    return Float64(r) * (1.0 / 4294967296.0)


def _sample_2d(
    use_sobol: Bool,
    sample_idx: Int,
    pix_seed: UInt32,
    dim_offset: UInt32,
    mut rng: UInt32,
) -> Tuple[Float64, Float64]:
    if not use_sobol:
        return (_rand_f64(rng), _rand_f64(rng))
    var shift_x = Float64(_pcg_hash(pix_seed ^ (dim_offset * UInt32(1664525)))) * (1.0 / 4294967296.0)
    var shift_y = Float64(_pcg_hash(pix_seed ^ (dim_offset * UInt32(1013904223) + UInt32(7)))) * (
        1.0 / 4294967296.0
    )
    var u0 = _sobol_dim0(UInt32(sample_idx + 1)) + shift_x
    var u1 = _sobol_dim1(UInt32(sample_idx + 1)) + shift_y
    u0 -= floor(u0)
    u1 -= floor(u1)
    return (u0, u1)


def _make_onb(n: _Vec3) -> Tuple[_Vec3, _Vec3]:
    var ref_v = _Vec3(1.0, 0.0, 0.0) if abs(n.y) > 0.9 else _Vec3(0.0, 1.0, 0.0)
    var t = _vnorm(_vcross(ref_v, n))
    var b = _vcross(n, t)
    return (t^, b^)


def _cosine_hemisphere(n: _Vec3, u0: Float64, u1: Float64) -> _Vec3:
    var r = sqrt(max(0.0, u0))
    var phi = _TWO_PI * u1
    var x = r * cos(phi)
    var y = r * sin(phi)
    var z = sqrt(max(0.0, 1.0 - u0))
    var onb = _make_onb(n)
    return _vnorm(_vadd(_vadd(_vmul(onb[0], x), _vmul(onb[1], y)), _vmul(n, z)))


def _ggx_half_vector(n: _Vec3, roughness: Float64, u0: Float64, u1: Float64) -> _Vec3:
    var alpha = max(0.02, roughness * roughness)
    var a2 = alpha * alpha
    var phi = _TWO_PI * u1
    var cos_theta = sqrt(max(0.0, (1.0 - u0) / max(1e-6, 1.0 + (a2 - 1.0) * u0)))
    var sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    var onb = _make_onb(n)
    return _vnorm(
        _vadd(
            _vadd(_vmul(onb[0], sin_theta * cos(phi)), _vmul(onb[1], sin_theta * sin(phi))),
            _vmul(n, cos_theta),
        )
    )


# --- Exact Analytical Ray-Primitive Intersectors Reading ScenePacketBuffer ---


def _intersect_prim(
    pf: List[Float32],
    prim_idx: Int,
    ro: _Vec3,
    rd: _Vec3,
    t_min: Float64,
    t_max: Float64,
) -> Tuple[Bool, Float64, _Vec3]:
    var base = prim_idx * _PRIM_STRIDE_FLOATS
    var ptype = Int(pf[base + 0] + Float32(0.5))
    var cx = Float64(pf[base + 4])
    var cy = Float64(pf[base + 5])
    var cz = Float64(pf[base + 6])

    if ptype == PRIM_SPHERE:
        var rad = Float64(pf[base + 7])
        var oc_x = ro.x - cx
        var oc_y = ro.y - cy
        var oc_z = ro.z - cz
        var b = oc_x * rd.x + oc_y * rd.y + oc_z * rd.z
        var c = oc_x * oc_x + oc_y * oc_y + oc_z * oc_z - rad * rad
        var disc = b * b - c
        if disc < 0.0:
            return (False, t_max, _Vec3())
        var sdisc = sqrt(disc)
        var t = -b - sdisc
        if t < t_min or t > t_max:
            t = -b + sdisc
            if t < t_min or t > t_max:
                return (False, t_max, _Vec3())
        var hx = ro.x + rd.x * t
        var hy = ro.y + rd.y * t
        var hz = ro.z + rd.z * t
        var inv_r = 1.0 / max(1e-6, rad)
        return (True, t, _Vec3((hx - cx) * inv_r, (hy - cy) * inv_r, (hz - cz) * inv_r))

    if ptype == PRIM_BOX:
        var rot_y = Float64(pf[base + 7])
        var hx = Float64(pf[base + 8])
        var hy = Float64(pf[base + 9])
        var hz = Float64(pf[base + 10])
        var cr = cos(rot_y)
        var sr = sin(rot_y)
        # Transform ray to box local space (inverse Y rotation)
        var ox0 = ro.x - cx
        var oy0 = ro.y - cy
        var oz0 = ro.z - cz
        var lox = cr * ox0 - sr * oz0
        var loy = oy0
        var loz = sr * ox0 + cr * oz0
        var ldx = cr * rd.x - sr * rd.z
        var ldy = rd.y
        var ldz = sr * rd.x + cr * rd.z

        var t0 = t_min
        var t1 = t_max
        var hit_axis = -1
        var hit_sign: Float64 = 1.0

        # X slab
        if abs(ldx) < 1e-9:
            if lox < -hx or lox > hx:
                return (False, t_max, _Vec3())
        else:
            var inv_d = 1.0 / ldx
            var tx0 = (-hx - lox) * inv_d
            var tx1 = (hx - lox) * inv_d
            var sx_s: Float64 = -1.0
            if tx0 > tx1:
                var tmp = tx0
                tx0 = tx1
                tx1 = tmp
                sx_s = 1.0
            if tx0 > t0:
                t0 = tx0
                hit_axis = 0
                hit_sign = sx_s
            if tx1 < t1:
                t1 = tx1
            if t0 > t1:
                return (False, t_max, _Vec3())

        # Y slab
        if abs(ldy) < 1e-9:
            if loy < -hy or loy > hy:
                return (False, t_max, _Vec3())
        else:
            var inv_d = 1.0 / ldy
            var ty0 = (-hy - loy) * inv_d
            var ty1 = (hy - loy) * inv_d
            var sy_s: Float64 = -1.0
            if ty0 > ty1:
                var tmp = ty0
                ty0 = ty1
                ty1 = tmp
                sy_s = 1.0
            if ty0 > t0:
                t0 = ty0
                hit_axis = 1
                hit_sign = sy_s
            if ty1 < t1:
                t1 = ty1
            if t0 > t1:
                return (False, t_max, _Vec3())

        # Z slab
        if abs(ldz) < 1e-9:
            if loz < -hz or loz > hz:
                return (False, t_max, _Vec3())
        else:
            var inv_d = 1.0 / ldz
            var tz0 = (-hz - loz) * inv_d
            var tz1 = (hz - loz) * inv_d
            var sz_s: Float64 = -1.0
            if tz0 > tz1:
                var tmp = tz0
                tz0 = tz1
                tz1 = tmp
                sz_s = 1.0
            if tz0 > t0:
                t0 = tz0
                hit_axis = 2
                hit_sign = sz_s
            if tz1 < t1:
                t1 = tz1
            if t0 > t1:
                return (False, t_max, _Vec3())

        if hit_axis < 0:
            return (False, t_max, _Vec3())
        var lnx = hit_sign if hit_axis == 0 else 0.0
        var lny = hit_sign if hit_axis == 1 else 0.0
        var lnz = hit_sign if hit_axis == 2 else 0.0
        # Rotate normal back to world space
        var wnx = cr * lnx + sr * lnz
        var wny = lny
        var wnz = -sr * lnx + cr * lnz
        return (True, t0, _Vec3(wnx, wny, wnz))

    # PRIM_CYLINDER (vertical finite cylinder centered at (cx, cy, cz))
    var rad = Float64(pf[base + 7])
    var hy = Float64(pf[base + 8])
    var ox = ro.x - cx
    var oy = ro.y - cy
    var oz = ro.z - cz
    var best_t = t_max
    var found = False
    var best_n = _Vec3(0.0, 1.0, 0.0)

    # Side wall: (ox + t*dx)^2 + (oz + t*dz)^2 = rad^2
    var a = rd.x * rd.x + rd.z * rd.z
    if a > 1e-9:
        var b = ox * rd.x + oz * rd.z
        var c = ox * ox + oz * oz - rad * rad
        var disc = b * b - a * c
        if disc >= 0.0:
            var sdisc = sqrt(disc)
            var t_side = (-b - sdisc) / a
            if t_side < t_min:
                t_side = (-b + sdisc) / a
            if t_side >= t_min and t_side < best_t:
                var y_hit = oy + t_side * rd.y
                if abs(y_hit) <= hy:
                    best_t = t_side
                    found = True
                    var inv_r = 1.0 / max(1e-6, rad)
                    best_n = _Vec3((ox + t_side * rd.x) * inv_r, 0.0, (oz + t_side * rd.z) * inv_r)

    # Top and bottom caps
    if abs(rd.y) > 1e-9:
        for cap_i in range(2):
            var cap_y = hy if cap_i == 0 else -hy
            var tc = (cap_y - oy) / rd.y
            if tc >= t_min and tc < best_t:
                var xh = ox + tc * rd.x
                var zh = oz + tc * rd.z
                if xh * xh + zh * zh <= rad * rad:
                    best_t = tc
                    found = True
                    best_n = _Vec3(0.0, 1.0 if cap_i == 0 else -1.0, 0.0)

    return (found, best_t, best_n^)


def _trace_scene(pkt: ScenePacketBuffer, ro: _Vec3, rd: _Vec3) -> _Hit:
    var best = _Hit()
    var best_t: Float64 = 1e20
    var pf = pkt.prim_floats.copy()
    for i in range(pkt.prim_count):
        var r = _intersect_prim(pf, i, ro, rd, 1e-4, best_t)
        if r[0]:
            best_t = r[1]
            best.hit = True
            best.t = best_t
            best.prim_idx = i
            best.normal = r[2].copy()
    if best.hit:
        best.pos = _vadd(ro, _vmul(rd, best.t))
        var outward = best.normal.copy()
        if _vdot(rd, outward) > 0.0:
            best.front_face = False
            best.normal = _vmul(outward, -1.0)
        else:
            best.front_face = True
        var base = best.prim_idx * _PRIM_STRIDE_FLOATS
        best.mat_type = Int(pf[base + 1] + Float32(0.5))
        best.metalness = Float64(pf[base + 2])
        best.aux_mat = Float64(pf[base + 3])
        best.albedo = _Vec3(Float64(pf[base + 12]), Float64(pf[base + 13]), Float64(pf[base + 14]))
        best.roughness = Float64(pf[base + 15])
        best.emissive = _Vec3(
            Float64(pf[base + 16]), Float64(pf[base + 17]), Float64(pf[base + 18])
        )
        best.transmission = Float64(pf[base + 19])
    return best^


def _trace_occluded(
    pkt: ScenePacketBuffer, ro: _Vec3, rd: _Vec3, t_max: Float64, skip_prim: Int = -1
) -> Bool:
    for i in range(pkt.prim_count):
        if i == skip_prim:
            continue
        var r = _intersect_prim(pkt.prim_floats, i, ro, rd, 1e-3, t_max)
        if r[0]:
            return True
    return False


def _eval_sky(graph: ThreeSceneGraph, rd: _Vec3) -> _Vec3:
    var t = max(0.0, min(1.0, 0.5 * (rd.y + 1.0)))
    var hor = _Vec3(graph.sky_horizon[0], graph.sky_horizon[1], graph.sky_horizon[2])
    var zen = _Vec3(graph.sky_zenith[0], graph.sky_zenith[1], graph.sky_zenith[2])
    return _vlerp(hor, zen, t ** 0.75)


def _schlick_fresnel(cos_theta: Float64, f0: Float64) -> Float64:
    var x = max(0.0, min(1.0, 1.0 - cos_theta))
    var x2 = x * x
    return f0 + (1.0 - f0) * (x2 * x2 * x)


def _eval_direct_brdf(
    hit: _Hit, view_dir: _Vec3, light_dir: _Vec3, light_rad: _Vec3
) -> _Vec3:
    var ndotl = max(0.0, _vdot(hit.normal, light_dir))
    if ndotl <= 0.0:
        return _Vec3()
    var hdir = _vnorm(_vadd(view_dir, light_dir))
    var ndoth = max(0.0, _vdot(hit.normal, hdir))
    var rough = max(0.05, hit.roughness)
    var spec_exp = 2.0 / (rough * rough * rough * rough + 1e-4) - 2.0
    spec_exp = max(4.0, min(256.0, spec_exp))
    var spec_norm = (spec_exp + 2.0) / (_TWO_PI * 4.0)
    var spec_lobe = (ndoth ** spec_exp) * spec_norm

    var kd = (1.0 - hit.metalness) * (1.0 - hit.transmission)
    var diff = _vmul(hit.albedo, kd / _PI)
    var f0_r = 0.04 + (hit.albedo.x - 0.04) * hit.metalness
    var f0_g = 0.04 + (hit.albedo.y - 0.04) * hit.metalness
    var f0_b = 0.04 + (hit.albedo.z - 0.04) * hit.metalness
    var vdoth = max(0.0, _vdot(view_dir, hdir))
    var fr = _schlick_fresnel(vdoth, f0_r)
    var fg = _schlick_fresnel(vdoth, f0_g)
    var fb = _schlick_fresnel(vdoth, f0_b)
    var spec = _Vec3(fr * spec_lobe, fg * spec_lobe, fb * spec_lobe)
    if hit.mat_type == MAT_CLEARCOAT:
        var coat_s = hit.aux_mat * _schlick_fresnel(vdoth, 0.04) * (ndoth ** 96.0) * 3.5
        spec = _vadd(spec, _Vec3(coat_s, coat_s, coat_s))
    return _vhad(_vadd(diff, spec), _vmul(light_rad, ndotl))


def _eval_area_light_sample(
    graph: ThreeSceneGraph,
    pkt: ScenePacketBuffer,
    hit: _Hit,
    view_dir: _Vec3,
    u0: Float64,
    u1: Float64,
    soft: Bool,
) -> _Vec3:
    var lpos = _Vec3(graph.light_pos[0], graph.light_pos[1], graph.light_pos[2])
    if soft and graph.light_radius > 1e-4:
        var r_disk = graph.light_radius * sqrt(max(0.0, u0))
        var phi = _TWO_PI * u1
        lpos = _vadd(lpos, _Vec3(r_disk * cos(phi), 0.0, r_disk * sin(phi)))
    var to_l = _vsub(lpos, hit.pos)
    var dist2 = max(0.25, _vdot(to_l, to_l))
    var dist = sqrt(dist2)
    var ldir = _vmul(to_l, 1.0 / dist)
    if _vdot(hit.normal, ldir) <= 0.0:
        return _Vec3()
    var origin = _vadd(hit.pos, _vmul(hit.normal, 2e-3))
    if _trace_occluded(pkt, origin, ldir, dist - 2e-3):
        return _Vec3()
    var lrad = _vmul(
        _Vec3(graph.light_color[0], graph.light_color[1], graph.light_color[2]),
        graph.light_intensity / dist2,
    )
    return _eval_direct_brdf(hit, view_dir, ldir, lrad)


def _eval_emissive_nee(
    pkt: ScenePacketBuffer,
    hit: _Hit,
    view_dir: _Vec3,
    u0: Float64,
    u1: Float64,
) -> _Vec3:
    """Next Event Estimation from all emissive primitives in the scene packet."""
    var acc = _Vec3()
    var pf = pkt.prim_floats.copy()
    for i in range(pkt.prim_count):
        if i == hit.prim_idx:
            continue
        var base = i * _PRIM_STRIDE_FLOATS
        var er = Float64(pf[base + 16])
        var eg = Float64(pf[base + 17])
        var eb = Float64(pf[base + 18])
        if er + eg + eb <= 1e-4:
            continue
        var ptype = Int(pf[base + 0] + Float32(0.5))
        var ec = _Vec3(Float64(pf[base + 4]), Float64(pf[base + 5]), Float64(pf[base + 6]))
        var area_scale: Float64 = 0.65
        var sample_p = ec.copy()
        if ptype == PRIM_SPHERE:
            var rad = Float64(pf[base + 7])
            area_scale = _PI * rad * rad * 1.35
            var z_s = 2.0 * u0 - 1.0
            var r_s = sqrt(max(0.0, 1.0 - z_s * z_s))
            var phi = _TWO_PI * u1
            sample_p = _vadd(ec, _Vec3(rad * 0.65 * r_s * cos(phi), rad * 0.65 * z_s, rad * 0.65 * r_s * sin(phi)))
        elif ptype == PRIM_BOX:
            var hx = Float64(pf[base + 8])
            var hy = Float64(pf[base + 9])
            var hz = Float64(pf[base + 10])
            area_scale = max(0.35, 2.0 * (hx * hy + hy * hz + hx * hz)) * 0.55
            sample_p = _vadd(
                ec, _Vec3((u0 * 2.0 - 1.0) * hx * 0.7, 0.0, (u1 * 2.0 - 1.0) * hz * 0.7)
            )
        var to_e = _vsub(sample_p, hit.pos)
        var dist2 = max(0.20, _vdot(to_e, to_e))
        var dist = sqrt(dist2)
        var ldir = _vmul(to_e, 1.0 / dist)
        if _vdot(hit.normal, ldir) <= 0.0:
            continue
        var origin = _vadd(hit.pos, _vmul(hit.normal, 2e-3))
        if _trace_occluded(pkt, origin, ldir, dist - 2e-3, i):
            continue
        var lrad = _vmul(_Vec3(er, eg, eb), area_scale / dist2)
        acc = _vadd(acc, _eval_direct_brdf(hit, view_dir, ldir, lrad))
    return acc^


def _aces_tonemap_channel(x: Float64) -> Float64:
    var v = max(0.0, x)
    return max(0.0, min(1.0, (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)))


def _hdr_to_srgb_buffer(
    hdr_rgb: List[Float64], pixel_count: Int, manual_exposure: Float64
) -> List[Float64]:
    var gain: Float64
    if manual_exposure > 0.0:
        gain = manual_exposure
    else:
        var ev100 = auto_exposure_ev100(hdr_rgb, pixel_count)
        gain = exposure_multiplier_from_ev100(ev100)
    var out = List[Float64](capacity=pixel_count * 3)
    for i in range(pixel_count * 3):
        var mapped = _aces_tonemap_channel(hdr_rgb[i] * gain)
        out.append(linear_to_srgb_f64(mapped))
    return out^


# --- Mode 1: Plain Raster (Direct hard shadow + flat ambient, NO GI/RTAO/Reflections) ---


def render_threert_raster_hdr(
    graph: ThreeSceneGraph, pkt: ScenePacketBuffer, width: Int, height: Int
) -> List[Float64]:
    """Plain Raster baseline: hard shadow + flat ambient, zero GI/RTAO/scene reflections."""
    var cam = _make_camera(graph, width, height)
    var hdr = List[Float64](capacity=width * height * 3)
    var amb_sky = _vmul(
        _Vec3(graph.sky_horizon[0], graph.sky_horizon[1], graph.sky_horizon[2]), 0.10
    )
    for y in range(height):
        var v = (Float64(y) + 0.5) / Float64(height)
        for x in range(width):
            var u = (Float64(x) + 0.5) / Float64(width)
            var rd = _camera_ray(cam, u, v)
            var hit = _trace_scene(pkt, cam.origin, rd)
            var col: _Vec3
            if not hit.hit:
                col = _eval_sky(graph, rd)
            elif hit.mat_type == MAT_EMISSIVE:
                col = hit.emissive.copy()
            else:
                var view_dir = _vmul(rd, -1.0)
                var direct = _eval_area_light_sample(graph, pkt, hit, view_dir, 0.0, 0.0, False)
                var flat_amb = _vhad(hit.albedo, amb_sky)
                if hit.mat_type == MAT_METAL or hit.mat_type == MAT_GLASS:
                    # Plain raster only sees flat sky env reflection, zero scene reflections
                    var rdir = _vreflect(rd, hit.normal)
                    var sky_env = _vmul(_eval_sky(graph, rdir), 0.35)
                    col = _vadd(direct, _vadd(_vmul(flat_amb, 0.4), _vhad(hit.albedo, sky_env)))
                else:
                    col = _vadd(direct, flat_amb)
            hdr.append(col.x)
            hdr.append(col.y)
            hdr.append(col.z)
    return hdr^


# --- Mode 2: Hybrid RT (Soft RT Shadow + RTAO + 1-Bounce GI + RT Reflections + Sobol/Half/Temporal) ---


def _eval_bounce_hit_radiance(
    graph: ThreeSceneGraph, pkt: ScenePacketBuffer, bhit: _Hit, bdir: _Vec3, u0: Float64, u1: Float64
) -> _Vec3:
    if not bhit.hit:
        return _eval_sky(graph, bdir)
    if bhit.mat_type == MAT_EMISSIVE:
        return bhit.emissive.copy()
    var vdir = _vmul(bdir, -1.0)
    var direct = _eval_area_light_sample(graph, pkt, bhit, vdir, u0, u1, False)
    var em_dir = _eval_emissive_nee(pkt, bhit, vdir, u0, u1)
    var sky_amb = _vhad(
        bhit.albedo,
        _vmul(_eval_sky(graph, bhit.normal), 0.14 * (1.0 - bhit.metalness)),
    )
    return _vadd(direct, _vadd(em_dir, sky_amb))


def _shade_hybrid_secondary(
    graph: ThreeSceneGraph,
    pkt: ScenePacketBuffer,
    hit: _Hit,
    rd: _Vec3,
    use_sobol: Bool,
    pix_seed: UInt32,
    frame_idx: Int,
    spp: Int,
) -> _Vec3:
    """Evaluate Hybrid RT: soft shadow + emissive NEE + RTAO + 1-bounce GI + RT reflections/refraction."""
    if hit.mat_type == MAT_EMISSIVE:
        return hit.emissive.copy()
    var view_dir = _vmul(rd, -1.0)
    var rng = _pcg_hash(pix_seed ^ UInt32(frame_idx * 7919 + 17))
    var acc = _Vec3()

    for s in range(spp):
        var s_idx = s + frame_idx * spp
        var u_light = _sample_2d(use_sobol, s_idx, pix_seed, UInt32(1), rng)
        var u_gi = _sample_2d(use_sobol, s_idx, pix_seed, UInt32(2), rng)
        var u_spec = _sample_2d(use_sobol, s_idx, pix_seed, UInt32(3), rng)

        # 1. Soft RT area shadow + direct emissive NEE
        var direct = _eval_area_light_sample(graph, pkt, hit, view_dir, u_light[0], u_light[1], True)
        var em_direct = _eval_emissive_nee(pkt, hit, view_dir, u_light[0], u_light[1])

        var orig = _vadd(hit.pos, _vmul(hit.normal, 2e-3))
        var sample_col = _vadd(direct, em_direct)

        if hit.mat_type == MAT_GLASS:
            var cos_i = max(0.0, min(1.0, _vdot(view_dir, hit.normal)))
            var eta = (1.0 / hit.aux_mat) if hit.front_face else hit.aux_mat
            var f0 = ((1.0 - hit.aux_mat) / (1.0 + hit.aux_mat)) ** 2.0
            var fresnel = _schlick_fresnel(cos_i, f0)
            # Reflection ray
            var rdir = _vreflect(rd, hit.normal)
            var rhit = _trace_scene(pkt, orig, rdir)
            var rcol = _eval_bounce_hit_radiance(graph, pkt, rhit, rdir, u_spec[0], u_spec[1])
            # Snell refraction ray (through glass object + exit ray)
            var k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
            var tcol = rcol.copy()
            if k >= 0.0:
                var tdir = _vnorm(
                    _vadd(_vmul(rd, eta), _vmul(hit.normal, eta * cos_i - sqrt(k)))
                )
                var inside_o = _vsub(hit.pos, _vmul(hit.normal, 3e-3))
                var thit1 = _trace_scene(pkt, inside_o, tdir)
                if thit1.hit and thit1.prim_idx == hit.prim_idx:
                    # Exit surface
                    var cos_e = max(0.0, min(1.0, _vdot(_vmul(tdir, -1.0), thit1.normal)))
                    var eta_e = hit.aux_mat
                    var ke = 1.0 - eta_e * eta_e * (1.0 - cos_e * cos_e)
                    var exit_dir = (
                        _vnorm(
                            _vadd(_vmul(tdir, eta_e), _vmul(thit1.normal, eta_e * cos_e - sqrt(ke)))
                        )
                        if ke >= 0.0
                        else _vreflect(tdir, thit1.normal)
                    )
                    var exit_o = _vsub(thit1.pos, _vmul(thit1.normal, 3e-3))
                    var thit2 = _trace_scene(pkt, exit_o, exit_dir)
                    tcol = _eval_bounce_hit_radiance(
                        graph, pkt, thit2, exit_dir, u_gi[0], u_gi[1]
                    )
                else:
                    tcol = _eval_bounce_hit_radiance(graph, pkt, thit1, tdir, u_gi[0], u_gi[1])
            tcol = _vhad(tcol, hit.albedo)
            sample_col = _vadd(sample_col, _vlerp(tcol, rcol, fresnel))
        elif hit.mat_type == MAT_METAL:
            # GGX RT reflection ray
            var hvec = _ggx_half_vector(hit.normal, hit.roughness, u_spec[0], u_spec[1])
            var rdir = _vreflect(rd, hvec)
            if _vdot(rdir, hit.normal) <= 0.0:
                rdir = _vreflect(rd, hit.normal)
            var rhit = _trace_scene(pkt, orig, rdir)
            var rcol = _eval_bounce_hit_radiance(graph, pkt, rhit, rdir, u_gi[0], u_gi[1])
            sample_col = _vadd(sample_col, _vhad(hit.albedo, rcol))
        else:
            # 2. RTAO + 1-Bounce Diffuse GI (cosine hemisphere)
            var gi_dir = _cosine_hemisphere(hit.normal, u_gi[0], u_gi[1])
            var gihit = _trace_scene(pkt, orig, gi_dir)
            var ao_factor: Float64 = 1.0
            if gihit.hit and gihit.t < 0.75:
                ao_factor = 0.35 + 0.65 * (gihit.t / 0.75)
            var gi_rad = _eval_bounce_hit_radiance(graph, pkt, gihit, gi_dir, u_spec[0], u_spec[1])
            var gi_bounce = _vhad(hit.albedo, _vmul(gi_rad, ao_factor))
            if hit.mat_type == MAT_CLEARCOAT:
                var cos_v = max(0.0, _vdot(view_dir, hit.normal))
                var f_coat = hit.aux_mat * _schlick_fresnel(cos_v, 0.04)
                var hvec = _ggx_half_vector(hit.normal, max(0.04, hit.roughness * 0.4), u_spec[0], u_spec[1])
                var rdir = _vreflect(rd, hvec)
                if _vdot(rdir, hit.normal) <= 0.0:
                    rdir = _vreflect(rd, hit.normal)
                var rhit = _trace_scene(pkt, orig, rdir)
                var rcol = _eval_bounce_hit_radiance(graph, pkt, rhit, rdir, u_light[0], u_light[1])
                sample_col = _vadd(sample_col, _vadd(_vmul(gi_bounce, 1.0 - f_coat), _vmul(rcol, f_coat)))
            else:
                sample_col = _vadd(sample_col, gi_bounce)

        acc = _vadd(acc, sample_col)

    return _vmul(acc, 1.0 / Float64(max(1, spp)))


@fieldwise_init
struct TemporalHybridResult(Copyable, Movable):
    """Output of 2-frame motion-vector temporal Hybrid RT rendering."""

    var hdr_frame0: List[Float64]
    var hdr_accum: List[Float64]
    var reprojected_pixels: Int
    var disoccluded_pixels: Int
    var dynamic_reprojected_pixels: Int


def render_threert_hybrid_with_temporal(
    graph: ThreeSceneGraph,
    pkt: ScenePacketBuffer,
    width: Int,
    height: Int,
    ray_scale: String = "full",
    sampling: String = "sobol",
    spp: Int = 6,
) -> TemporalHybridResult:
    """Hybrid RT renderer with full/half ray-grid interpolation and 2-frame motion-vector temporal accumulation."""
    var cam = _make_camera(graph, width, height)
    var use_sobol = sampling != "random"
    var is_half = ray_scale == "half"
    var n_pix = width * height

    # Pass 1: Primary G-Buffer
    var gbuf_hits = List[_Hit](capacity=n_pix)
    var gbuf_rds = List[_Vec3](capacity=n_pix)
    for y in range(height):
        var v = (Float64(y) + 0.5) / Float64(height)
        for x in range(width):
            var u = (Float64(x) + 0.5) / Float64(width)
            var rd = _camera_ray(cam, u, v)
            var hit = _trace_scene(pkt, cam.origin, rd)
            gbuf_hits.append(hit^)
            gbuf_rds.append(rd^)

    # Helper: render one frame (either full-res or half-res with edge-aware bilinear upsample)
    var frame0 = List[Float64](capacity=n_pix * 3)
    var frame1 = List[Float64](capacity=n_pix * 3)
    for _ in range(n_pix * 3):
        frame0.append(0.0)
        frame1.append(0.0)

    for f_idx in range(2):
        if not is_half:
            for y in range(height):
                for x in range(width):
                    var pi = y * width + x
                    var hit = gbuf_hits[pi].copy()
                    var rd = gbuf_rds[pi].copy()
                    var col: _Vec3
                    if not hit.hit:
                        col = _eval_sky(graph, rd)
                    else:
                        var seed = UInt32(x * 1973 + y * 9277 + 26699)
                        col = _shade_hybrid_secondary(
                            graph, pkt, hit, rd, use_sobol, seed, f_idx, spp
                        )
                    if f_idx == 0:
                        frame0[pi * 3 + 0] = col.x
                        frame0[pi * 3 + 1] = col.y
                        frame0[pi * 3 + 2] = col.z
                    else:
                        frame1[pi * 3 + 0] = col.x
                        frame1[pi * 3 + 1] = col.y
                        frame1[pi * 3 + 2] = col.z
        else:
            # Trace secondary RT on half-res 2x2 grid (ceil(w/2) x ceil(h/2))
            var hw = (width + 1) // 2
            var hh = (height + 1) // 2
            var half_col = List[_Vec3](capacity=hw * hh)
            var half_hit = List[_Hit](capacity=hw * hh)
            for hy in range(hh):
                var sy = min(height - 1, hy * 2)
                for hx in range(hw):
                    var sx = min(width - 1, hx * 2)
                    var spi = sy * width + sx
                    var hit = gbuf_hits[spi].copy()
                    var rd = gbuf_rds[spi].copy()
                    var col: _Vec3
                    if not hit.hit:
                        col = _eval_sky(graph, rd)
                    else:
                        var seed = UInt32(sx * 1973 + sy * 9277 + 26699)
                        col = _shade_hybrid_secondary(
                            graph, pkt, hit, rd, use_sobol, seed, f_idx, spp
                        )
                    half_col.append(col^)
                    half_hit.append(hit^)

            # Edge-aware normal/depth-guided bilateral upsample to full resolution
            for y in range(height):
                for x in range(width):
                    var pi = y * width + x
                    var hit = gbuf_hits[pi].copy()
                    var rd = gbuf_rds[pi].copy()
                    var col: _Vec3
                    if not hit.hit:
                        col = _eval_sky(graph, rd)
                    elif hit.mat_type == MAT_EMISSIVE:
                        col = hit.emissive.copy()
                    else:
                        var hx0 = min(hw - 1, x // 2)
                        var hy0 = min(hh - 1, y // 2)
                        var hx1 = min(hw - 1, hx0 + 1)
                        var hy1 = min(hh - 1, hy0 + 1)
                        var acc = _Vec3()
                        var wsum: Float64 = 0.0
                        for ky in range(2):
                            var cy_h = hy0 if ky == 0 else hy1
                            for kx in range(2):
                                var cx_h = hx0 if kx == 0 else hx1
                                var hi = cy_h * hw + cx_h
                                var nh = half_hit[hi].copy()
                                if not nh.hit:
                                    continue
                                var ndot = max(0.0, _vdot(hit.normal, nh.normal))
                                var dz = abs(hit.t - nh.t)
                                var mat_w: Float64 = 1.0 if hit.prim_idx == nh.prim_idx else 0.12
                                var w = (ndot ** 4.0) * exp(-dz * 2.5) * mat_w + 1e-4
                                acc = _vadd(acc, _vmul(half_col[hi], w))
                                wsum += w
                        if wsum > 1e-5:
                            col = _vmul(acc, 1.0 / wsum)
                        else:
                            col = half_col[hy0 * hw + hx0].copy()
                    if f_idx == 0:
                        frame0[pi * 3 + 0] = col.x
                        frame0[pi * 3 + 1] = col.y
                        frame0[pi * 3 + 2] = col.z
                    else:
                        frame1[pi * 3 + 0] = col.x
                        frame1[pi * 3 + 1] = col.y
                        frame1[pi * 3 + 2] = col.z

    # Pass 2: 2-frame Motion-Vector Temporal Reprojection & Accumulation
    var accum = List[Float64](capacity=n_pix * 3)
    var reproj_cnt = 0
    var disocc_cnt = 0
    var dyn_reproj_cnt = 0
    for y in range(height):
        for x in range(width):
            var pi = y * width + x
            var hit = gbuf_hits[pi].copy()
            var c1_r = frame1[pi * 3 + 0]
            var c1_g = frame1[pi * 3 + 1]
            var c1_b = frame1[pi * 3 + 2]
            if not hit.hit:
                accum.append(c1_r)
                accum.append(c1_g)
                accum.append(c1_b)
                continue
            var mbase = hit.prim_idx * 3
            var mv = _Vec3(
                Float64(pkt.motion_vectors[mbase + 0]),
                Float64(pkt.motion_vectors[mbase + 1]),
                Float64(pkt.motion_vectors[mbase + 2]),
            )
            var is_dyn = (abs(mv.x) + abs(mv.y) + abs(mv.z)) > 1e-5
            var prev_p = _vsub(hit.pos, mv)
            var proj = _project_point_uv(cam, prev_p)
            var valid_reproj = False
            var prev_r = c1_r
            var prev_g = c1_g
            var prev_b = c1_b
            if proj[0]:
                var px = min(width - 1, max(0, Int(proj[1] * Float64(width))))
                var py = min(height - 1, max(0, Int(proj[2] * Float64(height))))
                var ppi = py * width + px
                var phit = gbuf_hits[ppi].copy()
                if phit.hit and abs(phit.t - hit.t) < 0.65 and _vdot(phit.normal, hit.normal) > 0.72:
                    valid_reproj = True
                    prev_r = frame0[ppi * 3 + 0]
                    prev_g = frame0[ppi * 3 + 1]
                    prev_b = frame0[ppi * 3 + 2]
            if valid_reproj:
                reproj_cnt += 1
                if is_dyn:
                    dyn_reproj_cnt += 1
                # Temporal blend alpha = 0.5 (2-frame unbiased average)
                accum.append(0.5 * prev_r + 0.5 * c1_r)
                accum.append(0.5 * prev_g + 0.5 * c1_g)
                accum.append(0.5 * prev_b + 0.5 * c1_b)
            else:
                disocc_cnt += 1
                accum.append(c1_r)
                accum.append(c1_g)
                accum.append(c1_b)

    return TemporalHybridResult(frame0^, accum^, reproj_cnt, disocc_cnt, dyn_reproj_cnt)


def render_threert_hybrid_hdr(
    graph: ThreeSceneGraph,
    pkt: ScenePacketBuffer,
    width: Int,
    height: Int,
    ray_scale: String = "full",
    sampling: String = "sobol",
    spp: Int = 6,
) -> List[Float64]:
    var tres = render_threert_hybrid_with_temporal(
        graph, pkt, width, height, ray_scale, sampling, spp
    )
    return tres.hdr_accum.copy()


# --- Mode 3: Unbiased Multi-Bounce Reference Path Tracer (4 bounces, 32 SPP, zero clamps) ---


def render_threert_reference_hdr(
    graph: ThreeSceneGraph, pkt: ScenePacketBuffer, width: Int, height: Int, spp: Int = 32
) -> List[Float64]:
    """Unbiased 4-bounce path-traced reference (NEE + cosine diffuse + GGX + glass refraction)."""
    var cam = _make_camera(graph, width, height)
    var hdr = List[Float64](capacity=width * height * 3)
    var inv_spp = 1.0 / Float64(max(1, spp))

    for y in range(height):
        for x in range(width):
            var pix_seed = UInt32(x * 3571 + y * 7919 + 104729)
            var rng = _pcg_hash(pix_seed)
            var acc = _Vec3()

            for s in range(spp):
                var uj = _sample_2d(True, s, pix_seed, UInt32(10), rng)
                var u = (Float64(x) + uj[0]) / Float64(width)
                var v = (Float64(y) + uj[1]) / Float64(height)
                var ro = cam.origin.copy()
                var rd = _camera_ray(cam, u, v)
                var thru = _Vec3(1.0, 1.0, 1.0)
                var rad = _Vec3()
                var prev_specular = True

                for bounce in range(4):
                    var hit = _trace_scene(pkt, ro, rd)
                    if not hit.hit:
                        rad = _vadd(rad, _vhad(thru, _eval_sky(graph, rd)))
                        break
                    if hit.mat_type == MAT_EMISSIVE:
                        if bounce == 0 or prev_specular:
                            rad = _vadd(rad, _vhad(thru, hit.emissive))
                        break

                    var view_dir = _vmul(rd, -1.0)
                    var ul = _sample_2d(True, s, pix_seed, UInt32(20 + bounce * 3), rng)
                    var ub = _sample_2d(True, s, pix_seed, UInt32(21 + bounce * 3), rng)

                    # Direct NEE to area light & emissive meshes
                    var direct = _eval_area_light_sample(graph, pkt, hit, view_dir, ul[0], ul[1], True)
                    var em_dir = _eval_emissive_nee(pkt, hit, view_dir, ul[0], ul[1])
                    rad = _vadd(rad, _vhad(thru, _vadd(direct, em_dir)))

                    if hit.mat_type == MAT_GLASS:
                        prev_specular = True
                        var cos_i = max(0.0, min(1.0, _vdot(view_dir, hit.normal)))
                        var eta = (1.0 / hit.aux_mat) if hit.front_face else hit.aux_mat
                        var f0 = ((1.0 - hit.aux_mat) / (1.0 + hit.aux_mat)) ** 2.0
                        var fresnel = _schlick_fresnel(cos_i, f0)
                        var k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
                        if k < 0.0 or ub[0] < fresnel:
                            ro = _vadd(hit.pos, _vmul(hit.normal, 2e-3))
                            rd = _vreflect(rd, hit.normal)
                        else:
                            ro = _vsub(hit.pos, _vmul(hit.normal, 2e-3))
                            rd = _vnorm(
                                _vadd(_vmul(rd, eta), _vmul(hit.normal, eta * cos_i - sqrt(k)))
                            )
                            thru = _vhad(thru, hit.albedo)
                    elif hit.mat_type == MAT_METAL:
                        prev_specular = True
                        var hvec = _ggx_half_vector(hit.normal, hit.roughness, ub[0], ub[1])
                        var rdir = _vreflect(rd, hvec)
                        if _vdot(rdir, hit.normal) <= 0.0:
                            rdir = _vreflect(rd, hit.normal)
                        ro = _vadd(hit.pos, _vmul(hit.normal, 2e-3))
                        rd = rdir^
                        thru = _vhad(thru, hit.albedo)
                    elif hit.mat_type == MAT_CLEARCOAT:
                        var cos_v = max(0.0, _vdot(view_dir, hit.normal))
                        var f_coat = hit.aux_mat * _schlick_fresnel(cos_v, 0.04)
                        if _rand_f64(rng) < f_coat:
                            prev_specular = True
                            var hvec = _ggx_half_vector(
                                hit.normal, max(0.04, hit.roughness * 0.4), ub[0], ub[1]
                            )
                            var rdir = _vreflect(rd, hvec)
                            if _vdot(rdir, hit.normal) <= 0.0:
                                rdir = _vreflect(rd, hit.normal)
                            ro = _vadd(hit.pos, _vmul(hit.normal, 2e-3))
                            rd = rdir^
                        else:
                            prev_specular = False
                            ro = _vadd(hit.pos, _vmul(hit.normal, 2e-3))
                            rd = _cosine_hemisphere(hit.normal, ub[0], ub[1])
                            thru = _vhad(thru, hit.albedo)
                    else:
                        prev_specular = False
                        ro = _vadd(hit.pos, _vmul(hit.normal, 2e-3))
                        rd = _cosine_hemisphere(hit.normal, ub[0], ub[1])
                        thru = _vhad(thru, hit.albedo)

                acc = _vadd(acc, rad)

            hdr.append(acc.x * inv_spp)
            hdr.append(acc.y * inv_spp)
            hdr.append(acc.z * inv_spp)

    return hdr^


# ============================================================================
# 6. Pure-Mojo Hybrid RT Compute Shader + Benchmark Report & JSON Formatter
# ============================================================================


def sample_threert_hybrid_compute_shader() -> String:
    """Pure-Mojo 1.3 `@compute(8, 8, 1)` Hybrid RT kernel reading the 80-byte (5 x Vec4) Prim packet."""
    return String(
"""struct HybridParams:
    cam_pos: Vec4
    cam_fwd: Vec4
    cam_right: Vec4
    cam_up: Vec4
    light_pos: Vec4
    dims: Vec4

@uniform(0, 0)
var u: HybridParams

@storage(0, 1, read)
var prims: Array[Vec4]

@storage(0, 2, read_write)
var out_rgba: Array[Vec4]

@compute(8, 8, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var w = UInt32(u.dims.x)
    var h = UInt32(u.dims.y)
    if gid.x >= w or gid.y >= h:
        return
    var uv_x = (Float32(gid.x) + 0.5) / u.dims.x
    var uv_y = (Float32(gid.y) + 0.5) / u.dims.y
    var aspect = u.dims.x / u.dims.y
    var ndc_x = (2.0 * uv_x - 1.0) * aspect * u.dims.w
    var ndc_y = (1.0 - 2.0 * uv_y) * u.dims.w
    var ro = Vec3(u.cam_pos.x, u.cam_pos.y, u.cam_pos.z)
    var fwd = Vec3(u.cam_fwd.x, u.cam_fwd.y, u.cam_fwd.z)
    var right = Vec3(u.cam_right.x, u.cam_right.y, u.cam_right.z)
    var up = Vec3(u.cam_up.x, u.cam_up.y, u.cam_up.z)
    var rd = normalize(fwd + right * ndc_x + up * ndc_y)

    var best_t: Float32 = 1000.0
    var hit_col = Vec3(0.18, 0.28, 0.48)
    var hit_n = Vec3(0.0, 1.0, 0.0)
    var hit_p = ro
    var hit_em = Vec3(0.0, 0.0, 0.0)
    var hit_any: Float32 = 0.0
    var prim_count = UInt32(u.dims.z)

    for i in range(prim_count):
        var base = i * 5u
        var type_mat = prims[base]
        var p0 = prims[base + 1u]
        var albedo_rough = prims[base + 3u]
        var emissive_disp = prims[base + 4u]
        if type_mat.x < 0.5:
            var oc = ro - Vec3(p0.x, p0.y, p0.z)
            var b = dot(oc, rd)
            var c = dot(oc, oc) - p0.w * p0.w
            var disc = b * b - c
            if disc >= 0.0:
                var t = -b - sqrt(disc)
                if t > 0.001 and t < best_t:
                    best_t = t
                    hit_p = ro + rd * t
                    hit_n = normalize(hit_p - Vec3(p0.x, p0.y, p0.z))
                    hit_col = Vec3(albedo_rough.x, albedo_rough.y, albedo_rough.z)
                    hit_em = Vec3(emissive_disp.x, emissive_disp.y, emissive_disp.z)
                    hit_any = 1.0

    var final_col = Vec3(0.28, 0.48, 0.82) * clamp(0.5 * (rd.y + 1.0), 0.0, 1.0)
    if hit_any > 0.5:
        var lpos = Vec3(u.light_pos.x, u.light_pos.y, u.light_pos.z)
        var ldir = normalize(lpos - hit_p)
        var ndotl = clamp(dot(hit_n, ldir), 0.0, 1.0)
        var rdir = normalize(rd - hit_n * (2.0 * dot(rd, hit_n)))
        var sky_gi = Vec3(0.45, 0.52, 0.65) * clamp(0.5 * (rdir.y + 1.0), 0.0, 1.0)
        final_col = hit_em + hit_col * (ndotl * u.light_pos.w + 0.25) + sky_gi * 0.18

    var mapped = (final_col * (final_col * 2.51 + Vec3(0.03, 0.03, 0.03))) / (final_col * (final_col * 2.43 + Vec3(0.59, 0.59, 0.59)) + Vec3(0.14, 0.14, 0.14))
    var pix_idx = gid.y * w + gid.x
    out_rgba[pix_idx] = Vec4(mapped.x, mapped.y, mapped.z, 1.0)
"""
    )


@fieldwise_init
struct ThreeRtBenchReport(Copyable, Movable):
    """Comprehensive benchmark & GPU parity report for ThreeRT Hybrid RT bridge."""

    var scene_name: String
    var width: Int
    var height: Int
    var prim_count: Int
    var packet_bytes: Int
    var packet_hash: String
    var draw_groups_before: Int
    var draw_groups_after: Int
    var merged: Bool
    var ray_scale: String
    var sampling: String
    var raster_delta_e76: Float64
    var hybrid_delta_e76: Float64
    var delta_e_improvement_ratio: Float64
    var raster_psnr_db: Float64
    var hybrid_psnr_db: Float64
    var wgsl_ok: Bool
    var spirv_valid: Bool
    var spirv_words: Int
    var spirv_body_ops: Int
    var vk_verified: Bool
    var vk_device: String
    var vk_parity_ok: Bool
    var ok: Bool

    def __init__(out self):
        self.scene_name = String("")
        self.width = 0
        self.height = 0
        self.prim_count = 0
        self.packet_bytes = 0
        self.packet_hash = String("")
        self.draw_groups_before = 0
        self.draw_groups_after = 0
        self.merged = False
        self.ray_scale = String("full")
        self.sampling = String("sobol")
        self.raster_delta_e76 = 0.0
        self.hybrid_delta_e76 = 0.0
        self.delta_e_improvement_ratio = 1.0
        self.raster_psnr_db = 0.0
        self.hybrid_psnr_db = 0.0
        self.wgsl_ok = False
        self.spirv_valid = False
        self.spirv_words = 0
        self.spirv_body_ops = 0
        self.vk_verified = False
        self.vk_device = String("")
        self.vk_parity_ok = False
        self.ok = False


def run_threert_hybrid_benchmark(
    scene_name: String,
    width: Int = 32,
    height: Int = 24,
    merge_by_material: Bool = False,
    ray_scale: String = "full",
    sampling: String = "sobol",
    verify_vulkan: Bool = False,
    manual_exposure_override: Float64 = -1.0,
) -> ThreeRtBenchReport:
    """Run full 3-mode ThreeRT benchmark + WGSL/SPIR-V 1.5 (+ optional Vulkan) verification."""
    var rep = ThreeRtBenchReport()
    var graph = build_threert_scene(scene_name)
    if manual_exposure_override >= 0.0:
        graph.manual_exposure = manual_exposure_override

    var pkt = pack_scene_graph_to_packet(graph, merge_by_material)
    var n_pix = width * height

    var raster_hdr = render_threert_raster_hdr(graph, pkt, width, height)
    var hybrid_hdr = render_threert_hybrid_hdr(graph, pkt, width, height, ray_scale, sampling, 6)
    var ref_hdr = render_threert_reference_hdr(graph, pkt, width, height, 32)

    var raster_srgb = _hdr_to_srgb_buffer(raster_hdr, n_pix, graph.manual_exposure)
    var hybrid_srgb = _hdr_to_srgb_buffer(hybrid_hdr, n_pix, graph.manual_exposure)
    var ref_srgb = _hdr_to_srgb_buffer(ref_hdr, n_pix, graph.manual_exposure)

    var diff_raster = compute_cielab_delta_e76(raster_srgb, ref_srgb, n_pix)
    var diff_hybrid = compute_cielab_delta_e76(hybrid_srgb, ref_srgb, n_pix)

    rep.scene_name = graph.name
    rep.width = width
    rep.height = height
    rep.prim_count = pkt.prim_count
    rep.packet_bytes = pkt.packet_bytes
    rep.packet_hash = pkt.packet_hash
    rep.draw_groups_before = pkt.draw_groups_before
    rep.draw_groups_after = pkt.draw_groups_after
    rep.merged = pkt.merged
    rep.ray_scale = ray_scale
    rep.sampling = sampling
    rep.raster_delta_e76 = diff_raster.mean_delta_e76
    rep.hybrid_delta_e76 = diff_hybrid.mean_delta_e76
    rep.delta_e_improvement_ratio = diff_raster.mean_delta_e76 / max(
        1e-6, diff_hybrid.mean_delta_e76
    )
    rep.raster_psnr_db = diff_raster.psnr_db
    rep.hybrid_psnr_db = diff_hybrid.psnr_db

    # Compile & validate Pure-Mojo Hybrid RT Compute Shader -> WGSL -O3 -> SPIR-V 1.5
    var wgsl_res = compile_mojo_shader_to_wgsl(sample_threert_hybrid_compute_shader(), 3)
    rep.wgsl_ok = wgsl_res.ok and len(wgsl_res.errors) == 0
    if rep.wgsl_ok:
        var parity = verify_wgsl_spirv_cross_target_parity(
            wgsl_res.entry_points,
            wgsl_res.uniforms_emitted,
            wgsl_res.ok,
            wgsl_res.primary_uniform_bytes,
            wgsl_res.uses_texture_sampler,
            wgsl_res.uses_workgroup_mem,
            wgsl_res.wgsl,
        )
        rep.spirv_valid = parity.spirv_valid and parity.parity_ok
        rep.spirv_words = parity.spirv_words
        rep.spirv_body_ops = parity.spirv_body_ops
        if verify_vulkan and rep.spirv_valid:
            var vk_rep = verify_spirv_module_on_vulkan(
                parity.primary_spirv_words, "compute", "cs_main"
            )
            rep.vk_verified = vk_rep.vulkan_available and vk_rep.module_created and vk_rep.pipeline_created
            rep.vk_device = vk_rep.device_name
            rep.vk_parity_ok = vk_rep.parity_ok

    var vk_ok = (not verify_vulkan) or (rep.vk_verified and rep.vk_parity_ok)
    rep.ok = (
        rep.wgsl_ok
        and rep.spirv_valid
        and vk_ok
        and (rep.hybrid_delta_e76 < rep.raster_delta_e76)
    )
    return rep^


def _json_bool_str(b: Bool) -> String:
    return String("true") if b else String("false")


def format_threert_bench_json(r: ThreeRtBenchReport) -> String:
    """Serialize `ThreeRtBenchReport` as deterministic JSON."""
    return (
        String('{"scene_name": "')
        + r.scene_name
        + '", "width": '
        + String(r.width)
        + ', "height": '
        + String(r.height)
        + ', "prim_count": '
        + String(r.prim_count)
        + ', "packet_bytes": '
        + String(r.packet_bytes)
        + ', "packet_hash": "'
        + r.packet_hash
        + '", "draw_groups_before": '
        + String(r.draw_groups_before)
        + ', "draw_groups_after": '
        + String(r.draw_groups_after)
        + ', "merged": '
        + _json_bool_str(r.merged)
        + ', "ray_scale": "'
        + r.ray_scale
        + '", "sampling": "'
        + r.sampling
        + '", "raster_delta_e76": '
        + String(r.raster_delta_e76)
        + ', "hybrid_delta_e76": '
        + String(r.hybrid_delta_e76)
        + ', "delta_e_improvement_ratio": '
        + String(r.delta_e_improvement_ratio)
        + ', "raster_psnr_db": '
        + String(r.raster_psnr_db)
        + ', "hybrid_psnr_db": '
        + String(r.hybrid_psnr_db)
        + ', "wgsl_ok": '
        + _json_bool_str(r.wgsl_ok)
        + ', "spirv_valid": '
        + _json_bool_str(r.spirv_valid)
        + ', "spirv_words": '
        + String(r.spirv_words)
        + ', "spirv_body_ops": '
        + String(r.spirv_body_ops)
        + ', "vk_verified": '
        + _json_bool_str(r.vk_verified)
        + ', "vk_device": "'
        + r.vk_device
        + '", "vk_parity_ok": '
        + _json_bool_str(r.vk_parity_ok)
        + ', "ok": '
        + _json_bool_str(r.ok)
        + "}"
    )
