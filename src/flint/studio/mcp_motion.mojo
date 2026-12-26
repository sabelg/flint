"""Flint Studio MCP v2 Pure-Mojo Unified Motion Engine Handlers (`flint.studio.mcp_motion`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room engine; declarative API concepts adapted from
MIT-licensed `juliangarnier/anime` v4 — zero JavaScript/Node deps):
  Exposes 4 composable `motion.*` MCP tools backed by `MotionStudioSession`:
    Read-only inspection (`mutating=False, shared_readonly=True`, escalating to `mutating=True`
    when `out_svg` is supplied):
      1. `motion.eval_ease`        — evaluate any Anime v4 easing, cubic-bezier, perceptual spring, or 1D/2D grid stagger + optional SVG plot
      2. `motion.path_morph`       — arc-length MotionPath2D sampling, polyline shape-to-shape morphing & drawable stroke `[start, end]` slicing + optional SVG
    Mutating authoring (`mutating=True`, allowed for `ROLE_SCENE_BUILDER`):
      3. `motion.timeline_bake`    — build & evaluate a multi-track AnimeTimeline with labels, relative offsets (`+=`, `-=`, `<<`), `alternate`, and `replace`/`additive` composition
      4. `motion.stagger_entities` — apply a 1D or 2D grid-staggered Anime v4 TRS wave to live Studio entities (or spawn a staggered 3D demo grid) with Undo/Redo
"""
from std.collections import List
from std.math import cos, max, min, sin

from flint.app.engine_app import Resource
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.core.anime import (
    AnimeTimeline,
    COMP_ADDITIVE,
    COMP_REPLACE,
    MotionPath2D,
    STAGGER_AXIS_BOTH,
    STAGGER_AXIS_X,
    STAGGER_AXIS_Y,
    STAGGER_FROM_CENTER,
    STAGGER_FROM_FIRST,
    STAGGER_FROM_INDEX,
    STAGGER_FROM_LAST,
    StaggerConfig,
    compute_stagger,
    eval_ease,
    morph_polyline,
    parse_ease,
    render_ease_svg,
    slice_drawable_path,
)
from flint.core.math import Vec2, Vec3
from flint.devtools.mcp_transport import sanitize_output_path
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.studio.studio_app import FlintStudioState


comptime _TAU: Float32 = 6.28318530


struct MotionStudioSession(Resource, Copyable, Movable):
    """Live Anime v4 motion timeline state stored as a Flint ECS/Studio `Resource`."""

    comptime RESOURCE_ID: UInt64 = UInt64(0x4D4F5449_4F4E3031)

    var timeline: AnimeTimeline
    var revision: Int

    def __init__(out self):
        self.timeline = AnimeTimeline("studio_motion")
        self.revision = 0

    def __init__(out self, *, copy: Self):
        self.timeline = copy.timeline.copy()
        self.revision = copy.revision


def _ensure_motion_session(mut studio: FlintStudioState):
    if not studio.app.resources.has[MotionStudioSession]():
        studio.app.insert_resource(MotionStudioSession())


def _write_motion_text(path: String, text: String) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_file_durable(path, buf)


def _stagger_from_mode(name: String) -> Int:
    var s = name.lower()
    if s == "last":
        return STAGGER_FROM_LAST
    if s == "center":
        return STAGGER_FROM_CENTER
    if s == "index":
        return STAGGER_FROM_INDEX
    return STAGGER_FROM_FIRST


def _stagger_axis(name: String) -> Int:
    var s = name.lower()
    if s == "x":
        return STAGGER_AXIS_X
    if s == "y":
        return STAGGER_AXIS_Y
    return STAGGER_AXIS_BOTH


def _polygon_shape(sides: Int, radius: Float32, star: Bool = False) -> List[Vec2]:
    var pts = List[Vec2]()
    var n = max(3, sides)
    var verts = n * 2 if star else n
    for i in range(verts + 1):
        var ang = _TAU * Float32(i % verts) / Float32(verts)
        var r = radius * (Float32(0.45) if (star and (i % 2 == 1)) else Float32(1.0))
        pts.append(Vec2(cos(ang) * r, sin(ang) * r))
    return pts^


def _shape_by_name(name: String) -> List[Vec2]:
    var s = name.lower()
    if s == "star":
        return _polygon_shape(5, Float32(100.0), True)
    if s == "triangle":
        return _polygon_shape(3, Float32(100.0), False)
    if s == "square":
        return _polygon_shape(4, Float32(100.0), False)
    if s == "hexagon":
        return _polygon_shape(6, Float32(100.0), False)
    return _polygon_shape(24, Float32(100.0), False)


@no_inline
def motion_tools_list_json() -> String:
    var s = String("")
    s += ',{"name":"motion.eval_ease","description":"Read-only evaluator for Anime v4 easing curves (inOutCubic, outElastic, outBounce, cubicBezier(...), spring(...), steps(n)), perceptual spring settling time, and 1D/2D grid staggers (escalates to mutating if out_svg is supplied).","inputSchema":{"type":"object","properties":{"ease":{"type":"string"},"samples":{"type":"integer"},"stagger_count":{"type":"integer"},"stagger_step":{"type":"number"},"stagger_from":{"type":"string"},"grid_cols":{"type":"integer"},"grid_rows":{"type":"integer"},"axis":{"type":"string"},"out_svg":{"type":"string"}}}}'
    s += ',{"name":"motion.path_morph","description":"Read-only arc-length MotionPath2D sampler, uniform-arclength polyline shape morpher (circle/square/hexagon/star/triangle), and drawable stroke-range [start_t, end_t] slicer (escalates if out_svg is supplied).","inputSchema":{"type":"object","properties":{"from_shape":{"type":"string"},"to_shape":{"type":"string"},"t":{"type":"number"},"start_t":{"type":"number"},"end_t":{"type":"number"},"samples":{"type":"integer"},"out_svg":{"type":"string"}}}}'
    s += ',{"name":"motion.timeline_bake","description":"Builds and evaluates a composable multi-track AnimeTimeline with labels, relative positions (+=, -=, <<), looping, alternate (yoyo), and replace/additive composition, persisting it in Studio.","inputSchema":{"type":"object","properties":{"name":{"type":"string"},"tracks":{"type":"array"},"eval_time_s":{"type":"number"},"target_id":{"type":"string"},"property":{"type":"string"}}}}'
    s += ',{"name":"motion.stagger_entities","description":"Applies a 1D or 2D grid-staggered Anime v4 TRS wave (elevation/scale with spring/elastic/bezier easing) to live Studio entities or spawns a staggered 3D grid with Undo/Redo.","inputSchema":{"type":"object","properties":{"grid_cols":{"type":"integer"},"grid_rows":{"type":"integer"},"spacing_m":{"type":"number"},"ease":{"type":"string"},"from":{"type":"string"},"axis":{"type":"string"},"step_s":{"type":"number"},"duration_s":{"type":"number"},"eval_time_s":{"type":"number"},"amplitude_y":{"type":"number"},"spawn_grid":{"type":"boolean"}}}}'
    return s^


@no_inline
def dispatch_mcp_motion_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    mut studio: FlintStudioState,
) -> Tuple[Bool, Bool, String]:
    """Dispatches `motion.*` MCP tools; returns `(handled, is_error, result_json)`."""
    if not tool_name.startswith("motion."):
        return (False, False, "")

    _ensure_motion_session(studio)
    var mopt = studio.app.resources.get_ptr_mut[MotionStudioSession]()
    if not mopt:
        return (True, True, '{"ok":false,"error":"MotionStudioSession resource unavailable"}')

    if tool_name == "motion.eval_ease":
        var ease_s = doc.text(doc.object_get(args_node, "ease"), "outElastic") if args_node >= 0 else String("outElastic")
        var samples = max(3, min(128, Int(doc.number(doc.object_get(args_node, "samples"), 11.0) if args_node >= 0 else 11.0)))
        var st_n = max(0, min(256, Int(doc.number(doc.object_get(args_node, "stagger_count"), 0.0) if args_node >= 0 else 0.0)))
        var st_step = Float32(doc.number(doc.object_get(args_node, "stagger_step"), 0.08) if args_node >= 0 else 0.08)
        var st_from = doc.text(doc.object_get(args_node, "stagger_from"), "first") if args_node >= 0 else String("first")
        var gcols = max(0, Int(doc.number(doc.object_get(args_node, "grid_cols"), 0.0) if args_node >= 0 else 0.0))
        var grows = max(0, Int(doc.number(doc.object_get(args_node, "grid_rows"), 0.0) if args_node >= 0 else 0.0))
        var axis_s = doc.text(doc.object_get(args_node, "axis"), "both") if args_node >= 0 else String("both")
        var raw_svg = doc.text(doc.object_get(args_node, "out_svg"), "") if args_node >= 0 else String("")

        var spec = parse_ease(ease_s)
        var vals = String("[")
        for i in range(samples):
            if i > 0:
                vals += ","
            var t = Float32(i) / Float32(samples - 1)
            vals += String(Float64(eval_ease(spec, t)))
        vals += "]"

        var stag_json = String("[]")
        if st_n > 0:
            var scfg = StaggerConfig(
                st_step,
                Float32(0.0),
                _stagger_from_mode(st_from),
                0,
                gcols,
                grows,
                _stagger_axis(axis_s),
                spec,
            )
            var st_vals = compute_stagger(st_n, scfg)
            stag_json = String("[")
            for i in range(len(st_vals)):
                if i > 0:
                    stag_json += ","
                stag_json += String(Float64(st_vals[i]))
            stag_json += "]"

        var wrote_svg = False
        if raw_svg.byte_length() > 0:
            try:
                var safe_svg = sanitize_output_path(workspace_root, raw_svg)
                wrote_svg = _write_motion_text(safe_svg, render_ease_svg(ease_s, spec))
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var out = (
            '{"ok":true,"ease":' + json_quote(ease_s)
            + ',"settling_duration_s":' + String(Float64(spec.spring.settling_duration_s))
            + ',"values":' + vals
            + ',"stagger":' + stag_json
            + ',"wrote_svg":' + ("true" if wrote_svg else "false") + "}"
        )
        return (True, False, out^)

    if tool_name == "motion.path_morph":
        var from_s = doc.text(doc.object_get(args_node, "from_shape"), "square") if args_node >= 0 else String("square")
        var to_s = doc.text(doc.object_get(args_node, "to_shape"), "star") if args_node >= 0 else String("star")
        var t = Float32(doc.number(doc.object_get(args_node, "t"), 0.5) if args_node >= 0 else 0.5)
        var start_t = Float32(doc.number(doc.object_get(args_node, "start_t"), 0.0) if args_node >= 0 else 0.0)
        var end_t = Float32(doc.number(doc.object_get(args_node, "end_t"), 1.0) if args_node >= 0 else 1.0)
        var samples = max(8, min(128, Int(doc.number(doc.object_get(args_node, "samples"), 32.0) if args_node >= 0 else 32.0)))
        var raw_svg = doc.text(doc.object_get(args_node, "out_svg"), "") if args_node >= 0 else String("")

        var a = _shape_by_name(from_s)
        var b = _shape_by_name(to_s)
        var morphed = morph_polyline(a, b, t, samples)
        var sliced = slice_drawable_path(morphed, start_t, end_t, samples)
        var mp = MotionPath2D(morphed)
        var mid = mp.sample(Float32(0.5))

        var wrote_svg = False
        if raw_svg.byte_length() > 0:
            try:
                var safe_svg = sanitize_output_path(workspace_root, raw_svg)
                var d = String("M ")
                for i in range(len(sliced)):
                    if i > 0:
                        d += " L "
                    d += String(Float64(sliced[i].x + Float32(150.0))) + " " + String(Float64(sliced[i].y + Float32(150.0)))
                var svg = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n'
                    + '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">'
                    + '<rect width="100%" height="100%" fill="#0F1117"/>'
                    + '<path d="' + d + '" fill="none" stroke="#38BDF8" stroke-width="2.5"/>'
                    + "</svg>\n"
                )
                wrote_svg = _write_motion_text(safe_svg, svg)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var out = (
            '{"ok":true,"from_shape":' + json_quote(from_s)
            + ',"to_shape":' + json_quote(to_s)
            + ',"t":' + String(Float64(t))
            + ',"morphed_points":' + String(len(morphed))
            + ',"sliced_points":' + String(len(sliced))
            + ',"path_length":' + String(Float64(mp.total_length))
            + ',"midpoint":[' + String(Float64(mid[0].x)) + "," + String(Float64(mid[0].y)) + "]"
            + ',"mid_tangent_rad":' + String(Float64(mid[1]))
            + ',"wrote_svg":' + ("true" if wrote_svg else "false") + "}"
        )
        return (True, False, out^)

    if tool_name == "motion.timeline_bake":
        var tl_name = doc.text(doc.object_get(args_node, "name"), "studio_timeline") if args_node >= 0 else String("studio_timeline")
        var eval_t = Float32(doc.number(doc.object_get(args_node, "eval_time_s"), 0.5) if args_node >= 0 else 0.5)
        var q_target = doc.text(doc.object_get(args_node, "target_id"), "hero") if args_node >= 0 else String("hero")
        var q_prop = doc.text(doc.object_get(args_node, "property"), "y") if args_node >= 0 else String("y")
        var tl = AnimeTimeline(tl_name)
        var tracks_node = doc.object_get(args_node, "tracks") if args_node >= 0 else -1
        if tracks_node >= 0 and doc.array_size(tracks_node) > 0:
            for i in range(doc.array_size(tracks_node)):
                var tn = doc.at(tracks_node, i)
                var lbl = doc.text(doc.object_get(tn, "label"), "")
                if lbl.byte_length() > 0:
                    tl.add_label(lbl)
                var tgt = doc.text(doc.object_get(tn, "target_id"), q_target)
                var prop = doc.text(doc.object_get(tn, "property"), q_prop)
                var fv = Float32(doc.number(doc.object_get(tn, "from"), 0.0))
                var tv = Float32(doc.number(doc.object_get(tn, "to"), 1.0))
                var dur = Float32(doc.number(doc.object_get(tn, "duration_s"), 0.5))
                var ease_s = doc.text(doc.object_get(tn, "ease"), "outCubic")
                var pos_s = doc.text(doc.object_get(tn, "position"), "")
                var loops = Int(doc.number(doc.object_get(tn, "loop_count"), 1.0))
                var alt = doc.boolean(doc.object_get(tn, "alternate"), False)
                var comp_s = doc.text(doc.object_get(tn, "composition"), "replace")
                var comp = COMP_ADDITIVE if comp_s == "additive" else COMP_REPLACE
                tl.add(tgt, prop, fv, tv, dur, parse_ease(ease_s), pos_s, loops, alt, comp)
        else:
            tl.add_label("intro", Float32(0.0))
            tl.add(q_target, q_prop, Float32(0.0), Float32(2.0), Float32(0.6), parse_ease("outCubic"), "intro")
            tl.add(q_target, q_prop, Float32(0.0), Float32(0.5), Float32(0.4), parse_ease("outElastic"), "-=0.3", 1, False, COMP_ADDITIVE)

        var sampled = tl.eval_property(q_target, q_prop, eval_t)
        var dur_total = tl.duration_s()
        var n_tracks = len(tl.tracks)
        ref sess = mopt.value()[unsafe_offset=0]
        sess.timeline = tl^
        sess.revision += 1

        var out = (
            '{"ok":true,"name":' + json_quote(tl_name)
            + ',"track_count":' + String(n_tracks)
            + ',"duration_s":' + String(Float64(dur_total))
            + ',"eval_time_s":' + String(Float64(eval_t))
            + ',"value":' + String(Float64(sampled)) + "}"
        )
        return (True, False, out^)

    if tool_name == "motion.stagger_entities":
        var cols = max(1, min(12, Int(doc.number(doc.object_get(args_node, "grid_cols"), 4.0) if args_node >= 0 else 4.0)))
        var rows = max(1, min(12, Int(doc.number(doc.object_get(args_node, "grid_rows"), 4.0) if args_node >= 0 else 4.0)))
        var spacing = Float32(doc.number(doc.object_get(args_node, "spacing_m"), 1.2) if args_node >= 0 else 1.2)
        var ease_s = doc.text(doc.object_get(args_node, "ease"), "outElastic") if args_node >= 0 else String("outElastic")
        var from_s = doc.text(doc.object_get(args_node, "from"), "center") if args_node >= 0 else String("center")
        var axis_s = doc.text(doc.object_get(args_node, "axis"), "both") if args_node >= 0 else String("both")
        var step_s = Float32(doc.number(doc.object_get(args_node, "step_s"), 0.08) if args_node >= 0 else 0.08)
        var dur_s = Float32(doc.number(doc.object_get(args_node, "duration_s"), 0.6) if args_node >= 0 else 0.6)
        var eval_t = Float32(doc.number(doc.object_get(args_node, "eval_time_s"), 0.35) if args_node >= 0 else 0.35)
        var amp_y = Float32(doc.number(doc.object_get(args_node, "amplitude_y"), 1.5) if args_node >= 0 else 1.5)
        var spawn_grid = doc.boolean(doc.object_get(args_node, "spawn_grid"), True) if args_node >= 0 else True

        var total = cols * rows
        var ease_spec = parse_ease(ease_s)
        var scfg = StaggerConfig(
            step_s,
            Float32(0.0),
            _stagger_from_mode(from_s),
            0,
            cols,
            rows,
            _stagger_axis(axis_s),
            parse_ease("linear"),
        )
        var delays = compute_stagger(total, scfg)
        var tl = AnimeTimeline("stagger_grid_wave")
        var spawned = 0
        var max_y = Float32(0.0)
        for i in range(total):
            var cx = Float32(i % cols) - Float32(cols - 1) * Float32(0.5)
            var cz = Float32(i // cols) - Float32(rows - 1) * Float32(0.5)
            var tid = "wave_" + String(i)
            tl.add(tid, "y", Float32(0.0), amp_y, dur_s, ease_spec, String(Float64(delays[i])))
            var y_val = tl.eval_property(tid, "y", eval_t)
            if y_val > max_y:
                max_y = y_val
            if spawn_grid:
                var col_t = Float32(i) / Float32(max(1, total - 1))
                var eid = studio.spawn_entity(
                    name=tid,
                    position=Vec3(cx * spacing, y_val, cz * spacing),
                    collider_half_extents=Vec3(0.35, 0.35, 0.35),
                    base_color=Vec3(Float32(0.25) + col_t * Float32(0.65), Float32(0.55), Float32(0.90) - col_t * Float32(0.45)),
                    roughness=Float32(0.35),
                    metallic=Float32(0.15),
                    record_undo=True,
                )
                if eid >= 0:
                    spawned += 1

        var dur_total = tl.duration_s()
        ref sess = mopt.value()[unsafe_offset=0]
        sess.timeline = tl^
        sess.revision += 1

        var out = (
            '{"ok":true,"total_targets":' + String(total)
            + ',"spawned_entities":' + String(spawned)
            + ',"timeline_duration_s":' + String(Float64(dur_total))
            + ',"eval_time_s":' + String(Float64(eval_t))
            + ',"max_elevation_y":' + String(Float64(max_y)) + "}"
        )
        return (True, False, out^)

    return (False, False, "")
