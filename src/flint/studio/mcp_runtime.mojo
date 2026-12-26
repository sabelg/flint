"""Flint Studio MCP v2 Runtime, PIE, Physics, NavMesh, Playtest & Tweaks Handlers
(`flint.studio.mcp_runtime`).

Extracted out of `studio_mcp_handlers.mojo` (`#089`) to isolate deterministic physics/nav/anim/audio
queries, PIE control & input injection, headless 100x playtesting + FlintGym RL rollouts,
F6 tweaks, undo/redo, compiler diagnostics, and web publish helpers.
"""
from std.collections import Dict
from std.math import (
    abs,
    cos,
    isfinite,
    max,
    min,
    sin,
    sqrt,
)
from flint.anim.plugin import (
    AnimAssetCache,
    AnimatorComponent,
    SkeletonComponent,
)
from flint.assets.checkpoint import pack_checkpoint_lz4
from flint.assets.image import encode_png
from flint.assets.json import (
    JsonDocument,
    parse_json,
)
from flint.assets.json_write import json_quote
from flint.assets.server import AssetServer
from flint.audio.server import (
    BUS_SFX,
    AudioServer,
)
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.core.replay import (
    ReplayBlob,
    encode_checks,
    encode_header,
    write_input,
)
from flint.core.serial import BlobWriter
from flint.devtools.job_runner import (
    JOB_KIND_TASK,
    JobRunner,
)
from flint.devtools.mcp_transport import (
    MAX_MCP_INLINE_IMAGE_BYTES,
    _S_IFMT,
    _first_str_arg,
    _fmt_json_f64,
    _fmt_vec3_json,
    _lstat_mode_uid,
    _parse_finite_f32_arg,
    _parse_strict_json_int,
    _parse_vec3_arg,
    _sanitize_workspace_path,
    _sanitize_workspace_rel_and_abs,
    sanitize_output_path,
)
from flint.devtools.problems import (
    DIAG_ERROR,
    DIAG_SRC_TEST,
    DIAG_WARNING,
    Diagnostic,
    ProblemFilter,
    ProblemStore,
    severity_label,
    source_label,
)
from flint.devtools.tweaks import (
    TWEAK_ACTION,
    TWEAK_CHOICE,
    TWEAK_INTEGER,
    TWEAK_NUMBER,
    TWEAK_TOGGLE,
    TweakPanel,
)
from flint.input.input_map import (
    ACTION_AXIS1D,
    ACTION_AXIS2D,
    ACTION_BOOL,
    BIND_KEY,
    InputMap,
)
from flint.input.plugin import InputStateResource
from flint.ml.flintgym import (
    GYM_V2_3DOF_OBS_DIM,
    GYM_V2_ACT_DIM,
    GYM_V2_HIDDEN,
    BatchedColliderSpec,
    GpuFeatherstoneBatchedWorld,
    NeuralPolicyComponent,
)
from flint.studio.flintgym_panel import FlintGymPanelState
from flint.nav.plugin import NavPluginStateResource
from flint.physics.plugin import CharacterControllerComponent
from flint.physics.world import (
    TRIGGER_ENTER,
    TRIGGER_EXIT,
    TRIGGER_STAY,
)
from flint.platform.os import (
    get_time,
    make_dirs,
    parent_directory,
    write_bytes,
)
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.render_world import ScalableRenderer
from flint.render.simd_canvas import SimdCanvas
from flint.studio.agent_critic import AgentCritic
from flint.studio.studio_app import (
    PIE_PAUSED,
    PIE_PLAYING,
    PIE_STOPPED,
    FlintStudioState,
)
from flint.studio.mcp_art import (
    _blit_pixels_into_canvas,
    _entity_world_aabb,
)
from flint.studio.mcp_ecs import _resolve_entity_ref

def _tweak_kind_name(kind: Int) -> String:
    if kind == TWEAK_NUMBER:
        return "number"
    if kind == TWEAK_INTEGER:
        return "integer"
    if kind == TWEAK_TOGGLE:
        return "toggle"
    if kind == TWEAK_CHOICE:
        return "choice"
    if kind == TWEAK_ACTION:
        return "action"
    return "unknown"


def _append_tweaks_from_panel(
    panel: TweakPanel,
    source_tag: String,
    group_filter: String,
    mut seen_names: List[String],
    mut items_json: String,
    mut count: Int,
):
    for i in range(len(panel.tweaks)):
        ref t = panel.tweaks[i]
        if t.name in seen_names:
            continue
        var grp = t.group()
        if group_filter.byte_length() > 0 and grp != group_filter:
            continue
        seen_names.append(t.name)
        if count > 0:
            items_json += ","
        var opts_json = String("[")
        for oi in range(len(t.options)):
            if oi > 0:
                opts_json += ","
            opts_json += json_quote(t.options[oi])
        opts_json += "]"
        items_json += (
            '{"name":' + json_quote(t.name)
            + ',"group":' + json_quote(grp)
            + ',"kind":' + json_quote(_tweak_kind_name(t.kind))
            + ',"value":' + _fmt_json_f64(Float64(t.value))
            + ',"shown_value":' + json_quote(t.shown_value())
            + ',"default":' + _fmt_json_f64(Float64(t.default))
            + ',"min":' + _fmt_json_f64(Float64(t.min_value))
            + ',"max":' + _fmt_json_f64(Float64(t.max_value))
            + ',"step":' + _fmt_json_f64(Float64(t.step))
            + ',"options":' + opts_json
            + ',"dirty":' + ("true" if t.dirty else "false")
            + ',"source":' + json_quote(source_tag) + "}"
        )
        count += 1


@no_inline
def _tool_tweaks_list(doc: JsonDocument, args_node: Int, studio: FlintStudioState) -> Tuple[Bool, String]:
    var group_filter = doc.text(doc.object_get(args_node, "group") if args_node >= 0 else -1, "")
    var items_json = String("[")
    var seen = List[String]()
    var cnt = 0
    var res_tp = studio.app.resources.get_ptr[TweakPanel]()
    if res_tp:
        _append_tweaks_from_panel(res_tp.value()[unsafe_offset=0], "world_resource", group_filter, seen, items_json, cnt)
    _append_tweaks_from_panel(studio.pie_tweaks, "studio_pie", group_filter, seen, items_json, cnt)
    items_json += "]"
    var rev = res_tp.value()[unsafe_offset=0].revision if res_tp else studio.pie_tweaks.revision
    return (
        False,
        '{"ok":true,"count":' + String(cnt)
        + ',"revision":' + String(rev)
        + ',"tweaks":' + items_json + "}",
    )



@no_inline
def _tool_tweaks_set(
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    var tname = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "")
    if tname.byte_length() == 0:
        return (True, '{"ok":false,"error":"tweak name string is required"}')
    var do_reset = doc.boolean(doc.object_get(args_node, "reset") if args_node >= 0 else -1, False)
    var do_press = doc.boolean(doc.object_get(args_node, "press") if args_node >= 0 else -1, False)
    var do_save = doc.boolean(doc.object_get(args_node, "save") if args_node >= 0 else -1, False)
    var val_node = doc.object_get(args_node, "value") if args_node >= 0 else -1

    var res_tp = studio.app.resources.get_ptr_mut[TweakPanel]()
    var in_res = Bool(res_tp) and res_tp.value()[unsafe_offset=0].find(tname) >= 0
    var in_pie = studio.pie_tweaks.find(tname) >= 0
    if not in_res and not in_pie:
        return (True, '{"ok":false,"error":' + json_quote("unknown tweak: " + tname) + "}")

    var updated_ok = False
    var out_val = Float32(0.0)
    var out_shown = String("")
    var out_rev = 0

    # Apply helper over whichever panel owns the tweak (world resource takes precedence, mirrored to pie_tweaks if present)
    for pass_i in range(2):
        if pass_i == 0 and not in_res:
            continue
        if pass_i == 1 and not in_pie:
            continue
        var tp_ptr = Int(res_tp.value()) if pass_i == 0 else Int(Pointer(to=studio.pie_tweaks))
        ref tp = Pointer[TweakPanel, MutAnyOrigin](unsafe_from_address=tp_ptr)[unsafe_offset=0]
        var idx = tp.find(tname)
        if idx < 0:
            continue
        var kind = tp.tweaks[idx].kind
        if do_reset:
            tp.reset(tname)
            updated_ok = True
        elif do_press or kind == TWEAK_ACTION:
            if kind != TWEAK_ACTION:
                return (True, '{"ok":false,"error":"press=true is only valid for action tweaks"}')
            tp.press(tname)
            updated_ok = True
        else:
            if val_node < 0:
                return (True, '{"ok":false,"error":"value, press, or reset is required"}')
            var knd = doc.nodes[val_node].kind
            if kind == TWEAK_TOGGLE and knd == 1:
                updated_ok = tp.set_index(idx, Float32(1.0) if doc.boolean(val_node) else Float32(0.0))
            elif kind == TWEAK_CHOICE and knd == 3:
                var opt_s = doc.text(val_node, "")
                var picked = -1
                for oi in range(len(tp.tweaks[idx].options)):
                    if tp.tweaks[idx].options[oi] == opt_s:
                        picked = oi
                        break
                if picked < 0:
                    return (True, '{"ok":false,"error":' + json_quote("invalid choice option: " + opt_s) + "}")
                updated_ok = tp.set_index(idx, Float32(picked))
            elif knd == 2:
                var fr = _parse_finite_f32_arg(doc, val_node, Float32(0.0))
                if not fr[0]:
                    return (True, '{"ok":false,"error":"non-finite tweak value"}')
                updated_ok = tp.set_index(idx, fr[1])
            else:
                return (True, '{"ok":false,"error":"incompatible value type for tweak"}')
        out_val = tp.tweaks[idx].value
        out_shown = tp.tweaks[idx].shown_value()
        out_rev = tp.revision
        if do_save:
            try:
                var save_p = sanitize_output_path(workspace_root, tp.path if tp.path.byte_length() > 0 else String("tweaks.cfg"))
                tp.path = save_p
                _ = tp.save()
            except:
                pass

    if not updated_ok:
        return (True, '{"ok":false,"error":"failed to update tweak"}')
    return (
        False,
        '{"ok":true,"name":' + json_quote(tname)
        + ',"value":' + _fmt_json_f64(Float64(out_val))
        + ',"shown_value":' + json_quote(out_shown)
        + ',"revision":' + String(out_rev)
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
    )



@no_inline
def _tool_pie_inject_input(doc: JsonDocument, args_node: Int, mut studio: FlintStudioState) -> Tuple[Bool, String]:
    if studio.pie.mode == PIE_STOPPED:
        return (True, '{"ok":false,"error":"pie.inject_input requires an active PIE session (PIE is stopped)"}')
    var action = doc.text(doc.object_get(args_node, "action") if args_node >= 0 else -1, "")
    var pressed = doc.boolean(doc.object_get(args_node, "pressed") if args_node >= 0 else -1, True)
    var a1_node = doc.object_get(args_node, "axis_1d") if args_node >= 0 else -1
    var a2_node = doc.object_get(args_node, "axis_2d") if args_node >= 0 else -1
    var key_node = doc.object_get(args_node, "key") if args_node >= 0 else -1
    var mb_node = doc.object_get(args_node, "mouse_button") if args_node >= 0 else -1
    var md_node = doc.object_get(args_node, "mouse_delta") if args_node >= 0 else -1
    var hold_ticks = max(1, min(600, doc.integer(doc.object_get(args_node, "hold_ticks") if args_node >= 0 else -1, 1)))
    var do_step = doc.boolean(doc.object_get(args_node, "step_ticks") if args_node >= 0 else -1, True)

    var has_a1 = a1_node >= 0
    var a1_val = Float32(0.0)
    if has_a1:
        var a1r = _parse_finite_f32_arg(doc, a1_node, Float32(0.0))
        if not a1r[0]:
            return (True, '{"ok":false,"error":"invalid axis_1d"}')
        a1_val = a1r[1]

    var has_a2 = a2_node >= 0
    var a2_x = Float32(0.0)
    var a2_y = Float32(0.0)
    if has_a2:
        if doc.nodes[a2_node].kind != 4 or doc.array_size(a2_node) != 2:
            return (True, '{"ok":false,"error":"axis_2d must be a 2-element numeric array [x, y]"}')
        var r0 = _parse_finite_f32_arg(doc, doc.at(a2_node, 0), Float32(0.0))
        var r1 = _parse_finite_f32_arg(doc, doc.at(a2_node, 1), Float32(0.0))
        if not (r0[0] and r1[0]):
            return (True, '{"ok":false,"error":"axis_2d values must be finite numbers"}')
        a2_x = r0[1]
        a2_y = r1[1]

    var key_code = -1
    if key_node >= 0:
        var kp = _parse_strict_json_int(doc, key_node)
        if not kp[0] or kp[1] < 0 or kp[1] >= 512:
            return (True, '{"ok":false,"error":"key must be an integer in 0..511"}')
        key_code = kp[1]

    var mouse_btn = -1
    if mb_node >= 0:
        var mp = _parse_strict_json_int(doc, mb_node)
        if not mp[0] or mp[1] < 0 or mp[1] > 2:
            return (True, '{"ok":false,"error":"mouse_button must be 0, 1, or 2"}')
        mouse_btn = mp[1]

    var has_md = md_node >= 0
    var mdx = Float32(0.0)
    var mdy = Float32(0.0)
    if has_md:
        if doc.nodes[md_node].kind != 4 or doc.array_size(md_node) != 2:
            return (True, '{"ok":false,"error":"mouse_delta must be [dx, dy]"}')
        mdx = _parse_finite_f32_arg(doc, doc.at(md_node, 0), Float32(0.0))[1]
        mdy = _parse_finite_f32_arg(doc, doc.at(md_node, 1), Float32(0.0))[1]

    if action.byte_length() == 0 and key_code < 0 and mouse_btn < 0 and not has_md:
        return (True, '{"ok":false,"error":"at least one of action, key, mouse_button, or mouse_delta is required"}')

    if not studio.app.resources.has[InputStateResource]():
        studio.app.insert_resource[InputStateResource](InputStateResource())
    if not studio.app.resources.has[InputMap]():
        studio.app.insert_resource[InputMap](InputMap())

    var ticks_adv = 0
    var dt = Float32(1.0 / 60.0)
    var loops = hold_ticks if do_step else 1
    for tk in range(loops):
        _inject_pie_input_frame(
            studio,
            action,
            pressed,
            has_a1,
            a1_val,
            has_a2,
            a2_x,
            a2_y,
            key_code,
            mouse_btn,
            has_md,
            mdx,
            mdy,
            is_first=(tk == 0),
            dt=dt,
        )
        if do_step:
            ticks_adv += studio.pie_step(1, dt)

    return (
        False,
        '{"ok":true,"action":' + json_quote(action)
        + ',"pressed":' + ("true" if pressed else "false")
        + ',"hold_ticks":' + String(hold_ticks)
        + ',"ticks_advanced":' + String(ticks_adv)
        + ',"pie_ticks_simulated":' + String(studio.pie.ticks_simulated)
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
    )



@no_inline
def _tool_pie_run_playtest(
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    suppress_stdio_on_gpu_init: Bool,
    mut trigger_event_cursor: Int,
    mut diagnostics_store: ProblemStore,
    mut inline_png_out: List[UInt8],
    mut studio: FlintStudioState,
    has_renderer: Bool = False,
    ren_ptr: Int = 0,
) -> Tuple[Bool, String]:
    if studio.pie.mode != PIE_STOPPED:
        return (True, '{"ok":false,"error":"pie.run_playtest requires PIE to be stopped so it can run an isolated session and restore cleanly"}')
    var max_ticks = max(1, min(6000, doc.integer(doc.object_get(args_node, "max_ticks") if args_node >= 0 else -1, 300)))
    var dt_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "dt") if args_node >= 0 else -1, Float32(1.0 / 60.0))
    if not dt_r[0] or dt_r[1] <= Float32(0.0):
        return (True, '{"ok":false,"error":"dt must be a positive finite number"}')
    var dt = max(Float32(0.001), min(Float32(0.1), dt_r[1]))
    var seed = max(1, doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 1))
    var move_speed = max(
        Float32(0.25),
        min(Float32(30.0), _parse_finite_f32_arg(doc, doc.object_get(args_node, "move_speed") if args_node >= 0 else -1, Float32(4.0))[1]),
    )
    var raw_mode = String(doc.text(doc.object_get(args_node, "mode") if args_node >= 0 else -1, "").strip()).lower()
    var cap_on_fail = doc.boolean(doc.object_get(args_node, "capture_on_failure") if args_node >= 0 else -1, True)
    var inline_img = doc.boolean(doc.object_get(args_node, "inline_image") if args_node >= 0 else -1, False)

    var raw_replay_path = doc.text(doc.object_get(args_node, "replay_path") if args_node >= 0 else -1, "build/playtest_repro.flrp")
    var replay_abs = String("")
    if raw_replay_path.byte_length() > 0:
        try:
            replay_abs = sanitize_output_path(workspace_root, raw_replay_path)
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected replay_path: " + String(e)) + "}")

    # Resolve player entity before starting PIE
    var player_eid = _resolve_entity_ref(studio, doc, args_node, "player_entity_id", "player_editor_id")
    var player_name_req = doc.text(doc.object_get(args_node, "player_name") if args_node >= 0 else -1, "")
    if player_eid < 0 and player_name_req.byte_length() > 0:
        for i in range(len(studio.entities)):
            if studio.entities[i].alive and studio.entities[i].name == player_name_req:
                player_eid = i
                break
    if player_eid < 0:
        for i in range(len(studio.entities)):
            if studio.entities[i].alive and FlintStudioState._ascii_lower(studio.entities[i].name).find("player").or_else(-1) >= 0:
                player_eid = i
                break
    if player_eid < 0:
        for i in range(len(studio.entities)):
            if studio.entities[i].alive and studio.entities[i].mass > Float32(0.0):
                player_eid = i
                break
    if player_eid < 0:
        for i in range(len(studio.entities)):
            if studio.entities[i].alive:
                player_eid = i
                break

    # Resolve goal position for navigate_to mode
    var has_goal = False
    var goal_pos = Vec3()
    var goal_eid = _resolve_entity_ref(studio, doc, args_node, "goal_entity_id", "goal_editor_id")
    if goal_eid >= 0 and studio.is_alive_id(goal_eid):
        goal_pos = studio.entities[goal_eid].translation
        has_goal = True
    else:
        var gn = doc.object_get(args_node, "goal") if args_node >= 0 else -1
        if gn < 0 and args_node >= 0:
            gn = doc.object_get(args_node, "goal_position")
        if gn >= 0:
            var gr = _parse_vec3_arg(doc, gn, Vec3())
            if gr[0]:
                goal_pos = gr[1]
                has_goal = True

    var script_node = doc.object_get(args_node, "script") if args_node >= 0 else -1
    var mode = raw_mode
    if mode.byte_length() == 0:
        if has_goal:
            mode = String("navigate_to")
        elif script_node >= 0:
            mode = String("scripted")
        else:
            mode = String("scripted")

    # Parse invariants
    var inv_node = doc.object_get(args_node, "invariants") if args_node >= 0 else -1
    var check_fall = False
    var min_fall_y = Float32(-10.0)
    var check_nan = True
    var check_pen = False
    var max_pen_m = Float32(0.15)
    var check_stuck = False
    var stuck_limit = 60
    var check_trigger = False
    var trig_target_name = String("")
    var trig_target_eid = -1
    var trig_within_ticks = max_ticks
    var check_comp = False
    var comp_eid = -1
    var comp_name = String("")
    var comp_field = String("")
    var comp_op = String("==")
    var comp_val_num = Float64(0.0)
    var comp_val_is_num = False
    var comp_val_str = String("")

    if inv_node >= 0 and doc.nodes[inv_node].kind == 5:
        var fy_n = doc.object_get(inv_node, "no_fall_below_y")
        if fy_n >= 0:
            var fyr = _parse_finite_f32_arg(doc, fy_n, Float32(-10.0))
            if fyr[0]:
                check_fall = True
                min_fall_y = fyr[1]
        check_nan = doc.boolean(doc.object_get(inv_node, "no_nan_state"), True)
        var mp_n = doc.object_get(inv_node, "max_penetration_m")
        if mp_n >= 0:
            var mpr = _parse_finite_f32_arg(doc, mp_n, Float32(0.15))
            if mpr[0]:
                check_pen = True
                max_pen_m = max(Float32(0.001), mpr[1])
        var st_n = doc.object_get(inv_node, "stagnation_stuck_ticks")
        if st_n >= 0:
            var stp = _parse_strict_json_int(doc, st_n)
            if stp[0] and stp[1] > 0:
                check_stuck = True
                stuck_limit = stp[1]
        var tr_n = doc.object_get(inv_node, "trigger_reached")
        if tr_n >= 0:
            check_trigger = True
            if doc.nodes[tr_n].kind == 3:
                trig_target_name = doc.text(tr_n, "")
            elif doc.nodes[tr_n].kind == 5:
                trig_target_name = doc.text(doc.object_get(tr_n, "name"), "")
                trig_target_eid = _resolve_entity_ref(studio, doc, tr_n, "entity_id", "editor_id")
                trig_within_ticks = max(1, doc.integer(doc.object_get(tr_n, "within_ticks"), max_ticks))
        var cc_n = doc.object_get(inv_node, "component_check")
        if cc_n >= 0 and doc.nodes[cc_n].kind == 5:
            comp_eid = _resolve_entity_ref(studio, doc, cc_n, "entity_id", "editor_id")
            if comp_eid < 0:
                comp_eid = player_eid
            comp_name = doc.text(doc.object_get(cc_n, "component"), "")
            comp_field = doc.text(doc.object_get(cc_n, "field"), "")
            comp_op = doc.text(doc.object_get(cc_n, "op"), "==")
            var cv_n = doc.object_get(cc_n, "value")
            if cv_n >= 0 and comp_name.byte_length() > 0 and comp_field.byte_length() > 0:
                check_comp = True
                if doc.nodes[cv_n].kind == 2:
                    comp_val_is_num = True
                    comp_val_num = doc.nodes[cv_n].number
                else:
                    comp_val_str = doc.text(cv_n, "")

    # Parse scripted actions into flat arrays for zero-overhead 100x-realtime stepping
    var sc_start = List[Int]()
    var sc_end = List[Int]()
    var sc_action = List[String]()
    var sc_pressed = List[Bool]()
    var sc_has_a1 = List[Bool]()
    var sc_a1 = List[Float32]()
    var sc_has_a2 = List[Bool]()
    var sc_a2x = List[Float32]()
    var sc_a2y = List[Float32]()
    var sc_key = List[Int]()
    var sc_has_vel = List[Bool]()
    var sc_vel = List[Vec3]()
    if script_node >= 0 and doc.nodes[script_node].kind == 4:
        for si in range(doc.array_size(script_node)):
            var sn = doc.at(script_node, si)
            if sn < 0 or doc.nodes[sn].kind != 5:
                continue
            var st_t = max(0, doc.integer(doc.object_get(sn, "start_tick"), 0))
            var ht_t = max(1, doc.integer(doc.object_get(sn, "hold_ticks"), 1))
            sc_start.append(st_t)
            sc_end.append(st_t + ht_t)
            sc_action.append(doc.text(doc.object_get(sn, "action"), ""))
            sc_pressed.append(doc.boolean(doc.object_get(sn, "pressed"), True))
            var a1n = doc.object_get(sn, "axis_1d")
            sc_has_a1.append(a1n >= 0)
            sc_a1.append(_parse_finite_f32_arg(doc, a1n, Float32(0.0))[1])
            var a2n = doc.object_get(sn, "axis_2d")
            var ok_a2 = a2n >= 0 and doc.nodes[a2n].kind == 4 and doc.array_size(a2n) == 2
            sc_has_a2.append(ok_a2)
            sc_a2x.append(_parse_finite_f32_arg(doc, doc.at(a2n, 0), Float32(0.0))[1] if ok_a2 else Float32(0.0))
            sc_a2y.append(_parse_finite_f32_arg(doc, doc.at(a2n, 1), Float32(0.0))[1] if ok_a2 else Float32(0.0))
            sc_key.append(doc.integer(doc.object_get(sn, "key"), -1))
            var vn = doc.object_get(sn, "velocity")
            var vr = _parse_vec3_arg(doc, vn, Vec3())
            sc_has_vel.append(vn >= 0 and vr[0])
            sc_vel.append(vr[1])

    # Start isolated cloned PIE session
    var t_start = get_time()
    if not studio.pie_play():
        return (True, '{"ok":false,"error":"pie_play failed to start isolated playtest"}')
    var pre_hash = studio.pie.pre_play_hash
    trigger_event_cursor = studio._pie_trigger_buffer.total_seq
    if not studio.app.resources.has[InputStateResource]():
        studio.app.insert_resource[InputStateResource](InputStateResource())
    if not studio.app.resources.has[InputMap]():
        studio.app.insert_resource[InputMap](InputMap())

    # Plan NavMesh waypoints if navigate_to / explore_reachable
    var nav_wps = List[Vec3]()
    var nav_wp_idx = 0
    if (mode == "navigate_to" or mode == "explore_reachable") and player_eid >= 0 and studio.is_alive_id(player_eid):
        var nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
        if not nav_opt or not nav_opt.value()[unsafe_offset=0].baked or nav_opt.value()[unsafe_offset=0].navmesh.poly_count() == 0:
            _ = studio.bake_navmesh()
            nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
        var start_p = studio.entities[player_eid].translation
        var tgt_p = goal_pos if has_goal else (start_p + Vec3(Float32(4.0), Float32(0.0), Float32(0.0)))
        if nav_opt and nav_opt.value()[unsafe_offset=0].navmesh.poly_count() > 0:
            var np = nav_opt.value()[unsafe_offset=0].navmesh.find_path(start_p, tgt_p, Float32(10.0))
            if np.found and len(np.waypoints) > 0:
                for wi in range(len(np.waypoints)):
                    nav_wps.append(np.waypoints[wi])
        if len(nav_wps) == 0:
            nav_wps.append(tgt_p)

    # FlintGym v2 Autonomous RL-Policy Playtesting (`mode == "rl_explorer"` / `"rl_adversarial"`)
    var is_rl_mode = mode == "rl_explorer" or mode == "rl_adversarial"
    var rl_arenas = max(4, min(256, doc.integer(doc.object_get(args_node, "rl_arenas") if args_node >= 0 else -1, 64)))
    var rl_ledge_max_h = max(
        Float32(0.5),
        min(
            Float32(12.0),
            _parse_finite_f32_arg(doc, doc.object_get(args_node, "max_reach_ledge_height_m") if args_node >= 0 else -1, Float32(2.2))[1],
        ),
    )
    var rl_policy_path = doc.text(doc.object_get(args_node, "policy_path") if args_node >= 0 else -1, "")
    var rl_policy_loaded = False
    var rl_res = _RlPlaytestRollout()
    if is_rl_mode:
        var rl_pol = NeuralPolicyComponent(GYM_V2_3DOF_OBS_DIM, GYM_V2_HIDDEN, GYM_V2_ACT_DIM)
        if rl_policy_path.byte_length() > 0:
            try:
                var pol_abs = _sanitize_workspace_path(workspace_root, rl_policy_path)
                rl_pol = NeuralPolicyComponent.load_safetensors(pol_abs)
                rl_policy_loaded = True
            except:
                rl_policy_loaded = False
        else:
            var fg_pol_opt = studio.app.resources.get_ptr[FlintGymPanelState]()
            if fg_pol_opt and fg_pol_opt.value()[unsafe_offset=0].policy_ready:
                rl_pol = fg_pol_opt.value()[unsafe_offset=0].policy.copy()
                rl_policy_loaded = True
        rl_res = _run_flintgym_rl_playtest_rollout(
            studio,
            player_eid,
            mode == "rl_adversarial",
            rl_arenas,
            max_ticks,
            dt,
            move_speed,
            seed,
            min_fall_y if check_fall else Float32(-10.0),
            max_pen_m if check_pen else Float32(0.15),
            rl_ledge_max_h,
            rl_pol,
        )

    # Prepare deterministic .flrp replay header + tick stream
    var meta_json = (
        '{"tool":"pie.run_playtest","mode":' + json_quote(mode)
        + ',"seed":' + String(seed)
        + ',"max_ticks":' + String(max_ticks)
        + ',"pre_hash":' + json_quote(String(pre_hash)) + "}"
    )
    var meta_bytes = List[UInt8](capacity=meta_json.byte_length())
    for b in meta_json.as_bytes():
        meta_bytes.append(b)
    var blobs = List[ReplayBlob]()
    blobs.append(ReplayBlob("playtest_meta.json", meta_bytes^))
    var replay_bytes = encode_header(0, 0, blobs)

    var violations = List[String]()
    var viol_diags = List[Diagnostic]()
    var trigger_hit = False
    var trigger_hit_tick = -1
    var nav_goal_reached = False
    var stuck_counter = 0
    var prev_player_pos = studio.entities[player_eid].translation if (player_eid >= 0 and studio.is_alive_id(player_eid)) else Vec3()
    var ticks_run = 0
    var has_plugin = studio.hot_reload_host.is_loaded()
    var fail_png_path = String("")
    var fail_inline_attached = False

    for tk in range(max_ticks):
        var actively_moving = False

        # Apply any active scripted entries for this tick
        for si in range(len(sc_start)):
            if tk >= sc_start[si] and tk < sc_end[si]:
                if sc_action[si].byte_length() > 0 or sc_key[si] >= 0:
                    _inject_pie_input_frame(
                        studio,
                        sc_action[si],
                        sc_pressed[si],
                        sc_has_a1[si],
                        sc_a1[si],
                        sc_has_a2[si],
                        sc_a2x[si],
                        sc_a2y[si],
                        sc_key[si],
                        -1,
                        False,
                        Float32(0.0),
                        Float32(0.0),
                        is_first=(tk == sc_start[si]),
                        dt=dt,
                    )
                    actively_moving = True
                if sc_has_vel[si] and player_eid >= 0 and studio.is_alive_id(player_eid):
                    var nd = studio.entities[player_eid].copy()
                    nd.translation = nd.translation + sc_vel[si] * dt
                    _ = studio.set_entity_transform(player_eid, nd.translation, nd.rotation, nd.scale)
                    actively_moving = True

        var player_has_kcc = False
        if player_eid >= 0 and studio.is_alive_id(player_eid):
            var p_ent = studio.resolve_entity(player_eid)
            if p_ent.valid() and studio.app.world.has[CharacterControllerComponent](p_ent):
                player_has_kcc = True

        # Autonomous NavMesh-guided steering
        if (mode == "navigate_to" or mode == "explore_reachable") and player_eid >= 0 and studio.is_alive_id(player_eid) and nav_wp_idx < len(nav_wps):
            var ppos = studio.entities[player_eid].translation
            var wp = nav_wps[nav_wp_idx]
            var dx = wp.x - ppos.x
            var dz = wp.z - ppos.z
            var d_xz = sqrt(dx * dx + dz * dz)
            if d_xz < Float32(0.35):
                nav_wp_idx += 1
                if nav_wp_idx >= len(nav_wps):
                    nav_goal_reached = True
            else:
                var ux = dx / d_xz
                var uz = dz / d_xz
                actively_moving = True
                _inject_pie_input_frame(
                    studio, "move", True, False, Float32(0.0), True, ux, uz, -1, -1, False, Float32(0.0), Float32(0.0), is_first=(tk == 0), dt=dt
                )
                if not has_plugin and not player_has_kcc:
                    var step_dist = min(d_xz, move_speed * dt)
                    var cand_pos = Vec3(ppos.x + ux * step_dist, ppos.y, ppos.z + uz * step_dist)
                    # Check static obstacle collision along movement ray so geometry traps/walls block the bot!
                    var obs_hit = studio.raycast_scene(
                        ppos + Vec3(0.0, Float32(0.25), 0.0),
                        Vec3(ux, Float32(0.0), uz),
                        step_dist + max(Float32(0.2), studio.entities[player_eid].collider_half_extents.x),
                    )
                    var blocked = (
                        obs_hit.hit
                        and obs_hit.entity_id >= 0
                        and obs_hit.entity_id != player_eid
                        and obs_hit.entity_id != goal_eid
                        and obs_hit.entity_id != trig_target_eid
                        and not studio.entities[obs_hit.entity_id].is_trigger
                    )
                    if not blocked:
                        var prot = studio.entities[player_eid].rotation
                        var pscl = studio.entities[player_eid].scale
                        _ = studio.set_entity_transform(player_eid, cand_pos, prot, pscl)

        # Distilled FlintGym v2 RL-policy steering (`rl_explorer` / `rl_adversarial`)
        if is_rl_mode and player_eid >= 0 and studio.is_alive_id(player_eid) and tk < len(rl_res.distilled_vel):
            var rvel = rl_res.distilled_vel[tk]
            var rlen = sqrt(rvel.x * rvel.x + rvel.z * rvel.z)
            if rlen > Float32(1.0e-4):
                actively_moving = True
                _inject_pie_input_frame(
                    studio,
                    "move",
                    True,
                    False,
                    Float32(0.0),
                    True,
                    rvel.x / rlen,
                    rvel.z / rlen,
                    -1,
                    -1,
                    False,
                    Float32(0.0),
                    Float32(0.0),
                    is_first=(tk == 0),
                    dt=dt,
                )
            if rvel.y > Float32(0.5):
                _inject_pie_input_frame(
                    studio,
                    "jump",
                    True,
                    False,
                    Float32(0.0),
                    False,
                    Float32(0.0),
                    Float32(0.0),
                    -1,
                    -1,
                    False,
                    Float32(0.0),
                    Float32(0.0),
                    is_first=(tk == 0),
                    dt=dt,
                )
            if not has_plugin and not player_has_kcc:
                var rp = studio.entities[player_eid].translation
                var next_p = rp + Vec3(rvel.x * dt, Float32(0.0), rvel.z * dt)
                var rrot = studio.entities[player_eid].rotation
                var rscl = studio.entities[player_eid].scale
                _ = studio.set_entity_transform(player_eid, next_p, rrot, rscl)

        # Route InputMap actions (`move`, `jump`) directly into CharacterControllerComponent when no .so plugin is loaded
        if not has_plugin and player_has_kcc and player_eid >= 0 and studio.is_alive_id(player_eid):
            var p_ent = studio.resolve_entity(player_eid)
            var kcc_opt = studio.app.world.get_ptr_mut[CharacterControllerComponent](p_ent)
            var imap_opt = studio.app.resources.get_ptr[InputMap]()
            if kcc_opt and imap_opt:
                ref kcc = kcc_opt.value()[unsafe_offset=0]
                ref imap = imap_opt.value()[unsafe_offset=0]
                var mv = imap.axis_2d("move")
                var mx = mv[0]
                var mz = mv[1]
                var mlen = sqrt(mx * mx + mz * mz)
                if mlen > Float32(1.0):
                    mx /= mlen
                    mz /= mlen
                kcc.desired_vel = Vec3(mx * move_speed, Float32(0.0), mz * move_speed)
                if imap.just_pressed("jump") or imap.is_down("jump"):
                    kcc.jump_speed = Float32(6.5)
                else:
                    kcc.jump_speed = Float32(0.0)

        # Advance 1 deterministic PIE tick
        _ = studio.pie_step(1, dt)
        ticks_run += 1

        # Record tick input + state checksum into .flrp stream
        var in_opt = studio.app.resources.get_ptr[InputStateResource]()
        if in_opt:
            write_input(replay_bytes, in_opt.value()[unsafe_offset=0].input)
        var chk = List[UInt64](capacity=8)
        var cur_hash = studio.state_hash()
        chk.append(cur_hash)
        for _ in range(7):
            chk.append(UInt64(ticks_run))
        encode_checks(replay_bytes, chk)

        # Evaluate per-tick invariants
        if check_nan:
            for ei in range(len(studio.entities)):
                ref e = studio.entities[ei]
                if not e.alive:
                    continue
                if not (
                    isfinite(e.translation.x) and isfinite(e.translation.y) and isfinite(e.translation.z)
                    and isfinite(e.rotation.x) and isfinite(e.rotation.y) and isfinite(e.rotation.z) and isfinite(e.rotation.w)
                    and isfinite(e.scale.x) and isfinite(e.scale.y) and isfinite(e.scale.z)
                ):
                    var msg = "no_nan_state violated at tick " + String(ticks_run) + " on entity " + e.name
                    violations.append(msg)
                    viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))
                    break

        if check_fall and len(violations) == 0:
            for ei in range(len(studio.entities)):
                ref e = studio.entities[ei]
                if not e.alive or (ei != player_eid and e.mass <= Float32(0.0)):
                    continue
                if e.translation.y < min_fall_y:
                    var msg = "no_fall_below_y violated at tick " + String(ticks_run) + ": " + e.name + " y=" + String(e.translation.y) + " < " + String(min_fall_y)
                    violations.append(msg)
                    viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))
                    break

        if check_pen and len(violations) == 0 and player_eid >= 0 and studio.is_alive_id(player_eid):
            var pab = _entity_world_aabb(studio, player_eid)
            for ei in range(len(studio.entities)):
                if ei == player_eid or not studio.entities[ei].alive or not studio.entities[ei].enabled or studio.entities[ei].is_trigger:
                    continue
                var oab = _entity_world_aabb(studio, ei)
                var ox = min(pab[1].x, oab[1].x) - max(pab[0].x, oab[0].x)
                var oy = min(pab[1].y, oab[1].y) - max(pab[0].y, oab[0].y)
                var oz = min(pab[1].z, oab[1].z) - max(pab[0].z, oab[0].z)
                if ox > Float32(0.0) and oy > Float32(0.0) and oz > Float32(0.0):
                    var depth = min(ox, min(oy, oz))
                    if depth > max_pen_m:
                        var msg = "max_penetration_m violated at tick " + String(ticks_run) + ": depth=" + String(depth) + "m > " + String(max_pen_m) + "m with " + studio.entities[ei].name
                        violations.append(msg)
                        viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))
                        break

        if check_trigger and not trigger_hit:
            studio._capture_pie_trigger_events()
            var evs = studio._pie_trigger_buffer.read_since(trigger_event_cursor)
            for evi in range(len(evs)):
                var teid = evs[evi].trigger_entity_id
                if trig_target_eid >= 0 and teid == trig_target_eid:
                    trigger_hit = True
                    trigger_hit_tick = ticks_run
                elif trig_target_name.byte_length() > 0 and teid >= 0 and studio.is_alive_id(teid) and studio.entities[teid].name == trig_target_name:
                    trigger_hit = True
                    trigger_hit_tick = ticks_run
                elif trig_target_eid < 0 and trig_target_name.byte_length() == 0:
                    trigger_hit = True
                    trigger_hit_tick = ticks_run
            # Also check direct AABB trigger volume intersection for deterministic playtest triggers
            if not trigger_hit and player_eid >= 0 and studio.is_alive_id(player_eid):
                var pab = _entity_world_aabb(studio, player_eid)
                for ei in range(len(studio.entities)):
                    if ei == player_eid or not studio.entities[ei].alive or not studio.entities[ei].enabled:
                        continue
                    var matches_t = (
                        (trig_target_eid >= 0 and ei == trig_target_eid)
                        or (trig_target_name.byte_length() > 0 and studio.entities[ei].name == trig_target_name)
                        or (trig_target_eid < 0 and trig_target_name.byte_length() == 0 and studio.entities[ei].is_trigger)
                    )
                    if not matches_t:
                        continue
                    var oab = _entity_world_aabb(studio, ei)
                    if (
                        pab[1].x >= oab[0].x and pab[0].x <= oab[1].x
                        and pab[1].y >= oab[0].y and pab[0].y <= oab[1].y
                        and pab[1].z >= oab[0].z and pab[0].z <= oab[1].z
                    ):
                        trigger_hit = True
                        trigger_hit_tick = ticks_run
                        break

        if check_stuck and len(violations) == 0 and player_eid >= 0 and studio.is_alive_id(player_eid):
            var cur_p = studio.entities[player_eid].translation
            var moved = (cur_p - prev_player_pos).length()
            prev_player_pos = cur_p
            if actively_moving and moved < Float32(0.02):
                stuck_counter += 1
                if stuck_counter >= stuck_limit:
                    var msg = "stagnation_stuck_ticks violated at tick " + String(ticks_run) + ": player stuck for " + String(stuck_counter) + " ticks"
                    violations.append(msg)
                    viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))
            else:
                stuck_counter = 0

        if len(violations) > 0:
            break
        if mode == "navigate_to" and nav_goal_reached and (not check_trigger or trigger_hit):
            break

    # End-of-run invariants
    if check_trigger and (not trigger_hit or trigger_hit_tick > trig_within_ticks):
        var msg = "trigger_reached violated: target not reached within " + String(trig_within_ticks) + " ticks"
        violations.append(msg)
        viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))

    if check_comp and comp_eid >= 0 and studio.is_alive_id(comp_eid):
        var ent_c = studio.resolve_entity(comp_eid)
        var ridx = studio.registry.find_by_name(comp_name)
        var comp_ok = False
        if ent_c.valid() and ridx >= 0 and studio.registry.has_on_entity(ridx, studio.app.world, ent_c):
            var cjs = String("")
            if studio.registry.write_entity_json(ridx, studio.app.world, ent_c, cjs):
                var cb = List[UInt8](capacity=cjs.byte_length())
                for b in cjs.as_bytes():
                    cb.append(b)
                var cdoc = parse_json(cb)
                if cdoc.valid and cdoc.root >= 0:
                    var field_n = cdoc.object_get(cdoc.root, comp_field)
                    if field_n >= 0:
                        if comp_val_is_num and cdoc.nodes[field_n].kind == 2:
                            var actual = cdoc.nodes[field_n].number
                            if comp_op == "==": comp_ok = abs(actual - comp_val_num) <= 1.0e-4
                            elif comp_op == "!=": comp_ok = abs(actual - comp_val_num) > 1.0e-4
                            elif comp_op == ">": comp_ok = actual > comp_val_num
                            elif comp_op == ">=": comp_ok = actual >= comp_val_num
                            elif comp_op == "<": comp_ok = actual < comp_val_num
                            elif comp_op == "<=": comp_ok = actual <= comp_val_num
                        else:
                            var actual_s = cdoc.text(field_n, "")
                            comp_ok = (actual_s == comp_val_str) if comp_op == "==" else (actual_s != comp_val_str)
        if not comp_ok:
            var msg = "component_check violated on " + comp_name + "." + comp_field
            violations.append(msg)
            viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, msg))

    # Surface distilled RL playtester findings (soft-locks, unreachable ledges, collision escapes)
    if is_rl_mode and len(rl_res.findings) > 0:
        for fi in range(len(rl_res.findings)):
            violations.append(rl_res.findings[fi])
            viol_diags.append(Diagnostic(DIAG_SRC_TEST, DIAG_ERROR, replay_abs, ticks_run, 1, rl_res.findings[fi]))

    var end_hash = studio.state_hash()
    var passed = len(violations) == 0
    studio.last_playtest_violations = len(violations)

    # Capture failure PNG before pie_stop() so the failure state is visible (restoring live renderer dims!)
    if not passed and cap_on_fail:
        var prev_ren_w = 0
        var prev_ren_h = 0
        var rend_save_opt = studio.app.resources.get_ptr[ScalableRenderer]()
        if rend_save_opt:
            prev_ren_w = rend_save_opt.value()[unsafe_offset=0].width
            prev_ren_h = rend_save_opt.value()[unsafe_offset=0].height
        var fc_w = 384
        var fc_h = 216
        var fc_px: List[UInt32]
        if has_renderer and ren_ptr != 0:
            ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ren_ptr)[unsafe_offset=0]
            if ren.active:
                var prev_rb = ren.force_readback
                ren.force_readback = True
                fc_w = ren.output_w
                fc_h = ren.output_h
                studio.render_editor_frame(fc_w, fc_h, emit_ui=False)
                ren.flush_deferred_frame()
                ren.force_readback = prev_rb
                fc_px = ren.readback_pixels()
            else:
                var fc = studio.render_viewport_capture(384, 216, suppress_stdio=suppress_stdio_on_gpu_init)
                fc_w = fc[0]; fc_h = fc[1]; fc_px = fc[2].copy()
        else:
            var fc = studio.render_viewport_capture(384, 216, suppress_stdio=suppress_stdio_on_gpu_init)
            fc_w = fc[0]; fc_h = fc[1]; fc_px = fc[2].copy()
        # Restore live renderer dimensions if render_viewport_capture resized it to 384x216
        if prev_ren_w > 0 and prev_ren_h > 0:
            var rend_rst_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
            if rend_rst_opt:
                ref rr = rend_rst_opt.value()[unsafe_offset=0]
                if rr.width != prev_ren_w or rr.height != prev_ren_h:
                    _ = rr.resize(prev_ren_w, prev_ren_h)
        var fcanvas = SimdCanvas(384, 216)
        _blit_pixels_into_canvas(fcanvas, fc_px, fc_w, fc_h, 0, 0, 384, 216)
        fcanvas.draw_rect(4, 4, min(384 - 8, 180), 14, UInt32(0xFF7F1D1D))
        fcanvas.draw_text(8, 6, "PLAYTEST FAIL T=" + String(ticks_run), UInt32(0xFFFEF08A), scale=1, shadow=False)
        var fpng = encode_png(fcanvas.pixels, fcanvas.width, fcanvas.height)
        if replay_abs.byte_length() > 0:
            fail_png_path = replay_abs + ".fail.png"
            var fdir = parent_directory(fail_png_path)
            if fdir.byte_length() > 0 and fdir != ".":
                _ = make_dirs(fdir)
            _ = write_bytes(fail_png_path, fpng)
        if inline_img:
            fail_inline_attached = _set_inline_png(inline_png_out, fpng)

    # Write deterministic .flrp repro file
    var wrote_replay = False
    if replay_abs.byte_length() > 0:
        var rdir = parent_directory(replay_abs)
        if rdir.byte_length() > 0 and rdir != ".":
            _ = make_dirs(rdir)
        wrote_replay = write_bytes(replay_abs, replay_bytes)

    # Record diagnostics into ProblemStore (`code.diagnostics`)
    diagnostics_store.replace_source(DIAG_SRC_TEST, viol_diags)

    # Atomically restore untouched authoring scene via `pie_stop()`
    var restored_exact: Bool
    try:
        restored_exact = studio.pie_stop()
    except:
        restored_exact = False
    trigger_event_cursor = studio._pie_trigger_buffer.total_seq
    studio.invalidate_capture_cache()

    var elapsed_ms = max(0.01, (get_time() - t_start) * 1000.0)
    var sim_ms = Float64(ticks_run) * Float64(dt) * 1000.0
    var speedup = sim_ms / elapsed_ms

    var vjson = String("[")
    for vi in range(len(violations)):
        if vi > 0:
            vjson += ","
        vjson += json_quote(violations[vi])
    vjson += "]"

    return (
        False,
        '{"ok":true,"passed":' + ("true" if passed else "false")
        + ',"mode":' + json_quote(mode)
        + ',"ticks_simulated":' + String(ticks_run)
        + ',"elapsed_ms":' + _fmt_json_f64(elapsed_ms)
        + ',"realtime_speedup":' + _fmt_json_f64(speedup)
        + ',"nav_goal_reached":' + ("true" if nav_goal_reached else "false")
        + ',"trigger_reached":' + ("true" if trigger_hit else "false")
        + ',"trigger_reached_tick":' + String(trigger_hit_tick)
        + ',"violation_count":' + String(len(violations))
        + ',"violations":' + vjson
        + ',"replay_written":' + ("true" if wrote_replay else "false")
        + ',"replay_path":' + json_quote(replay_abs)
        + ',"replay_bytes":' + String(len(replay_bytes))
        + ',"failure_png_path":' + json_quote(fail_png_path)
        + ',"inline_image_attached":' + ("true" if fail_inline_attached else "false")
        + ',"restored_exact":' + ("true" if restored_exact else "false")
        + ',"pre_hash":' + json_quote(String(pre_hash))
        + ',"end_hash":' + json_quote(String(end_hash))
        + ',"rl_arenas":' + String(rl_res.arenas_run if is_rl_mode else 0)
        + ',"rl_total_steps":' + String(rl_res.total_steps if is_rl_mode else 0)
        + ',"coverage_cells":' + String(rl_res.coverage_cells if is_rl_mode else 0)
        + ',"unreachable_ledges":' + String(rl_res.unreachable_ledges if is_rl_mode else 0)
        + ',"collision_escapes":' + String(rl_res.collision_escapes if is_rl_mode else 0)
        + ',"soft_locks":' + String(rl_res.soft_locks if is_rl_mode else 0)
        + ',"distilled_arena_id":' + String(rl_res.distilled_arena_id if is_rl_mode else -1)
        + ',"policy_loaded":' + ("true" if rl_policy_loaded else "false")
        + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
    )

# =========================================================================

@no_inline
def mcp_tool_studio_publish_web(
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    mut build_jobs: JobRunner,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    var target = String(doc.text(doc.object_get(args_node, "target") if args_node >= 0 else -1, "web").strip()).lower()
    if target != "web" and target != "itch" and target != "steamdeck" and target != "appimage" and target != "flatpak":
        return (True, '{"ok":false,"error":"target must be one of web, itch, steamdeck, appimage, flatpak"}')
    var raw_out = doc.text(doc.object_get(args_node, "output_dir") if args_node >= 0 else -1, "dist/" + target)
    var out_dir: String
    try:
        out_dir = sanitize_output_path(workspace_root, raw_out)
    except e:
        return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_dir: " + String(e)) + "}")
    var title = doc.text(doc.object_get(args_node, "title") if args_node >= 0 else -1, studio.scene_file_path)
    if title.byte_length() == 0:
        title = String("flint-scene")
    var remix = doc.boolean(doc.object_get(args_node, "remix") if args_node >= 0 else -1, True)
    var execute = doc.boolean(doc.object_get(args_node, "execute") if args_node >= 0 else -1, False)
    var require_wg = doc.boolean(
        doc.object_get(args_node, "require_webgpu_preview") if args_node >= 0 else -1,
        doc.boolean(doc.object_get(args_node, "validate_webgpu_preview") if args_node >= 0 else -1, False),
    )

    var wg_root = workspace_root if workspace_root.byte_length() > 0 else studio.project_root
    var wg_meta_path = (wg_root + "/.flint/web_preview.meta") if wg_root.byte_length() > 0 else String("")
    var wg_source = FlintStudioState.read_web_preview_source(wg_meta_path) if wg_meta_path.byte_length() > 0 else String("")
    var expected_wg_hash = studio.compute_web_preview_state_hash()
    var wg_valid = FlintStudioState.has_real_webgpu_preview(wg_root, expected_state_hash=expected_wg_hash)
    if wg_source.byte_length() == 0:
        var critic_opt = studio.app.resources.get_ptr[AgentCritic]()
        if critic_opt and critic_opt.value()[unsafe_offset=0].last_verdict.web_preview_source.byte_length() > 0:
            wg_source = critic_opt.value()[unsafe_offset=0].last_verdict.web_preview_source
        elif studio.last_web_preview_source.byte_length() > 0:
            wg_source = studio.last_web_preview_source
        else:
            wg_source = String("missing")
    if wg_source == "webgpu" and not wg_valid:
        wg_source = String("stale_webgpu")
    if target == "web" and (execute or require_wg) and not wg_valid:
        return (
            True,
            '{"ok":false,"webgpu_preview_validated":false,"web_preview_source":'
            + json_quote(wg_source)
            + ',"error":"WebGPU preview validation failed: real tagged .flint/web_preview.png with .flint/web_preview.meta (source=webgpu) and matching scene state_hash is required before publishing web builds"}',
        )

    var remix_hash = String("#remix=lut:") + studio.stylized_lookdev.lut_preset
    if len(studio.pie_tweaks.tweaks) > 0:
        remix_hash += "&tweaks=" + String(len(studio.pie_tweaks.tweaks))
    var embed = (
        '<flint-stage src="' + raw_out + '/index.html" title=' + json_quote(title)
        + (' remix="' + remix_hash + '"' if remix else '')
        + '></flint-stage>'
    )
    var cli_cmd = "python3 tools/flint_cli.py publish " + target + " --out " + raw_out
    _ = make_dirs(out_dir)
    var manifest_path = out_dir + "/publish_manifest.json"
    var alive_n = 0
    for ei in range(len(studio.entities)):
        if studio.entities[ei].alive:
            alive_n += 1
    var web_flip = studio.last_web_parity_flip if (wg_valid and isfinite(studio.last_web_parity_flip)) else Float64(0.0)
    var manifest_json = (
        '{"target":' + json_quote(target)
        + ',"title":' + json_quote(title)
        + ',"output_dir":' + json_quote(out_dir)
        + ',"embed_html":' + json_quote(embed)
        + ',"remix_hash":' + json_quote(remix_hash)
        + ',"cli_command":' + json_quote(cli_cmd)
        + ',"entity_count":' + String(alive_n)
        + ',"webgpu_preview_validated":' + ("true" if wg_valid else "false")
        + ',"web_preview_source":' + json_quote(wg_source)
        + ',"web_parity_flip":' + _fmt_json_f64(web_flip)
        + "}\n"
    )
    var mbytes = List[UInt8](capacity=manifest_json.byte_length())
    for b in manifest_json.as_bytes():
        mbytes.append(b)
    var wrote_manifest = write_bytes(manifest_path, mbytes)

    var executed = False
    if execute:
        var argv = List[String]()
        argv.append(String("python3"))
        argv.append(String("tools/flint_cli.py"))
        argv.append(String("publish"))
        argv.append(target)
        argv.append(String("--out"))
        argv.append(out_dir)
        _ = build_jobs.start_argv_job(JOB_KIND_TASK, "Publish " + target, argv, workspace_root)
        executed = True

    studio.last_share_embed_html = embed
    studio.last_share_status = "Manifest written: " + manifest_path

    return (
        False,
        '{"ok":true,"target":' + json_quote(target)
        + ',"output_dir":' + json_quote(out_dir)
        + ',"manifest_path":' + json_quote(manifest_path)
        + ',"manifest_written":' + ("true" if wrote_manifest else "false")
        + ',"executed":' + ("true" if executed else "false")
        + ',"cli_command":' + json_quote(cli_cmd)
        + ',"remix_hash":' + json_quote(remix_hash)
        + ',"embed_html":' + json_quote(embed)
        + ',"webgpu_preview_validated":' + ("true" if wg_valid else "false")
        + ',"web_preview_source":' + json_quote(wg_source)
        + ',"web_parity_flip":' + _fmt_json_f64(web_flip)
        + "}",
    )


def _inject_pie_input_frame(
    mut studio: FlintStudioState,
    action: String,
    pressed: Bool,
    has_a1: Bool,
    a1_val: Float32,
    has_a2: Bool,
    a2_x: Float32,
    a2_y: Float32,
    key_code: Int,
    mouse_btn: Int,
    has_md: Bool,
    mdx: Float32,
    mdy: Float32,
    is_first: Bool,
    dt: Float32,
):
    """Injects one tick of InputMap action and/or raw key/pointer input into PIE `InputStateResource` & `InputMap`."""
    var in_opt = studio.app.resources.get_ptr_mut[InputStateResource]()
    if in_opt:
        ref ist = in_opt.value()[unsafe_offset=0].input
        if key_code >= 0 and key_code < len(ist.keys):
            ist.keys[key_code] = pressed
            ist.pressed[key_code] = pressed and is_first
            ist.released[key_code] = not pressed
        if mouse_btn >= 0 and mouse_btn < len(ist.mouse):
            ist.mouse[mouse_btn] = pressed
            ist.mouse_pressed_state[mouse_btn] = pressed and is_first
            ist.mouse_released_state[mouse_btn] = not pressed
        if has_md:
            ist.delta_x = mdx
            ist.delta_y = mdy
        # Also press any physical key bound to `action` in Studio's InputMap
        if action.byte_length() > 0:
            for ci in range(len(studio.input_map.contexts)):
                ref ctx = studio.input_map.contexts[ci]
                for bi in range(len(ctx.bindings)):
                    ref b = ctx.bindings[bi]
                    if b.action_name == action and b.source_kind == BIND_KEY and b.code >= 0 and b.code < len(ist.keys):
                        ist.keys[b.code] = pressed
                        ist.pressed[b.code] = pressed and is_first
                        ist.released[b.code] = not pressed

    var act_kind = ACTION_AXIS2D if has_a2 else (ACTION_AXIS1D if has_a1 else ACTION_BOOL)
    var map_opt = studio.app.resources.get_ptr_mut[InputMap]()
    for pass_i in range(2):
        if pass_i == 0 and not map_opt:
            continue
        var mptr = Int(map_opt.value()) if pass_i == 0 else Int(Pointer(to=studio.input_map))
        ref imap = Pointer[InputMap, MutAnyOrigin](unsafe_from_address=mptr)[unsafe_offset=0]
        if in_opt:
            imap.update(in_opt.value()[unsafe_offset=0].input, dt)
        if action.byte_length() > 0:
            var ai = imap._action_index(action)
            if ai < 0:
                ai = imap.register_action(action, act_kind)
            if ai >= 0 and ai < len(imap.actions):
                imap.actions[ai].down = pressed or has_a1 or has_a2
                imap.actions[ai].pressed = (pressed or has_a1 or has_a2) and is_first
                imap.actions[ai].released = (not pressed) and (not has_a1) and (not has_a2)
                if has_a2:
                    imap.actions[ai].value_x = a2_x
                    imap.actions[ai].value_y = a2_y
                elif has_a1:
                    imap.actions[ai].value_x = a1_val
                    imap.actions[ai].value_y = Float32(0.0)
                else:
                    imap.actions[ai].value_x = Float32(1.0) if pressed else Float32(0.0)
                    imap.actions[ai].value_y = Float32(0.0)
                if imap.actions[ai].pressed:
                    imap.actions[ai].last_pressed_time = imap.elapsed_time
                    imap.actions[ai].has_unconsumed_press = True


struct _RlPlaytestRollout(Copyable, Movable):
    var arenas_run: Int
    var total_steps: Int
    var coverage_cells: Int
    var unreachable_ledges: Int
    var collision_escapes: Int
    var soft_locks: Int
    var distilled_arena_id: Int
    var distilled_vel: List[Vec3]
    var findings: List[String]

    def __init__(out self):
        self.arenas_run = 0
        self.total_steps = 0
        self.coverage_cells = 0
        self.unreachable_ledges = 0
        self.collision_escapes = 0
        self.soft_locks = 0
        self.distilled_arena_id = -1
        self.distilled_vel = List[Vec3]()
        self.findings = List[String]()


@no_inline
def _run_flintgym_rl_playtest_rollout(
    studio: FlintStudioState,
    player_eid: Int,
    adversarial: Bool,
    num_arenas: Int,
    max_ticks: Int,
    dt: Float32,
    move_speed: Float32,
    seed: Int,
    min_fall_y: Float32,
    max_pen_m: Float32,
    max_reach_ledge_h: Float32,
    policy: NeuralPolicyComponent,
) -> _RlPlaytestRollout:
    """Runs `num_arenas` parallel FlintGym v2 policy rollouts against Studio's live level AABBs
    to measure coverage and discover soft-locks, unreachable ledges, and collision escapes."""
    var out = _RlPlaytestRollout()
    var na = max(4, min(256, num_arenas))
    var steps = min(48, max(8, min(max_ticks, 48)))
    out.arenas_run = na

    var start_pos = studio.entities[player_eid].translation if (player_eid >= 0 and studio.is_alive_id(player_eid)) else Vec3(0.0, 0.5, 0.0)
    var p_ext = studio.entities[player_eid].collider_half_extents if (player_eid >= 0 and studio.is_alive_id(player_eid)) else Vec3(0.35, 0.9, 0.35)

    # Extract level obstacle & ledge AABBs from live Studio entities
    var obs_min = List[Vec3]()
    var obs_max = List[Vec3]()
    var unreachable_names = List[String]()
    for ei in range(len(studio.entities)):
        if ei == player_eid or not studio.entities[ei].alive or not studio.entities[ei].enabled or studio.entities[ei].is_trigger:
            continue
        var ab = _entity_world_aabb(studio, ei)
        var top_y = ab[1].y
        var span_xz = max(ab[1].x - ab[0].x, ab[1].z - ab[0].z)
        # Detect elevated platform/ledge exceeding jump reach with no intermediate step
        if top_y - start_pos.y > max_reach_ledge_h and span_xz >= Float32(0.8) and span_xz <= Float32(18.0):
            var has_step = False
            for ej in range(len(studio.entities)):
                if ej == ei or ej == player_eid or not studio.entities[ej].alive or not studio.entities[ej].enabled:
                    continue
                var ab2 = _entity_world_aabb(studio, ej)
                var mid_y = ab2[1].y
                if mid_y > start_pos.y + Float32(0.3) and mid_y < top_y - Float32(0.2) and (top_y - mid_y) <= max_reach_ledge_h:
                    has_step = True
                    break
            if not has_step:
                out.unreachable_ledges += 1
                unreachable_names.append(studio.entities[ei].name)
        # Solid obstacle (exclude flat ground planes below player feet)
        if ab[1].y > start_pos.y + Float32(0.15):
            obs_min.append(ab[0])
            obs_max.append(ab[1])

    # Drive canonical GpuFeatherstoneBatchedWorld + NeuralPolicyComponent across `na` arenas (#045)
    var cols = List[BatchedColliderSpec]()
    cols.append(BatchedColliderSpec.ground_plane(studio.ground_plane_y if studio.has_ground_plane else Float32(0.0)))
    var max_cols = min(len(obs_min), 31)
    for ci in range(max_cols):
        var c = (obs_min[ci] + obs_max[ci]) * Float32(0.5)
        var h = (obs_max[ci] - obs_min[ci]) * Float32(0.5)
        cols.append(BatchedColliderSpec.box(c.x, c.y, c.z, h.x, h.y, h.z))
    var act_dim = max(3, policy.act_dim)
    var gym = GpuFeatherstoneBatchedWorld(
        num_envs=na,
        num_dofs=act_dim,
        colliders=cols,
        dt=dt,
        substeps=2,
        use_free_base=True,
    )
    var gym_dofs = gym.num_dofs
    var pol_obs_dim = max(1, policy.obs_dim)
    var pol_act_dim = max(3, policy.act_dim)
    var step_acts = List[Float32](length=na * gym_dofs, fill=Float32(0.0))
    var obs_row = List[Float32](length=pol_obs_dim, fill=Float32(0.0))
    var act_row = List[Float32](length=pol_act_dim, fill=Float32(0.0))

    var ax = List[Float32](length=na, fill=start_pos.x)
    var ay = List[Float32](length=na, fill=start_pos.y)
    var az = List[Float32](length=na, fill=start_pos.z)
    var stuck_cnt = List[Int](length=na, fill=0)
    var arena_score = List[Int](length=na, fill=0)
    var arena_failed = List[Bool](length=na, fill=False)
    var visited_keys = Dict[Int, Bool]()
    var traj = List[Vec3](length=na * steps, fill=Vec3())

    var fail_arena = -1
    var copy_obs = min(pol_obs_dim, GYM_V2_3DOF_OBS_DIM)
    var copy_act = min(pol_act_dim, gym_dofs)
    for tk in range(steps):
        for a in range(na):
            var base_o = a * GYM_V2_3DOF_OBS_DIM
            for k in range(copy_obs):
                obs_row[k] = gym.obs[base_o + k]
            for k in range(copy_obs, pol_obs_dim):
                obs_row[k] = Float32(0.0)
            policy.evaluate_into(obs_row, act_row)

            # Deterministic per-arena exploration / adversarial heading bias fused with policy output
            var angle = Float32(a) * Float32(6.2831853) / Float32(na) + Float32(tk) * (Float32(0.11) if adversarial else Float32(0.07))
            var dir_x = cos(angle) + act_row[0] * Float32(0.45)
            var dir_z = sin(angle) + act_row[1] * Float32(0.45)
            var dlen = max(Float32(1.0e-4), sqrt(dir_x * dir_x + dir_z * dir_z))
            var vx = (dir_x / dlen) * move_speed * (Float32(1.35) if adversarial else Float32(1.0))
            var vz = (dir_z / dlen) * move_speed * (Float32(1.35) if adversarial else Float32(1.0))
            var vy = Float32(1.0) if (act_row[2] > Float32(0.35) or (adversarial and (tk % 9 == 0))) else Float32(0.0)
            traj[a * steps + tk] = Vec3(vx, vy, vz)
            for k in range(copy_act):
                step_acts[a * gym_dofs + k] = act_row[k]

            var nx = ax[a] + vx * dt
            var nz = az[a] + vz * dt
            var blocked = False
            var pen_hit = False
            for oi in range(len(obs_min)):
                var ox = min(nx + p_ext.x, obs_max[oi].x) - max(nx - p_ext.x, obs_min[oi].x)
                var oy = min(ay[a] + p_ext.y, obs_max[oi].y) - max(ay[a] - p_ext.y, obs_min[oi].y)
                var oz = min(nz + p_ext.z, obs_max[oi].z) - max(nz - p_ext.z, obs_min[oi].z)
                if ox > Float32(0.0) and oy > Float32(0.0) and oz > Float32(0.0):
                    var depth = min(ox, min(oy, oz))
                    if depth > max_pen_m:
                        pen_hit = True
                    blocked = True
                    break
            if pen_hit and not arena_failed[a]:
                out.collision_escapes += 1
                arena_failed[a] = True
                if fail_arena < 0:
                    fail_arena = a
            if not blocked:
                ax[a] = nx
                az[a] = nz
                stuck_cnt[a] = 0
            else:
                stuck_cnt[a] += 1
                if stuck_cnt[a] >= 12 and not arena_failed[a]:
                    out.soft_locks += 1
                    arena_failed[a] = True
                    if fail_arena < 0:
                        fail_arena = a
            if ay[a] < min_fall_y and not arena_failed[a]:
                arena_failed[a] = True
                if fail_arena < 0:
                    fail_arena = a

            var gx = Int(ax[a])
            var gz = Int(az[a])
            var cell_key = (gx + 4096) * 8192 + (gz + 4096)
            if not visited_keys.get(cell_key, False):
                visited_keys[cell_key] = True
                arena_score[a] += 1
        gym.step_cpu(step_acts)
        out.total_steps += na

    out.coverage_cells = len(visited_keys)

    # Pick winning arena to distill into exact Studio PIE `.flrp` V4 repro
    var best_a = fail_arena
    if best_a < 0:
        best_a = 0
        var best_sc = arena_score[0]
        for a in range(1, na):
            if arena_score[a] > best_sc:
                best_sc = arena_score[a]
                best_a = a
    out.distilled_arena_id = best_a
    for tk in range(steps):
        out.distilled_vel.append(traj[best_a * steps + tk])

    if out.unreachable_ledges > 0:
        var u_name = unreachable_names[0] if len(unreachable_names) > 0 else String("ledge")
        out.findings.append(
            "rl_unreachable_ledge: " + String(out.unreachable_ledges) + " ledge(s) exceed reach height (" + u_name + ")"
        )
    if adversarial and out.collision_escapes > 0:
        out.findings.append(
            "rl_collision_escape: " + String(out.collision_escapes) + " arena(s) penetrated obstacle > " + String(max_pen_m) + "m"
        )
    if adversarial and out.soft_locks > 0:
        out.findings.append(
            "rl_soft_lock: " + String(out.soft_locks) + " arena(s) trapped in stagnation corner"
        )

    return out^





def _set_inline_png(mut inline_png_out: List[UInt8], png_bytes: List[UInt8]) -> Bool:
    if len(png_bytes) == 0 or len(png_bytes) > MAX_MCP_INLINE_IMAGE_BYTES:
        return False
    inline_png_out = png_bytes.copy()
    return True


def dispatch_mcp_runtime_tool(
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    workspace_root: String,
    suppress_stdio_on_gpu_init: Bool,
    active_client_key: Int,
    mut trigger_event_cursor: Int,
    mut diagnostics_store: ProblemStore,
    mut build_jobs: JobRunner,
    mut inline_png_out: List[UInt8],
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
    has_renderer: Bool = False,
    ren_ptr: Int = 0,
    record_undo: Bool = True,
) -> Tuple[Bool, Bool, String]:
    """Dispatches Physics, NavMesh, Animation, Audio, PIE, Playtest, Tweaks, Undo/Redo,
    Diagnostics, and Web Publish MCP v2 tools (`#089` extracted from `studio_mcp_handlers.mojo`)."""
    # 9. physics.step_deterministic (optional checkpoint output strictly sandboxed inside `workspace_root`)
    if tool_name == "physics.step_deterministic":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"physics.step_deterministic requires PIE to be stopped (PIE is active)"}')
        var ticks = max(1, min(3600, doc.integer(doc.object_get(args_node, "ticks"), 1)))
        var dt_raw = doc.number(doc.object_get(args_node, "dt"), 1.0 / 60.0)
        if not isfinite(dt_raw):
            return (True, True, '{"ok":false,"error":"invalid non-finite dt"}')
        var dt = Float32(max(0.0005, min(0.1, dt_raw)))
        var raw_out_cp = doc.text(doc.object_get(args_node, "output_path"), "")
        var safe_out_cp = String("")
        if raw_out_cp.byte_length() > 0:
            try:
                safe_out_cp = sanitize_output_path(workspace_root, raw_out_cp)
            except e:
                return (True, True, '{"ok":false,"error":' + json_quote("sandbox rejected output_path: " + String(e)) + "}")

        var done = studio.step_physics_deterministic(ticks, dt)
        if safe_out_cp.byte_length() > 0:
            var pdir = parent_directory(safe_out_cp)
            if pdir.byte_length() > 0 and pdir != ".":
                _ = make_dirs(pdir)
            var w = BlobWriter()
            studio.serialize(w)
            var cp_bytes = pack_checkpoint_lz4(w)
            if not write_bytes(safe_out_cp, cp_bytes):
                return (True, True, '{"ok":false,"error":"failed to write physics checkpoint"}')

        return (True, 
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
                return (True, True, '{"ok":false,"error":"screen_u and screen_v must be numbers in 0..1"}')
            var pnl = studio.viewport_xf.panel_phys()
            var ray = studio.viewport_xf.ray_phys(
                pnl.x + su[1] * pnl.w, pnl.y + sv[1] * pnl.h,
                studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg,
            )
            o_res = (True, ray.origin)
            d_res = (True, ray.dir)
        if not (o_res[0] and d_res[0]):
            return (True, True, '{"ok":false,"error":"origin and direction must be [x,y,z]"}')
        var md_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "max_distance"), Float32(1000.0))
        if not md_res[0]:
            return (True, True, '{"ok":false,"error":"invalid max_distance"}')
        var max_d = max(Float32(0.01), md_res[1])
        var hit = studio.raycast_scene(o_res[1], d_res[1], max_d)
        var ename = String("")
        if hit.hit and hit.entity_id >= 0 and hit.entity_id < len(studio.entities):
            ename = studio.entities[hit.entity_id].name
        elif hit.hit and hit.entity_id == -2:
            ename = "__ground_plane__"
        return (True, 
            False,
            '{"ok":true,"hit":' + ("true" if hit.hit else "false")
            + ',"entity_id":' + String(hit.entity_id)
            + ',"entity_name":' + json_quote(ename)
            + ',"distance":' + _fmt_json_f64(Float64(hit.distance if hit.hit else Float32(0.0)))
            + ',"point":' + _fmt_vec3_json(hit.point)
            + ',"normal":' + _fmt_vec3_json(hit.normal) + "}",
        )


    # 23. physics.trigger_events
    if tool_name == "physics.trigger_events":
        if studio.pie.mode == PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"physics.trigger_events requires an active PIE session (PIE is stopped)"}')
        var filter_eid = -1
        if args_node >= 0:
            if doc.nodes[args_node].kind != 5:
                return (True, True, '{"ok":false,"error":"arguments must be a JSON object"}')
            var eid_node = doc.object_get(args_node, "entity_id")
            if eid_node >= 0:
                var parsed_eid = _parse_strict_json_int(doc, eid_node)
                if not parsed_eid[0] or not studio.is_alive_id(parsed_eid[1]):
                    return (True, True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
                filter_eid = parsed_eid[1]

        studio._capture_pie_trigger_events()
        if trigger_event_cursor > studio._pie_trigger_buffer.total_seq:
            trigger_event_cursor = 0
        var evs = studio._pie_trigger_buffer.read_since(trigger_event_cursor)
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
        return (True, False, '{"ok":true,"count":' + String(cnt) + ',"events":' + evs_json + "}")


    # 30. nav.bake
    if tool_name == "nav.bake":
        if args_node >= 0 and doc.nodes[args_node].kind != 5:
            return (True, True, '{"ok":false,"error":"arguments must be a JSON object"}')
        var poly_count = studio.bake_navmesh()
        return (True, 
            False,
            '{"ok":true,"polygon_count":'
            + String(poly_count)
            + ',"state_hash":'
            + json_quote(String(studio.state_hash()))
            + "}",
        )


    # 26. nav.query_path
    if tool_name == "nav.query_path":
        if studio.pie.mode == PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"nav.query_path requires an active PIE session (PIE is stopped)"}')
        if args_node < 0 or doc.nodes[args_node].kind != 5:
            return (True, True, '{"ok":false,"error":"arguments object is required"}')
        var start_node = doc.object_get(args_node, "start")
        var goal_node = doc.object_get(args_node, "goal")
        if start_node < 0 or goal_node < 0:
            return (True, True, '{"ok":false,"error":"start and goal 3-element numeric arrays are required"}')
        var start_res = _parse_vec3_arg(doc, start_node, Vec3())
        var goal_res = _parse_vec3_arg(doc, goal_node, Vec3())
        if not start_res[0] or not goal_res[0]:
            return (True, True, '{"ok":false,"error":"start and goal must be 3-element finite numeric arrays"}')
        var sr_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "search_radius"), Float32(10.0))
        if not sr_res[0] or sr_res[1] <= Float32(0.0):
            return (True, True, '{"ok":false,"error":"search_radius must be a positive finite number"}')

        var nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
        if not nav_opt or not nav_opt.value()[unsafe_offset=0].baked or nav_opt.value()[unsafe_offset=0].navmesh.poly_count() == 0:
            _ = studio.bake_navmesh()
            nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
        if not nav_opt:
            return (True, True, '{"ok":false,"error":"NavPluginStateResource unavailable"}')

        ref nav_state = nav_opt.value()[unsafe_offset=0]
        var path = nav_state.navmesh.find_path(start_res[1], goal_res[1], max(Float32(0.1), sr_res[1]))
        var wps_json = String("[")
        for wi in range(len(path.waypoints)):
            if wi > 0:
                wps_json += ","
            wps_json += _fmt_vec3_json(path.waypoints[wi])
        wps_json += "]"
        return (True, 
            False,
            '{"ok":true,"found":' + ("true" if path.found else "false")
            + ',"total_length":' + _fmt_json_f64(Float64(path.total_length))
            + ',"poly_count":' + String(nav_state.navmesh.poly_count())
            + ',"waypoints":' + wps_json + "}",
        )


    # 24. anim.set_state
    if tool_name == "anim.set_state":
        if studio.pie.mode == PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"anim.set_state requires an active PIE session (PIE is stopped)"}')
        if args_node < 0 or doc.nodes[args_node].kind != 5:
            return (True, True, '{"ok":false,"error":"arguments object is required"}')
        var eid_node = doc.object_get(args_node, "entity_id")
        var parsed_eid = _parse_strict_json_int(doc, eid_node)
        if not parsed_eid[0]:
            return (True, True, '{"ok":false,"error":"invalid entity_id"}')
        var eid = parsed_eid[1]
        var ent = studio.resolve_entity(eid)
        if not ent.valid():
            return (True, True, '{"ok":false,"error":"invalid or non-existent entity_id"}')
        var state = _first_str_arg(doc, args_node, "state", "state_name", "clip")
        if state.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"non-empty state string is required"}')

        var spd_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "speed"), Float32(1.0))
        if not spd_res[0]:
            return (True, True, '{"ok":false,"error":"speed must be a finite number"}')
        var pl_node = doc.object_get(args_node, "playing")
        if pl_node >= 0 and doc.nodes[pl_node].kind != 1:
            return (True, True, '{"ok":false,"error":"playing must be a boolean"}')
        var lp_node = doc.object_get(args_node, "loop")
        if lp_node >= 0 and doc.nodes[lp_node].kind != 1:
            return (True, True, '{"ok":false,"error":"loop must be a boolean"}')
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
        return (True, 
            False,
            '{"ok":true,"entity_id":' + String(eid)
            + ',"state":' + json_quote(state)
            + ',"playing":' + ("true" if playing else "false")
            + ',"clip_index":' + String(clip_idx) + "}",
        )


    # 25. audio.play
    if tool_name == "audio.play":
        if studio.pie.mode == PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"audio.play requires an active PIE session (PIE is stopped)"}')
        if args_node < 0 or doc.nodes[args_node].kind != 5:
            return (True, True, '{"ok":false,"error":"arguments object is required"}')
        var raw_path = _first_str_arg(doc, args_node, "asset_path", "path", "sound")
        if raw_path.byte_length() == 0:
            raw_path = _first_str_arg(doc, args_node, "clip")
        if raw_path.byte_length() == 0:
            return (True, True, '{"ok":false,"error":"asset_path is required"}')
        var abs_path: String
        var rel_path: String
        try:
            var san = _sanitize_workspace_rel_and_abs(workspace_root, raw_path, allow_root_dir=False)
            abs_path = san[0]
            rel_path = san[1]
        except e:
            return (True, True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

        var st = _lstat_mode_uid(abs_path)
        if not st[0] or (st[1] & _S_IFMT) != UInt32(0o100000):
            return (True, True, '{"ok":false,"error":"audio file does not exist or is not a regular file"}')
        var lower_rel = FlintStudioState._ascii_lower(rel_path)
        if not (lower_rel.endswith(".wav") or lower_rel.endswith(".qoa")):
            return (True, True, '{"ok":false,"error":"audio.play supports only .wav and .qoa files"}')

        var vol_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "volume"), Float32(1.0))
        if not vol_res[0]:
            return (True, True, '{"ok":false,"error":"volume must be a finite number"}')
        var pch_res = _parse_finite_f32_arg(doc, doc.object_get(args_node, "pitch"), Float32(1.0))
        if not pch_res[0]:
            return (True, True, '{"ok":false,"error":"pitch must be a finite number"}')
        var lp_node = doc.object_get(args_node, "looping")
        if lp_node >= 0 and doc.nodes[lp_node].kind != 1:
            return (True, True, '{"ok":false,"error":"looping must be a boolean"}')
        var looping = doc.boolean(lp_node, False)
        var pos_node = doc.object_get(args_node, "position")
        var pos_res = _parse_vec3_arg(doc, pos_node, Vec3())
        if not pos_res[0]:
            return (True, True, '{"ok":false,"error":"position must be a 3-element finite numeric array"}')

        var aud_opt = studio.app.resources.get_ptr_mut[AudioServer]()
        if not aud_opt:
            return (True, True, '{"ok":false,"error":"AudioServer resource unavailable"}')
        ref aud_srv = aud_opt.value()[unsafe_offset=0]
        var aid = aud_srv.load_audio_cached(abs_path)
        if aid < 0:
            return (True, True, '{"ok":false,"error":"failed to decode audio file"}')
        var vol = max(Float32(0.0), min(Float32(4.0), vol_res[1]))
        var pch = max(Float32(0.1), min(Float32(4.0), pch_res[1]))
        var h = (
            aud_srv.play_3d(aid, pos_res[1], Vec3(), vol, pch, BUS_SFX, looping)
            if pos_node >= 0
            else aud_srv.play_2d(aid, vol, pch, Float32(0.0), BUS_SFX, looping)
        )
        return (True, 
            False,
            '{"ok":true,"asset_path":' + json_quote(rel_path)
            + ',"asset_id":' + String(aid)
            + ',"slot":' + String(Int(h.slot))
            + ',"generation":' + String(Int(h.generation)) + "}",
        )


    # 11. studio.pie_control
    if tool_name == "studio.pie_control":
        var act = doc.text(doc.object_get(args_node, "action"), "play")
        var ticks = max(1, min(3600, doc.integer(doc.object_get(args_node, "ticks"), 1)))
        var restored_exact = False
        var was_stopped = studio.pie.mode == PIE_STOPPED
        if act == "play":
            if not studio.pie_play():
                return (True, True, '{"ok":false,"error":"pie_play failed"}')
            if was_stopped:
                trigger_event_cursor = studio._pie_trigger_buffer.total_seq
        elif act == "pause":
            _ = studio.pie_pause()
        elif act == "step":
            if was_stopped:
                trigger_event_cursor = studio._pie_trigger_buffer.total_seq
            _ = studio.pie_step(ticks)
            studio.invalidate_capture_cache()
        elif act == "stop":
            try:
                restored_exact = studio.pie_stop()
            except:
                return (True, True, '{"ok":false,"error":"pie_stop LZ4 verification failed"}')
            trigger_event_cursor = studio._pie_trigger_buffer.total_seq
            studio.invalidate_capture_cache()
        else:
            return (True, True, '{"ok":false,"error":"unknown PIE action"}')

        var m_str = "playing" if studio.pie.mode == PIE_PLAYING else ("paused" if studio.pie.mode == PIE_PAUSED else "stopped")
        return (True, 
            False,
            '{"ok":true,"pie_mode":' + json_quote(m_str)
            + ',"ticks_simulated":' + String(studio.pie.ticks_simulated)
            + ',"restored_exact":' + ("true" if restored_exact else "false")
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )


    # 12. studio.undo_redo
    if tool_name == "studio.undo_redo":
        if studio.pie.mode != PIE_STOPPED:
            return (True, True, '{"ok":false,"error":"studio.undo_redo requires PIE to be stopped (PIE is active)"}')
        var act = doc.text(doc.object_get(args_node, "action"), "undo")
        var steps = max(1, min(1024, doc.integer(doc.object_get(args_node, "steps"), 1)))
        var applied = 0
        # A socket agent may only undo / redo its own entries: stepping over the user's (or another
        # agent's) edits would silently throw their work away. It stops at the first foreign entry.
        var caller = studio._active_tx_agent_id
        var own_only = active_client_key != 0 and caller > 0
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
            return (True, True, '{"ok":false,"error":"action must be undo or redo"}')
        if stopped_at_foreign and applied == 0:
            return (True, True, '{"ok":false,"error":"the next entry was made by the user or another agent; only your own edits can be undone or redone"}')
        return (True, 
            False,
            '{"ok":true,"action":' + json_quote(act)
            + ',"applied_steps":' + String(applied)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"redo_depth":' + String(len(studio.redo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )



    # 29. code.diagnostics
    if tool_name == "code.diagnostics":
        if args_node >= 0 and doc.nodes[args_node].kind != 5:
            return (True, True, '{"ok":false,"error":"arguments must be a JSON object"}')
        var file_filter = _first_str_arg(doc, args_node, "file", "path")
        var sev_filter = _first_str_arg(doc, args_node, "severity")
        var max_items = 100
        if args_node >= 0:
            var mn = doc.object_get(args_node, "max_items")
            if mn >= 0:
                var mi = _parse_strict_json_int(doc, mn)
                if not mi[0] or mi[1] <= 0:
                    return (True, True, '{"ok":false,"error":"max_items must be a positive integer"}')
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
        var matched = diagnostics_store.query(pf, file_filter)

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
        return (True, 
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



    if tool_name == "tweaks.list":
        var r = _tool_tweaks_list(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "tweaks.set":
        var r = _tool_tweaks_set(doc, args_node, workspace_root, studio)
        return (True, r[0], r[1])
    if tool_name == "pie.inject_input":
        var r = _tool_pie_inject_input(doc, args_node, studio)
        return (True, r[0], r[1])
    if tool_name == "pie.run_playtest":
        var r = _tool_pie_run_playtest(
            doc,
            args_node,
            workspace_root,
            suppress_stdio_on_gpu_init,
            trigger_event_cursor,
            diagnostics_store,
            inline_png_out,
            studio,
            has_renderer,
            ren_ptr,
        )
        return (True, r[0], r[1])
    if tool_name == "studio.publish_web":
        var r = mcp_tool_studio_publish_web(doc, args_node, workspace_root, build_jobs, studio)
        return (True, r[0], r[1])

    return (False, True, '{"ok":false,"error":' + json_quote("unknown runtime tool: " + tool_name) + "}")
