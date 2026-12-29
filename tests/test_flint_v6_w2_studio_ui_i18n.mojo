"""Flint v6 Wave 2 — Initiative #5 Verification Suite (`test_flint_v6_w2_studio_ui_i18n.mojo`).

Tests all 5 pillars in 100% Pure Mojo 1.2 under `-O3 --fp-mode contract=off --Werror`:
  1. Panel-scoped offscreen viewports, orthographic Quad-View + PiP & GPU VisBuffer box-picking
  2. Editable `CodeDrawer` + JSON-RPC `LspClient`, circular scrollback `IdePty`,
     `TimelineCurveTrack`/`BezierKeyframe`, and 8-op `StudioCoopBridge` + `FLAD` delta autosave
  3. GPU `PRIM_GLASS_LENS` inside `UiContext`/`FlexTree`, `HudAccessibilityConfig` +
     `hud_subtitles`, right-stick (`RS`) & Nintendo Switch glyphs
  4. `.ttc` TrueType Collection loading, USE/Indic/SEA cluster reordering, full GPOS
     (SinglePos/PairPos/MarkToBase/MarkToMark), and Fluent/ICU `MessageCatalog`
  5. Concurrent domain-locked `DirectorGraph` stages with HMAC-SHA256 `AgentSessionIdentity`
     and immutable audit trails
"""
from std.collections import Dict, List
from std.ffi import external_call
from std.math import abs
from std.sys.info import CompilationTarget
from std.testing import assert_equal, assert_false, assert_true
from std.time import monotonic
from flint.ai.behavior_tree import BehaviorTree, Blackboard, BtExecutionState
from flint.app.engine_app import AppConfig, EngineApp
from flint.audio.plugin import AudioPlugin
from flint.audio.server import AudioServer
from flint.core.math import Quat, Vec3
from flint.devtools.mcp_auth import sign_mcp_envelope
from flint.devtools.problems import DIAG_ERROR, DIAG_SRC_LSP, DIAG_WARNING
from flint.ecs.world import Entity, World
from flint.input.input_map import (
    ACTION_AXIS1D,
    ACTION_AXIS2D,
    ACTION_BOOL,
    ActionChord,
    AxisCurve,
    InputContext,
    InputMap,
    MOD_NONE,
    MOD_SHIFT,
    MOD_SUPER,
)
from flint.app.window_plugin import WindowStateResource, active_window_backend_name
from flint.platform.file_dialog import (
    FILE_DIALOG_FOLDER,
    FILE_DIALOG_OPEN,
    FILE_DIALOG_SAVE,
    FileDialogRequest,
    FileFilter,
    build_kdialog_argv,
    build_xdg_portal_filechooser_argv,
    build_zenity_argv,
    escape_gvariant_string,
    open_file_dialog,
    parse_dialog_stdout_paths,
    pick_folder_dialog,
    save_file_dialog,
    win32_build_ofn_filter_utf16,
    win32_pack_openfilenamew,
    win32_parse_ofn_paths,
)
from flint.platform.android_window import (
    AndroidWindow,
    JNI_ENV_GET_ARRAY_LENGTH,
    JNI_ENV_GET_BYTE_ARRAY_REGION,
    Java_com_flint_engine_FlintActivity_flint_1android_1on_1audio_1focus_1change,
    Java_com_flint_engine_FlintActivity_flint_1android_1on_1ime_1delete_1backward,
    Java_com_flint_engine_FlintActivity_flint_1android_1on_1ime_1text_1commit,
    Java_com_flint_engine_FlintActivity_flint_1android_1on_1window_1insets_1ime,
    android_bridge_reset,
)
from flint.platform.ios_window import (
    IosWindow,
    flint_ios_main,
    flint_ios_on_audio_interruption,
    flint_ios_on_drawable_resize,
    flint_ios_on_ime_delete_backward,
    flint_ios_on_ime_text_commit,
    flint_ios_on_keyboard_height,
    flint_ios_tick,
    ios_bridge_reset,
    ios_display_link_ticks,
    ios_metal_layer_ptr,
)
from flint.platform.traits import (
    AUDIO_INTERRUPTION_BEGAN,
    AUDIO_INTERRUPTION_ENDED_NO_RESUME,
    LIFECYCLE_AUDIO_INTERRUPTION,
)
from flint.platform.kms import KmsWindow
from flint.platform.macos_window import (
    CocoaWindow,
    MACOS_DELEGATE_DID_RESIGN_KEY,
    NS_EVENT_FLAGS_CHANGED,
    NS_EVENT_SCROLL_WHEEL,
    NS_MOD_COMMAND,
    NS_MOD_SHIFT,
    NS_NOT_FOUND,
    NX_DEVICERCMDKEYMASK,
    NX_DEVICERSHIFTKEYMASK,
    macos_ime_required_selectors,
    macos_ime_state_first_rect,
    macos_ime_state_has_marked,
    macos_ime_state_marked_range,
    macos_ime_state_write_insert,
    macos_ime_state_write_marked,
    macos_ime_state_write_unmark,
    macos_utf16_offset_to_scalar,
    macos_utf16_range_to_scalar,
    macos_utf8_to_utf16_len,
    macos_utf8_truncate_len,
)
from flint.platform.os import (
    file_size,
    make_dirs,
    make_secure_temp_path,
    read_bytes,
    remove_file,
    run_process_stdout_to_file,
)
from flint.input.hidraw import (
    DS_FLAG1_LIGHTBAR,
    DS_FLAG1_PLAYER_LEDS,
    DS_TRIG_MODE_BOW,
    DS_TRIG_MODE_CONTINUOUS,
    DS_TRIG_MODE_GALLOP,
    DS_TRIG_MODE_OFF,
    DS_TRIG_MODE_SECTION,
    DS_TRIG_MODE_SLOPE_FEEDBACK,
    DS_TRIG_MODE_VIBRATION,
    DualSenseLedConfig,
    DualSenseTriggerEffect,
    HID_TRANSPORT_LINUX_HIDRAW,
    HID_TRANSPORT_MACOS_IOHID,
    HID_TRANSPORT_WIN32_HID,
    frame_dualsense_hid_report,
    pack_dualsense_adaptive_triggers_report,
    verify_dualsense_bt_crc32,
)
from flint.audio.speech import (
    A11Y_ROLE_BUTTON,
    A11Y_ROLE_CHECKBOX,
    A11Y_ROLE_SLIDER,
    A11Y_ROLE_TEXT_INPUT,
    A11Y_ROLE_TOGGLE,
    A11yTree,
    SPEECH_ROUTE_FORMANT,
    SpeechQueue,
    SpeechQueueResource,
    clear_neural_tts_provider,
    has_neural_tts_provider,
    macos_nsaccessibility_post_announcement,
    narrate_ui_focus,
    win32_uia_raise_announcement,
)
from flint.platform.win32_window import (
    IS_WINDOWS,
    WM_KILLFOCUS,
    Win32Window,
    utf8_to_utf16le,
    win32_pack_candidateform,
    win32_pack_compositionform,
)
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, RenderCameraPacket
from flint.net.coop_oplog import (
    ACTOR_HUMAN,
    EDLT_OP_DESPAWN,
    OP_CAP_ALL,
    EDLT_OP_ENV_PATCH,
    EDLT_OP_PATCH_MATERIAL,
    EDLT_OP_PATCH_META,
    EDLT_OP_PATCH_TRANSFORM,
    EDLT_OP_REPARENT,
    EDLT_OP_SPAWN,
    EDLT_OP_TWEAK_SET,
)
from flint.render.font import Glyph, SdfFont
from flint.render.plugin import MaterialOverrideComponent
from flint.scene.transform_hierarchy import LocalTransform, Parent
from flint.studio.agent_bus import (
    AgentSession,
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
)
from flint.studio.agent_critic import CriticVerdict
from flint.studio.agent_director import (
    AGENT_DOMAIN_AUDIO,
    AGENT_DOMAIN_CODE,
    AGENT_DOMAIN_LIGHTING,
    AGENT_DOMAIN_QA,
    AGENT_DOMAIN_SCENE,
    ARTIFACT_SCENE_DIGEST,
    DIRECTOR_STAGE_AUDIO,
    DIRECTOR_STAGE_GAMEPLAY,
    DIRECTOR_STAGE_LAYOUT,
    DIRECTOR_STAGE_LOOKDEV,
    DIRECTOR_STAGE_QA_PLAYTEST,
    DirectorArtifact,
    DirectorGraph,
    DirectorNode,
)
from flint.studio.agent_panel import director_concurrency_badge, draw_authenticated_theatre_strip
from flint.studio.audio_deck_panel import AudioDeckPanelState
from flint.studio.autosave import delta_journal_path, discard_snapshot, snapshot_path
from flint.studio.code_drawer import CodeDrawer, lsp_frame_jsonrpc
from flint.studio.gizmo import (
    GIZMO_AXIS_NONE,
    GIZMO_MODE_TRANSLATE,
    ViewportRay,
    emit_gizmo_draw_list,
    gizmo_world_scale_ortho,
    pick_gizmo_handle,
)
from flint.studio.graph_inspector_panel import (
    GRAPH_MODE_BEHAVIOR_TREE,
    GraphInspectorState,
    draw_graph_inspector_panel,
)
from flint.studio.ide_pty import IdePty
from flint.studio.source_editor import EmbeddedIde
from flint.studio.picking import (
    MarqueeSelectionRect,
    box_pick_ids,
    decode_visbuffer_pick_ortho,
    encode_visbuffer_words,
    visbuffer_box_pick_shader,
)
from flint.studio.studio_app import FlintStudioState
from flint.studio.studio_scene_io import unwrap_incremental_autosave_delta
from flint.studio.studio_undo import EditorTransaction, StudioCoopBridge
from flint.studio.timeline_panel import (
    BezierKeyframe,
    CURVE_HANDLE_KEY,
    CURVE_HANDLE_OUT_TANGENT,
    INTERP_BEZIER,
    TANGENT_MODE_ALIGNED,
    TRACK_FLOAT_CURVE,
    TimelineCurveTrack,
    TimelinePanelState,
    draw_timeline_panel,
)
from flint.studio.viewport_transform import (
    OffscreenViewportTarget,
    QuadViewLayout,
    VP_PANE_ORTHO_FRONT,
    VP_PANE_ORTHO_RIGHT,
    VP_PANE_ORTHO_TOP,
    VP_PANE_PERSP,
    VP_PANE_PIP,
    make_rh_reverse_z_ortho_symmetric,
)
from flint.text.catalog import (
    MessageCatalog,
    cldr_ordinal_category,
    cldr_plural_category,
    format_icu_pattern,
    format_locale_currency,
    format_locale_date,
    format_locale_float,
    format_locale_int,
    format_locale_time,
)
from flint.text.rich_text import resolve_rich_button_prompt
from flint.text.shaper import UseClusterGlyph, reorder_indic_sea_clusters, script_of
from flint.text.ttf import (
    MAX_COLR_LAYERS,
    TrueTypeFont,
    colr_find_base_glyph_record,
    cpal_lookup_rgba,
    parse_colr_cpal_layers,
    ttc_face_count,
)
from flint.ui.button_glyphs import (
    ACTION_CAMERA_RESET,
    ACTION_LOOK,
    BUTTON_A,
    BUTTON_B,
    BUTTON_BACK,
    BUTTON_LB,
    BUTTON_LT,
    BUTTON_RB,
    BUTTON_RIGHT_STICK,
    BUTTON_RIGHT_STICK_PRESS,
    BUTTON_RT,
    BUTTON_START,
    BUTTON_X,
    BUTTON_Y,
    PAD_LAYOUT_SONY,
    PAD_LAYOUT_SWITCH,
    PAD_LAYOUT_XBOX,
    button_from_pad_code,
    pad_label_for_layout,
)
from flint.platform.input import (
    InputState,
    PAD_AXIS_LEFT_X,
    PAD_AXIS_LEFT_Y,
    PAD_AXIS_RT,
    PAD_LB,
    PAD_RB,
    PAD_RIGHT_STICK,
)
from flint.ui.context import (
    CurveKeyframe,
    GradientStop,
    UiContext,
    eval_curve_keyframes,
    eval_gradient_stops,
    hex_to_rgba,
    hsv_to_rgb,
    rgb_to_hsv,
    rgba_to_hex,
    soft_wrap_text_lines,
)
from flint.ui.draw_list import (
    PRIM_GLASS_LENS,
    UI_FLAG_GLASS_DISPERSION,
    UI_FLAG_GLASS_SMIN,
    UiDrawList,
)
from flint.ui.flexbox_dock import (
    FLEX_COL,
    FLEX_ROW,
    FLEX_WRAP,
    FLEX_WRAP_REVERSE,
    FlexStyle,
    FlexTree,
    RectF,
)
from flint.ui.hud import (
    COLORBLIND_DEUTAN,
    COLORBLIND_NONE,
    COLORBLIND_PROTAN,
    COLORBLIND_TRITAN,
    HudAccessibilityConfig,
    HudSubtitleQueue,
    game_hud,
    hud_subtitles,
)
from flint.ui.liquid_glass import (
    GlassActionButton,
    GlassButton,
    GlassMaterialParams,
    GlassRangeSlider,
    GlassSlideToConfirm,
    GlassSwitch,
    GlassTabs,
)
from flint.ui.motion_kit import DynamicIsland, ShiftCard
from flint.ui.theme import StudioTheme


def _str_bytes(s: String) -> List[UInt8]:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        out.append(b[i])
    return out^


def _put_u16_be(mut out: List[UInt8], v: Int):
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


def _put_i16_be(mut out: List[UInt8], v: Int):
    var u = v & 0xFFFF
    _put_u16_be(out, u)


def _put_u32_be(mut out: List[UInt8], v: Int):
    out.append(UInt8((v >> 24) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))


def _put_tag(mut out: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(4):
        out.append(b[i])


def _build_minimal_gpos_table() -> List[UInt8]:
    """Builds a real OpenType GPOS v1.0 table with LookupType 1 (SinglePos), LookupType 2 (PairPos),
    LookupType 4 (MarkToBase), and LookupType 6 (MarkToMark)."""
    var g = List[UInt8]()
    # Header: major=1, minor=0, scriptList=10, featureList=14, lookupList=42
    _put_u16_be(g, 1); _put_u16_be(g, 0)
    _put_u16_be(g, 10)  # scriptList
    _put_u16_be(g, 14)  # featureList
    _put_u16_be(g, 42)  # lookupList

    # ScriptList at offset 10 (4 bytes): count=0
    _put_u16_be(g, 0); _put_u16_be(g, 0)

    # FeatureList at offset 14 (28 bytes: 2 + 3*6 = 20, plus 3 features of 6 bytes? Let's place features tightly)
    # Actually 3 features: 'kern' (lookups 0, 1), 'mark' (lookup 2), 'mkmk' (lookup 3)
    # Recompute exact offsets cleanly:
    g.clear()
    # Header (10 bytes): scriptList=10, featureList=12, lookupList=56
    _put_u16_be(g, 1); _put_u16_be(g, 0)
    _put_u16_be(g, 10)  # scriptList
    _put_u16_be(g, 12)  # featureList
    _put_u16_be(g, 56)  # lookupList

    # ScriptList at 10 (2 bytes): count=0
    _put_u16_be(g, 0)

    # FeatureList at 12 (44 bytes -> ends at 56):
    # count=3 (2 bytes), 3 records * 6 = 18 bytes -> feature tables start at rel 20
    # feat0 ('kern'): params=0, count=2, lookups=[0, 1] -> 8 bytes (rel 20..28)
    # feat1 ('mark'): params=0, count=1, lookups=[2]    -> 6 bytes (rel 28..34)
    # feat2 ('mkmk'): params=0, count=1, lookups=[3]    -> 6 bytes (rel 34..40) + 4 pad = 44 bytes
    _put_u16_be(g, 3)
    _put_tag(g, "kern"); _put_u16_be(g, 20)
    _put_tag(g, "mark"); _put_u16_be(g, 28)
    _put_tag(g, "mkmk"); _put_u16_be(g, 34)
    # feat0
    _put_u16_be(g, 0); _put_u16_be(g, 2); _put_u16_be(g, 0); _put_u16_be(g, 1)
    # feat1
    _put_u16_be(g, 0); _put_u16_be(g, 1); _put_u16_be(g, 2)
    # feat2
    _put_u16_be(g, 0); _put_u16_be(g, 1); _put_u16_be(g, 3)
    _put_u16_be(g, 0); _put_u16_be(g, 0)

    # LookupList at 56:
    # count=4 (2 bytes), 4 offsets (8 bytes) -> lookup0 starts at rel 10
    # Build each lookup independently first so offsets are exact!
    # Lookup 0: LookupType 1 (SinglePos Format 1): glyph 1 -> xPlacement=12, yPlacement=34, xAdvance=50
    var l0 = List[UInt8]()
    _put_u16_be(l0, 1); _put_u16_be(l0, 0); _put_u16_be(l0, 1); _put_u16_be(l0, 8)  # subtable at rel 8
    # SinglePos Format 1 at rel 8: fmt=1, cov=12, vfmt=0x07 (xP,yP,xA), values(6B) -> cov at rel 12
    _put_u16_be(l0, 1); _put_u16_be(l0, 12); _put_u16_be(l0, 7)
    _put_i16_be(l0, 12); _put_i16_be(l0, 34); _put_i16_be(l0, 50)
    # Coverage Format 1: fmt=1, count=1, glyph=1
    _put_u16_be(l0, 1); _put_u16_be(l0, 1); _put_u16_be(l0, 1)

    # Lookup 1: LookupType 2 (PairPos Format 1): pair (glyph 1, glyph 2) -> xAdvance=-80
    var l1 = List[UInt8]()
    _put_u16_be(l1, 2); _put_u16_be(l1, 0); _put_u16_be(l1, 1); _put_u16_be(l1, 8)
    # PairPos Format 1 at subtable: fmt=1, cov=12, vf1=4(xAdv), vf2=0, pairSetCount=1, pairSetOff[0]=18
    _put_u16_be(l1, 1); _put_u16_be(l1, 12); _put_u16_be(l1, 4); _put_u16_be(l1, 0); _put_u16_be(l1, 1); _put_u16_be(l1, 18)
    # Coverage at rel 12 (6 bytes): glyph 1
    _put_u16_be(l1, 1); _put_u16_be(l1, 1); _put_u16_be(l1, 1)
    # PairSet at rel 18: pairValueCount=1, secondGlyph=2, xAdv=-80
    _put_u16_be(l1, 1); _put_u16_be(l1, 2); _put_i16_be(l1, -80)

    # Lookup 2: LookupType 4 (MarkToBase Format 1): base=1 (anchor 300,700), mark=3 (anchor 100,500) -> (200, 200)
    var l2 = List[UInt8]()
    _put_u16_be(l2, 4); _put_u16_be(l2, 0); _put_u16_be(l2, 1); _put_u16_be(l2, 8)
    # MarkBasePos Format 1 (12 bytes): fmt=1, markCov=12, baseCov=18, classCount=1, markArr=24, baseArr=36
    _put_u16_be(l2, 1); _put_u16_be(l2, 12); _put_u16_be(l2, 18); _put_u16_be(l2, 1); _put_u16_be(l2, 24); _put_u16_be(l2, 36)
    # markCov at 12 (6B): glyph 3
    _put_u16_be(l2, 1); _put_u16_be(l2, 1); _put_u16_be(l2, 3)
    # baseCov at 18 (6B): glyph 1
    _put_u16_be(l2, 1); _put_u16_be(l2, 1); _put_u16_be(l2, 1)
    # markArr at 24 (12B): count=1, rec=(class=0, anchor=6), anchor(fmt=1, x=100, y=500)
    _put_u16_be(l2, 1); _put_u16_be(l2, 0); _put_u16_be(l2, 6)
    _put_u16_be(l2, 1); _put_i16_be(l2, 100); _put_i16_be(l2, 500)
    # baseArr at 36 (10B): count=1, anchor=4, anchor(fmt=1, x=300, y=700)
    _put_u16_be(l2, 1); _put_u16_be(l2, 4)
    _put_u16_be(l2, 1); _put_i16_be(l2, 300); _put_i16_be(l2, 700)

    # Lookup 3: LookupType 6 (MarkToMark Format 1): baseMark=3 (anchor 120,620), mark=4 (anchor 100,500) -> (20, 120)
    var l3 = List[UInt8]()
    _put_u16_be(l3, 6); _put_u16_be(l3, 0); _put_u16_be(l3, 1); _put_u16_be(l3, 8)
    _put_u16_be(l3, 1); _put_u16_be(l3, 12); _put_u16_be(l3, 18); _put_u16_be(l3, 1); _put_u16_be(l3, 24); _put_u16_be(l3, 36)
    # mark1Cov (attaching mark) = glyph 4
    _put_u16_be(l3, 1); _put_u16_be(l3, 1); _put_u16_be(l3, 4)
    # mark2Cov (base mark) = glyph 3
    _put_u16_be(l3, 1); _put_u16_be(l3, 1); _put_u16_be(l3, 3)
    # mark1Arr: count=1, class=0, anchor=6, anchor(100, 500)
    _put_u16_be(l3, 1); _put_u16_be(l3, 0); _put_u16_be(l3, 6)
    _put_u16_be(l3, 1); _put_i16_be(l3, 100); _put_i16_be(l3, 500)
    # mark2Arr: count=1, anchor=4, anchor(120, 620)
    _put_u16_be(l3, 1); _put_u16_be(l3, 4)
    _put_u16_be(l3, 1); _put_i16_be(l3, 120); _put_i16_be(l3, 620)

    var off0 = 10
    var off1 = off0 + len(l0)
    var off2 = off1 + len(l1)
    var off3 = off2 + len(l2)
    _put_u16_be(g, 4)
    _put_u16_be(g, off0); _put_u16_be(g, off1); _put_u16_be(g, off2); _put_u16_be(g, off3)
    for b in l0: g.append(b)
    for b in l1: g.append(b)
    for b in l2: g.append(b)
    for b in l3: g.append(b)
    return g^


def _build_synthetic_ttf_face(upem: Int, num_glyphs: Int, include_gpos: Bool = False) -> Tuple[List[String], List[List[UInt8]]]:
    """Builds minimal valid TrueType tables (`head`, `hhea`, `maxp`, `cmap`, `hmtx`, `loca`, `glyf`, optional `GPOS`)."""
    var names = List[String]()
    var blobs = List[List[UInt8]]()

    # head (54 bytes): unitsPerEm at +18, indexToLocFormat=0 (short) at +50
    var head = List[UInt8](length=54, fill=0)
    head[18] = UInt8((upem >> 8) & 0xFF); head[19] = UInt8(upem & 0xFF)
    names.append("head"); blobs.append(head^)

    # hhea (36 bytes): ascender=800 at +4, descender=-200 at +6, numberOfHMetrics=num_glyphs at +34
    var hhea = List[UInt8](length=36, fill=0)
    hhea[4] = UInt8((800 >> 8) & 0xFF); hhea[5] = UInt8(800 & 0xFF)
    var desc_u = (-200) & 0xFFFF
    hhea[6] = UInt8((desc_u >> 8) & 0xFF); hhea[7] = UInt8(desc_u & 0xFF)
    hhea[34] = UInt8((num_glyphs >> 8) & 0xFF); hhea[35] = UInt8(num_glyphs & 0xFF)
    names.append("hhea"); blobs.append(hhea^)

    # maxp (6 bytes): version=0x00010000, numGlyphs at +4
    var maxp = List[UInt8]()
    _put_u32_be(maxp, 0x00010000); _put_u16_be(maxp, num_glyphs)
    names.append("maxp"); blobs.append(maxp^)

    # cmap (format 4 mapping 'A'..'D' -> glyphs 1..4)
    var cmap = List[UInt8]()
    _put_u16_be(cmap, 0); _put_u16_be(cmap, 1)  # version=0, numTables=1
    _put_u16_be(cmap, 3); _put_u16_be(cmap, 1); _put_u32_be(cmap, 12)  # platform=3, enc=1, off=12
    # Format 4 subtable (2 segments: 65..68 + 0xFFFF): length = 14 + 2 + 4*2*2 = 32
    _put_u16_be(cmap, 4); _put_u16_be(cmap, 32); _put_u16_be(cmap, 0)
    _put_u16_be(cmap, 4); _put_u16_be(cmap, 4); _put_u16_be(cmap, 1); _put_u16_be(cmap, 0)
    _put_u16_be(cmap, 68); _put_u16_be(cmap, 0xFFFF)  # endCode
    _put_u16_be(cmap, 0)  # reservedPad
    _put_u16_be(cmap, 65); _put_u16_be(cmap, 0xFFFF)  # startCode
    _put_i16_be(cmap, -64); _put_u16_be(cmap, 1)      # idDelta (65 - 64 = 1)
    _put_u16_be(cmap, 0); _put_u16_be(cmap, 0)        # idRangeOffset
    names.append("cmap"); blobs.append(cmap^)

    # hmtx: num_glyphs * 4 bytes (advance=600, lsb=0)
    var hmtx = List[UInt8]()
    for _ in range(num_glyphs):
        _put_u16_be(hmtx, 600); _put_i16_be(hmtx, 0)
    names.append("hmtx"); blobs.append(hmtx^)

    # loca (short format: (num_glyphs + 1) * 2 bytes, all 0)
    var loca = List[UInt8](length=(num_glyphs + 1) * 2, fill=0)
    names.append("loca"); blobs.append(loca^)

    # glyf (4 bytes dummy)
    var glyf = List[UInt8](length=4, fill=0)
    names.append("glyf"); blobs.append(glyf^)

    if include_gpos:
        names.append("GPOS"); blobs.append(_build_minimal_gpos_table())

    return (names^, blobs^)


def _build_synthetic_ttc_two_faces() -> List[UInt8]:
    """Builds a valid 2-face TrueType Collection (`.ttc` `ttcf`) binary with Face 0 (upem=1000, GPOS)
    and Face 1 (upem=2048, 8 glyphs)."""
    var f0 = _build_synthetic_ttf_face(1000, 6, include_gpos=True)
    var f1 = _build_synthetic_ttf_face(2048, 8, include_gpos=False)

    var ttc = List[UInt8]()
    # TTC Header v1.0: "ttcf", major=1, minor=0, numFonts=2, offset[0], offset[1] -> 20 bytes
    var dir0_off = 20
    var dir0_sz = 12 + len(f0[0]) * 16
    var dir1_off = dir0_off + dir0_sz
    var dir1_sz = 12 + len(f1[0]) * 16
    var data_off = dir1_off + dir1_sz

    _put_tag(ttc, "ttcf")
    _put_u16_be(ttc, 1); _put_u16_be(ttc, 0)
    _put_u32_be(ttc, 2)
    _put_u32_be(ttc, dir0_off)
    _put_u32_be(ttc, dir1_off)

    # Precompute absolute data offsets for face 0 and face 1 tables
    var f0_offs = List[Int]()
    var cur = data_off
    for i in range(len(f0[1])):
        f0_offs.append(cur)
        cur += len(f0[1][i])
    var f1_offs = List[Int]()
    for i in range(len(f1[1])):
        f1_offs.append(cur)
        cur += len(f1[1][i])

    # Face 0 sfnt directory
    _put_u32_be(ttc, 0x00010000); _put_u16_be(ttc, len(f0[0])); _put_u16_be(ttc, 0); _put_u16_be(ttc, 0); _put_u16_be(ttc, 0)
    for i in range(len(f0[0])):
        _put_tag(ttc, f0[0][i]); _put_u32_be(ttc, 0); _put_u32_be(ttc, f0_offs[i]); _put_u32_be(ttc, len(f0[1][i]))

    # Face 1 sfnt directory
    _put_u32_be(ttc, 0x00010000); _put_u16_be(ttc, len(f1[0])); _put_u16_be(ttc, 0); _put_u16_be(ttc, 0); _put_u16_be(ttc, 0)
    for i in range(len(f1[0])):
        _put_tag(ttc, f1[0][i]); _put_u32_be(ttc, 0); _put_u32_be(ttc, f1_offs[i]); _put_u32_be(ttc, len(f1[1][i]))

    # Append all table payloads
    for i in range(len(f0[1])):
        for b in f0[1][i]:
            ttc.append(b)
    for i in range(len(f1[1])):
        for b in f1[1][i]:
            ttc.append(b)
    return ttc^


# ============================================================================
# Pillar 1 Tests: Offscreen Viewport, Ortho Quad-View & GPU Box-Picking
# ============================================================================

def test_pillar1_offscreen_quadview_and_box_picking() raises:
    # 1a. Panel-scoped OffscreenViewportTarget eliminates hidden-panel overdraw
    var panel = RectF(260.0, 48.0, 760.0, 520.0)
    var tgt = OffscreenViewportTarget.from_panel(0, panel, ui_scale=1.0)
    assert_equal(tgt.phys_w, 760)
    assert_equal(tgt.phys_h, 520)
    var savings = tgt.overdraw_savings_ratio(1920, 1080)
    assert_true(savings > Float32(0.80))

    # 1b. Real Reverse-Z orthographic projection matrix
    var ortho_m = make_rh_reverse_z_ortho_symmetric(Float32(10.0), Float32(5.0), Float32(0.1), Float32(100.1))
    var z_near = ortho_m.at(2, 2) * Float32(-0.1) + ortho_m.at(2, 3)
    var z_far = ortho_m.at(2, 2) * Float32(-100.1) + ortho_m.at(2, 3)
    assert_true(abs(z_near - Float32(1.0)) < Float32(1.0e-4))
    assert_true(abs(z_far - Float32(0.0)) < Float32(1.0e-4))

    # 1c. Quad-View (Persp + Top/Front/Right Ortho) + PiP sub-viewport
    var qv = QuadViewLayout()
    qv.enabled = True
    qv.configure_pip(True, Vec3(0.0, 3.0, 8.0), Vec3(0.0, 0.0, 0.0), Float32(45.0), "Hero Cam")
    qv.sync_layout(
        RectF(0.0, 0.0, 1000.0, 600.0),
        Float32(1.0),
        Vec3(0.0, 3.0, 10.0),
        Vec3(0.0, 0.0, -1.0),
        Vec3(1.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Float32(55.0),
        Float32(0.15),
        Float32(1000.0),
        False,
    )
    assert_equal(qv.active_pane_count(), 5)
    assert_equal(qv.pane_at(100.0, 100.0), VP_PANE_PERSP)
    assert_equal(qv.pane_at(700.0, 100.0), VP_PANE_ORTHO_TOP)
    assert_equal(qv.pane_at(100.0, 450.0), VP_PANE_ORTHO_FRONT)
    assert_equal(qv.pane_at(550.0, 350.0), VP_PANE_ORTHO_RIGHT)
    assert_equal(qv.pane_at(950.0, 560.0), VP_PANE_PIP)
    assert_true(qv.panes[1].cam_ortho)
    assert_true(qv.panes[2].cam_ortho)
    assert_true(qv.panes[3].cam_ortho)

    # Parallel rays in ortho pane & distance-invariant gizmo scale
    var r0 = qv.panes[2].ray_at_logical(50.0, 400.0)
    var r1 = qv.panes[2].ray_at_logical(350.0, 400.0)
    assert_true((r0.dir - r1.dir).length() < Float32(1.0e-5))
    assert_true((r1.origin - r0.origin).length() > Float32(1.0))
    var g_near = gizmo_world_scale_ortho(Float32(6.0), 600, Float32(96.0))
    var g_far = qv.panes[2].gizmo_scale(Vec3(0.0, 0.0, -500.0), Float32(96.0))
    assert_true(g_near > Float32(0.0) and g_far > Float32(0.0))

    # 1d. Orthographic VisBuffer pick decoding & GPU box-picking
    var vis_words = encode_visbuffer_words(3, 12, 5, 7)
    var inst_to_ent: List[Int] = [10, 20, 30, 42]
    var opick = decode_visbuffer_pick_ortho(
        50, 50, vis_words[0], vis_words[1], Float32(0.9), 100, 100,
        Vec3(0.0, 0.0, 20.0), Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0),
        Float32(5.0), Float32(0.0), Float32(100.0), inst_to_ent,
    )
    assert_true(opick.hit)
    assert_equal(opick.entity_id, 42)
    assert_true(abs(opick.linear_depth_m - Float32(10.0)) < Float32(0.05))

    var spv = visbuffer_box_pick_shader()
    assert_true(len(spv) > 20)
    assert_equal(spv[0], UInt32(0x07230203))

    var w = 16
    var h = 16
    var vw0 = List[UInt32](length=w * h, fill=0)
    var vw1 = List[UInt32](length=w * h, fill=0)
    var e1 = encode_visbuffer_words(1, 0, 0, 0)
    var e2 = encode_visbuffer_words(2, 0, 0, 0)
    var e3 = encode_visbuffer_words(3, 0, 0, 0)
    vw0[4 * w + 4] = e1[0]; vw1[4 * w + 4] = e1[1]
    vw0[5 * w + 6] = e2[0]; vw1[5 * w + 6] = e2[1]
    vw0[14 * w + 14] = e3[0]; vw1[14 * w + 14] = e3[1]  # outside marquee
    var hits = box_pick_ids(MarqueeSelectionRect(2, 2, 8, 8), vw0, vw1, w, h, inst_to_ent)
    assert_equal(len(hits), 2)
    assert_equal(hits[0], 20)
    assert_equal(hits[1], 30)

    # 1e. Live FlintStudioState ortho & quad-view toggles
    var studio = FlintStudioState(headless=True)
    assert_false(studio.cam_ortho)
    studio.toggle_ortho_camera()
    assert_true(studio.cam_ortho)
    studio.toggle_quad_view()
    assert_true(studio.viewport_ctrl.quad_view.enabled)
    assert_equal(studio.viewport_ctrl.quad_view.active_pane_count(), 4)
    studio.set_pip_viewport(True, Vec3(0.0, 2.0, 5.0), Vec3(0.0, 0.0, 0.0))
    assert_equal(studio.viewport_ctrl.quad_view.active_pane_count(), 5)
    print("[PASS] Pillar 1: Offscreen Viewports, Ortho Quad-View, PiP & GPU Box-Picking")


# ============================================================================
# Pillar 2 Tests: Editable CodeDrawer + LspClient, IdePty Scrollback,
#                 Timeline Curves & 8-Op StudioCoopBridge
# ============================================================================

def test_pillar2_studio_shell_lsp_pty_curves_coop() raises:
    # 2a. Editable CodeDrawer + JSON-RPC LspClient -> ProblemStore
    var drawer = CodeDrawer()
    _ = drawer.open_source("/project/src/hero.mojo", "def main():\n    var x = 1\n")
    _ = drawer.lsp_initialize("/project")
    assert_true(drawer.set_cursor(1, 13))
    assert_true(drawer.insert_text_at_cursor(" + 2"))
    assert_true(drawer.tabs[0].dirty)
    assert_true(drawer.tabs[0].lines[1] == "    var x = 1 + 2")
    assert_true(drawer.undo_edit())
    assert_true(drawer.tabs[0].lines[1] == "    var x = 1")
    assert_true(drawer.redo_edit())
    assert_true(drawer.tabs[0].lines[1] == "    var x = 1 + 2")

    var comp_id = drawer.lsp_request_completion()
    var hover_id = drawer.lsp_request_hover()
    var out_frames = drawer.lsp.drain_outbound()
    assert_true(len(out_frames) >= 5)

    # Feed framed LSP initialize + publishDiagnostics + completion + hover responses
    var resp_init = lsp_frame_jsonrpc('{"jsonrpc":"2.0","id":1,"result":{"capabilities":{}}}')
    var resp_diag = lsp_frame_jsonrpc(
        '{"jsonrpc":"2.0","method":"textDocument/publishDiagnostics","params":{'
        + '"uri":"file:///project/src/hero.mojo","diagnostics":['
        + '{"range":{"start":{"line":1,"character":8},"end":{"line":1,"character":9}},'
        + '"severity":1,"message":"unused variable x"},'
        + '{"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":3}},'
        + '"severity":2,"message":"missing docstring"}]}}'
    )
    var resp_comp = lsp_frame_jsonrpc(
        '{"jsonrpc":"2.0","id":' + String(comp_id) + ',"result":{"items":[{"label":"Vec3","detail":"struct Vec3","kind":23}]}}'
    )
    var resp_hover = lsp_frame_jsonrpc(
        '{"jsonrpc":"2.0","id":' + String(hover_id) + ',"result":{"contents":{"kind":"markdown","value":"`var x: Int`"}}}'
    )
    var parsed = drawer.lsp_feed_bytes(_str_bytes(resp_init + resp_diag + resp_comp + resp_hover))
    assert_equal(parsed, 4)
    assert_true(drawer.lsp.initialized)
    assert_equal(len(drawer.problems.items), 2)
    assert_equal(drawer.problems.items[0].source, DIAG_SRC_LSP)
    assert_equal(drawer.problems.items[0].severity, DIAG_ERROR)
    assert_equal(drawer.problems.items[0].line, 2)
    assert_equal(drawer.problems.items[0].col, 9)
    assert_equal(drawer.problems.items[1].severity, DIAG_WARNING)
    assert_equal(len(drawer.lsp.last_completions), 1)
    assert_equal(drawer.lsp.last_completions[0].label, "Vec3")
    assert_true(drawer.lsp.last_hover.valid)

    # 2b. IdePty circular scrollback buffer & scroll offset navigation
    var pty = IdePty(scrollback_capacity=5)
    var pushed = pty.ingest_output_bytes(_str_bytes("L0\r\nL1\nL2\nL3\nL4\nL5\nL6\n"))
    assert_equal(pushed, 7)
    assert_equal(pty.scrollback_count(), 5)
    assert_equal(pty.scrollback_line_at(0), "L2")
    assert_equal(pty.scrollback_line_at(4), "L6")
    var bottom_view = pty.visible_scrollback_lines(3)
    assert_equal(len(bottom_view), 3)
    assert_equal(bottom_view[0], "L4")
    assert_equal(bottom_view[2], "L6")
    pty.scroll_up(2, viewport_rows=3)
    var top_view = pty.visible_scrollback_lines(3)
    assert_equal(top_view[0], "L2")
    assert_equal(top_view[2], "L4")
    pty.scroll_to_bottom()
    assert_equal(pty.scroll_offset, 0)

    # 2c. TimelineCurveTrack & BezierKeyframe direct-manipulation handles
    var ct = TimelineCurveTrack(1, "Exposure", "exposure", 0xFFFBBF24, 0.0, 2.0)
    _ = ct.add_keyframe(BezierKeyframe(0.0, 0.2, -0.2, 0.0, 0.3, 0.0, TANGENT_MODE_ALIGNED, True))
    _ = ct.add_keyframe(BezierKeyframe(2.0, 1.8, -0.3, 0.0, 0.2, 0.0, TANGENT_MODE_ALIGNED, False))
    var mid_before = ct.evaluate(1.0)
    assert_true(abs(mid_before - Float32(1.0)) < Float32(0.05))
    # Drag outgoing tangent upward -> mid value increases, aligned incoming tangent mirrors cleanly
    assert_true(ct.drag_tangent_handle(0, True, Float32(0.5), Float32(1.2)))
    assert_true(ct.keyframes[0].in_dv < Float32(0.0))
    var mid_after = ct.evaluate(1.0)
    assert_true(mid_after > mid_before + Float32(0.15))
    # Frame-snapped keyframe drag
    var new_i = ct.drag_keyframe(1, Float32(2.008), Float32(1.6), snap_fps=60)
    assert_equal(new_i, 1)
    assert_true(abs(ct.keyframes[1].value - Float32(1.6)) < Float32(1.0e-4))
    var rect = RectF(0.0, 0.0, 400.0, 160.0)
    var hit_k = ct.hit_test_handle(Float32(0.0), ct._to_screen(0.0, 0.2, rect, 4.0)[1], rect, 4.0)
    assert_equal(hit_k[0], 0)
    assert_equal(hit_k[1], CURVE_HANDLE_KEY)
    var out_scr = ct._to_screen(ct.keyframes[0].time_sec + ct.keyframes[0].out_dt, ct.keyframes[0].value + ct.keyframes[0].out_dv, rect, 4.0)
    var hit_t = ct.hit_test_handle(out_scr[0], out_scr[1], rect, 4.0)
    assert_equal(hit_t[1], CURVE_HANDLE_OUT_TANGENT)

    var tl = TimelinePanelState()
    tl.curve_view = True
    tl.curve_tracks.append(ct^)
    var ui = UiContext()
    _ = draw_timeline_panel(ui, tl, RectF(0.0, 0.0, 640.0, 220.0), StudioTheme())
    assert_true(len(ui.draw_list.prims) > 10)

    # 2d. 8-Op StudioCoopBridge + Incremental FLAD Delta Autosave
    var world_a = World()
    var world_b = World()
    var bridge_a = StudioCoopBridge(UInt16(1), ACTOR_HUMAN)
    var bridge_b = StudioCoopBridge(UInt16(2), ACTOR_HUMAN)
    bridge_b.oplog.grant_peer_caps(UInt16(1), OP_CAP_ALL)
    bridge_a.oplog.grant_peer_caps(UInt16(2), OP_CAP_ALL)
    var undo_a = List[EditorTransaction]()

    var parent_a = world_a.spawn()
    _ = world_a.insert[LocalTransform](parent_a, LocalTransform(Vec3(1.0, 2.0, 3.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    var child_a = world_a.spawn()
    _ = world_a.insert[LocalTransform](child_a, LocalTransform(Vec3(4.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    var temp_a = world_a.spawn()
    _ = world_a.insert[LocalTransform](temp_a, LocalTransform())

    # 1. SPAWN
    var op_sp1 = bridge_a.record_spawn_edit(world_a, parent_a, 1000, undo_a)
    var op_sp2 = bridge_a.record_spawn_edit(world_a, child_a, 1001, undo_a)
    var op_sp3 = bridge_a.record_spawn_edit(world_a, temp_a, 1002, undo_a)
    assert_true(op_sp1[0] and op_sp2[0] and op_sp3[0])
    assert_equal(op_sp1[1].op_kind, EDLT_OP_SPAWN)
    # 2. REPARENT
    var op_rep = bridge_a.record_reparent_edit(child_a, op_sp1[1].entity_id, 0, 1003, undo_a)
    assert_true(op_rep[0] and op_rep[1].op_kind == EDLT_OP_REPARENT)
    # 3. PATCH_TRANSFORM
    _ = world_a.insert[LocalTransform](parent_a, LocalTransform(Vec3(5.0, 6.0, 7.0), Quat.identity(), Vec3(2.0, 2.0, 2.0)))
    var op_tr = bridge_a.record_transform_edit(world_a, parent_a, Vec3(1.0, 2.0, 3.0), Quat.identity(), Vec3(1.0, 1.0, 1.0), 1004, undo_a)
    assert_true(op_tr[0] and op_tr[1].op_kind == EDLT_OP_PATCH_TRANSFORM)
    # 4. PATCH_MATERIAL
    var mat = MaterialOverrideComponent()
    mat.base_color = Vec3(0.9, 0.2, 0.1)
    mat.roughness = Float32(0.25)
    mat.metallic = Float32(0.8)
    _ = world_a.insert[MaterialOverrideComponent](parent_a, mat^)
    var op_mat = bridge_a.record_material_edit(world_a, parent_a, MaterialOverrideComponent(), 1005, undo_a)
    assert_true(op_mat[0] and op_mat[1].op_kind == EDLT_OP_PATCH_MATERIAL)
    # 5. PATCH_META
    var op_meta = bridge_a.record_meta_edit(parent_a, "Entity", "HeroRoot", 1006, undo_a)
    assert_true(op_meta[0] and op_meta[1].op_kind == EDLT_OP_PATCH_META)
    # 6. ENV_PATCH
    var op_env = bridge_a.record_env_patch("{}", '{"mood":"sunset","exposure":1.25}', 1007, undo_a)
    assert_true(op_env[0] and op_env[1].op_kind == EDLT_OP_ENV_PATCH)
    # 7. TWEAK_SET
    var op_tw = bridge_a.record_tweak_set("lighting.exposure", Float32(1.0), Float32(1.45), 1008, undo_a)
    assert_true(op_tw[0] and op_tw[1].op_kind == EDLT_OP_TWEAK_SET)
    # 8. DESPAWN
    var op_desp = bridge_a.record_despawn_edit(world_a, temp_a, 1009, undo_a)
    assert_true(op_desp[0] and op_desp[1].op_kind == EDLT_OP_DESPAWN)

    # Flush incremental FLAD autosave delta before draining network batches
    var as_seq = bridge_a.flush_incremental_autosave()
    assert_equal(as_seq, UInt64(1))
    assert_equal(bridge_a.autosave_journal.frame_count(), 1)
    var unwr = unwrap_incremental_autosave_delta(bridge_a.autosave_journal.frames[0])
    assert_true(unwr[0])
    assert_equal(unwr[2], UInt64(1))

    # Replicate all 8 ops to Peer B
    var batches = bridge_a.drain_outbound_batches()
    var total_applied = 0
    for bi in range(len(batches)):
        total_applied += bridge_b.ingest_remote_batch(world_b, batches[bi], 2000 + UInt64(bi))
    assert_equal(total_applied, 10)
    assert_equal(bridge_b.latest_env_patch, '{"mood":"sunset","exposure":1.25}')
    var tw_b = bridge_b.synced_tweaks.get("lighting.exposure")
    assert_true(Bool(tw_b) and abs(tw_b.value() - Float32(1.45)) < Float32(1.0e-4))
    var name_b = bridge_b.entity_meta_names.get(op_sp1[1].entity_id)
    assert_true(Bool(name_b) and name_b.value() == "HeroRoot")
    var pb_bits = bridge_b.coop_to_entity.get(op_sp1[1].entity_id)
    var cb_bits = bridge_b.coop_to_entity.get(op_sp2[1].entity_id)
    var tb_bits = bridge_b.coop_to_entity.get(op_sp3[1].entity_id)
    assert_true(Bool(pb_bits) and Bool(cb_bits) and Bool(tb_bits))
    var pe_b = world_b.get_ptr[LocalTransform](Entity.from_bits(pb_bits.value()))
    assert_true(Bool(pe_b) and abs(pe_b.value()[unsafe_offset=0].translation.x - Float32(5.0)) < Float32(1.0e-4))
    var par_comp = world_b.get_ptr[Parent](Entity.from_bits(cb_bits.value()))
    assert_true(Bool(par_comp))
    assert_false(world_b.is_alive(Entity.from_bits(tb_bits.value())))
    print("[PASS] Pillar 2: Editable CodeDrawer + LspClient, IdePty Scrollback, Timeline Curves & 8-Op Coop")


# ============================================================================
# Pillar 3 Tests: GPU Liquid-Glass FlexTree UI & Accessible Localized HUD
# ============================================================================

def test_pillar3_gpu_liquid_glass_hud_a11y_and_glyphs() raises:
    # 3a. Direct PRIM_GLASS_LENS primitive metadata verification
    var dl = UiDrawList()
    dl.add_glass_lens(
        10.0, 20.0, 200.0, 80.0, 0x66121824, 0x99EBF6FF,
        corner_radius=16.0, ior=1.52, dispersion=0.06, blur_radius=12.0, smin_k=14.0,
    )
    assert_equal(len(dl.prims), 1)
    var p = dl.prims[0]
    assert_equal(p.header & UInt32(0xF), PRIM_GLASS_LENS)
    assert_true((p.header & (UI_FLAG_GLASS_DISPERSION << UInt32(16))) != 0)
    assert_true((p.header & (UI_FLAG_GLASS_SMIN << UInt32(16))) != 0)
    assert_true(abs(p.u0 - Float32(1.52)) < Float32(1.0e-4))
    assert_true(abs(p.v0 - Float32(0.06)) < Float32(1.0e-4))
    assert_true(abs(p.u1 - Float32(12.0)) < Float32(1.0e-4))
    assert_true(abs(p.v1 - Float32(14.0)) < Float32(1.0e-4))

    # 3b. FlexTree + UiContext Liquid Glass & MotionKit integration
    var ft = FlexTree()
    var root_st = FlexStyle.col(8.0, 10.0).with_glass(0x5C121824, 14.0, 1.5, 0.05, 10.0, 6.0)
    root_st.fixed_w = 300.0
    root_st.fixed_h = 200.0
    _ = ft.add_node(-1, root_st)
    ft.solve(RectF(0.0, 0.0, 300.0, 200.0), 0)
    var emitted_ft = ft.emit_glass_backdrops(dl)
    assert_equal(emitted_ft, 1)

    var ctx = UiContext()
    ctx.begin_frame(InputState(), 1280.0, 720.0, 1.0 / 60.0)
    ctx.begin_glass_box("glass_panel", FlexStyle.col(6.0, 10.0), GlassMaterialParams.frosted(), 14.0, 8.0)
    var gbtn = GlassButton("Deploy")
    var gact = GlassActionButton("Build")
    var gtabs = GlassTabs(3, 1)
    var gsw = GlassSwitch(True)
    var gsld = GlassRangeSlider(0.65)
    var isl = DynamicIsland()
    var card = ShiftCard("Status", "Ready")
    _ = ctx.glass_button("gbtn", gbtn)
    _ = ctx.glass_action_button("gact", gact)
    _ = ctx.glass_tabs("gtabs", gtabs)
    _ = ctx.glass_switch("gsw", gsw)
    _ = ctx.glass_range_slider("gsld", gsld)
    _ = ctx.motion_dynamic_island("isl", isl)
    _ = ctx.motion_shift_card("card", card)
    ctx.end_box()
    ctx.end_frame()

    var glass_lens_count = 0
    for i in range(len(ctx.draw_list.prims)):
        if (ctx.draw_list.prims[i].header & UInt32(0xF)) == PRIM_GLASS_LENS:
            glass_lens_count += 1
    assert_true(glass_lens_count >= 7)

    # Also verify GlassSlideToConfirm GPU render path
    var slide = GlassSlideToConfirm()
    var dl_s = UiDrawList()
    slide.render(dl_s, StudioTheme(), 0.0, 0.0, 220.0, 44.0)
    var has_slide_lens = False
    for i in range(len(dl_s.prims)):
        if (dl_s.prims[i].header & UInt32(0xF)) == PRIM_GLASS_LENS:
            has_slide_lens = True
    assert_true(has_slide_lens)

    # 3c. HudAccessibilityConfig, colorblind palettes & hud_subtitles
    var a_def = HudAccessibilityConfig(1.0, 1.0, False, COLORBLIND_NONE)
    var a_deut = HudAccessibilityConfig(1.4, 1.2, True, COLORBLIND_DEUTAN)
    var a_prot = HudAccessibilityConfig(1.0, 1.0, False, COLORBLIND_PROTAN)
    var a_trit = HudAccessibilityConfig(1.0, 1.0, False, COLORBLIND_TRITAN)
    assert_true(a_def.hp_color(Float32(0.8)) != a_deut.hp_color(Float32(0.8)))
    assert_true(a_def.hp_color(Float32(0.15)) != a_prot.hp_color(Float32(0.15)))
    assert_true(a_deut.hp_color(Float32(0.5)) != a_trit.hp_color(Float32(0.5)))
    assert_true(a_deut.effective_text_scale() > Float32(1.5))

    var subs = HudSubtitleQueue(max_visible=2)
    subs.push("Mira", "Hold the bridge!", duration_sec=3.0)
    subs.push("Kael", "Incoming storm front.", duration_sec=1.0)
    subs.push("Oracle", "Power restored.", duration_sec=5.0)
    assert_equal(subs.active_count(), 2)  # capped at max_visible=2
    subs.tick(Float32(1.5))
    assert_equal(subs.active_count(), 1)  # "Kael" expired, "Oracle" remains

    var hud_ctx = UiContext()
    hud_ctx.set_locale("de-DE")
    hud_ctx.catalog.set_message("hud.hp", "LP")
    hud_ctx.catalog.set_message("hud.score", "PUNKTE")
    var n_hud = game_hud(hud_ctx, 72, 100, 12500, 0.0, 0.0, 1280.0, 720.0, True, "ESC", "F8", a_deut)
    var n_sub = hud_subtitles(hud_ctx, subs, a_deut, 0.0, 0.0, 1280.0, 720.0)
    assert_true(n_hud > 5)
    assert_true(n_sub >= 1)

    # 3d. Right-stick (RS) & Nintendo Switch button glyphs
    assert_equal(button_from_pad_code(PAD_RIGHT_STICK), BUTTON_RIGHT_STICK_PRESS)
    assert_equal(pad_label_for_layout(BUTTON_RIGHT_STICK, PAD_LAYOUT_XBOX), "RS")
    assert_equal(pad_label_for_layout(BUTTON_RIGHT_STICK_PRESS, PAD_LAYOUT_XBOX), "RS")
    assert_equal(pad_label_for_layout(BUTTON_RIGHT_STICK_PRESS, PAD_LAYOUT_SONY), "R3")
    assert_equal(pad_label_for_layout(BUTTON_A, PAD_LAYOUT_SWITCH), "B")
    assert_equal(pad_label_for_layout(BUTTON_B, PAD_LAYOUT_SWITCH), "A")
    assert_equal(pad_label_for_layout(BUTTON_X, PAD_LAYOUT_SWITCH), "Y")
    assert_equal(pad_label_for_layout(BUTTON_Y, PAD_LAYOUT_SWITCH), "X")
    assert_equal(pad_label_for_layout(BUTTON_LB, PAD_LAYOUT_SWITCH), "L")
    assert_equal(pad_label_for_layout(BUTTON_RB, PAD_LAYOUT_SWITCH), "R")
    assert_equal(pad_label_for_layout(BUTTON_LT, PAD_LAYOUT_SWITCH), "ZL")
    assert_equal(pad_label_for_layout(BUTTON_RT, PAD_LAYOUT_SWITCH), "ZR")
    assert_equal(pad_label_for_layout(BUTTON_START, PAD_LAYOUT_SWITCH), "+")
    assert_equal(pad_label_for_layout(BUTTON_BACK, PAD_LAYOUT_SWITCH), "-")
    var imap = InputMap()
    var pr_look = resolve_rich_button_prompt(imap, ACTION_LOOK, "", True, PAD_LAYOUT_SWITCH)
    assert_equal(pr_look[1], "RS")
    var pr_rst = resolve_rich_button_prompt(imap, ACTION_CAMERA_RESET, "", True, PAD_LAYOUT_SONY)
    assert_equal(pr_rst[1], "R3")
    print("[PASS] Pillar 3: GPU Liquid-Glass FlexTree UI, Accessible HUD, Subtitles & Switch/RS Glyphs")


# ============================================================================
# Pillar 4 Tests: .ttc Collections, USE/Indic/SEA Shaping, Full GPOS & Fluent/ICU
# ============================================================================

def test_pillar4_ttc_indic_sea_gpos_and_fluent_icu() raises:
    # 4a. TrueType Collection (.ttc ttcf) loading + Full GPOS (LookupTypes 1/2/4/6)
    var ttc_bytes = _build_synthetic_ttc_two_faces()
    assert_equal(ttc_face_count(ttc_bytes), 2)

    var face0 = TrueTypeFont()
    assert_true(face0.load_ttc_face(ttc_bytes.copy(), face_index=0))
    assert_equal(face0.ttc_num_faces, 2)
    assert_equal(face0.ttc_face_index, 0)
    assert_equal(face0.units_per_em, 1000)
    assert_equal(face0.glyph_count, 6)

    # Verify GPOS LookupType 1 (SinglePos), 2 (PairPos), 4 (MarkToBase), 6 (MarkToMark)
    var sp = face0.single_pos_offset(1)
    assert_true(sp[0])
    assert_true(abs(sp[1] - Float32(12.0)) < Float32(1.0e-3))
    assert_true(abs(sp[2] - Float32(34.0)) < Float32(1.0e-3))
    assert_true(abs(sp[3] - Float32(50.0)) < Float32(1.0e-3))
    assert_true(abs(face0.kerning(1, 2) - Float32(-80.0)) < Float32(1.0e-3))
    var mb = face0.mark_base_offset(1, 3)
    assert_true(mb[0])
    assert_true(abs(mb[1] - Float32(200.0)) < Float32(1.0e-3))
    assert_true(abs(mb[2] - Float32(200.0)) < Float32(1.0e-3))
    var mm = face0.mark_mark_offset(3, 4)
    assert_true(mm[0])
    assert_true(abs(mm[1] - Float32(20.0)) < Float32(1.0e-3))
    assert_true(abs(mm[2] - Float32(120.0)) < Float32(1.0e-3))

    var face1 = TrueTypeFont()
    assert_true(face1.load_ttc_face(ttc_bytes.copy(), face_index=1))
    assert_equal(face1.ttc_face_index, 1)
    assert_equal(face1.units_per_em, 2048)
    assert_equal(face1.glyph_count, 8)
    var face_oob = TrueTypeFont()
    assert_false(face_oob.load_ttc_face(ttc_bytes.copy(), face_index=2))

    # 4b. Script detection & USE / Indic / SEA syllable cluster reordering
    assert_equal(script_of(0x0915), "deva")
    assert_equal(script_of(0x0995), "beng")
    assert_equal(script_of(0x0B95), "taml")
    assert_equal(script_of(0x0E01), "thai")
    assert_equal(script_of(0x1780), "khmr")
    assert_equal(script_of(0x1000), "mymr")

    # Devanagari pre-base matra I (U+093F) moves before conjunct (Ka + Virama + Ssa + I -> I + Ka + Virama + Ssa)
    var deva_in = List[UseClusterGlyph]()
    deva_in.append(UseClusterGlyph(0x0915, 10, 0, 0))  # Ka
    deva_in.append(UseClusterGlyph(0x094D, 11, 1, 0))  # Virama
    deva_in.append(UseClusterGlyph(0x0937, 12, 2, 0))  # Ssa
    deva_in.append(UseClusterGlyph(0x093F, 13, 3, 0))  # Matra I (pre-base)
    var deva_out = reorder_indic_sea_clusters(deva_in, "deva")
    assert_equal(len(deva_out), 4)
    assert_equal(deva_out[0].codepoint, 0x093F)
    assert_equal(deva_out[1].codepoint, 0x0915)
    assert_equal(deva_out[3].cluster, 0)  # unified syllable cluster

    # Devanagari Reph: Ra (0x0930) + Virama (0x094D) + Ka (0x0915) -> Ka + Ra + Virama
    var reph_in = List[UseClusterGlyph]()
    reph_in.append(UseClusterGlyph(0x0930, 20, 0, 0))
    reph_in.append(UseClusterGlyph(0x094D, 21, 1, 0))
    reph_in.append(UseClusterGlyph(0x0915, 22, 2, 0))
    var reph_out = reorder_indic_sea_clusters(reph_in, "deva")
    assert_equal(reph_out[0].codepoint, 0x0915)
    assert_equal(reph_out[1].codepoint, 0x0930)
    assert_equal(reph_out[2].codepoint, 0x094D)

    # Khmer pre-base vowel E (U+17C1) moves before base consonant Ka (U+1780)
    var khmr_in = List[UseClusterGlyph]()
    khmr_in.append(UseClusterGlyph(0x1780, 30, 0, 0))
    khmr_in.append(UseClusterGlyph(0x17C1, 31, 1, 0))
    var khmr_out = reorder_indic_sea_clusters(khmr_in, "khmr")
    assert_equal(khmr_out[0].codepoint, 0x17C1)
    assert_equal(khmr_out[1].codepoint, 0x1780)

    # Thai canonical mark ordering: tone (0x0E48) + above-vowel (0x0E35) -> vowel before tone
    var thai_in = List[UseClusterGlyph]()
    thai_in.append(UseClusterGlyph(0x0E01, 40, 0, 0))
    thai_in.append(UseClusterGlyph(0x0E48, 41, 1, 0))
    thai_in.append(UseClusterGlyph(0x0E35, 42, 2, 0))
    var thai_out = reorder_indic_sea_clusters(thai_in, "thai")
    assert_equal(thai_out[1].codepoint, 0x0E35)
    assert_equal(thai_out[2].codepoint, 0x0E48)

    # 4c. Fluent/ICU MessageCatalog: named placeholders, CLDR plurals & locale numbers
    assert_equal(cldr_plural_category("en-US", 1), "one")
    assert_equal(cldr_plural_category("en-US", 2), "other")
    assert_equal(cldr_plural_category("fr-FR", 0), "one")
    assert_equal(cldr_plural_category("ru-RU", 21), "one")
    assert_equal(cldr_plural_category("ru-RU", 23), "few")
    assert_equal(cldr_plural_category("ru-RU", 25), "many")
    assert_equal(cldr_plural_category("ar", 0), "zero")
    assert_equal(cldr_plural_category("ar", 1), "one")
    assert_equal(cldr_plural_category("ar", 2), "two")
    assert_equal(cldr_plural_category("ar", 5), "few")
    assert_equal(cldr_plural_category("ar", 15), "many")
    assert_equal(cldr_plural_category("ar", 100), "other")
    assert_equal(cldr_plural_category("ja-JP", 1), "other")

    assert_equal(format_locale_int("en-US", 1250000), "1,250,000")
    assert_equal(format_locale_int("de-DE", 1250000), "1.250.000")
    assert_equal(format_locale_int("fr-FR", 1250000), "1 250 000")
    assert_equal(format_locale_float("de-DE", Float32(1234.5), 1), "1.234,5")

    var json_cat = (
        '{"en":{'
        + '"greet":"Hello, {name}!",'
        + '"items":"{count, plural, =0 {No items} one {# item} other {# items}}",'
        + '"coins":{"one":"{count} coin","other":"{count} coins"}'
        + '},"de":{'
        + '"greet":"Hallo, {name}!",'
        + '"coins":{"one":"{count} Muenze","other":"{count} Muenzen"}'
        + '}}'
    )
    var cat_en = MessageCatalog(_str_bytes(json_cat), "en-US")
    assert_equal(cat_en.format_one("greet", "name", "Flint"), "Hello, Flint!")
    assert_equal(cat_en.format_plural("items", 0), "No items")
    assert_equal(cat_en.format_plural("items", 1), "1 item")
    assert_equal(cat_en.format_plural("items", 1250), "1,250 items")
    assert_equal(cat_en.format_plural("coins", 1), "1 coin")
    assert_equal(cat_en.format_plural("coins", 4200), "4,200 coins")

    var cat_de = MessageCatalog(_str_bytes(json_cat), "de-DE")
    assert_equal(cat_de.format_one("greet", "name", "Flint"), "Hallo, Flint!")
    assert_equal(cat_de.format_plural("coins", 4200), "4.200 Muenzen")
    print("[PASS] Pillar 4: .ttc Collections, USE/Indic/SEA Shaping, Full GPOS & Fluent/ICU Catalog")


# ============================================================================
# Pillar 5 Tests: Concurrent Authenticated Multi-Agent Studio Theatre
# ============================================================================

def test_pillar5_concurrent_authenticated_agent_theatre() raises:
    var g = DirectorGraph.concurrent_studio_pipeline("Build sunset harbor showcase", workspace_trusted=True)
    # 5a. Start & pass Layout (AGENT_DOMAIN_SCENE)
    var s0 = g.begin_stage_authenticated(DIRECTOR_STAGE_LAYOUT, UInt64(101), 1, "sess_layout", UInt64(1111))
    assert_true(s0[0])
    assert_equal(g.locked_domain_mask(), AGENT_DOMAIN_SCENE)
    var c0 = s0[2].clone_client_signer()
    var env0 = sign_mcp_envelope(c0, '{"tool":"ecs.spawn_entity"}')
    var auth0 = g.authorize_session_tool("sess_layout", "ecs.spawn_entity", env0)
    assert_true(auth0[0])
    # Replay of same signed envelope MUST be rejected!
    var replay0 = g.authorize_session_tool("sess_layout", "ecs.spawn_entity", env0)
    assert_false(replay0[0])
    # Forged / tampered signature MUST be rejected!
    var forged = '{"seq":2,"sig":"0000000000000000000000000000000000000000000000000000000000000000","payload":{"tool":"ecs.spawn_entity"}}'
    var bad_auth = g.authorize_session_tool("sess_layout", "ecs.spawn_entity", forged)
    assert_false(bad_auth[0])
    # Missing HMAC envelope MUST be rejected when require_hmac_auth=True!
    var missing_auth = g.authorize_session_tool("sess_layout", "ecs.spawn_entity", "")
    assert_false(missing_auth[0])

    var v_pass = CriticVerdict()
    v_pass.passed = True
    var comp0 = g.complete_stage(
        DIRECTOR_STAGE_LAYOUT, v_pass, DirectorArtifact(ARTIFACT_SCENE_DIGEST, DIRECTOR_STAGE_LAYOUT, DIRECTOR_STAGE_LOOKDEV, "Layout done")
    )
    assert_true(comp0[0])
    assert_equal(g.locked_domain_mask(), UInt32(0))

    # 5b. Disjoint domains (LIGHTING, AUDIO, CODE) run CONCURRENTLY!
    var ready = g.ready_stages()
    assert_equal(len(ready), 3)
    var s_look = g.begin_stage_authenticated(DIRECTOR_STAGE_LOOKDEV, UInt64(201), 2, "sess_lookdev", UInt64(2222))
    var s_aud = g.begin_stage_authenticated(DIRECTOR_STAGE_AUDIO, UInt64(202), 3, "sess_audio", UInt64(3333))
    var s_code = g.begin_stage_authenticated(DIRECTOR_STAGE_GAMEPLAY, UInt64(203), 4, "sess_code", UInt64(4444))
    assert_true(s_look[0] and s_aud[0] and s_code[0])
    assert_equal(len(g.running_stages()), 3)
    assert_equal(g.locked_domain_mask(), AGENT_DOMAIN_LIGHTING | AGENT_DOMAIN_AUDIO | AGENT_DOMAIN_CODE)

    # Conflicting domain lock stage MUST be blocked while LookDev holds AGENT_DOMAIN_LIGHTING
    var conflict_node = DirectorNode(
        99, "LookDev-2", ROLE_LOOKDEV_ARTIST, "Extra lighting pass", domain_mask=AGENT_DOMAIN_LIGHTING
    )
    g.nodes.append(conflict_node^)
    var conflict_chk = g.can_start_stage(99)
    assert_false(conflict_chk[0])

    # Per-session HMAC-verified role allowlists work concurrently for each session
    var c_look = s_look[2].clone_client_signer()
    var c_code = s_code[2].clone_client_signer()
    var env_look_ok = sign_mcp_envelope(c_look, '{"tool":"scene.set_mood"}')
    var env_look_deny = sign_mcp_envelope(c_look, '{"tool":"code.build_hot_reload"}')
    var env_code_ok = sign_mcp_envelope(c_code, '{"tool":"code.build_hot_reload"}')
    assert_true(g.authorize_session_tool("sess_lookdev", "scene.set_mood", env_look_ok)[0])
    assert_false(g.authorize_session_tool("sess_lookdev", "code.build_hot_reload", env_look_deny)[0])
    assert_true(g.authorize_session_tool("sess_code", "code.build_hot_reload", env_code_ok)[0])

    # Verify HMAC verified flags & immutable audit trail
    var si_look = g.find_session_index("sess_lookdev")
    var si_code = g.find_session_index("sess_code")
    assert_true(si_look >= 0 and g.sessions[si_look].hmac_verified)
    assert_true(si_code >= 0 and g.sessions[si_code].hmac_verified)
    assert_true(len(g.audit_log) >= 7)

    # Verify AgentSession binding & Agent Panel concurrency badge/strip
    var bus_sess = AgentSession(1, ROLE_LOOKDEV_ARTIST)
    bus_sess.bind_authenticated_session("sess_lookdev", AGENT_DOMAIN_LIGHTING, True)
    assert_true(bus_sess.hmac_verified)
    assert_equal(bus_sess.domain_mask, AGENT_DOMAIN_LIGHTING)

    var badge = director_concurrency_badge(g)
    assert_true(badge.find("Active:3").or_else(-1) >= 0)
    assert_true(badge.find("lighting").or_else(-1) >= 0)
    assert_true(badge.find("HMAC:").or_else(-1) >= 0)
    var dl = UiDrawList()
    var added = draw_authenticated_theatre_strip(dl, 0, SdfFont(), StudioTheme(), g, 0.0, 0.0, 420.0)
    assert_true(added >= 1)
    print("[PASS] Pillar 5: Concurrent Domain-Locked Authenticated Multi-Agent Studio Theatre")


# ============================================================================
# Pillar 6 Tests: Wave 2A Live Studio Authoring Cutover
# ============================================================================

def test_pillar6_wave2a_authoring_cutover() raises:
    # 6a. Timeline CurveTrack bridge, .flseq v3 roundtrip, dope-sheet authoring & Combat/Motion sub-lanes
    var tl = TimelinePanelState()
    var ti = tl.add_track(TRACK_FLOAT_CURVE, "Exposure")
    assert_true(tl.tracks[ti].curve_track_idx >= 0, "TRACK_FLOAT_CURVE must auto-bridge to TimelineCurveTrack")
    tl.playhead_sec = Float32(0.0)
    _ = tl.insert_keyframe_at_playhead(ti)
    tl.tracks[ti].keyframes[0].v0 = Float32(1.0)
    tl.playhead_sec = Float32(1.0)
    _ = tl.insert_keyframe_at_playhead(ti)
    tl.tracks[ti].keyframes[1].v0 = Float32(3.0)
    tl.tracks[ti].keyframes[0].interp = INTERP_BEZIER
    tl.sync_curve_track_from_dope(ti)
    var cidx = tl.tracks[ti].curve_track_idx
    tl.curve_tracks[cidx].keyframes[0].out_dt = Float32(0.25)
    tl.curve_tracks[cidx].keyframes[0].out_dv = Float32(0.8)

    var eval_mid = tl.evaluate_at(Float32(0.5))
    assert_true(len(eval_mid.curve_values) >= 1 and eval_mid.curve_values[0] > Float32(1.0) and eval_mid.curve_values[0] < Float32(3.5))
    # Mute track suppresses evaluation
    assert_true(tl.toggle_track_mute(ti))
    assert_true(tl.tracks[ti].muted)
    var eval_muted = tl.evaluate_at(Float32(0.5))
    assert_equal(len(eval_muted.curve_values), 0)
    assert_true(tl.toggle_track_mute(ti))
    assert_false(tl.tracks[ti].muted)

    # .flseq v3 JSON roundtrip preserves curve track Bezier tangents
    var flseq_v3 = tl.to_flseq_json()
    assert_true(flseq_v3.find('"version":3').or_else(-1) >= 0 and flseq_v3.find('"curve_tracks"').or_else(-1) >= 0)
    var tl_reloaded = TimelinePanelState()
    assert_true(tl_reloaded.load_flseq_json(flseq_v3))
    assert_true(len(tl_reloaded.curve_tracks) >= 1)
    assert_true(abs(tl_reloaded.curve_tracks[0].keyframes[0].out_dv - Float32(0.8)) < Float32(0.01))

    # Move/delete keyframe, CombatTiming & MotionSequence docked sub-lanes
    var moved_idx = tl.move_keyframe(ti, 1, Float32(1.5))
    assert_true(moved_idx >= 0 and abs(tl.tracks[ti].keyframes[moved_idx].time_sec - Float32(1.5)) < Float32(0.02))
    assert_true(tl.delete_keyframe(ti, moved_idx))
    assert_equal(len(tl.tracks[ti].keyframes), 1)
    tl.combat_fps = 60
    tl.combat_end_frame = 40
    tl.combat_impact_frame = 10
    tl.combat_close_frame = 20
    tl.combat_chain_frame = 28
    assert_true(tl.move_combat_marker(0, 14))
    assert_equal(tl.combat_impact_frame, 14)
    tl.motion_cue_frames.append(12)
    tl.motion_cue_labels.append("HitSpark")
    var ui_tl = UiContext()
    ui_tl.begin_frame(InputState(), Float32(800.0), Float32(600.0))
    _ = draw_timeline_panel(ui_tl, tl, RectF(0, 0, 760, 260), StudioTheme())
    assert_true(len(ui_tl.draw_list.prims) > 20)

    # 6b. Graph Inspector real BehaviorTree Mojo ejection + pan/zoom canvas
    var gi = GraphInspectorState()
    var bt = BehaviorTree()
    _ = bt.begin_sequence()
    _ = bt.add_wait(Float32(0.5))
    _ = bt.add_action(1)
    bt.end_composite()
    var bt_exec = BtExecutionState()
    var bt_bb = Blackboard()
    gi.load_behavior_tree(bt, bt_exec, bt_bb, "Guard")
    assert_equal(gi.mode, GRAPH_MODE_BEHAVIOR_TREE)
    var ej = gi.eject_to_mojo()
    assert_true(ej[1].find("var b = BehaviorTree()").or_else(-1) >= 0 and ej[1].find("b.end_composite()").or_else(-1) >= 0, "BT eject must emit real BehaviorTree code: " + ej[1])
    assert_true(ej[1].find("TODO").or_else(-1) < 0, "BT eject must not emit TODO stubs")
    var ui_gi = UiContext()
    ui_gi.begin_frame(InputState(), Float32(800.0), Float32(600.0))
    ui_gi.mouse_x = Float32(200.0)
    ui_gi.mouse_y = Float32(180.0)
    ui_gi.mouse_wheel = Float32(1.0)
    var old_zoom = gi.zoom
    _ = draw_graph_inspector_panel(ui_gi, gi, RectF(0, 0, 600, 360), StudioTheme())
    assert_true(gi.zoom > old_zoom, "Graph Inspector wheel scroll must zoom in around cursor")

    # 6c. CodeDrawer live UTF-8 editing, selection, clipboard, undo/redo, completion popup & docked PTY UI
    var cd = CodeDrawer()
    _ = cd.open_source("test.mojo", "var x = 1\n")
    cd.has_keyboard_focus = True
    _ = cd.set_cursor(0, 9)
    assert_true(cd.insert_text_at_cursor(" + 2"))
    assert_equal(cd.tabs[0].lines[0], "var x = 1 + 2")
    for _ in range(5):
        cd.move_cursor_left(True)
    var copied = cd.copy_selection()
    assert_equal(copied, "1 + 2")
    assert_true(cd.delete_selection())
    assert_equal(cd.tabs[0].lines[0], "var x = ")
    assert_true(cd.paste_text(copied))
    assert_equal(cd.tabs[0].lines[0], "var x = 1 + 2")
    assert_true(cd.undo_edit())
    assert_true(cd.redo_edit())
    var ide = EmbeddedIde()
    ide.docked_mode = True
    var dl_pty = UiDrawList()
    ide.draw_docked_ui(dl_pty, 0, SdfFont(), Float32(0.0), Float32(0.0), Float32(480.0), Float32(220.0), True)
    assert_true(len(dl_pty.prims) > 0, "EmbeddedIde.draw_docked_ui must emit GPU SDF terminal primitives")

    # 6d. AudioDeck live Cycles editing + user_rt60_override survives AudioServer telemetry sync
    var ad = AudioDeckPanelState()
    ad.cycles_code = "bd ~ sn ~"
    ad.cycles_code_dirty = True
    ad.code_cursor = 9
    ad.code_editing = True
    assert_equal(ad.cycles_code, "bd ~ sn ~")
    ad.room_rt60_sec = Float32(1.85)
    ad.user_rt60_override = True
    var asrv = AudioServer()
    ad.sync_to_audio_server(asrv)
    assert_true(abs(ad.room_rt60_sec - Float32(1.85)) < Float32(0.01), "user_rt60_override must prevent telemetry clobber")

    # 6e. Ortho gizmo picking/drawing + RenderCameraPacket.ortho_height + live EDLT/FLAD incremental autosave & recovery
    var cam_pkt = RenderCameraPacket(ortho_height=Float32(10.0))
    assert_true(abs(cam_pkt.ortho_height - Float32(10.0)) < Float32(0.001))
    var dl_gz = UiDrawList()
    emit_gizmo_draw_list(
        dl_gz, Vec3(0.0, 0.0, 0.0), GIZMO_MODE_TRANSLATE, GIZMO_AXIS_NONE,
        Float32(0.0), Float32(0.0), Float32(640.0), Float32(480.0),
        Vec3(0.0, 0.0, 10.0), Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0),
        Float32(60.0), is_ortho=True, ortho_half_height=Float32(5.0),
    )
    assert_true(len(dl_gz.prims) > 0, "Ortho gizmo emit_gizmo_draw_list must render handles")
    var picked_h = pick_gizmo_handle(
        Float32(360.0), Float32(240.0),
        Vec3(0.0, 0.0, 0.0), GIZMO_MODE_TRANSLATE,
        Float32(0.0), Float32(0.0), Float32(640.0), Float32(480.0),
        Vec3(0.0, 0.0, 10.0), Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0),
        Float32(60.0), is_ortho=True, ortho_half_height=Float32(5.0),
    )
    assert_true(picked_h != GIZMO_AXIS_NONE, "Ortho pick_gizmo_handle must hit +X axis handle")

    var tmp_root = "/tmp/flint-w2a-flad-" + String(external_call["getpid", Int32]()) + "-" + String(monotonic())
    assert_true(make_dirs(tmp_root))
    var sc_path = tmp_root + "/scenes/demo.flscn"
    var st = FlintStudioState(
        project_root=tmp_root, headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=320, height=200, worker_threads=0
    )
    st.scene_file_path = sc_path
    var eid = st.spawn_entity("HeroProp")
    assert_true(st.save_scene_file())
    # First autosave writes full base snapshot
    assert_true(st.write_autosave())
    assert_true(file_size(snapshot_path(tmp_root, sc_path)) > 0)
    # Transform edit via commit_node_edit stamps EDLT v2 op -> second autosave writes incremental FLAD v1 delta journal!
    var view = st.entities[eid].copy()
    view.translation = Vec3(Float32(7.25), Float32(1.5), Float32(-3.0))
    assert_true(st.commit_node_edit(eid, view^, "Move HeroProp"))
    assert_true(len(st.coop_bridge.outbound_ops) >= 1, "commit_node_edit must stamp live EDLT v2 op")
    assert_true(st.write_autosave())
    assert_true(
        len(st.coop_bridge.outbound_ops) >= 1,
        "write_autosave must use independent autosave_journal_cursor and NEVER clear unsent co-op outbound_ops",
    )
    var flad_p = delta_journal_path(tmp_root, sc_path)
    assert_true(file_size(flad_p) > 0, "Second autosave after transform edit must write incremental FLAD v1 journal")

    # Selective peer undo reverts local peer transform edit cleanly
    assert_true(st.selective_undo_local_peer())
    assert_true(abs(st.entities[eid].translation.x) < Float32(0.01), "selective_undo_local_peer must revert local peer edit")

    # Fresh session recovers base snapshot + replays FLAD v1 delta journal!
    var fresh = FlintStudioState(
        project_root=tmp_root, headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD, width=320, height=200, worker_threads=0
    )
    assert_true(fresh.recover_autosave())
    var rec_e = -1
    for ei in range(len(fresh.entities)):
        if fresh.entities[ei].alive and fresh.entities[ei].name == "HeroProp":
            rec_e = ei
            break
    assert_true(rec_e >= 0)
    assert_true(abs(fresh.entities[rec_e].translation.x - Float32(7.25)) < Float32(0.05), "Recovered scene must replay FLAD v1 transform delta")
    discard_snapshot(tmp_root, sc_path)
    _ = remove_file(sc_path)
    print("[PASS] Pillar 6: Wave 2A Timeline/Graph/CodeDrawer/AudioDeck/OrthoGizmo & Incremental FLAD Autosave")


def test_pillar7_pod4_platform_ui_text_input() raises:
    # 1. Desktop platform guards, DPI, IME, pointer lock, multi-monitor KMS & window_plugin
    assert_false(IS_WINDOWS, "IS_WINDOWS must be False on Linux host")
    assert_true(active_window_backend_name().byte_length() > 0)
    var w32 = Win32Window()
    w32.apply_dpi_changed_rect(144, Int32(10), Int32(20), Int32(1930), Int32(1100))
    assert_equal(w32.dpi, 144)
    assert_equal(w32.width, 1920)
    assert_equal(w32.height, 1080)
    assert_true(abs(w32.content_scale() - Float32(1.5)) < Float32(0.01))
    w32.set_text_input(True, Float32(120.0), Float32(240.0), Float32(2.0), Float32(18.0))
    assert_true(w32.ime_active and w32.ime_caret_x == 120 and w32.ime_caret_y == 240)
    assert_equal(len(win32_pack_compositionform(10, 20)), 28)
    assert_equal(len(win32_pack_candidateform(10, 20)), 32)
    w32.set_pointer_lock(True)
    var w32_in = InputState()
    w32.process_win32_message(WM_KILLFOCUS, UInt64(0), Int64(0), w32_in)
    assert_false(w32.pointer_locked, "WM_KILLFOCUS must release Win32 pointer lock")

    var mac = CocoaWindow()
    mac.width = 1280
    mac.height = 720
    mac.set_text_input(True, Float32(100.0), Float32(50.0), Float32(2.0), Float32(20.0))
    var caret_r = mac.first_rect_for_character_range()
    assert_true(abs(caret_r.x - 100.0) < 0.01 and abs(caret_r.y - 650.0) < 0.01)
    var mac_in = InputState()
    mac.apply_marked_text("にほ", 2, 0, mac_in)
    assert_true(mac_in.ime_active and mac_in.ime_preedit == "にほ")
    mac.apply_insert_text("日本", mac_in)
    assert_equal(mac_in.ime_commit, "日本")
    mac.process_cocoa_event(NS_EVENT_SCROLL_WHEEL, 0, UInt64(0), 0.0, 0.0, 0.0, 0.0, 2.5, "", mac_in, -1.25)
    assert_true(abs(mac_in.wheel - Float32(2.5)) < Float32(0.01))
    assert_true(abs(mac_in.wheel_x - Float32(-1.25)) < Float32(0.01))
    mac.process_cocoa_event(
        NS_EVENT_FLAGS_CHANGED, 60, NS_MOD_SHIFT | NX_DEVICERSHIFTKEYMASK | NS_MOD_COMMAND | NX_DEVICERCMDKEYMASK,
        0.0, 0.0, 0.0, 0.0, 0.0, "", mac_in,
    )
    assert_true(mac_in.key_down(344) and not mac_in.key_down(340), "RShift must map to 344 distinct from LShift 340")
    assert_true(mac_in.key_down(347) and not mac_in.key_down(343), "RCmd must map to 347 distinct from LCmd 343")
    mac.set_pointer_lock(True)
    mac.handle_delegate_event(MACOS_DELEGATE_DID_RESIGN_KEY)
    assert_false(mac.pointer_locked, "MACOS_DELEGATE_DID_RESIGN_KEY must release pointer lock")
    mac.push_dropped_file("/tmp/scene.flint", mac_in)
    assert_equal(len(mac.pending_dropped_files), 1)
    var kms = KmsWindow()
    assert_equal(len(kms.list_connected_outputs(-1)), 0)
    assert_false(kms.choose_output(-1, 1))
    var wres = WindowStateResource(headless=True)
    wres.set_text_input(True, Float32(10.0), Float32(20.0), Float32(2.0), Float32(14.0))
    assert_true(wres.text_input_wanted)

    # 2. Pure-Mojo Native File Dialogs (`file_dialog.mojo`)
    var flt = List[FileFilter]()
    flt.append(FileFilter("Images", "*.png;*.jpg"))
    var req = FileDialogRequest("Open Texture", "/tmp", "hero.png", flt.copy(), True)
    var w_filt = win32_build_ofn_filter_utf16(flt)
    assert_true(len(w_filt) > 4 and w_filt[len(w_filt) - 1] == 0 and w_filt[len(w_filt) - 2] == 0)
    var ofn = win32_pack_openfilenamew(0, 0x1000, 0x2000, 260, 0, 0, 0x80000)
    assert_equal(len(ofn), 152)
    var multi_u16 = utf8_to_utf16le("C:\\assets", True)
    for u in utf8_to_utf16le("a.png", True):
        multi_u16.append(u)
    for u in utf8_to_utf16le("b.png", True):
        multi_u16.append(u)
    multi_u16.append(UInt16(0))
    var parsed_w = win32_parse_ofn_paths(multi_u16, True)
    assert_equal(len(parsed_w), 2)
    assert_equal(parsed_w[0], "C:\\assets\\a.png")
    assert_equal(parsed_w[1], "C:\\assets\\b.png")
    var z_argv = build_zenity_argv(FILE_DIALOG_OPEN, req)
    assert_true(len(z_argv) >= 4 and z_argv[1] == "--file-selection")
    var k_argv = build_kdialog_argv(FILE_DIALOG_SAVE, req)
    assert_true(len(k_argv) >= 4)
    var p_argv = build_xdg_portal_filechooser_argv(FILE_DIALOG_FOLDER, req)
    assert_true(len(p_argv) >= 10)
    var std_paths = parse_dialog_stdout_paths("/tmp/one.png\n/tmp/two.png\r\n")
    assert_equal(len(std_paths), 2)
    assert_equal(std_paths[1], "/tmp/two.png")
    var dr_open = open_file_dialog("Open", "/tmp", flt, True, dry_run=True)
    var dr_save = save_file_dialog("Save", "/tmp", "out.png", flt, dry_run=True)
    var dr_dir = pick_folder_dialog("Folder", "/tmp", dry_run=True)
    assert_true(dr_open.backend.byte_length() > 0 and dr_save.backend.byte_length() > 0 and dr_dir.backend.byte_length() > 0)

    # 3. Persistent A11yTree + Upward-Cycle-Free SpeechQueueResource & FocusableUi
    var a11y = A11yTree()
    a11y.upsert(10, A11Y_ROLE_BUTTON, "Play", Float32(10.0), Float32(20.0), Float32(120.0), Float32(36.0))
    a11y.upsert(11, A11Y_ROLE_CHECKBOX, "VSync", Float32(10.0), Float32(70.0), Float32(120.0), Float32(24.0), parent_id=10, checked=True)
    assert_equal(a11y.node_count(), 2)
    assert_true(a11y.set_focus(11))
    var fn_opt = a11y.focused_node()
    assert_true(Bool(fn_opt))
    assert_true(fn_opt.value().announcement_text().find("VSync, checkbox, checked").or_else(-1) >= 0)
    assert_equal(a11y.hit_test(Float32(25.0), Float32(80.0)), UInt64(11))
    assert_equal(len(a11y.children_of(10)), 1)
    assert_true(a11y.remove_node(11))
    assert_equal(a11y.node_count(), 1)
    assert_false(win32_uia_raise_announcement("Hello"))
    assert_false(macos_nsaccessibility_post_announcement(""))
    assert_equal(macos_nsaccessibility_post_announcement("Hello"), CompilationTarget.is_macos())

    # 4. LRU SDF Atlas Eviction (`render/font.mojo`)
    var lru_font = SdfFont()
    lru_font.valid = True
    lru_font.atlas_width = 64
    lru_font.atlas_height = 64
    lru_font.channels = 1
    lru_font.baked_count = 1
    lru_font.baked_height = 32
    lru_font.atlas = List[UInt8](length=64 * 64, fill=0)
    lru_font.lookup = List[Int](length=0x2700, fill=-1)
    lru_font.glyphs.append(Glyph())  # baked slot 0
    # Dynamic slot 1 (stale, frame 1) & dynamic slot 2 (active, frame 2)
    var g1 = Glyph()
    g1.x = 0; g1.y = 32; g1.w = 16; g1.h = 16; g1.last_used_frame = 1
    lru_font.glyphs.append(g1)
    lru_font.dynamic_slot_cap_w[1] = 16
    lru_font.dynamic_slot_cap_h[1] = 16
    lru_font.dynamic_slot_codes[1] = 0x4E00
    lru_font.extra[0x4E00] = 1
    var g2 = Glyph()
    g2.x = 16; g2.y = 32; g2.w = 16; g2.h = 16; g2.last_used_frame = 2
    lru_font.glyphs.append(g2)
    lru_font.dynamic_slot_cap_w[2] = 16
    lru_font.dynamic_slot_cap_h[2] = 16
    lru_font.dynamic_slot_codes[2] = 0x4E01
    lru_font.extra[0x4E01] = 2
    lru_font.frame_counter = 2
    var evicted = lru_font._evict_lru_slot(12, 12)
    assert_equal(evicted[2], 1, "LRU must evict oldest frame-1 slot 1 and preserve active frame-2 slot 2")
    assert_equal(lru_font.lru_evictions, 1)
    assert_equal(lru_font.flushes, 0)
    assert_equal(lru_font.glyph_index(0x4E00), -1)
    assert_equal(lru_font.glyph_index(0x4E01), 2, "Active mid-frame glyph must stay intact")

    # 5. OpenType COLR v0 + CPAL Color Emoji Parser (`text/ttf.mojo`)
    # Build a synthetic CPAL v0 table with 2 palettes x 2 entries (4 BGRA ColorRecords)
    var cpal = List[UInt8]()
    # Header: version=0, numPaletteEntries=2, numPalettes=2, numColorRecords=4, colorRecordsOffset=16
    var cpal_hdr: List[Int] = [0, 0, 0, 2, 0, 2, 0, 4, 0, 0, 0, 16, 0, 0, 0, 2]
    for b in cpal_hdr:
        cpal.append(UInt8(b))
    # Palette 0: entry 0 = Red (B=0,G=0,R=255,A=255), entry 1 = Yellow (B=0,G=220,R=255,A=255)
    # Palette 1: entry 0 = Blue (B=255,G=0,R=0,A=255), entry 1 = Green (B=0,G=200,R=0,A=255)
    var cpal_cols: List[Int] = [0, 0, 255, 255, 0, 220, 255, 255, 255, 0, 0, 255, 0, 200, 0, 255]
    for b in cpal_cols:
        cpal.append(UInt8(b))
    # Build synthetic COLR v0 table: 1 BaseGlyphRecord (gid=42, firstLayer=0, numLayers=3) at off=14, LayerRecords at off=20
    var colr = List[UInt8]()
    var colr_bytes: List[Int] = [
        0, 0, 0, 1, 0, 0, 0, 14, 0, 0, 0, 20, 0, 3,  # header (14 bytes)
        0, 42, 0, 0, 0, 3,                           # BaseGlyphRecord: gid=42, first=0, count=3
        0, 100, 0, 0,                                # Layer 0: gid=100, paletteEntry=0
        0, 101, 0, 1,                                # Layer 1: gid=101, paletteEntry=1
        0, 102, 255, 255,                            # Layer 2: gid=102, paletteEntry=0xFFFF (foreground)
    ]
    for b in colr_bytes:
        colr.append(UInt8(b))
    assert_true(colr_find_base_glyph_record(colr, 0, len(colr), 42)[0])
    assert_false(colr_find_base_glyph_record(colr, 0, len(colr), 99)[0])
    var p0 = cpal_lookup_rgba(cpal, 0, len(cpal), 0, 0)
    assert_equal(Int(p0[0]), 255)
    assert_equal(Int(p0[2]), 0)
    var layers0 = parse_colr_cpal_layers(colr, cpal, 42, palette_index=0)
    assert_equal(len(layers0), 3)
    assert_equal(layers0[0].glyph_id, 100)
    assert_equal(Int(layers0[0].r), 255)
    assert_equal(Int(layers0[1].g), 220)
    assert_true(layers0[2].use_foreground)
    var layers1 = parse_colr_cpal_layers(colr, cpal, 42, palette_index=1)
    assert_equal(Int(layers1[0].b), 255)
    assert_equal(Int(layers1[1].g), 200)

    # 6. ICU select / selectordinal / currency / date / time / Indian 2-2-3 grouping (`text/catalog.mojo`)
    assert_equal(format_locale_int("en-IN", 1234567), "12,34,567")
    assert_equal(format_locale_int("en-US", 1234567), "1,234,567")
    assert_equal(cldr_ordinal_category("en-US", 1), "one")
    assert_equal(cldr_ordinal_category("en-US", 2), "two")
    assert_equal(cldr_ordinal_category("en-US", 3), "few")
    assert_equal(cldr_ordinal_category("en-US", 11), "other")
    assert_equal(cldr_ordinal_category("en-US", 22), "two")
    var icu_args = Dict[String, String]()
    icu_args["gender"] = "female"
    icu_args["rank"] = "3"
    assert_equal(
        format_icu_pattern("{gender, select, male {He} female {She} other {They}} finished {rank, selectordinal, one {#st} two {#nd} few {#rd} other {#th}}!", "en-US", icu_args),
        "She finished 3rd!",
    )
    assert_equal(format_locale_currency("en-US", Float32(1250.5), "USD"), "$1,250.50")
    assert_equal(format_locale_currency("de-DE", Float32(1250.5), "EUR"), "1.250,50 €")
    assert_equal(format_locale_currency("ja-JP", Float32(1250.0), "JPY"), "¥1,250")
    assert_equal(format_locale_date("en-US", 2026, 4, 9), "04/09/2026")
    assert_equal(format_locale_date("de-DE", 2026, 4, 9), "09.04.2026")
    assert_equal(format_locale_date("ja-JP", 2026, 4, 9), "2026/04/09")
    assert_equal(format_locale_time("en-US", 15, 7), "3:07 PM")
    assert_equal(format_locale_time("de-DE", 15, 7, 5), "15:07:05")

    # 7. UiContext DPI + 2D focus rects + left-stick nav + color_edit4 + curve_editor_multi + gradient_editor + text_area + deferred modal + flex-wrap
    var ui = UiContext()
    ui.set_content_scale(Float32(2.0))
    assert_true(abs(ui.dp(Float32(16.0)) - Float32(32.0)) < Float32(0.01))
    var hsv = rgb_to_hsv(Float32(1.0), Float32(0.5), Float32(0.0))
    var rgb_back = hsv_to_rgb(hsv[0], hsv[1], hsv[2])
    assert_true(abs(rgb_back[0] - Float32(1.0)) < Float32(0.02) and abs(rgb_back[1] - Float32(0.5)) < Float32(0.02))
    var hex_s = rgba_to_hex(Float32(1.0), Float32(0.0), Float32(0.5), Float32(0.5))
    assert_equal(hex_s, "#FF008080")
    var parsed_hex = hex_to_rgba("#FF008080")
    assert_true(parsed_hex[0] and abs(parsed_hex[1] - Float32(1.0)) < Float32(0.01) and abs(parsed_hex[4] - Float32(128.0 / 255.0)) < Float32(0.01))

    var wrapped = soft_wrap_text_lines("hello world from flint engine", 11)
    assert_true(len(wrapped) >= 3)

    # text_area Ctrl+Z / Ctrl+Y undo/redo + IME commit + soft word_wrap
    var ta_ui = UiContext()
    var ta_text = String("base")
    var ta_in0 = InputState()
    ta_ui.begin_frame(ta_in0, Float32(600.0), Float32(400.0))
    _ = ta_ui.text_area("notes", ta_text, Float32(160.0), Float32(80.0), "Notes", word_wrap=True)
    var ta_wid = ta_ui.last_item_id
    ta_ui.focused_id = ta_wid
    ta_ui.end_frame()

    var ta_in1 = InputState()
    ta_in1.begin_frame()
    ta_in1.commit_ime_preedit("!")
    ta_ui.begin_frame(ta_in1, Float32(600.0), Float32(400.0))
    assert_true(ta_ui.text_area("notes", ta_text, Float32(160.0), Float32(80.0), "Notes", word_wrap=True))
    assert_equal(ta_text, "!base")
    ta_ui.end_frame()

    var ta_in2 = InputState()
    ta_in2.begin_frame()
    ta_in2.set_key(341, True)  # LCtrl
    ta_in2.set_key(90, True)   # Z
    ta_ui.begin_frame(ta_in2, Float32(600.0), Float32(400.0))
    assert_true(ta_ui.text_area("notes", ta_text, Float32(160.0), Float32(80.0), "Notes", word_wrap=True))
    assert_equal(ta_text, "base", "Ctrl+Z in text_area must undo previous edit")
    ta_ui.end_frame()

    var ta_in3 = InputState()
    ta_in3.begin_frame()
    ta_in3.set_key(341, True)  # LCtrl
    ta_in3.set_key(89, True)   # Y
    ta_ui.begin_frame(ta_in3, Float32(600.0), Float32(400.0))
    assert_true(ta_ui.text_area("notes", ta_text, Float32(160.0), Float32(80.0), "Notes", word_wrap=True))
    assert_equal(ta_text, "!base", "Ctrl+Y in text_area must redo undone edit")
    ta_ui.end_frame()

    var ui_in = InputState()
    ui.begin_frame(ui_in, Float32(800.0), Float32(600.0), Float32(1.0 / 60.0), content_scale=Float32(1.5))
    assert_true(abs(ui.content_scale - Float32(1.5)) < Float32(0.01))
    ui.begin_box("grid", FlexStyle.row(gap=8.0))
    _ = ui.button("btn_a", "Alpha", Float32(90.0), Float32(28.0))
    var id_a = ui.last_item_id
    _ = ui.button("btn_b", "Beta", Float32(90.0), Float32(28.0))
    var id_b = ui.last_item_id
    ui.end_box()
    assert_true(Bool(ui.focus_rect_of(id_a)) and Bool(ui.focus_rect_of(id_b)), "Interactive buttons must register 2D focus rects")
    ui.focused_id = id_a
    var moved = ui.focus_move_2d(Float32(1.0), Float32(0.0))
    assert_equal(moved, id_b, "focus_move_2d(+1, 0) must move from Alpha to Beta")
    var sq = SpeechQueueResource(prefer_atspi2=False, allow_atspi2=False)
    assert_true(narrate_ui_focus(sq, ui, role="button") > 0, "FocusableUi downward narration must enqueue focused label")

    var cr = Float32(0.2); var cg = Float32(0.4); var cb = Float32(0.8); var ca = Float32(0.9)
    _ = ui.color_edit4("tint4", "Tint", cr, cg, cb, ca)
    var ckeys = List[CurveKeyframe]()
    ckeys.append(CurveKeyframe(Float32(0.0), Float32(0.0), Float32(1.0)))
    ckeys.append(CurveKeyframe(Float32(0.5), Float32(0.75), Float32(0.5)))
    ckeys.append(CurveKeyframe(Float32(1.0), Float32(1.0), Float32(0.0)))
    _ = ui.curve_editor_multi("curve_m", ckeys)
    assert_true(eval_curve_keyframes(ckeys, Float32(0.5)) > Float32(0.7))
    var gstops = List[GradientStop]()
    gstops.append(GradientStop(Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0), Float32(1.0)))
    gstops.append(GradientStop(Float32(1.0), Float32(0.0), Float32(0.0), Float32(1.0), Float32(1.0)))
    var sel_stop = 0
    _ = ui.gradient_editor("grad_ed", gstops, sel_stop)
    var mid_rgba = eval_gradient_stops(gstops, Float32(0.5))
    assert_true(abs(mid_rgba[0] - Float32(0.5)) < Float32(0.02) and abs(mid_rgba[2] - Float32(0.5)) < Float32(0.02))

    # Deferred modal overlay draws on top of subsequent background widgets & restores nested modal stack
    var m1_open = True
    var m2_open = True
    var bg_prims_before_modal = len(ui.draw_list.prims)
    assert_true(ui.begin_modal("m1", "Outer Modal", Float32(300.0), Float32(200.0), m1_open))
    var m1_id = ui.active_modal_id
    assert_true(ui.begin_modal("m2", "Inner Modal", Float32(200.0), Float32(120.0), m2_open))
    assert_true(ui.active_modal_id != m1_id)
    ui.end_modal()
    assert_equal(ui.active_modal_id, m1_id, "Closing nested modal must restore outer modal ID")
    ui.end_modal()
    assert_equal(len(ui.draw_list.prims), bg_prims_before_modal, "Modal prims must be deferred out of main draw_list until end_frame")
    assert_true(len(ui._modal_overlay_prims) > 0)
    ui.end_frame()
    assert_true(len(ui.draw_list.prims) > bg_prims_before_modal, "end_frame must flush deferred modal overlay on top")

    # Left analog stick UI navigation + hold-repeat
    var stick_in = InputState()
    stick_in.pads[0].connected = True
    stick_in.pads[0].axes[PAD_AXIS_LEFT_X] = Float32(0.9)
    ui.begin_frame(stick_in, Float32(800.0), Float32(600.0), Float32(0.016))
    assert_true(ui.pad_nav_dx > Float32(0.5), "Left analog stick initial deflection must trigger UI nav")
    ui.begin_frame(stick_in, Float32(800.0), Float32(600.0), Float32(0.40))
    assert_true(ui.pad_nav_dx > Float32(0.5), "Held left analog stick must fire repeat pulse after hold delay")

    # Flex-wrap multi-line layout (`flexbox_dock.mojo`)
    var ft = FlexTree()
    var wrap_root = ft.add_node(-1, FlexStyle.row(gap=10.0, pad=0.0).with_wrap(FLEX_WRAP, cross_gap=8.0))
    var c0 = ft.add_node(wrap_root, FlexStyle(), Float32(100.0), Float32(30.0))
    var c1 = ft.add_node(wrap_root, FlexStyle(), Float32(100.0), Float32(30.0))
    var c2 = ft.add_node(wrap_root, FlexStyle(), Float32(100.0), Float32(30.0))
    ft.solve(RectF(0.0, 0.0, 220.0, 200.0), wrap_root)
    assert_true(abs(ft.nodes[c0].rect.y - Float32(0.0)) < Float32(0.5))
    assert_true(abs(ft.nodes[c1].rect.y - Float32(0.0)) < Float32(0.5))
    assert_true(ft.nodes[c2].rect.y >= Float32(37.5), "3rd item must wrap onto second row in 220px container")

    var ft_rev = FlexTree()
    var rroot = ft_rev.add_node(-1, FlexStyle.row(gap=10.0, pad=0.0).with_wrap(FLEX_WRAP_REVERSE, cross_gap=8.0))
    var rc0 = ft_rev.add_node(rroot, FlexStyle(), Float32(100.0), Float32(30.0))
    var rc1 = ft_rev.add_node(rroot, FlexStyle(), Float32(100.0), Float32(30.0))
    var rc2 = ft_rev.add_node(rroot, FlexStyle(), Float32(100.0), Float32(30.0))
    ft_rev.solve(RectF(0.0, 0.0, 220.0, 200.0), rroot)
    assert_true(abs(ft_rev.nodes[rc0].rect.y - ft_rev.nodes[rc1].rect.y) < Float32(0.5))
    assert_true(ft_rev.nodes[rc0].rect.y > ft_rev.nodes[rc2].rect.y, "FLEX_WRAP_REVERSE must stack wrapped lines bottom-to-top")

    # 8. InputMap: MOD_SUPER, ActionChord, InputCombo, and Mouse/Axis rebinding
    var imap = InputMap()
    _ = imap.register_action("save_super", ACTION_BOOL)
    _ = imap.register_action("light", ACTION_BOOL)
    _ = imap.register_action("heavy", ACTION_BOOL)
    _ = imap.register_action("throttle", ACTION_AXIS1D)
    _ = imap.register_action("aim", ACTION_AXIS2D)
    var ictx = InputContext("game", priority=10, strict_modifiers=True)
    ictx.bind_key("save_super", 83, MOD_SUPER)  # Super+S
    ictx.bind_key("light", 74, MOD_NONE)        # J
    ictx.bind_key("heavy", 75, MOD_NONE)        # K
    imap.add_context(ictx^)
    imap.push_context("game")
    assert_true(imap.rebind_mouse_button("game", "light", 2))
    assert_true(imap.rebind_pad_axis("game", "throttle", PAD_AXIS_RT, Float32(1.0), AxisCurve()))
    assert_true(imap.rebind_pad_stick("game", "aim", 1, AxisCurve()))
    assert_true(imap.prompt_glyph_for("save_super").label.find("Super+").or_else(-1) >= 0)

    var chord_btns = List[Int]()
    chord_btns.append(PAD_LB)
    chord_btns.append(PAD_RB)
    imap.register_chord(ActionChord("ultimate", required_pad_buttons=chord_btns))
    var combo_steps = List[String]()
    combo_steps.append("light")
    combo_steps.append("light")
    combo_steps.append("heavy")
    imap.register_combo("finisher", "combo_finisher", combo_steps, Float32(0.5))

    var im_in = InputState()
    im_in.begin_frame()
    im_in.set_key(343, True)  # LSuper
    im_in.set_key(83, True)   # S
    im_in.pads[0].connected = True
    im_in.pads[0].set_control(PAD_LB, True)
    im_in.pads[0].set_control(PAD_RB, True)
    imap.update(im_in, Float32(0.016))
    assert_true(imap.just_pressed("save_super"), "MOD_SUPER+S must fire save_super")
    assert_true(imap.just_pressed("ultimate"), "Simultaneous LB+RB ActionChord must fire ultimate")

    # Sequential timed InputCombo: light -> light -> heavy
    var c_in = InputState()
    c_in.begin_frame(); c_in.set_key(74, True); imap.update(c_in, Float32(0.05))
    assert_equal(imap.combo_progress("finisher"), 1)
    c_in.begin_frame(); c_in.set_key(74, False); imap.update(c_in, Float32(0.05))
    c_in.begin_frame(); c_in.set_key(74, True); imap.update(c_in, Float32(0.05))
    assert_equal(imap.combo_progress("finisher"), 2)
    c_in.begin_frame(); c_in.set_key(74, False); c_in.set_key(75, True); imap.update(c_in, Float32(0.05))
    assert_true(imap.combo_triggered("finisher") and imap.just_pressed("combo_finisher"), "Sequential combo must fire on final step within gap")

    # 9. Post-v24 Adversarial Regression Gates (Pod 4 P0 + P1)
    # 9a. InputCombo next-frame no-spurious-release/tap & wrong-step reset
    c_in.begin_frame(); c_in.set_key(75, False); imap.update(c_in, Float32(0.05))
    assert_false(imap.just_released("combo_finisher"), "Completed InputCombo must NOT fire spurious just_released next frame")
    assert_false(imap.just_tapped("combo_finisher"), "Completed InputCombo must NOT fire spurious just_tapped next frame")
    # Wrong step resets combo progress back to 0: light -> heavy (wrong) -> cursor == 0
    c_in.begin_frame(); c_in.set_key(74, True); imap.update(c_in, Float32(0.05))
    assert_equal(imap.combo_progress("finisher"), 1)
    c_in.begin_frame(); c_in.set_key(74, False); c_in.set_key(75, True); imap.update(c_in, Float32(0.05))
    assert_equal(imap.combo_progress("finisher"), 0, "Wrong step must reset InputCombo cursor to 0")
    assert_false(imap.combo_triggered("finisher"))
    # ActionChord respects blocks_lower_all modal context priority
    var modal_ctx = InputContext("modal_pause", priority=100, blocks_lower_all=True)
    imap.add_context(modal_ctx^)
    imap.push_context("modal_pause")
    var blk_in = InputState()
    blk_in.begin_frame()
    blk_in.pads[0].connected = True
    blk_in.pads[0].set_control(PAD_LB, True)
    blk_in.pads[0].set_control(PAD_RB, True)
    imap.update(blk_in, Float32(0.016))
    assert_false(imap.is_down("ultimate"), "Raw physical ActionChord must respect blocks_lower_all modal context")
    _ = imap.pop_context("modal_pause")

    # 9b. AudioPlugin.build() automatically registers Kokoro neural TTS & win32_uia never swallows speech
    clear_neural_tts_provider()
    assert_false(has_neural_tts_provider())
    var aud_app = EngineApp(AppConfig(headless=True, worker_threads=0))
    AudioPlugin(headless=True).build(aud_app)
    assert_true(has_neural_tts_provider(), "AudioPlugin.build() must register Kokoro neural TTS provider automatically")
    assert_false(win32_uia_raise_announcement("Critical warning", True), "win32_uia_raise_announcement must never swallow speech")
    var sq_fb = SpeechQueue(prefer_atspi2=True)
    _ = sq_fb.enqueue("Fallback check")
    var poll_fb = sq_fb.poll_next(allow_atspi2=False)
    assert_true(poll_fb[0] and poll_fb[1].valid and sq_fb.last_route() == SPEECH_ROUTE_FORMANT)

    # 9c. FileDialog GVariant escaping, kdialog `--` guard, secure unpredictable temp path & stderr separation
    assert_equal(escape_gvariant_string("a'b\\c"), "a\\'b\\\\c")
    var evil_req = FileDialogRequest("Save", "-weird-dir", "bob's\\plan.flint", flt.copy(), False)
    var evil_portal = build_xdg_portal_filechooser_argv(FILE_DIALOG_SAVE, evil_req)
    var opts_str = evil_portal[len(evil_portal) - 1]
    assert_true(opts_str.find("bob\\'s\\\\plan.flint").or_else(-1) >= 0, "GVariant default_name must escape quotes and backslashes: " + opts_str)
    var kd_argv = build_kdialog_argv(FILE_DIALOG_SAVE, evil_req)
    var dashdash_idx = -1
    for ki in range(len(kd_argv)):
        if kd_argv[ki] == "--":
            dashdash_idx = ki
            break
    assert_true(dashdash_idx >= 0 and dashdash_idx + 1 < len(kd_argv) and kd_argv[dashdash_idx + 1].startswith("-weird-dir"), "kdialog must place `--` before start path")
    var tp1 = make_secure_temp_path("flint_fd_test", ".out")
    var tp2 = make_secure_temp_path("flint_fd_test", ".out")
    assert_true(tp1 != tp2 and tp1.byte_length() > 32, "make_secure_temp_path must produce unpredictable unique paths")
    # O_EXCL must refuse pre-existing files; stderr must stay separated from stdout
    var sh_args = List[String]()
    sh_args.append("/bin/sh")
    sh_args.append("-c")
    sh_args.append("printf '/tmp/picked.png\\n'; printf 'Gtk-WARNING **: noisy\\n' >&2")
    var rc_fd = run_process_stdout_to_file(sh_args, "", tp1, redirect_stderr=False)
    assert_equal(rc_fd, Int32(0))
    var cap_txt = String(unsafe_from_utf8=read_bytes(tp1))
    var cap_paths = parse_dialog_stdout_paths(cap_txt)
    assert_equal(len(cap_paths), 1)
    assert_equal(cap_paths[0], "/tmp/picked.png", "Stderr warnings must never pollute dialog stdout paths")
    # Second exclusive run on the already-existing tp1 must fail with -1 (O_EXCL)
    assert_equal(run_process_stdout_to_file(sh_args, "", tp1, redirect_stderr=False), Int32(-1))
    _ = remove_file(tp1)

    # 9d. SdfFont LRU eviction bounds dynamic_gids/dynamic_codes, expands dirty_y1 & UiContext advances font clock
    var lru2 = SdfFont()
    lru2.valid = True
    lru2.atlas_width = 64
    lru2.atlas_height = 64
    lru2.channels = 1
    lru2.baked_count = 1
    lru2.baked_height = 32
    lru2.atlas = List[UInt8](length=64 * 64, fill=0)
    lru2.lookup = List[Int](length=0x2700, fill=-1)
    lru2.glyphs.append(Glyph())
    var dg = Glyph()
    dg.x = 0; dg.y = 32; dg.w = 12; dg.h = 12; dg.last_used_frame = 1
    lru2.glyphs.append(dg)
    lru2.dynamic_slot_cap_w[1] = 16
    lru2.dynamic_slot_cap_h[1] = 20
    lru2.dynamic_slot_gids[1] = 777
    lru2.dynamic_slot_codes[1] = 0x5000
    lru2.gid_extra[777] = 1
    lru2.extra[0x5000] = 1
    lru2.dynamic_gids.append(777)
    lru2.dynamic_codes.append(0x5000)
    lru2.mark_clean()
    lru2.begin_frame()  # frame_counter becomes 2
    var ev2 = lru2._evict_lru_slot(10, 10)
    assert_equal(ev2[2], 1)
    assert_equal(len(lru2.dynamic_gids), 0, "LRU eviction must remove evicted gid from dynamic_gids")
    assert_equal(len(lru2.dynamic_codes), 0, "LRU eviction must remove evicted code from dynamic_codes")
    assert_true(lru2.dirty_y0 <= 32 and lru2.dirty_y1 >= 52, "LRU eviction must expand dirty_y1 across full cleared slot capacity height")
    var ui_fc = UiContext()
    var f0 = ui_fc.font.frame_counter
    ui_fc.begin_frame(InputState(), Float32(640.0), Float32(480.0))
    assert_equal(ui_fc.font.frame_counter, f0 + UInt64(1), "UiContext.begin_frame must advance SdfFont LRU clock")
    ui_fc.end_frame()

    # 9e. Modal nested z-order (outer before inner!) + clip isolation + content_scale mouse + focus_move_2d ring guard
    var m_ui = UiContext()
    var m_in = InputState()
    m_in.begin_frame()
    m_in.move_mouse(Float32(300.0), Float32(200.0))
    m_ui.begin_frame(m_in, Float32(800.0), Float32(600.0), content_scale=Float32(2.0))
    assert_true(abs(m_ui.mouse_x - Float32(150.0)) < Float32(0.01) and abs(m_ui.mouse_y - Float32(100.0)) < Float32(0.01), "content_scale=2 must convert physical pointer to logical coords")
    # Open nested modals while a tight parent clip is active
    m_ui.draw_list.push_clip(10, 10, 50, 50)
    var om_open = True
    var im_open = True
    assert_true(m_ui.begin_modal("outer_m", "Outer", Float32(400.0), Float32(300.0), om_open))
    assert_true(m_ui.begin_modal("inner_m", "Inner", Float32(160.0), Float32(100.0), im_open))
    m_ui.end_modal()
    m_ui.end_modal()
    # Parent clip must be restored cleanly after end_modal
    var restored_clip = m_ui.draw_list.current_clip()
    assert_equal(Int(restored_clip[0]), 10)
    assert_equal(Int(restored_clip[2]), 50)
    m_ui.draw_list.pop_clip()
    m_ui.end_frame()
    # Find outer (w=400) and inner (w=160) modal panel rects in flushed draw_list: outer MUST precede inner AND be unclipped!
    var outer_prim_idx = -1
    var inner_prim_idx = -1
    for pi in range(len(m_ui.draw_list.prims)):
        var pr = m_ui.draw_list.prims[pi]
        var pw = pr.x1 - pr.x0
        var ph = pr.y1 - pr.y0
        if abs(pw - Float32(400.0)) < Float32(0.5) and abs(ph - Float32(300.0)) < Float32(0.5):
            outer_prim_idx = pi
            assert_equal(pr.clip_xy0, UInt32(0), "Modal prims must ignore parent clip rect")
            assert_equal(pr.clip_xy1, UInt32(0xFFFFFFFF), "Modal prims must use full-viewport clip")
        elif abs(pw - Float32(160.0)) < Float32(0.5) and abs(ph - Float32(100.0)) < Float32(0.5):
            inner_prim_idx = pi
            assert_equal(pr.clip_xy0, UInt32(0))
            assert_equal(pr.clip_xy1, UInt32(0xFFFFFFFF))
    assert_true(outer_prim_idx >= 0 and inner_prim_idx > outer_prim_idx, "Outer modal must flush BEFORE inner modal so inner renders on top")

    # focus_move_2d must clamp into active ring when focused_id is not a member of ring
    var f2d_ui = UiContext()
    f2d_ui.begin_frame(InputState(), Float32(800.0), Float32(600.0))
    _ = f2d_ui.button("only_btn", "Only", Float32(100.0), Float32(28.0))
    var only_id = f2d_ui.last_item_id
    f2d_ui.cached_rects[UInt64(999999)] = RectF(0.0, 0.0, 50.0, 20.0)
    f2d_ui.focused_id = UInt64(999999)
    assert_equal(f2d_ui.focus_move_2d(Float32(1.0), Float32(0.0)), only_id, "focus_move_2d must jump into active ring when focused_id is outside ring")
    f2d_ui.end_frame()

    # Wrapped flexbox respects min_w & shrink=0
    var ft_sh = FlexTree()
    var sh_root = ft_sh.add_node(-1, FlexStyle.row(gap=0.0, pad=0.0).with_wrap(FLEX_WRAP))
    var st_rigid = FlexStyle()
    st_rigid.min_w = Float32(120.0)
    st_rigid.shrink = Float32(0.0)
    var rigid_n = ft_sh.add_node(sh_root, st_rigid, Float32(150.0), Float32(30.0))
    ft_sh.solve(RectF(0.0, 0.0, 80.0, 100.0), sh_root)
    assert_true(ft_sh.nodes[rigid_n].rect.w >= Float32(149.5), "Wrapped flex item with shrink=0 must not shrink below basis")

    # 9f. OpenType COLR version guard (reject version != 0) & CPAL unsigned records_rel bounds check
    var colr_v1 = colr.copy()
    colr_v1[1] = UInt8(1)  # version = 1
    assert_false(colr_find_base_glyph_record(colr_v1, 0, len(colr_v1), 42)[0], "COLR v1 must be rejected by v0 parser")
    assert_equal(len(parse_colr_cpal_layers(colr_v1, cpal, 42)), 0)
    var bad_cpal = cpal.copy()
    # Set colorRecordsOffset = 10 (< 12 + numPalettes*2 = 16): must fall back safely to white
    bad_cpal[8] = 0; bad_cpal[9] = 0; bad_cpal[10] = 0; bad_cpal[11] = 10
    var fallback_rgba = cpal_lookup_rgba(bad_cpal, 0, len(bad_cpal), 0, 0)
    assert_equal(Int(fallback_rgba[0]), 255)
    assert_equal(Int(fallback_rgba[1]), 255)
    assert_equal(Int(fallback_rgba[2]), 255)
    assert_equal(Int(fallback_rgba[3]), 255)

    print("[PASS] Pillar 7: Pod 4 Platform/FileDialog/A11yTree/LRU-SDF/COLR-CPAL/ICU/UI-Widgets/InputMap-Combos")


def _build_square_glyf_record(x0: Int, y0: Int, x1: Int, y1: Int) -> List[UInt8]:
    """Builds a valid TrueType simple glyph binary for a 4-corner square contour `[x0,y0]..[x1,y1]`."""
    var g = List[UInt8]()
    _put_i16_be(g, 1)  # numberOfContours = 1
    _put_i16_be(g, x0); _put_i16_be(g, y0); _put_i16_be(g, x1); _put_i16_be(g, y1)
    _put_u16_be(g, 3)  # endPtsOfContours[0] = 3 (4 points)
    _put_u16_be(g, 0)  # instructionLength = 0
    # 4 on-curve flags (0x01 -> 16-bit signed dx/dy)
    g.append(UInt8(1)); g.append(UInt8(1)); g.append(UInt8(1)); g.append(UInt8(1))
    # Points: (x0, y0) -> (x0, y1) -> (x1, y1) -> (x1, y0)
    var w = x1 - x0
    var h = y1 - y0
    _put_i16_be(g, x0); _put_i16_be(g, 0); _put_i16_be(g, w); _put_i16_be(g, 0)
    _put_i16_be(g, y0); _put_i16_be(g, h); _put_i16_be(g, 0); _put_i16_be(g, -h)
    while (len(g) % 4) != 0:
        g.append(UInt8(0))
    return g^


def _build_synthetic_colr_emoji_ttf() -> List[UInt8]:
    """Builds a complete valid TrueType font binary with real `glyf` square outlines plus
    `COLR` v0 and `CPAL` v0 tables so `SdfFont` can rasterize multi-layer color glyphs end-to-end."""
    var num_glyphs = 4  # gid 0 (.notdef), gid 1 (outer square), gid 2 (inner square), gid 3 (color emoji)
    var names = List[String]()
    var blobs = List[List[UInt8]]()

    # head (54B): upem=1000 at +18, indexToLocFormat=0 (short) at +50
    var head = List[UInt8](length=54, fill=0)
    head[18] = UInt8((1000 >> 8) & 0xFF); head[19] = UInt8(1000 & 0xFF)
    names.append("head"); blobs.append(head^)

    # hhea (36B): ascender=900, descender=-100, numberOfHMetrics=4
    var hhea = List[UInt8](length=36, fill=0)
    hhea[4] = UInt8((900 >> 8) & 0xFF); hhea[5] = UInt8(900 & 0xFF)
    var du = (-100) & 0xFFFF
    hhea[6] = UInt8((du >> 8) & 0xFF); hhea[7] = UInt8(du & 0xFF)
    hhea[34] = 0; hhea[35] = UInt8(num_glyphs)
    names.append("hhea"); blobs.append(hhea^)

    # maxp
    var maxp = List[UInt8]()
    _put_u32_be(maxp, 0x00010000); _put_u16_be(maxp, num_glyphs)
    names.append("maxp"); blobs.append(maxp^)

    # cmap format 4: 'A'(65)->gid 1, 'B'(66)->gid 2, 'C'(67)->gid 3
    var cmap = List[UInt8]()
    _put_u16_be(cmap, 0); _put_u16_be(cmap, 1)
    _put_u16_be(cmap, 3); _put_u16_be(cmap, 1); _put_u32_be(cmap, 12)
    _put_u16_be(cmap, 4); _put_u16_be(cmap, 32); _put_u16_be(cmap, 0)
    _put_u16_be(cmap, 4); _put_u16_be(cmap, 4); _put_u16_be(cmap, 1); _put_u16_be(cmap, 0)
    _put_u16_be(cmap, 67); _put_u16_be(cmap, 0xFFFF)
    _put_u16_be(cmap, 0)
    _put_u16_be(cmap, 65); _put_u16_be(cmap, 0xFFFF)
    _put_i16_be(cmap, -64); _put_u16_be(cmap, 1)
    _put_u16_be(cmap, 0); _put_u16_be(cmap, 0)
    names.append("cmap"); blobs.append(cmap^)

    # hmtx: advance=1000, lsb matches each glyph's xMin so TrueType phantom-point shift preserves alignment
    var hmtx = List[UInt8]()
    _put_u16_be(hmtx, 1000); _put_i16_be(hmtx, 0)    # gid 0 (.notdef)
    _put_u16_be(hmtx, 1000); _put_i16_be(hmtx, 100)  # gid 1 (xMin=100)
    _put_u16_be(hmtx, 1000); _put_i16_be(hmtx, 300)  # gid 2 (xMin=300)
    _put_u16_be(hmtx, 1000); _put_i16_be(hmtx, 0)    # gid 3 (base color glyph)
    names.append("hmtx"); blobs.append(hmtx^)

    # glyf + loca (short format: offsets divided by 2)
    var g1 = _build_square_glyf_record(100, 100, 900, 900)
    var g2 = _build_square_glyf_record(300, 300, 700, 700)
    var glyf = List[UInt8]()
    var off0 = 0
    var off1 = 0
    for b in g1:
        glyf.append(b)
    var off2 = len(glyf)
    for b in g2:
        glyf.append(b)
    var off3 = len(glyf)
    var off4 = len(glyf)
    var loca = List[UInt8]()
    _put_u16_be(loca, off0 // 2)
    _put_u16_be(loca, off1 // 2)
    _put_u16_be(loca, off2 // 2)
    _put_u16_be(loca, off3 // 2)
    _put_u16_be(loca, off4 // 2)
    names.append("loca"); blobs.append(loca^)
    names.append("glyf"); blobs.append(glyf^)

    # CPAL v0: 2 palettes x 2 entries (BGRA)
    # Palette 0: entry 0 = Red (0, 0, 255, 255), entry 1 = Yellow (0, 220, 255, 255)
    # Palette 1: entry 0 = Blue (255, 0, 0, 255), entry 1 = Green (0, 240, 0, 255)
    var cpal = List[UInt8]()
    var cpal_raw: List[Int] = [
        0, 0, 0, 2, 0, 2, 0, 4, 0, 0, 0, 16, 0, 0, 0, 2,
        0, 0, 255, 255, 0, 220, 255, 255,
        255, 0, 0, 255, 0, 240, 0, 255,
    ]
    for b in cpal_raw:
        cpal.append(UInt8(b))
    names.append("CPAL"); blobs.append(cpal^)

    # COLR v0: gid 3 -> layer 0 = gid 1 (palette entry 0), layer 1 = gid 2 (palette entry 1)
    var colr = List[UInt8]()
    var colr_raw: List[Int] = [
        0, 0, 0, 1, 0, 0, 0, 14, 0, 0, 0, 20, 0, 2,
        0, 3, 0, 0, 0, 2,
        0, 1, 0, 0,
        0, 2, 0, 1,
    ]
    for b in colr_raw:
        colr.append(UInt8(b))
    names.append("COLR"); blobs.append(colr^)

    # Assemble sfnt binary
    var n_tables = len(names)
    var out = List[UInt8]()
    _put_u32_be(out, 0x00010000)
    _put_u16_be(out, n_tables); _put_u16_be(out, 0); _put_u16_be(out, 0); _put_u16_be(out, 0)
    var cur = 12 + n_tables * 16
    var offs = List[Int]()
    for i in range(n_tables):
        offs.append(cur)
        var padded = (len(blobs[i]) + 3) & (~3)
        cur += padded
    for i in range(n_tables):
        _put_tag(out, names[i])
        _put_u32_be(out, 0)
        _put_u32_be(out, offs[i])
        _put_u32_be(out, len(blobs[i]))
    for i in range(n_tables):
        for b in blobs[i]:
            out.append(b)
        while (len(out) % 4) != 0:
            out.append(UInt8(0))
    return out^


def test_pillar8_round7_mobile_emoji_a11y_ime_dualsense() raises:
    # 1. Color Emoji (COLR v0 + CPAL) Premultiplied RGBA8 Rasterizer & Atlas Packing (`render/font.mojo`)
    var ttf_bytes = _build_synthetic_colr_emoji_ttf()
    var ttf = TrueTypeFont()
    assert_true(ttf.load_bytes(ttf_bytes^), "Synthetic COLR/CPAL TTF must load cleanly")
    assert_true(ttf.has_colr_table())

    var cfont = SdfFont()
    cfont.valid = True
    cfont.bake_px = Float32(32.0)
    cfont.spread = Float32(4.0)
    cfont.source = ttf^
    cfont.has_source = True
    assert_true(cfont.has_color_glyph(67), "'C' (gid 3) must report has_color_glyph == True")
    assert_false(cfont.has_color_glyph(65), "'A' (gid 1) has no COLR record and must report False")

    var bmp0 = cfont.bake_color_glyph_rgba(67, palette_idx=0)
    assert_true(bmp0.w >= 20 and bmp0.h >= 20, "Color emoji bitmap must have valid dimensions")
    assert_equal(len(bmp0.rgba8), bmp0.w * bmp0.h * 4)
    # Center pixel sits inside both layers -> top layer (Yellow: R=255, G=220, B=0, A=255)
    var center0 = bmp0.pixel_rgba(bmp0.w // 2, bmp0.h // 2)
    assert_true(Int(center0[0]) >= 240 and Int(center0[1]) >= 200 and Int(center0[2]) <= 15 and Int(center0[3]) >= 240)
    # Outer ring pixel (inside layer 0 red square, outside inner layer 1 square) -> Red (R=255, G=0, B=0, A=255)
    var edge0 = bmp0.pixel_rgba(bmp0.w // 2, 5)
    assert_true(Int(edge0[0]) >= 240 and Int(edge0[1]) <= 20 and Int(edge0[2]) <= 20 and Int(edge0[3]) >= 240)

    # Palette 1 flips layer colors to Blue outer + Green center
    var bmp1 = cfont.bake_color_glyph_rgba(67, palette_idx=1)
    var center1 = bmp1.pixel_rgba(bmp1.w // 2, bmp1.h // 2)
    var edge1 = bmp1.pixel_rgba(bmp1.w // 2, 5)
    assert_true(Int(center1[1]) >= 220 and Int(center1[0]) <= 20)
    assert_true(Int(edge1[2]) >= 240 and Int(edge1[0]) <= 20)

    # Pack into SdfFont.color_atlas_rgba8 & verify dirty-rect tracking
    var cg_idx = cfont.ensure_color_glyph(67, palette_idx=0)
    assert_equal(cg_idx, 0)
    assert_true(cfont.color_atlas_is_dirty(), "Packing a color glyph must mark color atlas dirty")
    assert_true(cfont.color_dirty_y1 > cfont.color_dirty_y0)
    assert_true(cfont.color_atlas_version >= UInt64(1))
    var cg = cfont.color_glyphs[cg_idx]
    var atlas_center = cfont.color_texel_rgba(cg.x + cg.w // 2, cg.y + cg.h // 2)
    assert_equal(Int(atlas_center[0]), Int(center0[0]))
    assert_equal(Int(atlas_center[1]), Int(center0[1]))
    assert_equal(Int(atlas_center[3]), Int(center0[3]))
    cfont.mark_color_atlas_clean()
    assert_false(cfont.color_atlas_is_dirty())
    assert_equal(cfont.ensure_color_glyph(67, palette_idx=0), 0, "Repeated ensure_color_glyph must hit cache")

    # 2. UiContext Auto-Population of Persistent A11yTree & Focus Sync (`ui/context.mojo`, `platform/speech.mojo`)
    var a_ui = UiContext()
    var a_in = InputState()
    var cb_val = True
    var sl_val = Float32(0.75)
    var tg_val = True
    var ti_val = String("Alice")
    var ta_val = String("Hello\nWorld")

    a_ui.begin_frame(a_in, Float32(800.0), Float32(600.0))
    _ = a_ui.button("play_btn", "Play", Float32(120.0), Float32(28.0))
    var play_id = a_ui.last_item_id
    _ = a_ui.checkbox("vsync_cb", "VSync", cb_val)
    var vsync_id = a_ui.last_item_id
    _ = a_ui.slider_float("vol_sl", "Volume", sl_val, Float32(0.0), Float32(1.0), Float32(200.0))
    var vol_id = a_ui.last_item_id
    _ = a_ui.toggle_switch("hdr_tg", "HDR", tg_val, Float32(200.0))
    var hdr_id = a_ui.last_item_id
    _ = a_ui.text_input("player_name", ti_val, Float32(180.0), "Name")
    var ti_id = a_ui.last_item_id
    _ = a_ui.text_area("bio_area", ta_val, Float32(200.0), Float32(64.0), "Bio")
    var ta_id = a_ui.last_item_id
    a_ui.end_frame()

    assert_equal(a_ui.a11y_tree.node_count(), 6, "All 6 interactive widgets must auto-populate UiContext.a11y_tree")
    var n_play = a_ui.a11y_tree.get_node(play_id)
    assert_true(Bool(n_play) and n_play.value().role == A11Y_ROLE_BUTTON and n_play.value().name == "Play")
    var n_cb = a_ui.a11y_tree.get_node(vsync_id)
    assert_true(Bool(n_cb) and n_cb.value().role == A11Y_ROLE_CHECKBOX and n_cb.value().checked)
    var n_sl = a_ui.a11y_tree.get_node(vol_id)
    assert_true(Bool(n_sl) and n_sl.value().role == A11Y_ROLE_SLIDER and n_sl.value().value == "0.75")
    var n_tg = a_ui.a11y_tree.get_node(hdr_id)
    assert_true(Bool(n_tg) and n_tg.value().role == A11Y_ROLE_TOGGLE and n_tg.value().checked)
    var n_ti = a_ui.a11y_tree.get_node(ti_id)
    assert_true(Bool(n_ti) and n_ti.value().role == A11Y_ROLE_TEXT_INPUT and n_ti.value().value == "Alice")
    var n_ta = a_ui.a11y_tree.get_node(ta_id)
    assert_true(Bool(n_ta) and n_ta.value().role == A11Y_ROLE_TEXT_INPUT and n_ta.value().value == "Hello\nWorld")

    # Focus sync & rich screen-reader narration via SpeechQueueResource
    a_ui._set_focused(vsync_id)
    assert_equal(a_ui.a11y_tree.focused_id, vsync_id)
    var sq_a11y = SpeechQueueResource(prefer_atspi2=False, allow_atspi2=False)
    assert_true(narrate_ui_focus(sq_a11y, a_ui) > 0)
    assert_equal(sq_a11y.a11y_tree.node_count(), 6, "SpeechQueueResource must sync embedded UiContext.a11y_tree")
    assert_true(sq_a11y.last_focus_label.find("VSync, checkbox, checked").or_else(-1) >= 0)
    # Next frame clears and rebuilds cleanly
    a_ui.begin_frame(a_in, Float32(800.0), Float32(600.0))
    _ = a_ui.button("only_btn", "Only", Float32(100.0), Float32(28.0))
    a_ui.end_frame()
    assert_equal(a_ui.a11y_tree.node_count(), 1, "begin_frame() must clear and rebuild a11y_tree cleanly")

    # 3. macOS NSTextInputClient ObjC Method Selectors & Heap-Pinned IME Bridge (`platform/macos_window.mojo`)
    var ime_sels = macos_ime_required_selectors()
    assert_equal(len(ime_sels), 7)
    assert_equal(ime_sels[0], "hasMarkedText")
    assert_equal(ime_sels[3], "firstRectForCharacterRange:actualRange:")
    assert_equal(ime_sels[4], "setMarkedText:selectedRange:replacementRange:")
    assert_equal(ime_sels[5], "insertText:replacementRange:")
    assert_equal(ime_sels[6], "unmarkText")

    var cwin = CocoaWindow()
    cwin.width = 1280
    cwin.height = 720
    var ime_st = cwin.ensure_ime_state_bridge()
    assert_true(ime_st != 0)
    cwin.set_text_input(True, Float32(140.0), Float32(220.0), Float32(2.0), Float32(18.0))
    var frect = macos_ime_state_first_rect(ime_st)
    assert_true(abs(frect.x - 140.0) < 0.01 and abs(frect.height - 18.0) < 0.01)

    var mac_in = InputState()
    macos_ime_state_write_marked(ime_st, "nihon", 5, 0)
    assert_true(macos_ime_state_has_marked(ime_st))
    assert_equal(macos_ime_state_marked_range(ime_st).length, UInt64(5))
    assert_true(cwin.drain_ime_bridge(mac_in))
    assert_equal(mac_in.ime_preedit, "nihon")

    macos_ime_state_write_insert(ime_st, "日本")
    assert_false(macos_ime_state_has_marked(ime_st))
    assert_equal(macos_ime_state_marked_range(ime_st).location, NS_NOT_FOUND)
    assert_true(cwin.drain_ime_bridge(mac_in))
    assert_equal(mac_in.ime_commit, "日本")

    macos_ime_state_write_marked(ime_st, "ka", 2, 0)
    _ = cwin.drain_ime_bridge(mac_in)
    macos_ime_state_write_unmark(ime_st)
    assert_true(cwin.drain_ime_bridge(mac_in))
    assert_equal(mac_in.ime_preedit, "")
    cwin.shutdown()

    # 4. Cross-OS DualSense Adaptive Triggers (All 7 Modes) + Lightbar/Player LEDs + BT CRC32 (`input/hidraw.mojo`)
    var l_vib = DualSenseTriggerEffect.vibration(Float32(0.2), Float32(0.8), Float32(35.0))
    var r_bow = DualSenseTriggerEffect.bow(Float32(0.2), Float32(0.75), Float32(0.9), Float32(0.6))
    var leds = DualSenseLedConfig.rgb(UInt8(24), UInt8(160), UInt8(255), DualSenseLedConfig.player_led_pattern(0), True, UInt8(1))
    var usb_pkt = pack_dualsense_adaptive_triggers_report(l_vib, r_bow, Float32(0.4), Float32(0.7), leds, bluetooth=False)
    assert_equal(len(usb_pkt), 48)
    assert_equal(usb_pkt[0], UInt8(0x02))
    assert_true((usb_pkt[2] & DS_FLAG1_LIGHTBAR) != 0 and (usb_pkt[2] & DS_FLAG1_PLAYER_LEDS) != 0)
    assert_equal(usb_pkt[1 + 10], DS_TRIG_MODE_BOW)
    assert_equal(usb_pkt[1 + 21], DS_TRIG_MODE_VIBRATION)
    assert_equal(usb_pkt[1 + 22], UInt8(35))    # VIBRATION freq at off + 1
    assert_equal(usb_pkt[1 + 24], UInt8(51))    # VIBRATION start_pos (0.2 -> 51) at off + 3
    assert_equal(usb_pkt[1 + 38], UInt8(0x03))  # valid_flag2 = 0x01 | 0x02
    assert_equal(usb_pkt[1 + 43], UInt8(0x04))  # P1 center LED
    assert_equal(usb_pkt[1 + 44], UInt8(24))
    assert_equal(usb_pkt[1 + 45], UInt8(160))
    assert_equal(usb_pkt[1 + 46], UInt8(255))

    var l_slope = DualSenseTriggerEffect.slope_feedback(Float32(0.1), Float32(0.9), Float32(0.2), Float32(1.0))
    var r_gallop = DualSenseTriggerEffect.gallop(Float32(0.2), Float32(0.8), Float32(0.25), Float32(0.75), Float32(18.0))
    var bt_pkt = pack_dualsense_adaptive_triggers_report(l_slope, r_gallop, Float32(0.2), Float32(0.5), leds, bluetooth=True)
    assert_equal(len(bt_pkt), 78)
    assert_equal(bt_pkt[0], UInt8(0x31))
    assert_equal(bt_pkt[2 + 10], DS_TRIG_MODE_GALLOP)
    assert_equal(bt_pkt[2 + 14], UInt8(18))
    assert_equal(bt_pkt[2 + 21], DS_TRIG_MODE_SLOPE_FEEDBACK)
    assert_true(bt_pkt[2 + 22] != UInt8(0), "SLOPE_FEEDBACK must set active 10-zone bitmask")
    assert_true(verify_dualsense_bt_crc32(bt_pkt), "Bluetooth 0x31 report must carry valid IEEE 802.3 0xA2-seeded CRC-32")

    var bt_corrupt = bt_pkt.copy()
    bt_corrupt[15] ^= UInt8(0xFF)
    assert_false(verify_dualsense_bt_crc32(bt_corrupt), "Corrupted BT report must fail CRC-32 verification")

    var sec_pkt = pack_dualsense_adaptive_triggers_report(
        DualSenseTriggerEffect.section(Float32(0.2), Float32(0.6), Float32(0.85)),
        DualSenseTriggerEffect.off(),
        bluetooth=False,
    )
    assert_equal(sec_pkt[1 + 10], DS_TRIG_MODE_OFF)
    assert_equal(sec_pkt[1 + 21], DS_TRIG_MODE_SECTION)
    var win_bt = frame_dualsense_hid_report(bt_pkt, HID_TRANSPORT_WIN32_HID, bluetooth=True)
    var mac_bt = frame_dualsense_hid_report(bt_pkt, HID_TRANSPORT_MACOS_IOHID, bluetooth=True)
    var lin_usb = frame_dualsense_hid_report(usb_pkt, HID_TRANSPORT_LINUX_HIDRAW, bluetooth=False)
    assert_true(len(win_bt) == 78 and verify_dualsense_bt_crc32(win_bt))
    assert_true(len(mac_bt) == 78 and verify_dualsense_bt_crc32(mac_bt))
    assert_true(len(lin_usb) == 48 and lin_usb[0] == UInt8(0x02))

    # 5. Native Mobile Host Scaffolds (`templates/mobile/{android,ios}/*`)
    var kt = String(unsafe_from_utf8=read_bytes("templates/mobile/android/FlintActivity.kt"))
    assert_true(kt.find("NativeActivity").or_else(-1) >= 0)
    assert_true(kt.find("WindowInsetsCompat").or_else(-1) >= 0)
    assert_true(kt.find("flint_android_on_window_insets_ime").or_else(-1) >= 0)
    assert_true(kt.find("flint_android_on_audio_focus_change").or_else(-1) >= 0)
    assert_true(kt.find("flint_android_on_ime_text_commit").or_else(-1) >= 0)
    assert_true(kt.find("flint_android_on_ime_delete_backward").or_else(-1) >= 0)
    var manifest = String(unsafe_from_utf8=read_bytes("templates/mobile/android/AndroidManifest.xml"))
    assert_true(manifest.find("FlintActivity").or_else(-1) >= 0 and manifest.find("android.hardware.vulkan").or_else(-1) >= 0)
    var gradle = String(unsafe_from_utf8=read_bytes("templates/mobile/android/build.gradle.kts"))
    assert_true(gradle.find("com.android.application").or_else(-1) >= 0 and gradle.find("arm64-v8a").or_else(-1) >= 0)
    var swift = String(unsafe_from_utf8=read_bytes("templates/mobile/ios/FlintViewController.swift"))
    assert_true(swift.find("CAMetalLayer").or_else(-1) >= 0 and swift.find("UIKeyInput").or_else(-1) >= 0 and swift.find("UITextInput").or_else(-1) >= 0)
    assert_true(swift.find("AVAudioSession.interruptionNotification").or_else(-1) >= 0 and swift.find("UIWindowScene").or_else(-1) >= 0)
    var plist = String(unsafe_from_utf8=read_bytes("templates/mobile/ios/Info.plist"))
    assert_true(plist.find("UIApplicationSceneManifest").or_else(-1) >= 0 and plist.find("CADisableMinimumFrameDurationOnPhone").or_else(-1) >= 0)

    print("[PASS] Pillar 8: Round 7 Mobile Scaffolds, COLR/CPAL Emoji RGBA, Auto-A11yTree, macOS IME & DualSense")


def _mock_jni_get_array_length(env: UInt64, arr: UInt64) abi("C") -> Int32:
    _ = env
    if arr == 0:
        return Int32(0)
    return Pointer[Int32, origin=ImmAnyOrigin](unsafe_from_address=Int(arr))[unsafe_offset=0]


def _mock_jni_get_byte_array_region(
    env: UInt64, arr: UInt64, start: Int32, length: Int32, dst_addr: Int
) abi("C"):
    _ = env
    if arr == 0 or dst_addr == 0 or length <= Int32(0):
        return
    var src = Pointer[UInt8, origin=ImmAnyOrigin](unsafe_from_address=Int(arr) + 4 + Int(start))
    var dst = Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=dst_addr)
    for i in range(Int(length)):
        dst[unsafe_offset=i] = src[unsafe_offset=i]


def _build_synthetic_colr_fg_emoji_ttf() -> List[UInt8]:
    """Builds a valid TrueType font binary with a COLR v0 glyph whose layer uses paletteEntry=0xFFFF (foreground)."""
    var num_glyphs = 4
    var names = List[String]()
    var blobs = List[List[UInt8]]()
    var head = List[UInt8](length=54, fill=0)
    head[18] = UInt8((1000 >> 8) & 0xFF); head[19] = UInt8(1000 & 0xFF)
    names.append("head"); blobs.append(head^)
    var hhea = List[UInt8](length=36, fill=0)
    hhea[4] = UInt8((900 >> 8) & 0xFF); hhea[5] = UInt8(900 & 0xFF)
    var du = (-100) & 0xFFFF
    hhea[6] = UInt8((du >> 8) & 0xFF); hhea[7] = UInt8(du & 0xFF)
    hhea[34] = 0; hhea[35] = UInt8(num_glyphs)
    names.append("hhea"); blobs.append(hhea^)
    var maxp = List[UInt8]()
    _put_u32_be(maxp, 0x00010000); _put_u16_be(maxp, num_glyphs)
    names.append("maxp"); blobs.append(maxp^)
    var cmap = List[UInt8]()
    _put_u16_be(cmap, 0); _put_u16_be(cmap, 1)
    _put_u16_be(cmap, 3); _put_u16_be(cmap, 1); _put_u32_be(cmap, 12)
    _put_u16_be(cmap, 4); _put_u16_be(cmap, 32); _put_u16_be(cmap, 0)
    _put_u16_be(cmap, 4); _put_u16_be(cmap, 4); _put_u16_be(cmap, 1); _put_u16_be(cmap, 0)
    _put_u16_be(cmap, 67); _put_u16_be(cmap, 0xFFFF)
    _put_u16_be(cmap, 0)
    _put_u16_be(cmap, 65); _put_u16_be(cmap, 0xFFFF)
    _put_i16_be(cmap, -64); _put_u16_be(cmap, 1)
    _put_u16_be(cmap, 0); _put_u16_be(cmap, 0)
    names.append("cmap"); blobs.append(cmap^)
    var hmtx = List[UInt8]()
    _put_u16_be(hmtx, 1000); _put_i16_be(hmtx, 0)
    _put_u16_be(hmtx, 1000); _put_i16_be(hmtx, 100)
    _put_u16_be(hmtx, 1000); _put_i16_be(hmtx, 300)
    _put_u16_be(hmtx, 1000); _put_i16_be(hmtx, 0)
    names.append("hmtx"); blobs.append(hmtx^)
    var g1 = _build_square_glyf_record(100, 100, 900, 900)
    var glyf = List[UInt8]()
    for b in g1:
        glyf.append(b)
    var off_end = len(glyf)
    var loca = List[UInt8]()
    _put_u16_be(loca, 0); _put_u16_be(loca, 0); _put_u16_be(loca, off_end // 2); _put_u16_be(loca, off_end // 2); _put_u16_be(loca, off_end // 2)
    names.append("loca"); blobs.append(loca^)
    names.append("glyf"); blobs.append(glyf^)
    var cpal = List[UInt8]()
    var cpal_raw: List[Int] = [0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 14, 0, 0, 0, 0, 255, 255]
    for b in cpal_raw:
        cpal.append(UInt8(b))
    names.append("CPAL"); blobs.append(cpal^)
    # COLR v0: gid 3 -> 1 layer: gid 1 with paletteEntry=0xFFFF (foreground tint!)
    var colr = List[UInt8]()
    var colr_raw: List[Int] = [0, 0, 0, 1, 0, 0, 0, 14, 0, 0, 0, 20, 0, 1, 0, 3, 0, 0, 0, 1, 0, 1, 255, 255]
    for b in colr_raw:
        colr.append(UInt8(b))
    names.append("COLR"); blobs.append(colr^)
    var n_tables = len(names)
    var out = List[UInt8]()
    _put_u32_be(out, 0x00010000)
    _put_u16_be(out, n_tables); _put_u16_be(out, 0); _put_u16_be(out, 0); _put_u16_be(out, 0)
    var cur = 12 + n_tables * 16
    var offs = List[Int]()
    for i in range(n_tables):
        offs.append(cur)
        cur += (len(blobs[i]) + 3) & (~3)
    for i in range(n_tables):
        _put_tag(out, names[i]); _put_u32_be(out, 0); _put_u32_be(out, offs[i]); _put_u32_be(out, len(blobs[i]))
    for i in range(n_tables):
        for b in blobs[i]:
            out.append(b)
        while (len(out) % 4) != 0:
            out.append(UInt8(0))
    return out^


def test_pillar9_round10_stream4_hardening() raises:
    # 1. Android AGP 8.7 Manifest + Audio Focus + Real JNI ABI wrappers
    var manifest = String(unsafe_from_utf8=read_bytes("templates/mobile/android/AndroidManifest.xml"))
    assert_true(manifest.find("package=").or_else(-1) < 0, "AGP 8.7+ AndroidManifest.xml must not declare package=")
    var kt = String(unsafe_from_utf8=read_bytes("templates/mobile/android/FlintActivity.kt"))
    assert_true(kt.find("AUDIOFOCUS_LOSS").or_else(-1) >= 0 and kt.find("hasAudioFocus = false").or_else(-1) >= 0)
    assert_true(kt.find("audioFocusRequest == null && !hasAudioFocus").or_else(-1) >= 0)

    android_bridge_reset()
    Java_com_flint_engine_FlintActivity_flint_1android_1on_1window_1insets_1ime(UInt64(0), UInt64(0), Int32(320), Int32(1))
    Java_com_flint_engine_FlintActivity_flint_1android_1on_1audio_1focus_1change(UInt64(0), UInt64(0), Int32(-1))
    Java_com_flint_engine_FlintActivity_flint_1android_1on_1ime_1delete_1backward(UInt64(0), UInt64(0), Int32(2))
    # Mock JNIEnv vtable + jbyteArray ([Int32 len=3]["Hi!"]) with oversized byte_len=999 clamped safely
    var vtbl = List[UInt64](length=230, fill=UInt64(0))
    comptime GetArrLenFn = def(UInt64, UInt64) thin abi("C") -> Int32
    comptime GetByteRegFn = def(UInt64, UInt64, Int32, Int32, Int) thin abi("C") -> None
    var f_len: GetArrLenFn = _mock_jni_get_array_length
    var f_reg: GetByteRegFn = _mock_jni_get_byte_array_region
    vtbl[JNI_ENV_GET_ARRAY_LENGTH] = Pointer(to=f_len).unsafe_bitcast[UInt64]()[unsafe_offset=0]
    vtbl[JNI_ENV_GET_BYTE_ARRAY_REGION] = Pointer(to=f_reg).unsafe_bitcast[UInt64]()[unsafe_offset=0]
    var env_slot = List[UInt64](length=1, fill=UInt64(Int(vtbl.unsafe_ptr())))
    var mock_arr = List[UInt8](length=8, fill=UInt8(0))
    Pointer[Int32, origin=MutAnyOrigin](unsafe_from_address=Int(mock_arr.unsafe_ptr()))[unsafe_offset=0] = Int32(3)
    mock_arr[4] = UInt8(72)  # 'H'
    mock_arr[5] = UInt8(105) # 'i'
    mock_arr[6] = UInt8(33)  # '!'
    Java_com_flint_engine_FlintActivity_flint_1android_1on_1ime_1text_1commit(
        UInt64(Int(env_slot.unsafe_ptr())), UInt64(0), UInt64(Int(mock_arr.unsafe_ptr())), Int32(999)
    )
    _ = len(vtbl); _ = len(env_slot); _ = len(mock_arr)
    var awin = AndroidWindow()
    var ain = InputState()
    awin.poll_events(ain)
    assert_equal(ain.ime_commit, "Hi!", "JNI GetByteArrayRegion wrapper must clamp & deliver exact UTF-8 commit")
    assert_equal(ain.ime_delete_before, 2, "JNI delete_backward wrapper must deliver exact count")
    assert_true(abs(awin.vkb.inset_height_px - Float32(320.0)) < Float32(0.5))
    var aev = awin.poll_lifecycle_event()
    assert_equal(aev.kind, LIFECYCLE_AUDIO_INTERRUPTION)
    assert_equal(aev.reason_code, AUDIO_INTERRUPTION_BEGAN)
    android_bridge_reset()

    # 2. iOS flint_ios_main / flint_ios_tick / C-ABI hooks + WeakDisplayLinkProxy + UILaunchScreen
    var plist = String(unsafe_from_utf8=read_bytes("templates/mobile/ios/Info.plist"))
    assert_true(plist.find("<key>UILaunchScreen</key>").or_else(-1) >= 0, "iOS Info.plist must include UILaunchScreen")
    var swift = String(unsafe_from_utf8=read_bytes("templates/mobile/ios/FlintViewController.swift"))
    assert_true(swift.find("WeakDisplayLinkProxy").or_else(-1) >= 0, "CADisplayLink must use WeakDisplayLinkProxy to avoid retain cycle")
    assert_true(swift.find("flint_ios_tick").or_else(-1) >= 0 and swift.find("flint_ios_on_drawable_resize").or_else(-1) >= 0)
    assert_true(swift.find("flint_ios_on_ime_text_commit").or_else(-1) >= 0 and swift.find("flint_ios_on_ime_delete_backward").or_else(-1) >= 0)
    assert_true(swift.find("flint_ios_on_keyboard_height").or_else(-1) >= 0 and swift.find("flint_ios_on_audio_interruption").or_else(-1) >= 0)
    assert_true(swift.find(".shouldResume").or_else(-1) >= 0 and swift.find("viewDidDisappear").or_else(-1) >= 0)
    assert_true(swift.find("inputDelegate?.textWillChange").or_else(-1) >= 0 and swift.find("inputDelegate?.selectionDidChange").or_else(-1) >= 0)

    ios_bridge_reset()
    flint_ios_main(UInt64(0x12345678))
    assert_equal(ios_metal_layer_ptr(), UInt64(0x12345678))
    flint_ios_tick(Float64(1.0))
    flint_ios_tick(Float64(1.016))
    assert_equal(ios_display_link_ticks(), 2)
    flint_ios_on_drawable_resize(Int32(1170), Int32(2532), Float32(3.0))
    var ios_txt = String("ok")
    flint_ios_on_ime_text_commit(UInt64(Int(ios_txt.as_c_string_span().ptr())), Int32(2))
    _ = ios_txt.byte_length()
    flint_ios_on_ime_delete_backward(Int32(1))
    flint_ios_on_keyboard_height(Float32(420.0), Int32(1))
    flint_ios_on_audio_interruption(Int32(0), Int32(0))  # ended with shouldResume=false
    var iwin = IosWindow()
    var iin = InputState()
    iwin.poll_events(iin)
    assert_equal(iwin.contract.ca_metal_layer_ptr, UInt64(0x12345678))
    assert_equal(iwin.width, 1170)
    assert_equal(iwin.height, 2532)
    assert_true(abs(iwin.backing_scale - Float32(3.0)) < Float32(0.01))
    assert_equal(iin.ime_commit, "ok")
    assert_equal(iin.ime_delete_before, 1)
    assert_true(abs(iwin.vkb.inset_height_px - Float32(420.0)) < Float32(0.5))
    var saw_no_resume = False
    for _ in range(8):
        var iev = iwin.poll_lifecycle_event()
        if iev.kind == LIFECYCLE_AUDIO_INTERRUPTION and iev.reason_code == AUDIO_INTERRUPTION_ENDED_NO_RESUME:
            saw_no_resume = True
    assert_true(saw_no_resume, "flint_ios_on_audio_interruption(0, 0) must emit AUDIO_INTERRUPTION_ENDED_NO_RESUME")
    ios_bridge_reset()

    # 3. COLR >256 layer cap, bake_px clamp, oversized dim guard, negative codepoint & foreground RGBA cache key
    var big_colr = List[UInt8]()
    var n_big = 300
    _put_u16_be(big_colr, 0); _put_u16_be(big_colr, 1)
    _put_u32_be(big_colr, 14); _put_u32_be(big_colr, 20); _put_u16_be(big_colr, n_big)
    _put_u16_be(big_colr, 7); _put_u16_be(big_colr, 0); _put_u16_be(big_colr, n_big)
    for li in range(n_big):
        _put_u16_be(big_colr, 1 + (li % 4)); _put_u16_be(big_colr, 0xFFFF)
    var tiny_cpal = List[UInt8]()
    var cpal_min: List[Int] = [0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 14, 0, 0, 0, 0, 255, 255]
    for b in cpal_min:
        tiny_cpal.append(UInt8(b))
    var capped_layers = parse_colr_cpal_layers(big_colr, tiny_cpal, 7)
    assert_equal(len(capped_layers), MAX_COLR_LAYERS, "COLR parser must cap layer count at MAX_COLR_LAYERS (256)")

    var fg_ttf = TrueTypeFont()
    assert_true(fg_ttf.load_bytes(_build_synthetic_colr_fg_emoji_ttf()))
    var fg_font = SdfFont()
    fg_font.valid = True
    fg_font.bake_px = Float32(32.0)
    fg_font.source = fg_ttf^
    fg_font.has_source = True
    assert_equal(fg_font.ensure_color_glyph(-1), -1, "Negative codepoint must be rejected")
    assert_equal(fg_font.color_glyph_index(-1), -1)
    var idx_red = fg_font.ensure_color_glyph(67, palette_idx=-3, fg_r=UInt8(255), fg_g=UInt8(0), fg_b=UInt8(0), fg_a=UInt8(255))
    var idx_blu = fg_font.ensure_color_glyph(67, palette_idx=0, fg_r=UInt8(0), fg_g=UInt8(0), fg_b=UInt8(255), fg_a=UInt8(255))
    assert_true(idx_red >= 0 and idx_blu >= 0 and idx_red != idx_blu, "Distinct foreground RGBA tints must use distinct color cache entries")
    var r_px = fg_font.color_texel_rgba(fg_font.color_glyphs[idx_red].x + fg_font.color_glyphs[idx_red].w // 2, fg_font.color_glyphs[idx_red].y + fg_font.color_glyphs[idx_red].h // 2)
    var b_px = fg_font.color_texel_rgba(fg_font.color_glyphs[idx_blu].x + fg_font.color_glyphs[idx_blu].w // 2, fg_font.color_glyphs[idx_blu].y + fg_font.color_glyphs[idx_blu].h // 2)
    assert_true(Int(r_px[0]) >= 240 and Int(r_px[2]) <= 15)
    assert_true(Int(b_px[2]) >= 240 and Int(b_px[0]) <= 15)
    # Huge bake_px must clamp safely and never thrash flush_color_atlas()
    var ver_before = fg_font.color_atlas_version
    fg_font.bake_px = Float32(1.0e20)
    assert_equal(fg_font.ensure_color_glyph(67, palette_idx=0, fg_r=UInt8(0), fg_g=UInt8(255), fg_b=UInt8(0), fg_a=UInt8(255)), -1)
    assert_equal(fg_font.color_atlas_version, ver_before, "Oversized emoji glyph must not thrash flush_color_atlas()")
    fg_font.clear_fallbacks()
    assert_equal(len(fg_font.color_glyphs), 0, "clear_fallbacks() must flush color atlas")

    # 4. UiContext A11yTree post-nav focus sync, clear-focus (0), disabled state & O(1) A11yTree index
    var nav_ui = UiContext()
    var nav_in0 = InputState()
    nav_ui.begin_frame(nav_in0, Float32(800.0), Float32(600.0))
    _ = nav_ui.button("nav_a", "First", Float32(100.0), Float32(28.0))
    var nav_a_id = nav_ui.last_item_id
    _ = nav_ui.button("nav_b", "Second", Float32(100.0), Float32(28.0))
    var nav_b_id = nav_ui.last_item_id
    nav_ui.end_frame()
    assert_equal(nav_ui.focused_id, nav_a_id)
    assert_equal(nav_ui.a11y_tree.focused_id, nav_a_id)

    # Tab inside end_frame moves focus from First -> Second AND syncs a11y_tree AFTER nav!
    var nav_in1 = InputState()
    nav_in1.begin_frame()
    nav_in1.set_key(258, True)  # KEY_TAB
    nav_ui.begin_frame(nav_in1, Float32(800.0), Float32(600.0))
    _ = nav_ui.button("nav_a", "First", Float32(100.0), Float32(28.0))
    _ = nav_ui.button("nav_b", "Second", Float32(100.0), Float32(28.0))
    nav_ui.end_frame()
    assert_equal(nav_ui.focused_id, nav_b_id, "Tab must advance focused_id to Second")
    assert_equal(nav_ui.a11y_tree.focused_id, nav_b_id, "end_frame must sync a11y_tree focus AFTER Tab navigation")
    assert_true(nav_ui.a11y_tree.get_node(nav_b_id).value().focused)
    assert_false(nav_ui.a11y_tree.get_node(nav_a_id).value().focused)

    # _set_focused(0) & narrate_ui_focus with focused_id==0 must clear focus cleanly
    var sq_clr = SpeechQueueResource(prefer_atspi2=False, allow_atspi2=False)
    _ = narrate_ui_focus(sq_clr, nav_ui)
    assert_equal(sq_clr.a11y_tree.focused_id, nav_b_id)
    nav_ui._set_focused(UInt64(0))
    assert_equal(nav_ui.a11y_tree.focused_id, UInt64(0))
    assert_false(nav_ui.a11y_tree.get_node(nav_b_id).value().focused)
    _ = narrate_ui_focus(sq_clr, nav_ui)
    assert_equal(sq_clr.a11y_tree.focused_id, UInt64(0), "narrate_ui_focus must clear focus when ctx focused_id == 0")

    # Stale focused widget disappears next frame -> end_frame clears focused_id and a11y_tree.focused_id
    nav_ui._set_focused(nav_b_id)
    nav_ui.begin_frame(InputState(), Float32(800.0), Float32(600.0))
    _ = nav_ui.button("nav_a", "First", Float32(100.0), Float32(28.0))
    nav_ui.end_frame()
    assert_equal(nav_ui.focused_id, UInt64(0), "Removed focused widget must clear focused_id in end_frame")
    assert_equal(nav_ui.a11y_tree.focused_id, UInt64(0))

    # Disabled propagation for checkbox, slider_float, text_input, text_area
    var dis_ui = UiContext()
    var d_cb = False; var d_sl = Float32(0.5); var d_ti = String("a"); var d_ta = String("b")
    dis_ui.begin_frame(InputState(), Float32(800.0), Float32(600.0))
    dis_ui.push_disabled(True)
    _ = dis_ui.checkbox("dis_cb", "DisCB", d_cb); var id_dcb = dis_ui.last_item_id
    _ = dis_ui.slider_float("dis_sl", "DisSL", d_sl, Float32(0.0), Float32(1.0)); var id_dsl = dis_ui.last_item_id
    _ = dis_ui.text_input("dis_ti", d_ti, Float32(120.0), "Hint"); var id_dti = dis_ui.last_item_id
    _ = dis_ui.text_area("dis_ta", d_ta, Float32(120.0), Float32(60.0), "Area"); var id_dta = dis_ui.last_item_id
    dis_ui.pop_disabled()
    dis_ui.end_frame()
    assert_true(dis_ui.a11y_tree.get_node(id_dcb).value().disabled)
    assert_true(dis_ui.a11y_tree.get_node(id_dsl).value().disabled)
    assert_true(dis_ui.a11y_tree.get_node(id_dti).value().disabled)
    assert_true(dis_ui.a11y_tree.get_node(id_dta).value().disabled)

    # O(1) A11yTree indexed upsert/lookup/remove
    var big_tree = A11yTree()
    for i in range(1, 501):
        big_tree.upsert(UInt64(i), A11Y_ROLE_BUTTON, "Item " + String(i))
    assert_equal(big_tree.node_count(), 500)
    assert_true(big_tree.set_focus(UInt64(250)))
    assert_equal(big_tree.focused_id, UInt64(250))
    assert_true(big_tree.remove_node(UInt64(100)))
    assert_equal(big_tree.node_count(), 499)
    assert_equal(big_tree.get_node(UInt64(500)).value().name, "Item 500")
    assert_false(big_tree.set_focus(UInt64(0)))
    assert_equal(big_tree.focused_id, UInt64(0))
    assert_false(big_tree.get_node(UInt64(250)).value().focused)

    # 5. macOS UTF-16 NSRange conversion & UTF-8 codepoint-boundary truncation
    var astral = String("😀a")  # U+1F600 (4 UTF-8 bytes, 2 UTF-16 units) + 'a' (1 byte, 1 UTF-16 unit)
    assert_equal(macos_utf8_to_utf16_len(astral), 3)
    assert_equal(macos_utf16_offset_to_scalar(astral, 2), 1)
    var sc_r = macos_utf16_range_to_scalar(astral, UInt64(2), UInt64(1))
    assert_equal(sc_r[0], 1)
    assert_equal(sc_r[1], 1)
    assert_equal(macos_utf8_truncate_len("a😀b", 3), 1, "Must back up past incomplete 4-byte emoji")
    assert_equal(macos_utf8_truncate_len("a😀b", 5), 5, "Must retain complete 4-byte emoji")

    var cwin_u16 = CocoaWindow()
    var ime_st2 = cwin_u16.ensure_ime_state_bridge()
    var mac_in2 = InputState()
    macos_ime_state_write_marked(ime_st2, astral, 2, 1)
    assert_equal(macos_ime_state_marked_range(ime_st2).length, UInt64(3), "markedRange.length must be UTF-16 units (3)")
    assert_true(cwin_u16.drain_ime_bridge(mac_in2))
    assert_equal(mac_in2.ime_cursor_cp, 1, "drain_ime_bridge must convert UTF-16 selection offset to scalar offset")
    assert_equal(mac_in2.ime_sel_len, 1)
    # Overlong multi-byte string (>255 bytes) must never split a 3-byte UTF-8 CJK codepoint
    var long_cjk = String()
    for _ in range(90):
        long_cjk += "日"  # 270 bytes (3 bytes each)
    macos_ime_state_write_marked(ime_st2, long_cjk, 0, 0)
    assert_true(cwin_u16.drain_ime_bridge(mac_in2))
    assert_true(mac_in2.ime_preedit.byte_length() <= 255)
    assert_equal(mac_in2.ime_preedit.byte_length() % 3, 0, "Truncated IME preedit must end on a complete UTF-8 boundary")
    cwin_u16.shutdown()

    # 6. DualSense USB <-> BT framing shift & BOW/GALLOP z0 clamp
    var leds_ds = DualSenseLedConfig.rgb(UInt8(10), UInt8(200), UInt8(90), DualSenseLedConfig.player_led_pattern(2), True, UInt8(2))
    var usb_orig = pack_dualsense_adaptive_triggers_report(
        DualSenseTriggerEffect.vibration(Float32(0.4), Float32(0.9), Float32(42.0)),
        DualSenseTriggerEffect.bow(Float32(1.0), Float32(1.0), Float32(0.8), Float32(0.5)),
        Float32(0.3),
        Float32(0.6),
        leds_ds,
        bluetooth=False,
    )
    # BOW with start_pos=1.0, end_pos=1.0 clamps z0=8, z1=9 -> mask = (1<<8)|(1<<9) = 0x0300
    assert_equal(usb_orig[1 + 11], UInt8(0x00))
    assert_equal(usb_orig[1 + 12], UInt8(0x03))
    # GALLOP with start_pos=1.0, end_pos=1.0 clamps z0=8, z1=9 -> mask = 0x0300
    var gal_edge = pack_dualsense_adaptive_triggers_report(
        DualSenseTriggerEffect.off(),
        DualSenseTriggerEffect.gallop(Float32(1.0), Float32(1.0), Float32(0.2), Float32(0.8), Float32(15.0)),
        bluetooth=False,
    )
    assert_equal(gal_edge[1 + 11], UInt8(0x00))
    assert_equal(gal_edge[1 + 12], UInt8(0x03))
    # USB -> BT -> USB round-trip preserves all 47 common payload bytes identically!
    var bt_framed = frame_dualsense_hid_report(usb_orig, HID_TRANSPORT_LINUX_HIDRAW, bluetooth=True)
    assert_equal(len(bt_framed), 78)
    assert_equal(bt_framed[0], UInt8(0x31))
    assert_true(verify_dualsense_bt_crc32(bt_framed))
    for k in range(47):
        assert_equal(bt_framed[2 + k], usb_orig[1 + k], "USB->BT framing must shift all 47 payload bytes by +1")
    var usb_roundtrip = frame_dualsense_hid_report(bt_framed, HID_TRANSPORT_LINUX_HIDRAW, bluetooth=False)
    assert_equal(len(usb_roundtrip), 48)
    assert_equal(usb_roundtrip[0], UInt8(0x02))
    for k in range(47):
        assert_equal(usb_roundtrip[1 + k], usb_orig[1 + k], "BT->USB framing must restore all 47 payload bytes")

    print("[PASS] Pillar 9: Round 10 Stream 4 Zero-P0 Hardening (Android JNI, iOS, COLR, A11y, macOS IME, DualSense)")


def main() raises:
    test_pillar1_offscreen_quadview_and_box_picking()
    test_pillar2_studio_shell_lsp_pty_curves_coop()
    test_pillar3_gpu_liquid_glass_hud_a11y_and_glyphs()
    test_pillar4_ttc_indic_sea_gpos_and_fluent_icu()
    test_pillar5_concurrent_authenticated_agent_theatre()
    test_pillar6_wave2a_authoring_cutover()
    test_pillar7_pod4_platform_ui_text_input()
    test_pillar8_round7_mobile_emoji_a11y_ime_dualsense()
    test_pillar9_round10_stream4_hardening()
    print("=== ALL 9 FLINT V6 W2 STUDIO/UI/I18N/AGENT/POD4/ROUND7/ROUND10 PILLARS PASSED ===")
