"""Flint v11-G Standalone Media, CAD Framing, IDE Terminal, Critic, Wire Co-op & UI Tests.

Fast standalone regression suite (does not import monolithic `studio_app.mojo`) verifying:
  - `#104`: Default `faststart=True` (`moov` before `mdat`) in `video_render.mojo` & `Mp4StreamWriter`
            (faststart & fragmented fMP4 modes).
  - `#105`: AABB auto-framing for off-origin & non-unit-scale assemblies in `explainer_html.mojo`
            and `exploded_view.mojo`.
  - `#028`: Generic `UiContext` cursor-shape, IME surrounding-text/content-type, and XKB `preserve[...]`
            modifier forwarding helpers.
  - `#103`: Batched per-cell ANSI bg/fg/underline & `WIDE_CONTINUATION`-safe terminal rendering in `ide_view.mojo`.
  - `#090`: `AgentCritic` fail-closed `GATE_STATUS_UNRENDERED` (`"unrendered"`) when web parity is absent,
            and green/red evaluation when real web parity metrics are provided.
  - `#101`: Canonical `coop_oplog` binary wire format for `EDLT_OP_PATCH_COMPONENT` in `studio_undo.mojo`.
  - `#030`: `flint.devtools.mcp_server` compiles cleanly with guarded POSIX calls.
"""
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.core.math import Vec3
from flint.devtools.mcp_server import FlintMcpLiveEndpoint
from flint.net.coop_oplog import (
    EDLT_OP_PATCH_COMPONENT,
    decode_component_payload,
)
from flint.platform.input import InputState
from flint.platform.os import read_bytes, remove_file
from flint.procedural.cad_kit import cad_box_plate
from flint.render.font import SdfFont
from flint.studio.agent_critic import (
    AgentCritic,
    CriticMetrics,
    GATE_STATUS_GREEN,
    GATE_STATUS_RED,
    GATE_STATUS_UNRENDERED,
    gate_status_label,
)
from flint.studio.exploded_view import (
    AssemblyPart,
    ExplodedAssembly,
    ExplodedRenderConfig,
    compute_assembly_aabb_framing,
    render_exploded_view,
)
from flint.studio.explainer import ExplainerDeck
from flint.studio.explainer_html import compute_deck_aabb_framing, export_explainer_html
from flint.studio.ide_grid import IdeGrid, WIDE_CONTINUATION
from flint.studio.ide_pty import IdePty
from flint.studio.ide_view import draw_dockable_terminal_grid_ui
from flint.studio.mp4_muxer import Mp4StreamWriter, inspect_mp4_bytes
from flint.studio.studio_undo import (
    decode_component_patch_payload,
    encode_component_patch_payload,
)
from flint.studio.video_render import VideoRenderConfig, write_mp4_avc1_av_video
from flint.ui.context import (
    UI_CURSOR_DEFAULT,
    UI_CURSOR_POINTER,
    UI_CURSOR_TEXT,
    UI_IME_PURPOSE_PASSWORD,
    UiContext,
)
from flint.ui.draw_list import UiDrawList


def test_faststart_mp4_and_fmp4() raises:
    # #104: write_mp4_avc1_av_video produces faststart MP4 (`moov` before `mdat`) by default
    var mp4_path = "/tmp/test_v11g_faststart_avc1.mp4"
    var cfg = VideoRenderConfig("studio_orbit", 64, 64, 12, 3, Float32(120.0))
    var wr = write_mp4_avc1_av_video(mp4_path, cfg, include_audio=False, qp=28)
    assert_true(wr[0])
    var mp4_bytes = read_bytes(mp4_path)
    var info = inspect_mp4_bytes(mp4_bytes)
    assert_true(info.valid)
    assert_true(info.moov_before_mdat)
    _ = remove_file(mp4_path)

    # Direct Mp4StreamWriter fragmented fMP4 mode
    var fmp4_path = "/tmp/test_v11g_stream_fmp4.mp4"
    var sw = Mp4StreamWriter(
        fmp4_path, 32, 32, 12, audio_sample_rate=0, chunk_frames=2, qp=28, faststart=True, fragmented=True
    )
    assert_true(sw.open())
    var px = List[UInt32]()
    for _ in range(32 * 32):
        px.append(UInt32(0xFF3366AA))
    assert_true(sw.push_video_frame(px))
    assert_true(sw.push_video_frame(px))
    var f_res = sw.finish()
    assert_true(f_res[0])
    var f_info = inspect_mp4_bytes(read_bytes(fmp4_path))
    assert_true(f_info.valid)
    assert_true(f_info.moov_before_mdat)
    _ = remove_file(fmp4_path)


def test_aabb_auto_framing_off_origin_and_scale() raises:
    # #105: Off-origin & large-scale AABB auto-framing in explainer_html & exploded_view
    var deck = ExplainerDeck()
    deck.slug = "off_origin_big"
    deck.title = "Off Origin Assembly"
    var big_part = cad_box_plate(
        "huge_core",
        "Huge Core",
        Vec3(100.0, 60.0, 80.0),
        Vec3(500.0, -300.0, 200.0),
        "clayDark",
    )
    var big_mesh = big_part.mesh.copy()
    deck.parts.append(big_part^)
    var f_deck = compute_deck_aabb_framing(deck)
    assert_true(abs(f_deck[0] - Float32(500.0)) < Float32(1.0))
    assert_true(abs(f_deck[1] - Float32(-300.0)) < Float32(1.0))
    assert_true(abs(f_deck[2] - Float32(200.0)) < Float32(1.0))
    assert_true(f_deck[3] > Float32(100.0))
    var html = export_explainer_html(deck)
    assert_true(html.find("500").or_else(-1) >= 0)

    var asm = ExplodedAssembly("OffOriginHuge")
    asm.parts.append(
        AssemblyPart(
            "HugeCore",
            "Off-origin body",
            big_mesh^,
            Vec3(0.0, 0.0, 0.0),
            Vec3(0.0, 40.0, 0.0),
            Vec3(500.0, -300.0, 200.0),
            1,
            False,
            UInt32(0xFF8899AA),
        )
    )
    var f_asm = compute_assembly_aabb_framing(asm, Float32(0.0))
    assert_true(abs(f_asm[0].x - Float32(500.0)) < Float32(1.0))
    assert_true(f_asm[1] > Float32(100.0))
    var rcfg = ExplodedRenderConfig(
        64, 64, Float32(0.0), Float32(0.35), Float32(1.0), Float32(30.0), Float32(20.0), False
    )
    var rendered = render_exploded_view(asm, rcfg)
    assert_equal(len(rendered[0]), 64 * 64)

    # Small off-origin assembly (0.02m) also auto-frames tightly
    var tiny_deck = ExplainerDeck()
    tiny_deck.slug = "tiny_off"
    tiny_deck.title = "Tiny Off Origin"
    tiny_deck.parts.append(
        cad_box_plate("tiny", "Tiny", Vec3(0.01, 0.01, 0.01), Vec3(-25.0, 10.0, 5.0), "clayDark")
    )
    var f_tiny = compute_deck_aabb_framing(tiny_deck)
    assert_true(abs(f_tiny[0] - Float32(-25.0)) < Float32(0.05))
    assert_true(f_tiny[3] > Float32(0.01) and f_tiny[3] < Float32(0.05))


def test_ui_context_cursor_ime_xkb_and_ide_terminal() raises:
    # #028: Generic UiContext cursor-shape, IME surrounding-text/content-type, and XKB preserve[...]
    var ctx = UiContext()
    var inp = InputState()
    ctx.begin_frame(inp, Float32(800.0), Float32(600.0), Float32(0.016))
    assert_equal(ctx.requested_cursor_shape(), UI_CURSOR_DEFAULT)
    ctx.set_cursor_shape(UI_CURSOR_POINTER)
    assert_equal(ctx.requested_cursor_shape(), UI_CURSOR_POINTER)
    ctx.set_ime_surrounding_text("h\xc3\xa9llo", 6, 6)
    ctx.set_ime_content_type(0, UI_IME_PURPOSE_PASSWORD)
    var surr = ctx.ime_surrounding_state()
    assert_equal(surr[0], "h\xc3\xa9llo")
    assert_equal(surr[1], 6)
    assert_equal(surr[2], 6)
    var ct = ctx.ime_content_type_state()
    assert_equal(ct[1], UI_IME_PURPOSE_PASSWORD)
    # XKB preserve[...]: active=0x85 (Ctrl|Shift|AltGr), consumed=0x81 (AltGr|Shift), preserved=0x01 (Shift)
    ctx.set_xkb_modifier_state(UInt32(0x85), UInt32(0x81), UInt32(0x01))
    assert_equal(ctx.effective_xkb_shortcut_mods(), UInt32(0x05))
    assert_true(ctx.xkb_shortcut_has_mod(UInt32(0x04)))
    assert_true(ctx.xkb_shortcut_has_mod(UInt32(0x01)))
    assert_false(ctx.xkb_shortcut_has_mod(UInt32(0x80)))
    var t_shape = UI_CURSOR_TEXT
    assert_true(t_shape > 0)

    # #103: Terminal grid batched per-cell ANSI bg/fg/underline + WIDE_CONTINUATION safety
    var pty = IdePty()
    var grid = IdeGrid()
    grid.resize(24, 4)
    var seq = String("\x1b[4;31;44mAB\x1b[0m ")
    var sb = seq.as_bytes()
    for i in range(len(sb)):
        grid.feed(Int(sb[i]))
    # Feed UTF-8 bytes for CJK '日' (U+65E5: 0xE6 0x97 0xA5) + 'Z' so cell contains WIDE_CONTINUATION
    grid.feed(0xE6)
    grid.feed(0x97)
    grid.feed(0xA5)
    grid.feed(ord("Z"))
    var ui = UiDrawList()
    var font = SdfFont()
    _ = draw_dockable_terminal_grid_ui(
        ui, 0, font, pty, grid, Float32(0.0), Float32(0.0), Float32(400.0), Float32(160.0), "ready", True
    )
    assert_true(len(ui.prims) > 4)
    var has_wide_cont = False
    for c in range(grid.cols):
        if grid.cell(0, c).code == WIDE_CONTINUATION:
            has_wide_cont = True
    assert_true(has_wide_cont)


def test_critic_fail_closed_coop_wire_and_mcp_server() raises:
    # #090: AgentCritic fails closed ("unrendered") when web parity absent, green/red when present
    assert_equal(gate_status_label(GATE_STATUS_UNRENDERED), "unrendered")
    var critic = AgentCritic()
    var metrics = CriticMetrics()
    metrics.nav_walkable_ratio = Float32(0.8)
    metrics.state_hash = UInt64(0x12345)
    metrics.expected_hash = UInt64(0x12345)
    critic.baseline_state_hash = UInt64(0x12345)
    var native_px = List[UInt32]()
    for _ in range(16):
        native_px.append(UInt32(0xFF7F7F7F))
    var rep_unrendered = critic.evaluate(metrics, native_px, 4, 4)
    assert_equal(rep_unrendered.web_status, GATE_STATUS_UNRENDERED)

    var metrics_green = metrics.copy()
    metrics_green.has_web_parity = True
    metrics_green.web_parity_flip = Float64(0.01)
    var rep_green = critic.evaluate(metrics_green, native_px, 4, 4)
    assert_equal(rep_green.web_status, GATE_STATUS_GREEN)
    assert_true(rep_green.passed)

    var metrics_red = metrics.copy()
    metrics_red.has_web_parity = True
    metrics_red.web_parity_flip = Float64(0.85)
    var rep_red = critic.evaluate(metrics_red, native_px, 4, 4)
    assert_equal(rep_red.web_status, GATE_STATUS_RED)
    assert_false(rep_red.passed)

    # #101: Canonical binary EDLT_OP_PATCH_COMPONENT wire payload
    var payload = encode_component_patch_payload(
        "PointLightComponent", '{"intensity":3.5,"radius":22.0,"enabled":true}'
    )
    var raw_dec = decode_component_payload(payload)
    assert_true(raw_dec[0])
    var dec = decode_component_patch_payload(payload)
    assert_true(dec[0])
    assert_equal(dec[1], "PointLightComponent")
    assert_true(dec[2].find("3.5").or_else(-1) >= 0)
    assert_equal(Int(EDLT_OP_PATCH_COMPONENT), 9)

    # #030: FlintMcpLiveEndpoint constructs cleanly with guarded POSIX calls
    var ep = FlintMcpLiveEndpoint()
    assert_false(ep.active)


def main() raises:
    test_faststart_mp4_and_fmp4()
    test_aabb_auto_framing_off_origin_and_scale()
    test_ui_context_cursor_ime_xkb_and_ide_terminal()
    test_critic_fail_closed_coop_wire_and_mcp_server()
    print("PASS: test_flint_v11g_media_and_ui (4/4)")
