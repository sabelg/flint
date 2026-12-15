"""Zero-Dependency Programmatic Video Renderer: `.mp4`, `.y4m`, `.gif`, `.wav` & Studio Preview HTML (`flint.studio.video_render`).

Pure-Mojo 1.2 video rendering pipeline (zero Skia/FFmpeg C linkage):
  - 3 built-in programmatic motion presets (`flint_launch_reel`, `signal_lab_explainer`,
    `beat_kinetic_card`) driven by `FrameClock`, `BeatGrid`, `KeyframeTrack`, and `VideoSequencer`.
  - Pure-Mojo compressed ISO BMFF `.mp4` (`mp4v` / 4:2:0 Baseline JPEG) video encoder & muxer.
  - Pure-Mojo `YUV4MPEG2` (`.y4m` BT.709 `C420jpeg`) lossless video stream writer.
  - Pure-Mojo animated `GIF89a` writer via Flint's `write_animated_gif`.
  - Pure-Mojo beat-synced 16-bit PCM RIFF `.wav` soundtrack synthesizer.
  - Single-file offline scrubbable HTML timeline studio preview (`export_video_preview_html`).
"""
from std.collections import List
from std.math import exp, floor, isfinite, max, min, sin

from flint.assets.json_write import json_quote
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.sketch.stage_capture import write_animated_gif
from flint.studio.html_escape import html_escape, script_safe_json
from flint.studio.mp4_muxer import (
    Jpeg420EncoderContext,
    Mp4StreamWriter,
    encode_mp4_avc1_bytes,
    encode_mp4_video,
    encode_mp4_video_argb,
    mux_mp4_mjpeg_frames,
    write_mp4_avc1_video,
    write_mp4_bytes_durable,
)
from flint.studio.video_canvas import FrameCanvas, export_frame_svg, rasterize_frame_argb
from flint.studio.video_timeline import (
    EASE_IN_OUT_CUBIC,
    EASE_OUT_BACK,
    EASE_OUT_CUBIC,
    EASE_SPRING,
    BeatGrid,
    ColorTrack,
    FrameClock,
    KeyframeTrack,
    Transform2DTrack,
    VideoSequencer,
)


comptime _TAU: Float32 = 6.28318530


def list_video_presets() -> List[String]:
    var out = List[String]()
    out.append("flint_launch_reel")
    out.append("signal_lab_explainer")
    out.append("beat_kinetic_card")
    return out^


def is_valid_video_preset(preset: String) -> Bool:
    var ps = list_video_presets()
    for i in range(len(ps)):
        if ps[i] == preset:
            return True
    return False


def _write_text_file(path: String, text: String) -> Bool:
    var par = parent_directory(path)
    if par.byte_length() > 0 and par != ".":
        _ = make_dirs(par)
    var b = text.as_bytes()
    var buf = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        buf.append(b[i])
    return write_file_durable(path, buf)


def build_video_frame(
    preset: String,
    clock: FrameClock,
    width: Int,
    height: Int,
    bpm: Float32 = Float32(120.0),
) -> FrameCanvas:
    """Stateless pure function `(preset, clock) -> FrameCanvas` for parallel/random-access rendering."""
    var w = Float32(width)
    var h = Float32(height)
    var sec = clock.seconds()
    var dur = max(Float32(0.5), clock.duration_seconds())
    var grid = BeatGrid(bpm, Float32(0.0))
    var pulse = grid.beat_pulse(sec, Float32(5.5))
    var beat_i = grid.beat_index(sec)

    var cv = FrameCanvas(width, height, 0xFF0B1120, 0xFF172554)
    var sc_font = max(1, height // 140)

    if preset == "signal_lab_explainer":
        cv.set_bg_gradient(0xFF0A0F1A, 0xFF111827)
        # Animated telemetry grid + 12 beat-reactive signal bars
        var n_bars = 12
        var margin_x = w * Float32(0.10)
        var bar_area_w = w - margin_x * Float32(2.0)
        var gap = bar_area_w * Float32(0.02)
        var bar_w = (bar_area_w - gap * Float32(n_bars - 1)) / Float32(n_bars)
        var base_y = h * Float32(0.76)
        var max_bh = h * Float32(0.42)
        for bi in range(n_bars):
            var phase = Float32(bi) * Float32(0.55) + sec * Float32(3.8)
            var amp = (sin(phase) * Float32(0.5) + Float32(0.5)) * (Float32(0.65) + pulse * Float32(0.35))
            var bh = max(Float32(6.0), max_bh * amp)
            var bx = margin_x + Float32(bi) * (bar_w + gap)
            var col = UInt32(0xFF38BDF8) if (bi % 3 != 0) else UInt32(0xFFF59E0B)
            cv.add_rounded_rect(bx, base_y - bh, bar_w, bh, Float32(4.0), col, Float32(0.92))
        # Sweeping timeline cursor
        var cur_x = margin_x + bar_area_w * clock.progress()
        cv.add_line(cur_x, h * Float32(0.24), cur_x, base_y + Float32(8.0), Float32(2.5), 0xFFF43F5E, Float32(0.95))
        cv.add_text(margin_x, h * Float32(0.10), "SIGNAL LAB - TELEMETRY", 0xFFF8FAFC, sc_font, Float32(1.0))
        cv.add_text(margin_x, h * Float32(0.84), "F:" + String(clock.index) + " BEAT:" + String(beat_i), 0xFF94A3B8, sc_font, Float32(0.9))
        return cv^

    if preset == "beat_kinetic_card":
        var ctrack = ColorTrack(0xFF1E1B4B)
        ctrack.at(Float32(0.0), dur * Float32(0.5), 0xFF1E1B4B, 0xFF0F2942, EASE_IN_OUT_CUBIC)
        ctrack.at(dur * Float32(0.5), dur, 0xFF0F2942, 0xFF2E1065, EASE_IN_OUT_CUBIC)
        cv.set_bg_gradient(0xFF090D16, ctrack.eval(sec))

        var xform = Transform2DTrack()
        xform.tx.at(Float32(0.0), dur * Float32(0.45), w * Float32(0.12), w * Float32(0.50), EASE_SPRING)
        xform.tx.at(dur * Float32(0.45), dur, w * Float32(0.50), w * Float32(0.32), EASE_OUT_BACK)
        xform.rot_deg.at(Float32(0.0), dur * Float32(0.45), Float32(-5.5), Float32(2.5), EASE_SPRING)
        xform.rot_deg.at(dur * Float32(0.45), dur, Float32(2.5), Float32(-1.5), EASE_OUT_BACK)
        var xf = xform.eval(sec)
        var beat_sign = Float32(1.0) if (beat_i % 2 == 0) else Float32(-1.0)
        var card_rot = xf.rot_deg + beat_sign * pulse * Float32(4.0)
        var card_scale = Float32(1.0) + pulse * Float32(0.08)
        var cx = xf.tx
        var cy = h * Float32(0.48)
        var card_w = w * Float32(0.44)
        var card_h = h * Float32(0.34)
        cv.add_circle(cx, cy, min(w, h) * (Float32(0.22) + pulse * Float32(0.10)), 0xFF38BDF8, Float32(0.25), Float32(3.0))
        cv.add_rounded_rect(
            cx - card_w * Float32(0.5),
            cy - card_h * Float32(0.5),
            card_w,
            card_h,
            Float32(14.0),
            0xFF2563EB,
            Float32(0.92),
            card_rot,
            card_scale,
        )
        cv.add_text(cx - card_w * Float32(0.38), cy - Float32(sc_font * 4), "FLINT MOTION", 0xFFFFFFFF, sc_font, Float32(1.0))
        cv.add_text(w * Float32(0.08), h * Float32(0.84), "FRAME " + String(clock.index) + "/" + String(clock.total_frames), 0xFFCBD5E1, sc_font, Float32(0.85))
        return cv^

    # Default: `flint_launch_reel` — 3-scene beat-synced launch promo
    var seq = VideoSequencer()
    seq.add_scene("intro", dur * Float32(0.35))
    seq.add_scene("cards", dur * Float32(0.35))
    seq.add_scene("outro", dur * Float32(0.30))
    var cur = seq.active_scene(sec)
    var sc_idx = cur[0]
    var sc_prog = cur[3]

    if sc_idx == 0:
        var r_trk = KeyframeTrack(Float32(8.0))
        r_trk.at(Float32(0.0), Float32(1.0), min(w, h) * Float32(0.08), min(w, h) * Float32(0.34), EASE_OUT_BACK)
        var rad = r_trk.eval(sc_prog) + pulse * Float32(10.0)
        cv.add_circle(w * Float32(0.5), h * Float32(0.46), rad, 0xFF38BDF8, Float32(0.35), Float32(3.0))
        cv.add_circle(w * Float32(0.5), h * Float32(0.46), rad * Float32(0.68), 0xFF818CF8, Float32(0.55), Float32(2.0))
        var pill_w = w * Float32(0.54)
        var pill_h = h * Float32(0.22)
        cv.add_rounded_rect((w - pill_w) * Float32(0.5), (h - pill_h) * Float32(0.46), pill_w, pill_h, pill_h * Float32(0.45), 0xFF1D4ED8, Float32(0.92))
        cv.add_text(w * Float32(0.30), h * Float32(0.43), "FLINT V5", 0xFFF8FAFC, sc_font + 1, Float32(1.0))
    elif sc_idx == 1:
        var slide_t = KeyframeTrack(Float32(0.0))
        slide_t.at(Float32(0.0), Float32(1.0), Float32(0.0), Float32(1.0), EASE_OUT_CUBIC)
        var k = slide_t.eval(sc_prog)
        var cw = w * Float32(0.26)
        var ch = h * Float32(0.44)
        var cols: Array[UInt32, 3] = [0xFF0EA5E9, 0xFF8B5CF6, 0xFF10B981]
        for ci in range(3):
            var target_x = w * (Float32(0.08) + Float32(ci) * Float32(0.30))
            var x = target_x + (Float32(1.0) - k) * w * Float32(0.35)
            var y = h * Float32(0.24) - pulse * Float32(6.0) * Float32(1 if ci == (beat_i % 3) else 0)
            cv.add_rounded_rect(x, y, cw, ch, Float32(10.0), cols[ci], Float32(0.90))
        cv.add_text(w * Float32(0.08), h * Float32(0.10), "PURE MOJO ENGINE", 0xFFF8FAFC, sc_font, Float32(1.0))
    else:
        cv.set_bg_gradient(0xFF0F172A, 0xFF312E81)
        var bw = w * Float32(0.76) * clock.progress()
        cv.add_rounded_rect(w * Float32(0.12), h * Float32(0.62), w * Float32(0.76), Float32(12.0), Float32(6.0), 0xFF334155, Float32(0.9))
        cv.add_rounded_rect(w * Float32(0.12), h * Float32(0.62), max(Float32(8.0), bw), Float32(12.0), Float32(6.0), 0xFF22C55E, Float32(1.0))
        cv.add_circle(w * Float32(0.5), h * Float32(0.36), min(w, h) * (Float32(0.14) + pulse * Float32(0.05)), 0xFFF59E0B, Float32(0.92))
        cv.add_text(w * Float32(0.22), h * Float32(0.14), "READY TO SHIP", 0xFFF8FAFC, sc_font, Float32(1.0))

    cv.add_text(w * Float32(0.08), h * Float32(0.86), "F:" + String(clock.index) + " B:" + String(beat_i), 0xFF94A3B8, sc_font, Float32(0.85))
    return cv^


# ---------------------------------------------------------------------------
# Pure-Mojo YUV4MPEG2 (`.y4m` BT.709 C420jpeg) Video Encoder
# ---------------------------------------------------------------------------


def _append_str(mut out: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        out.append(b[i])


def write_y4m_video(
    path: String,
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    fps: Int = 30,
) -> Bool:
    """Writes a standard lossless-container `YUV4MPEG2` (`.y4m` C420jpeg) video stream."""
    if len(frames) == 0 or width < 2 or height < 2 or fps <= 0:
        return False
    # Ensure even dimensions for 4:2:0 chroma subsampling
    var w = width & (~1)
    var h = height & (~1)
    if w <= 0 or h <= 0:
        return False
    var min_px = (h - 1) * width + w
    for fi in range(len(frames)):
        if len(frames[fi]) < min_px:
            return False
    var cw = w // 2
    var ch = h // 2
    var frame_bytes = w * h + 2 * cw * ch

    var out = List[UInt8](capacity=64 + len(frames) * (frame_bytes + 8))
    _append_str(
        out,
        "YUV4MPEG2 W" + String(w) + " H" + String(h) + " F" + String(max(1, fps)) + ":1 Ip A1:1 C420jpeg\n",
    )

    for fi in range(len(frames)):
        ref px = frames[fi]
        _append_str(out, "FRAME\n")
        # Luma Y plane (BT.709 full-range C420jpeg)
        for y in range(h):
            var row = y * width
            for x in range(w):
                var c = px[row + x]
                var r = Float32((c >> UInt32(16)) & UInt32(0xFF))
                var g = Float32((c >> UInt32(8)) & UInt32(0xFF))
                var b = Float32(c & UInt32(0xFF))
                var yv = Int(Float32(0.2126) * r + Float32(0.7152) * g + Float32(0.0722) * b + Float32(0.5))
                out.append(UInt8(max(0, min(255, yv))))
        # Chroma Cb plane (2x2 box average)
        for cy in range(ch):
            var y0 = cy * 2
            for cx in range(cw):
                var x0 = cx * 2
                var sr = Float32(0.0); var sg = Float32(0.0); var sb = Float32(0.0)
                for dy in range(2):
                    for dx in range(2):
                        var c = px[(y0 + dy) * width + (x0 + dx)]
                        sr += Float32((c >> UInt32(16)) & UInt32(0xFF))
                        sg += Float32((c >> UInt32(8)) & UInt32(0xFF))
                        sb += Float32(c & UInt32(0xFF))
                sr *= Float32(0.25); sg *= Float32(0.25); sb *= Float32(0.25)
                var cb = Int(Float32(128.0) - Float32(0.1146) * sr - Float32(0.3854) * sg + Float32(0.5000) * sb + Float32(0.5))
                out.append(UInt8(max(0, min(255, cb))))
        # Chroma Cr plane (2x2 box average)
        for cy in range(ch):
            var y0 = cy * 2
            for cx in range(cw):
                var x0 = cx * 2
                var sr = Float32(0.0); var sg = Float32(0.0); var sb = Float32(0.0)
                for dy in range(2):
                    for dx in range(2):
                        var c = px[(y0 + dy) * width + (x0 + dx)]
                        sr += Float32((c >> UInt32(16)) & UInt32(0xFF))
                        sg += Float32((c >> UInt32(8)) & UInt32(0xFF))
                        sb += Float32(c & UInt32(0xFF))
                sr *= Float32(0.25); sg *= Float32(0.25); sb *= Float32(0.25)
                var cr = Int(Float32(128.0) + Float32(0.5000) * sr - Float32(0.4542) * sg - Float32(0.0458) * sb + Float32(0.5))
                out.append(UInt8(max(0, min(255, cr))))

    var par = parent_directory(path)
    if par.byte_length() > 0 and par != ".":
        _ = make_dirs(par)
    return write_file_durable(path, out)


# ---------------------------------------------------------------------------
# Pure-Mojo Compressed ISO BMFF `.mp4` Video Writer (Delegated to `mp4_muxer`)
# ---------------------------------------------------------------------------


def write_mp4_video(
    path: String,
    frames: List[List[UInt32]],
    width: Int,
    height: Int,
    fps: Int = 30,
    quality: Int = 80,
) -> Tuple[Bool, Int]:
    """Encodes ARGB frames into a Pure-Mojo compressed ISO BMFF `.mp4` file. Returns `(ok, bytes_written)`."""
    if path.byte_length() == 0:
        return (False, 0)
    var mp4_bytes = encode_mp4_video_argb(frames, width, height, fps, quality)
    return write_mp4_bytes_durable(path, mp4_bytes)


def write_mp4_video(
    path: String,
    frames: List[FrameCanvas],
    width: Int,
    height: Int,
    fps: Int = 30,
    quality: Int = 80,
) -> Tuple[Bool, Int]:
    """Streams `FrameCanvas` rasterization + 4:2:0 JPEG encoding into an `.mp4` file. Returns `(ok, bytes_written)`."""
    if path.byte_length() == 0:
        return (False, 0)
    var mp4_bytes = encode_mp4_video(frames, width, height, fps, quality)
    return write_mp4_bytes_durable(path, mp4_bytes)


# ---------------------------------------------------------------------------
# Pure-Mojo Beat-Synced 16-bit PCM RIFF `.wav` Soundtrack Synthesizer
# ---------------------------------------------------------------------------


def _append_u16_le(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


def _append_u32_le(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


def write_beat_wav(
    path: String,
    duration_s: Float32,
    bpm: Float32 = Float32(120.0),
    sample_rate: Int = 22050,
) -> Bool:
    """Synthesizes a deterministic beat-synced 16-bit mono PCM `.wav` soundtrack matching `BeatGrid`."""
    var sr = max(8000, sample_rate)
    var n_samples = max(1, Int(max(Float32(0.1), duration_s) * Float32(sr)))
    var data_bytes = n_samples * 2
    var out = List[UInt8](capacity=44 + data_bytes)

    _append_str(out, "RIFF")
    _append_u32_le(out, 36 + data_bytes)
    _append_str(out, "WAVE")
    _append_str(out, "fmt ")
    _append_u32_le(out, 16)       # PCM chunk size
    _append_u16_le(out, 1)        # PCM format
    _append_u16_le(out, 1)        # Mono
    _append_u32_le(out, sr)       # Sample rate
    _append_u32_le(out, sr * 2)   # Byte rate
    _append_u16_le(out, 2)        # Block align
    _append_u16_le(out, 16)       # Bits per sample
    _append_str(out, "data")
    _append_u32_le(out, data_bytes)

    var grid = BeatGrid(bpm, Float32(0.0))
    var inv_sr = Float32(1.0) / Float32(sr)
    for si in range(n_samples):
        var t = Float32(si) * inv_sr
        var b = grid.beat_at(t)
        var bf = b - floor(b)
        var beat_sec = bf * (Float32(60.0) / max(Float32(1.0), bpm))
        # Kick drum pitch envelope (130 Hz -> 48 Hz) + harmonic bass pulse
        var kick_env = exp(Float32(-14.0) * beat_sec)
        var kick_freq = Float32(48.0) + Float32(82.0) * exp(Float32(-22.0) * beat_sec)
        var kick = sin(kick_freq * beat_sec * _TAU) * kick_env * Float32(0.55)
        var bass = sin(Float32(110.0) * t * _TAU) * exp(Float32(-4.5) * beat_sec) * Float32(0.22)
        var sample = max(Float32(-0.98), min(Float32(0.98), kick + bass))
        var pcm = Int(sample * Float32(32767.0))
        if pcm < 0:
            pcm += 65536
        _append_u16_le(out, pcm)

    var par = parent_directory(path)
    if par.byte_length() > 0 and par != ".":
        _ = make_dirs(par)
    return write_file_durable(path, out)


# ---------------------------------------------------------------------------
# Offline Scrubbable Studio Timeline Preview HTML
# ---------------------------------------------------------------------------


def _relative_video_href(html_path: String, media_path: String) -> String:
    if media_path.byte_length() == 0:
        return String("")
    var hdir = parent_directory(html_path)
    if hdir.byte_length() > 0 and hdir != ".":
        var pref = hdir if hdir.endswith("/") else (hdir + "/")
        if media_path.startswith(pref):
            return String(media_path[byte=pref.byte_length() : media_path.byte_length()])
    return media_path


def export_video_preview_html(
    preset: String,
    frames_svg: List[String],
    width: Int,
    height: Int,
    fps: Int,
    bpm: Float32,
    mp4_path: String = "",
) -> String:
    """Builds a single-file offline scrubbable studio video preview with keyboard scrub controls
    (`Space`, `ArrowLeft`/`ArrowRight`, `Home`/`End`), visual beat markers along the timeline
    scrubber, and an optional `<video>` MP4 source toggle (`#105`)."""
    var arr = String("[")
    for i in range(len(frames_svg)):
        if i > 0:
            arr += ","
        arr += script_safe_json(json_quote(frames_svg[i]))
    arr += "]"

    var safe_title = html_escape(preset)
    var safe_mp4 = html_escape(mp4_path)
    var has_mp4 = mp4_path.byte_length() > 0
    var max_f = max(0, len(frames_svg) - 1)
    var safe_fps = max(1, fps)
    var safe_bpm = bpm if (isfinite(bpm) and bpm > Float32(0.0)) else Float32(120.0)

    var html = String("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n")
    html += "<title>" + safe_title + " — Flint Video Studio Preview</title>\n"
    html += "<style>*{box-sizing:border-box;margin:0;padding:0}body{background:#0b1120;color:#e2e8f0;font-family:system-ui,sans-serif;display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100vh;gap:14px;padding:18px}"
    html += "#stage{position:relative;border:1px solid #334155;border-radius:10px;overflow:hidden;box-shadow:0 16px 40px rgba(0,0,0,.45);background:#090d16}"
    html += "#svg-stage,#preview-video{display:block;width:100%;height:100%}"
    html += "#bar{display:flex;flex-direction:column;gap:8px;width:min(92vw,720px);background:#1e293b;border:1px solid #334155;border-radius:8px;padding:10px 14px}"
    html += "#controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap}"
    html += "#timeline-wrap{position:relative;flex:1;min-width:180px;display:flex;flex-direction:column;gap:4px}"
    html += "#beat-markers{position:relative;height:14px;width:100%;background:#0f172a;border-radius:4px;overflow:hidden}"
    html += ".beat-marker{position:absolute;top:2px;bottom:2px;width:3px;border-radius:2px;background:#38bdf8;opacity:.75;cursor:pointer;transform:translateX(-50%)}"
    html += ".beat-marker.downbeat{background:#f59e0b;width:4px;opacity:.95}"
    html += ".beat-marker.active{background:#f43f5e;opacity:1}"
    html += "button{background:#2563eb;color:#fff;border:0;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:12px}button.secondary{background:#334155}input[type=range]{width:100%}"
    html += "span{font-family:monospace;font-size:12px;color:#cbd5e1}#hints{font-size:11px;color:#94a3b8;font-family:monospace}</style>\n"
    html += "</head>\n<body>\n"
    html += "<div id=\"stage\" style=\"width:" + String(width) + "px;height:" + String(height) + "px\">"
    html += "<div id=\"svg-stage\"></div>"
    if has_mp4:
        html += "<video id=\"preview-video\" src=\"" + safe_mp4 + "\" width=\"" + String(width) + "\" height=\"" + String(height) + "\" controls playsinline loop style=\"display:none\"></video>"
    html += "</div>\n"
    html += "<div id=\"bar\"><div id=\"controls\"><button id=\"play\" type=\"button\">Pause</button>"
    if has_mp4:
        html += "<button id=\"src-toggle\" class=\"secondary\" type=\"button\">Source: SVG</button>"
    html += "<div id=\"timeline-wrap\"><input id=\"scrub\" type=\"range\" min=\"0\" max=\"" + String(max_f) + "\" value=\"0\"><div id=\"beat-markers\" aria-label=\"Beat markers\"></div></div>"
    html += "<span id=\"hud\">0</span></div>"
    html += "<div id=\"hints\">Keys: Space Play/Pause | ArrowLeft/ArrowRight Step | Home/End Jump</div></div>\n"
    html += "<script>\nconst FRAMES=" + arr + ";const FPS=" + String(safe_fps) + ";const BPM=" + String(Float64(safe_bpm)) + ";const MP4_SRC=" + script_safe_json(json_quote(mp4_path)) + ";\n"
    html += "const st=document.getElementById('svg-stage'),vid=document.getElementById('preview-video'),sc=document.getElementById('scrub'),hd=document.getElementById('hud'),pb=document.getElementById('play'),bm=document.getElementById('beat-markers'),stBtn=document.getElementById('src-toggle');\n"
    html += "let idx=0,playing=true,useMp4=false;\n"
    html += "const beatFrames=[];\n"
    html += "if(FRAMES.length>0&&BPM>0){const dur=FRAMES.length/FPS;const step=60/BPM;for(let b=0;b*step<=dur+1e-4;b++){const bf=Math.min(FRAMES.length-1,Math.round(b*step*FPS));beatFrames.push({beat:b,frame:bf});}}\n"
    html += "function renderBeats(){if(!bm)return;bm.innerHTML='';const denom=Math.max(1,FRAMES.length-1);beatFrames.forEach((m)=>{const d=document.createElement('div');d.className='beat-marker'+(m.beat%4===0?' downbeat':'');d.style.left=(m.frame/denom*100).toFixed(2)+'%';d.dataset.beat=String(m.beat);d.dataset.frame=String(m.frame);d.title='Beat '+m.beat+' (F'+m.frame+')';d.onclick=()=>{setPlaying(false);show(m.frame);};bm.appendChild(d);});}\n"
    html += "function syncBeatActive(){if(!bm)return;const kids=bm.children;const curB=Math.floor((idx/FPS)*BPM/60);for(let i=0;i<kids.length;i++){kids[i].classList.toggle('active',Number(kids[i].dataset.beat)===curB);}}\n"
    html += "function setPlaying(p){playing=!!p;pb.textContent=playing?'Pause':'Play';if(useMp4&&vid){if(playing){vid.play().catch(()=>{});}else{vid.pause();}}}\n"
    html += "function show(i){idx=Math.max(0,Math.min(Math.max(0,FRAMES.length-1),i));if(!useMp4){st.innerHTML=FRAMES[idx]||'';}else if(vid){try{vid.currentTime=idx/FPS;}catch(_e){}}sc.value=idx;const s=idx/FPS;hd.textContent='F '+idx+'/'+Math.max(0,FRAMES.length-1)+' | '+s.toFixed(2)+'s | B'+Math.floor(s*BPM/60);syncBeatActive();}\n"
    html += "function setSourceMode(mp4){if(!vid||!MP4_SRC)return;useMp4=!!mp4;st.style.display=useMp4?'none':'block';vid.style.display=useMp4?'block':'none';if(stBtn)stBtn.textContent=useMp4?'Source: MP4':'Source: SVG';if(useMp4){try{vid.currentTime=idx/FPS;}catch(_e){}if(playing)vid.play().catch(()=>{});else vid.pause();}else{vid.pause();st.innerHTML=FRAMES[idx]||'';}}\n"
    html += "sc.oninput=()=>{setPlaying(false);show(+sc.value);};\n"
    html += "pb.onclick=()=>{setPlaying(!playing);};\n"
    html += "if(stBtn){stBtn.onclick=()=>{setSourceMode(!useMp4);};}\n"
    html += "if(vid){vid.addEventListener('timeupdate',()=>{if(useMp4){idx=Math.max(0,Math.min(Math.max(0,FRAMES.length-1),Math.round(vid.currentTime*FPS)));sc.value=idx;const s=idx/FPS;hd.textContent='F '+idx+'/'+Math.max(0,FRAMES.length-1)+' | '+s.toFixed(2)+'s | B'+Math.floor(s*BPM/60);syncBeatActive();}});}\n"
    html += "document.addEventListener('keydown',(e)=>{if(e.target&&(e.target.tagName==='INPUT'||e.target.tagName==='TEXTAREA')&&e.target.id!=='scrub')return;if(e.code==='Space'||e.key===' '){e.preventDefault();setPlaying(!playing);}else if(e.key==='ArrowLeft'){e.preventDefault();setPlaying(false);show(idx-1);}else if(e.key==='ArrowRight'){e.preventDefault();setPlaying(false);show(idx+1);}else if(e.key==='Home'){e.preventDefault();setPlaying(false);show(0);}else if(e.key==='End'){e.preventDefault();setPlaying(false);show(Math.max(0,FRAMES.length-1));}});\n"
    html += "renderBeats();show(0);setInterval(()=>{if(playing&&!useMp4&&FRAMES.length>1)show((idx+1)%FRAMES.length);},1000/FPS);\n"
    html += "</script>\n</body>\n</html>\n"
    return html


struct VideoRenderConfig(Copyable, Movable):
    var preset: String
    var width: Int
    var height: Int
    var fps: Int
    var total_frames: Int
    var bpm: Float32
    var mp4_out: String
    var mp4_quality: Int

    def __init__(
        out self,
        preset: String,
        width: Int,
        height: Int,
        fps: Int,
        total_frames: Int,
        bpm: Float32,
        mp4_out: String = "",
        mp4_quality: Int = 80,
    ):
        self.preset = preset
        self.width = width
        self.height = height
        self.fps = fps
        self.total_frames = total_frames
        self.bpm = bpm
        self.mp4_out = mp4_out
        self.mp4_quality = mp4_quality


struct VideoRenderResult(Copyable, Movable):
    var ok: Bool
    var preset: String
    var frames_rendered: Int
    var wrote_gif: Bool
    var wrote_y4m: Bool
    var wrote_wav: Bool
    var wrote_svg: Bool
    var wrote_preview_html: Bool
    var svg_bytes: Int
    var preview_html_bytes: Int
    var wrote_mp4: Bool
    var mp4_bytes: Int

    def __init__(
        out self,
        ok: Bool,
        preset: String,
        frames_rendered: Int,
        wrote_gif: Bool,
        wrote_y4m: Bool,
        wrote_wav: Bool,
        wrote_svg: Bool,
        wrote_preview_html: Bool,
        svg_bytes: Int,
        preview_html_bytes: Int,
        wrote_mp4: Bool = False,
        mp4_bytes: Int = 0,
    ):
        self.ok = ok
        self.preset = preset
        self.frames_rendered = frames_rendered
        self.wrote_gif = wrote_gif
        self.wrote_y4m = wrote_y4m
        self.wrote_wav = wrote_wav
        self.wrote_svg = wrote_svg
        self.wrote_preview_html = wrote_preview_html
        self.svg_bytes = svg_bytes
        self.preview_html_bytes = preview_html_bytes
        self.wrote_mp4 = wrote_mp4
        self.mp4_bytes = mp4_bytes


def render_programmatic_video(
    cfg: VideoRenderConfig,
    gif_out: String = "",
    y4m_out: String = "",
    wav_out: String = "",
    svg_out: String = "",
    svg_frame_idx: Int = 0,
    preview_html_out: String = "",
    mp4_out: String = "",
    mp4_quality: Int = -999999,
    use_avc1: Bool = True,
    mp4_with_audio: Bool = True,
    mp4_qp: Int = 26,
    mp4_num_slices: Int = 0,
) -> VideoRenderResult:
    """Renders all frames deterministically and writes any requested `.mp4`, `.gif`, `.y4m`, `.wav`, `.svg`, or `.html`.
    Defaults to `use_avc1=True`, streaming Pure-Mojo H.264/AVC (`avc1`) BT.709 A/V MP4 directly via
    `Mp4StreamWriter` inside the per-frame render loop (O(1) ARGB frame RAM), or pass `use_avc1=False`
    for legacy MJPEG `mp4v` compatibility."""
    var effective_mp4_q = cfg.mp4_quality if mp4_quality == -999999 else mp4_quality
    if (
        not is_valid_video_preset(cfg.preset)
        or cfg.width < 2
        or cfg.height < 2
        or cfg.fps <= 0
        or cfg.total_frames <= 0
        or not isfinite(cfg.bpm)
        or cfg.bpm <= Float32(0.0)
        or effective_mp4_q < 0
        or effective_mp4_q > 100
        or mp4_qp < 0
        or mp4_qp > 51
    ):
        return VideoRenderResult(
            False, cfg.preset, 0, False, False, False, False, False, 0, 0, False, 0
        )
    var w = cfg.width & (~1)
    var h = cfg.height & (~1)
    var fps = max(1, min(1000000, cfg.fps))
    var n_frames = max(1, cfg.total_frames)
    var effective_mp4_out = mp4_out if mp4_out.byte_length() > 0 else cfg.mp4_out
    var want_mp4 = effective_mp4_out.byte_length() > 0
    var need_raster = gif_out.byte_length() > 0 or y4m_out.byte_length() > 0
    var stream_avc1 = want_mp4 and use_avc1
    var stream_mp4 = want_mp4 and (not use_avc1) and (not need_raster)
    var need_all_svg = preview_html_out.byte_length() > 0
    var target_svg_i = max(0, min(n_frames - 1, svg_frame_idx))

    var raster_frames = List[List[UInt32]]()
    var mp4_ctx = Jpeg420EncoderContext(effective_mp4_q)
    var mp4_encoded = List[List[UInt8]](capacity=n_frames if stream_mp4 else 0)
    var mp4_stream_ok = True
    var svg_frames = List[String]()
    var single_svg = String("")

    var avc_audio_sr = 22050 if mp4_with_audio else 0
    var avc_total_audio = max(1024, Int(max(Float32(0.1), Float32(n_frames) / Float32(fps)) * Float32(22050))) if mp4_with_audio else 0
    var avc_audio_cursor = 0
    var avc_writer = Mp4StreamWriter(
        effective_mp4_out,
        w,
        h,
        fps=fps,
        keyframe_interval=min(30, max(1, fps)),
        audio_sample_rate=avc_audio_sr,
        chunk_frames=max(1, min(15, n_frames)),
        qp=mp4_qp,
        faststart=True,
        num_slices=mp4_num_slices,
    )
    var avc_open_ok = False
    if stream_avc1:
        avc_open_ok = avc_writer.open()
        if not avc_open_ok:
            mp4_stream_ok = False

    for fi in range(n_frames):
        var clk = FrameClock(fi, fps, n_frames)
        var cv = build_video_frame(cfg.preset, clk, w, h, cfg.bpm)
        if need_raster or stream_avc1 or stream_mp4:
            var px = rasterize_frame_argb(cv)
            if stream_avc1 and avc_open_ok:
                if mp4_with_audio:
                    var target_a = ((fi + 1) * avc_total_audio) // n_frames
                    if target_a > avc_audio_cursor:
                        var pcm_slice = synthesize_beat_pcm_slice_i16(
                            avc_audio_cursor, target_a - avc_audio_cursor, cfg.bpm, 22050
                        )
                        if not avc_writer.push_audio_pcm(pcm_slice):
                            mp4_stream_ok = False
                        avc_audio_cursor = target_a
                if not avc_writer.push_video_frame(px):
                    mp4_stream_ok = False
            elif stream_mp4:
                var sample = mp4_ctx.encode_frame(px, w, h, cv.width)
                if len(sample) > 0:
                    mp4_encoded.append(sample^)
                else:
                    mp4_stream_ok = False
            if need_raster:
                raster_frames.append(px^)
        if need_all_svg:
            var s = export_frame_svg(cv)
            if fi == target_svg_i:
                single_svg = s
            svg_frames.append(s^)
        elif fi == target_svg_i and svg_out.byte_length() > 0:
            single_svg = export_frame_svg(cv)

    var ok = True
    var wrote_gif = False
    var wrote_y4m = False
    var wrote_wav = False
    var wrote_svg = False
    var wrote_html = False
    var html_bytes = 0
    var wrote_mp4 = False
    var mp4_bytes = 0

    if gif_out.byte_length() > 0:
        var delay_cs = max(2, Int(Float32(100.0) / Float32(fps) + Float32(0.5)))
        wrote_gif = write_animated_gif(gif_out, raster_frames, w, h, delay_cs, 0)
        if not wrote_gif:
            ok = False
    if y4m_out.byte_length() > 0:
        wrote_y4m = write_y4m_video(y4m_out, raster_frames, w, h, fps)
        if not wrote_y4m:
            ok = False
    if want_mp4:
        if stream_avc1:
            if avc_open_ok and mp4_stream_ok:
                var fin = avc_writer.finish()
                wrote_mp4 = fin[0]
                mp4_bytes = fin[1]
            else:
                if avc_open_ok:
                    _ = avc_writer.finish()
                wrote_mp4 = False
                mp4_bytes = 0
            if not wrote_mp4:
                ok = False
        elif stream_mp4:
            if mp4_stream_ok and len(mp4_encoded) == n_frames:
                var mp4_buf = mux_mp4_mjpeg_frames(mp4_encoded, w, h, fps)
                var mp4_res = write_mp4_bytes_durable(effective_mp4_out, mp4_buf)
                wrote_mp4 = mp4_res[0]
                mp4_bytes = mp4_res[1]
            if not wrote_mp4:
                ok = False
        else:
            var mp4_res = write_mp4_video(effective_mp4_out, raster_frames, w, h, fps, effective_mp4_q)
            wrote_mp4 = mp4_res[0]
            mp4_bytes = mp4_res[1]
            if not wrote_mp4:
                ok = False
    if wav_out.byte_length() > 0:
        wrote_wav = write_beat_wav(wav_out, Float32(n_frames) / Float32(fps), cfg.bpm)
        if not wrote_wav:
            ok = False
    if svg_out.byte_length() > 0:
        wrote_svg = _write_text_file(svg_out, single_svg)
        if not wrote_svg:
            ok = False
    if preview_html_out.byte_length() > 0:
        var rel_mp4 = _relative_video_href(preview_html_out, effective_mp4_out) if wrote_mp4 else String("")
        var html = export_video_preview_html(cfg.preset, svg_frames, w, h, fps, cfg.bpm, mp4_path=rel_mp4)
        html_bytes = html.byte_length()
        wrote_html = _write_text_file(preview_html_out, html)
        if not wrote_html:
            ok = False

    return VideoRenderResult(
        ok,
        cfg.preset,
        n_frames,
        wrote_gif,
        wrote_y4m,
        wrote_wav,
        wrote_svg,
        wrote_html,
        single_svg.byte_length(),
        html_bytes,
        wrote_mp4,
        mp4_bytes,
    )


def synthesize_beat_pcm_slice_i16(
    start_sample: Int, count: Int, bpm: Float32 = 120.0, sample_rate: Int = 22050
) -> List[Int16]:
    """Synthesize a phase-continuous slice of beat-synced 16-bit mono PCM samples for streaming MP4 muxing."""
    var sr = max(8000, sample_rate)
    var n = max(0, count)
    var out = List[Int16](capacity=n)
    var beat_sec = Float32(60.0) / max(Float32(40.0), bpm)
    for k in range(n):
        var i = start_sample + k
        var t = Float32(i) / Float32(sr)
        var beat_phase = t - floor(t / beat_sec) * beat_sec
        var kick_env = exp(-beat_phase * Float32(18.0))
        var kick = sin(_TAU * (Float32(55.0) + Float32(95.0) * kick_env) * beat_phase) * kick_env * Float32(0.55)
        var pad = sin(_TAU * Float32(220.0) * t) * Float32(0.18)
        var s = max(Float32(-0.98), min(Float32(0.98), kick + pad))
        out.append(Int16(Int(s * Float32(32767.0))))
    return out^


def synthesize_beat_pcm_i16(
    duration_sec: Float32, bpm: Float32 = 120.0, sample_rate: Int = 22050
) -> List[Int16]:
    """Synthesize beat-synced 16-bit mono PCM samples for MP4 `soun` audio track muxing."""
    var sr = max(8000, sample_rate)
    var n_samples = max(1024, Int(max(Float32(0.1), duration_sec) * Float32(sr)))
    return synthesize_beat_pcm_slice_i16(0, n_samples, bpm, sr)


def write_mp4_avc1_av_video(
    path: String,
    cfg: VideoRenderConfig,
    include_audio: Bool = True,
    use_co64: Bool = False,
    qp: Int = 26,
    num_slices: Int = 0,
) -> Tuple[Bool, Int]:
    """Stream a `VideoRenderConfig` preset directly to Pure-Mojo H.264/AVC (`avc1`) BT.709 A/V `.mp4` via `Mp4StreamWriter`."""
    _ = use_co64
    var w = max(16, cfg.width & (~1))
    var h = max(16, cfg.height & (~1))
    var fps = max(1, cfg.fps)
    var n_frames = max(1, cfg.total_frames)
    var writer = Mp4StreamWriter(
        path,
        w,
        h,
        fps=fps,
        keyframe_interval=min(30, max(1, fps)),
        audio_sample_rate=22050 if include_audio else 0,
        chunk_frames=max(1, min(15, n_frames)),
        qp=qp,
        faststart=True,
        num_slices=num_slices,
    )
    if not writer.open():
        return (False, 0)
    var total_audio = max(1024, Int(max(Float32(0.1), Float32(n_frames) / Float32(fps)) * Float32(22050))) if include_audio else 0
    var audio_cursor = 0
    for fi in range(n_frames):
        var clk = FrameClock(fi, fps, n_frames)
        var cv = build_video_frame(cfg.preset, clk, w, h, cfg.bpm)
        var px = rasterize_frame_argb(cv)
        if include_audio:
            var target_a = ((fi + 1) * total_audio) // n_frames
            if target_a > audio_cursor:
                var pcm_slice = synthesize_beat_pcm_slice_i16(audio_cursor, target_a - audio_cursor, cfg.bpm, 22050)
                if not writer.push_audio_pcm(pcm_slice):
                    _ = writer.finish()
                    return (False, 0)
                audio_cursor = target_a
        if not writer.push_video_frame(px):
            _ = writer.finish()
            return (False, 0)
    return writer.finish()
