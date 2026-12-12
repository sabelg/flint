"""Player settings for Flint games (`flint.app.settings`).

`GameSettings` is a `Resource` holding what a settings menu edits: resolution, fullscreen, vsync,
render scale, quality preset, per-bus volumes, mouse sensitivity / invert, subtitles and language.
It persists as JSON in the game's own player folder (`player_save_directory_for(game_id)/
settings.json`), next to the key bindings (`bindings.json`, written from the live `InputMap`), so
rebinding and volume survive a restart.

- `GameSettings.load(game_id)` / `save()`: read / write the file; unknown or bad fields fall back to
  defaults, so an old or hand-edited file never stops the game from starting.
- `apply_audio(server)`: pushes the volumes to the mixer buses.
- `apply_window(window_res)`: matches fullscreen to the setting.
- `save_bindings(input_map)` / `load_bindings(input_map)`: persist `InputMap` rebinding.
"""
from std.math import isfinite, max, min
from flint.app.engine_app import Resource
from flint.app.window_plugin import WindowStateResource
from flint.assets.json import parse_json
from flint.assets.json_write import json_quote
from flint.audio.server import AudioServer, BUS_AMBIENCE, BUS_MASTER, BUS_MUSIC, BUS_SFX, BUS_UI, BUS_VOICE
from flint.core.cvars import (
    CVAR_FLAG_ARCHIVE,
    CVAR_FLAG_RENDERER,
    CVAR_FLAG_USER_SETTING,
    CVarRegistry,
)
from flint.ecs.world import comp_hash64
from flint.input.input_map import InputMap
from flint.platform.os import file_size, make_dirs, player_save_directory_for, read_bytes, write_file_durable

comptime SETTINGS_FORMAT: Int = 1
comptime QUALITY_LOW: Int = 0
comptime QUALITY_MEDIUM: Int = 1
comptime QUALITY_HIGH: Int = 2
comptime QUALITY_ULTRA: Int = 3


@fieldwise_init
struct QualityPresetParams(Copyable, ImplicitlyCopyable, Movable):
    """Concrete renderer scalability targets mapped from `QUALITY_LOW..QUALITY_ULTRA`."""
    var quality_level: Int
    var shadow_resolution: Int
    var render_scale: Float32
    var lod_bias: Float32
    var ssr_enabled: Bool
    var gi_bounces: Int
    var anisotropy: Int


def quality_preset_params(quality: Int) -> QualityPresetParams:
    if quality <= QUALITY_LOW:
        return QualityPresetParams(QUALITY_LOW, 512, Float32(0.75), Float32(1.5), False, 0, 2)
    if quality == QUALITY_MEDIUM:
        return QualityPresetParams(QUALITY_MEDIUM, 1024, Float32(0.85), Float32(0.75), False, 1, 4)
    if quality == QUALITY_HIGH:
        return QualityPresetParams(QUALITY_HIGH, 2048, Float32(1.0), Float32(0.0), True, 1, 8)
    return QualityPresetParams(QUALITY_ULTRA, 4096, Float32(1.0), Float32(-0.5), True, 2, 16)


def _clamp01(v: Float64, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return Float32(max(0.0, min(1.0, v)))


def _bytes(text: String) -> List[UInt8]:
    var out = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        out.append(b)
    return out^


struct GameSettings(Resource, Copyable, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.GameSettings")
    var game_id: String
    var width: Int
    var height: Int
    var fullscreen: Bool
    var vsync: Bool
    var render_scale: Float32
    """Internal render resolution as a fraction of the window (0.5..1.0)."""
    var quality: Int
    var master_volume: Float32
    var music_volume: Float32
    var sfx_volume: Float32
    var voice_volume: Float32
    var ambience_volume: Float32
    var ui_volume: Float32
    var mouse_sensitivity: Float32
    var invert_y: Bool
    var subtitles: Bool
    var caption_size: Int
    var language: String

    def __init__(out self, game_id: String = ""):
        self.game_id = game_id
        self.width = 1280
        self.height = 720
        self.fullscreen = False
        self.vsync = True
        self.render_scale = Float32(1.0)
        self.quality = QUALITY_HIGH
        self.master_volume = Float32(1.0)
        self.music_volume = Float32(0.8)
        self.sfx_volume = Float32(1.0)
        self.voice_volume = Float32(1.0)
        self.ambience_volume = Float32(0.8)
        self.ui_volume = Float32(0.9)
        self.mouse_sensitivity = Float32(1.0)
        self.invert_y = False
        self.subtitles = True
        self.caption_size = 22
        self.language = String("en")

    def folder(self) -> String:
        return player_save_directory_for(self.game_id)

    def path(self) -> String:
        return self.folder() + "/settings.json"

    def bindings_path(self) -> String:
        return self.folder() + "/bindings.json"

    def to_json(self) -> String:
        return (
            '{"format":' + String(SETTINGS_FORMAT)
            + ',"width":' + String(self.width)
            + ',"height":' + String(self.height)
            + ',"fullscreen":' + ("true" if self.fullscreen else "false")
            + ',"vsync":' + ("true" if self.vsync else "false")
            + ',"render_scale":' + String(self.render_scale)
            + ',"quality":' + String(self.quality)
            + ',"master_volume":' + String(self.master_volume)
            + ',"music_volume":' + String(self.music_volume)
            + ',"sfx_volume":' + String(self.sfx_volume)
            + ',"voice_volume":' + String(self.voice_volume)
            + ',"ambience_volume":' + String(self.ambience_volume)
            + ',"ui_volume":' + String(self.ui_volume)
            + ',"mouse_sensitivity":' + String(self.mouse_sensitivity)
            + ',"invert_y":' + ("true" if self.invert_y else "false")
            + ',"subtitles":' + ("true" if self.subtitles else "false")
            + ',"caption_size":' + String(self.caption_size)
            + ',"language":' + json_quote(self.language)
            + "}"
        )

    def apply_json(mut self, text: String) -> Bool:
        """Overlays the fields present and valid in `text`; everything else keeps its current value."""
        var doc = parse_json(_bytes(text))
        if not doc.valid or doc.root < 0:
            return False
        var r = doc.root
        var w = doc.integer(doc.object_get(r, "width"), self.width)
        var h = doc.integer(doc.object_get(r, "height"), self.height)
        if w >= 320 and w <= 16384 and h >= 200 and h <= 16384:
            self.width = w
            self.height = h
        self.fullscreen = doc.boolean(doc.object_get(r, "fullscreen"), self.fullscreen)
        self.vsync = doc.boolean(doc.object_get(r, "vsync"), self.vsync)
        var rs = doc.number(doc.object_get(r, "render_scale"), Float64(self.render_scale))
        if isfinite(rs):
            self.render_scale = Float32(max(0.5, min(1.0, rs)))
        var q = doc.integer(doc.object_get(r, "quality"), self.quality)
        if q >= QUALITY_LOW and q <= QUALITY_ULTRA:
            self.quality = q
        self.master_volume = _clamp01(doc.number(doc.object_get(r, "master_volume"), Float64(self.master_volume)), self.master_volume)
        self.music_volume = _clamp01(doc.number(doc.object_get(r, "music_volume"), Float64(self.music_volume)), self.music_volume)
        self.sfx_volume = _clamp01(doc.number(doc.object_get(r, "sfx_volume"), Float64(self.sfx_volume)), self.sfx_volume)
        self.voice_volume = _clamp01(doc.number(doc.object_get(r, "voice_volume"), Float64(self.voice_volume)), self.voice_volume)
        self.ambience_volume = _clamp01(doc.number(doc.object_get(r, "ambience_volume"), Float64(self.ambience_volume)), self.ambience_volume)
        self.ui_volume = _clamp01(doc.number(doc.object_get(r, "ui_volume"), Float64(self.ui_volume)), self.ui_volume)
        var ms = doc.number(doc.object_get(r, "mouse_sensitivity"), Float64(self.mouse_sensitivity))
        if isfinite(ms):
            self.mouse_sensitivity = Float32(max(0.05, min(10.0, ms)))
        self.invert_y = doc.boolean(doc.object_get(r, "invert_y"), self.invert_y)
        self.subtitles = doc.boolean(doc.object_get(r, "subtitles"), self.subtitles)
        self.caption_size = max(12, min(64, doc.integer(doc.object_get(r, "caption_size"), self.caption_size)))
        var lang = doc.text(doc.object_get(r, "language"), self.language)
        if lang.byte_length() > 0 and lang.byte_length() <= 16:
            self.language = lang
        return True

    @staticmethod
    def load(game_id: String) -> GameSettings:
        """Defaults overlaid with the saved file (if any)."""
        var s = GameSettings(game_id)
        var p = s.path()
        if file_size(p) > 0:
            var raw = read_bytes(p)
            _ = s.apply_json(String(unsafe_from_utf8=raw))
        return s^

    def save(self) -> Bool:
        if not make_dirs(self.folder()):
            return False
        var data = _bytes(self.to_json())
        return write_file_durable(self.path(), data)

    def bus_gain(self, bus_id: Int) -> Float32:
        if bus_id == BUS_MASTER:
            return self.master_volume
        if bus_id == BUS_MUSIC:
            return self.music_volume
        if bus_id == BUS_SFX:
            return self.sfx_volume
        if bus_id == BUS_VOICE:
            return self.voice_volume
        if bus_id == BUS_AMBIENCE:
            return self.ambience_volume
        if bus_id == BUS_UI:
            return self.ui_volume
        return Float32(1.0)

    def apply_audio(self, server: AudioServer) -> Int:
        """Sets every mixer bus gain from the volumes; returns how many buses accepted it."""
        var n = 0
        for bus in [BUS_MASTER, BUS_SFX, BUS_MUSIC, BUS_VOICE, BUS_AMBIENCE, BUS_UI]:
            if server.set_bus_gain(bus, self.bus_gain(bus)):
                n += 1
        return n

    def apply_window(self, mut win_res: WindowStateResource):
        """Applies `width`, `height`, and `fullscreen` from settings onto `WindowStateResource`."""
        var _unused_vsync = self.vsync
        _ = self.apply_window(win_res, _unused_vsync)

    def apply_window(self, mut win_res: WindowStateResource, mut vsync_out: Bool) -> Bool:
        """Applies `width`, `height`, `fullscreen`, and `vsync` onto `WindowStateResource` and `vsync_out`.
        Returns True when `vsync_out` changed so the caller can update swapchain present mode."""
        if self.width >= 320 and self.height >= 200:
            if win_res.width != self.width or win_res.height != self.height:
                win_res.width = self.width
                win_res.height = self.height
                win_res.resized = True
        if len(win_res.windows) > 0:
            if win_res.windows[0].fullscreen != self.fullscreen:
                win_res.windows[0].toggle_fullscreen()
            if not self.fullscreen and self.width >= 320 and self.height >= 200:
                win_res.windows[0].width = self.width
                win_res.windows[0].height = self.height
        if len(win_res.macos_windows) > 0 and self.width >= 320 and self.height >= 200:
            win_res.macos_windows[0].width = self.width
            win_res.macos_windows[0].height = self.height
        if len(win_res.win32_windows) > 0 and self.width >= 320 and self.height >= 200:
            win_res.win32_windows[0].width = self.width
            win_res.win32_windows[0].height = self.height
        var vsync_changed = vsync_out != self.vsync
        vsync_out = self.vsync
        return vsync_changed

    def quality_params(self) -> QualityPresetParams:
        return quality_preset_params(self.quality)

    def sync_quality_preset_cvars(self, mut cvars: CVarRegistry):
        """Projects `QUALITY_*` scalability tier parameters into live renderer CVars (`r.*`)."""
        var qp = self.quality_params()
        var h_sh = cvars.register_int("r.shadow_resolution", qp.shadow_resolution, 256, 8192, CVAR_FLAG_RENDERER, "shadow cascade resolution")
        var h_lb = cvars.register_float("r.lod_bias", qp.lod_bias, Float32(-2.0), Float32(4.0), CVAR_FLAG_RENDERER, "mesh LOD distance bias")
        var h_ssr = cvars.register_bool("r.ssr", qp.ssr_enabled, CVAR_FLAG_RENDERER, "screen-space reflections")
        var h_gi = cvars.register_int("r.gi_bounces", qp.gi_bounces, 0, 4, CVAR_FLAG_RENDERER, "diffuse GI bounce count")
        var h_an = cvars.register_int("r.anisotropy", qp.anisotropy, 1, 16, CVAR_FLAG_RENDERER, "max texture anisotropy")
        _ = cvars.set_int(h_sh, qp.shadow_resolution)
        _ = cvars.set_float(h_lb, qp.lod_bias)
        _ = cvars.set_bool(h_ssr, qp.ssr_enabled)
        _ = cvars.set_int(h_gi, qp.gi_bounces)
        _ = cvars.set_int(h_an, qp.anisotropy)

    def register_and_sync_cvars(self, mut cvars: CVarRegistry):
        """Registers and pushes all `GameSettings` fields (`width`, `height`, `vsync`, `QUALITY_*`,
        audio, input, UI) into the unified `CVarRegistry`."""
        var user_arch = CVAR_FLAG_USER_SETTING | CVAR_FLAG_ARCHIVE
        var vid_flags = user_arch | CVAR_FLAG_RENDERER
        var h_w = cvars.register_int("video.width", self.width, 320, 16384, vid_flags, "window width in pixels")
        var h_h = cvars.register_int("video.height", self.height, 200, 16384, vid_flags, "window height in pixels")
        var h_fs = cvars.register_bool("video.fullscreen", self.fullscreen, vid_flags, "fullscreen window mode")
        var h_vs = cvars.register_bool("video.vsync", self.vsync, vid_flags, "vertical sync (FIFO vs mailbox)")
        var h_rs = cvars.register_float("video.render_scale", self.render_scale, Float32(0.5), Float32(1.0), vid_flags, "internal render scale")
        var h_q = cvars.register_int("video.quality", self.quality, QUALITY_LOW, QUALITY_ULTRA, vid_flags, "quality preset (0=low..3=ultra)")
        _ = cvars.set_int(h_w, self.width)
        _ = cvars.set_int(h_h, self.height)
        _ = cvars.set_bool(h_fs, self.fullscreen)
        _ = cvars.set_bool(h_vs, self.vsync)
        _ = cvars.set_float(h_rs, self.render_scale)
        _ = cvars.set_int(h_q, self.quality)

        # Project QUALITY_* scalability tier parameters into live renderer CVars
        self.sync_quality_preset_cvars(cvars)

        # Audio / Input / UI user settings
        var h_am = cvars.register_float("audio.master", self.master_volume, Float32(0.0), Float32(1.0), user_arch, "master bus volume")
        var h_amu = cvars.register_float("audio.music", self.music_volume, Float32(0.0), Float32(1.0), user_arch, "music bus volume")
        var h_as = cvars.register_float("audio.sfx", self.sfx_volume, Float32(0.0), Float32(1.0), user_arch, "sfx bus volume")
        var h_av = cvars.register_float("audio.voice", self.voice_volume, Float32(0.0), Float32(1.0), user_arch, "voice bus volume")
        var h_aa = cvars.register_float("audio.ambience", self.ambience_volume, Float32(0.0), Float32(1.0), user_arch, "ambience bus volume")
        var h_au = cvars.register_float("audio.ui", self.ui_volume, Float32(0.0), Float32(1.0), user_arch, "ui bus volume")
        var h_ms = cvars.register_float("input.mouse_sensitivity", self.mouse_sensitivity, Float32(0.05), Float32(10.0), user_arch, "mouse look sensitivity")
        var h_iy = cvars.register_bool("input.invert_y", self.invert_y, user_arch, "invert vertical look axis")
        var h_sub = cvars.register_bool("ui.subtitles", self.subtitles, user_arch, "show subtitles")
        var h_cap = cvars.register_int("ui.caption_size", self.caption_size, 12, 64, user_arch, "subtitle font size")
        var h_lng = cvars.register_string("ui.language", self.language, user_arch, "UI language code")
        _ = cvars.set_float(h_am, self.master_volume)
        _ = cvars.set_float(h_amu, self.music_volume)
        _ = cvars.set_float(h_as, self.sfx_volume)
        _ = cvars.set_float(h_av, self.voice_volume)
        _ = cvars.set_float(h_aa, self.ambience_volume)
        _ = cvars.set_float(h_au, self.ui_volume)
        _ = cvars.set_float(h_ms, self.mouse_sensitivity)
        _ = cvars.set_bool(h_iy, self.invert_y)
        _ = cvars.set_bool(h_sub, self.subtitles)
        _ = cvars.set_int(h_cap, self.caption_size)
        _ = cvars.set_string(h_lng, self.language)

    def pull_from_cvars(mut self, cvars: CVarRegistry) -> Bool:
        """Pulls any modified `video.*`/`audio.*`/`input.*`/`ui.*` CVar values back into `GameSettings`."""
        var changed = False
        var hw = cvars.find_handle("video.width")
        if hw.valid():
            var v = cvars.get_int(hw)
            if v >= 320 and v <= 16384 and v != self.width:
                self.width = v
                changed = True
        var hh = cvars.find_handle("video.height")
        if hh.valid():
            var v = cvars.get_int(hh)
            if v >= 200 and v <= 16384 and v != self.height:
                self.height = v
                changed = True
        var hfs = cvars.find_handle("video.fullscreen")
        if hfs.valid():
            var v = cvars.get_bool(hfs)
            if v != self.fullscreen:
                self.fullscreen = v
                changed = True
        var hvs = cvars.find_handle("video.vsync")
        if hvs.valid():
            var v = cvars.get_bool(hvs)
            if v != self.vsync:
                self.vsync = v
                changed = True
        var hrs = cvars.find_handle("video.render_scale")
        if hrs.valid():
            var v = cvars.get_float(hrs)
            if isfinite(v) and v >= Float32(0.5) and v <= Float32(1.0) and v != self.render_scale:
                self.render_scale = v
                changed = True
        var hq = cvars.find_handle("video.quality")
        if hq.valid():
            var v = cvars.get_int(hq)
            if v >= QUALITY_LOW and v <= QUALITY_ULTRA and v != self.quality:
                self.quality = v
                changed = True
        var ham = cvars.find_handle("audio.master")
        if ham.valid():
            var v = _clamp01(Float64(cvars.get_float(ham)), self.master_volume)
            if v != self.master_volume:
                self.master_volume = v
                changed = True
        var hamu = cvars.find_handle("audio.music")
        if hamu.valid():
            var v = _clamp01(Float64(cvars.get_float(hamu)), self.music_volume)
            if v != self.music_volume:
                self.music_volume = v
                changed = True
        var has = cvars.find_handle("audio.sfx")
        if has.valid():
            var v = _clamp01(Float64(cvars.get_float(has)), self.sfx_volume)
            if v != self.sfx_volume:
                self.sfx_volume = v
                changed = True
        var hav = cvars.find_handle("audio.voice")
        if hav.valid():
            var v = _clamp01(Float64(cvars.get_float(hav)), self.voice_volume)
            if v != self.voice_volume:
                self.voice_volume = v
                changed = True
        var haa = cvars.find_handle("audio.ambience")
        if haa.valid():
            var v = _clamp01(Float64(cvars.get_float(haa)), self.ambience_volume)
            if v != self.ambience_volume:
                self.ambience_volume = v
                changed = True
        var hau = cvars.find_handle("audio.ui")
        if hau.valid():
            var v = _clamp01(Float64(cvars.get_float(hau)), self.ui_volume)
            if v != self.ui_volume:
                self.ui_volume = v
                changed = True
        var hms = cvars.find_handle("input.mouse_sensitivity")
        if hms.valid():
            var raw_ms = cvars.get_float(hms)
            if isfinite(raw_ms):
                var v = Float32(max(0.05, min(10.0, Float64(raw_ms))))
                if v != self.mouse_sensitivity:
                    self.mouse_sensitivity = v
                    changed = True
        var hiy = cvars.find_handle("input.invert_y")
        if hiy.valid():
            var v = cvars.get_bool(hiy)
            if v != self.invert_y:
                self.invert_y = v
                changed = True
        var hsub = cvars.find_handle("ui.subtitles")
        if hsub.valid():
            var v = cvars.get_bool(hsub)
            if v != self.subtitles:
                self.subtitles = v
                changed = True
        var hcap = cvars.find_handle("ui.caption_size")
        if hcap.valid():
            var v = max(12, min(64, cvars.get_int(hcap)))
            if v != self.caption_size:
                self.caption_size = v
                changed = True
        var hlng = cvars.find_handle("ui.language")
        if hlng.valid():
            var v = cvars.get_string(hlng)
            if v.byte_length() > 0 and v.byte_length() <= 16 and v != self.language:
                self.language = v
                changed = True
        return changed

    def save_bindings(self, input_map: InputMap) -> Bool:
        if not make_dirs(self.folder()):
            return False
        var data = _bytes(input_map.save_json())
        return write_file_durable(self.bindings_path(), data)

    def load_bindings(self, mut input_map: InputMap) -> Bool:
        var p = self.bindings_path()
        if file_size(p) <= 0:
            return False
        var raw = read_bytes(p)
        return input_map.load_json(String(unsafe_from_utf8=raw))
