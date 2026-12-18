"""Game-agnostic Flint DevTools overlays for telemetry, memory, GPU inspector, and CVars."""
from std.math import isfinite
from flint.app.engine_app import Resource
from flint.assets.meshlet import MESHLET_MAX_TRIS, MESHLET_MAX_VERTS
from flint.core.console import (
    CONSOLE_LOG_LINE_H,
    CONSOLE_LOG_TOP_Y,
    CONSOLE_PANEL_HEIGHT,
    DevConsole,
    KEY_BACKSPACE,
    KEY_DELETE,
    KEY_END,
    KEY_ESCAPE,
    KEY_HOME,
    KEY_PAGE_DOWN,
    KEY_PAGE_UP,
    KEY_TAB,
    console_visible_log_window,
    register_builtin_console_commands,
    utf8_scalar_count_prefix,
)
from flint.core.cvars import (
    CVAR_TYPE_BOOL,
    CVarHandle,
    CVarRegistry,
)
from flint.ui.tweaks import TweakPanel
from flint.ecs.world import comp_hash64
from flint.core.memory import (
    MEM_GPU_MESHES,
    MEM_GPU_SHADERS,
    MEM_GPU_TARGETS,
    MEM_GPU_TEXTURES,
    MEM_TAGS,
    W_CPU_LIVE,
    W_CPU_PEAK,
    W_VRAM_LIVE,
    mem_live,
    mem_tag_key,
    mem_total,
)
from flint.platform.input import InputState
from flint.platform.os import file_size, process_rss_bytes
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.aaa_vsm import VSM_PHYS_TILE_COUNT, VSM_VIRTUAL_RES
from flint.render.font import SdfFont, bitmap_glyph
from flint.render.simd_canvas import SimdCanvas
from flint.ui.draw_list import UiDrawList

comptime KEY_GRAVE: Int = 96
comptime KEY_MINUS: Int = 45
comptime KEY_EQUAL: Int = 61
comptime KEY_C: Int = 67
comptime KEY_V: Int = 86
comptime KEY_ENTER: Int = 257
comptime KEY_RIGHT: Int = 262
comptime KEY_LEFT: Int = 263
comptime KEY_DOWN: Int = 264
comptime KEY_UP: Int = 265
comptime KEY_F2: Int = 291
comptime KEY_F3: Int = 292
comptime KEY_F4: Int = 293
comptime KEY_F5: Int = 294
comptime KEY_LEFT_SHIFT: Int = 340
comptime KEY_LEFT_CTRL: Int = 341
comptime KEY_LEFT_SUPER: Int = 343
comptime KEY_RIGHT_SHIFT: Int = 344
comptime KEY_RIGHT_CTRL: Int = 345
comptime KEY_RIGHT_SUPER: Int = 347


def console_caret_x(origin_x: Int, cursor: Int, line_len: Int, scale: Int = 2) -> Int:
    """Computes pixel X position of the `DevConsole` caret for `"> " + line` given column index and length (#026)."""
    var cur = max(0, min(max(0, line_len), cursor))
    return origin_x + (2 + cur) * (6 * max(1, scale))


def console_caret_x(origin_x: Int, line: String, cursor_byte: Int, scale: Int = 2) -> Int:
    """Computes pixel X position of the `DevConsole` caret using UTF-8 scalar column count
    (not raw UTF-8 byte offset) so multi-byte text carets align accurately (#026/#099)."""
    var col = utf8_scalar_count_prefix(line, cursor_byte)
    return origin_x + (2 + col) * (6 * max(1, scale))


def console_caret_x_font(
    origin_x: Int,
    line: String,
    cursor_byte: Int,
    font: SdfFont,
    size_px: Float32,
) -> Int:
    """Computes proportional pixel X position of the `DevConsole` caret for `"> " + line` using
    `font.measure(...)` over the UTF-8 codepoint-aligned prefix, falling back to fixed-width
    bitmap metrics when `font` is invalid or `size_px <= 0` (#026)."""
    if not font.valid or not isfinite(size_px) or size_px <= Float32(0.0):
        var fb_scale = max(1, Int((size_px + Float32(5.0)) / Float32(10.0))) if (isfinite(size_px) and size_px > Float32(0.0)) else 2
        return console_caret_x(origin_x, line, cursor_byte, fb_scale)
    var n = line.byte_length()
    var cur = max(0, min(n, cursor_byte))
    var b = line.as_bytes()
    while cur > 0 and cur < n and (Int(b[cur]) & 0xC0) == 0x80:
        cur -= 1
    var prefix = String("> ")
    if cur > 0:
        prefix += String(line[byte=0:cur])
    var measured = font.measure(prefix, size_px)
    return origin_x + Int(measured + Float32(0.5))


@always_inline
def _ov_argb(rgb: UInt32, alpha: Int = 255) -> UInt32:
    var a = UInt32(max(0, min(255, alpha)))
    return (a << 24) | (rgb & UInt32(0x00FFFFFF))


def _ov_clip_utf8_cols(text: String, max_cols: Int) -> String:
    """Clips `text` to at most `max_cols` UTF-8 Unicode scalars without slicing mid-codepoint."""
    if max_cols <= 0 or text.byte_length() == 0:
        return String()
    var b = text.as_bytes()
    var n = len(b)
    var cols = 0
    var cut = 0
    while cut < n:
        if (Int(b[cut]) & 0xC0) != 0x80:
            if cols >= max_cols:
                break
            cols += 1
        cut += 1
    return String(text[byte=0:cut]) if cut < n else text


def _ov_draw_ui_text(
    mut ui: UiDrawList,
    x: Int,
    y: Int,
    text: String,
    rgb: UInt32,
    scale: Int,
    font_slot: Int,
    font: SdfFont,
):
    if scale <= 0 or text.byte_length() == 0:
        return
    var rgba = _ov_argb(rgb, 255)
    if font_slot >= 0 and font.valid:
        var fs = Float32(10 * scale)
        ui.add_text(font_slot, font, text, Float32(x), Float32(y) + fs * Float32(0.85), fs, rgba)
        return
    var pen_x = x
    var bytes = text.as_bytes()
    var i = 0
    while i < len(bytes):
        var b = Int(bytes[i])
        if (b & 0xC0) == 0x80:
            i += 1
            continue
        var code = b if b < 128 else 63  # '?' fallback for non-ASCII in 5x7 ASCII bitmap font
        if code == 32:
            pen_x += 6 * scale
            i += 1
            continue
        var glyph = bitmap_glyph(code)
        for row in range(7):
            var row_bits = Int((glyph >> UInt64(row * 5)) & 0x1F)
            var col = 0
            while col < 5:
                if ((row_bits >> col) & 1) == 0:
                    col += 1
                    continue
                var run_start = col
                col += 1
                while col < 5 and ((row_bits >> col) & 1) != 0:
                    col += 1
                ui.add_rect(
                    Float32(pen_x + run_start * scale),
                    Float32(y + row * scale),
                    Float32((col - run_start) * scale),
                    Float32(scale),
                    rgba,
                )
        pen_x += 6 * scale
        i += 1


def map_console_key_with_shift(key_code: Int, shift: Bool) -> Int:
    """Maps US-ANSI shifted physical keycodes (`-` -> `_`, `;` -> `:`, `'` -> `\"`, `=` -> `+`, etc.)
    for `DevConsole` input while passing letters (`65..90`) through for `DevConsole.key(..., shift=shift)`."""
    if not shift:
        return key_code
    if key_code == 45:  # '-' -> '_'
        return 95
    if key_code == 59:  # ';' -> ':'
        return 58
    if key_code == 39:  # "'" -> '"'
        return 34
    if key_code == 61:  # '=' -> '+'
        return 43
    if key_code == 44:  # ',' -> '<'
        return 60
    if key_code == 46:  # '.' -> '>'
        return 62
    if key_code == 47:  # '/' -> '?'
        return 63
    if key_code == 91:  # '[' -> '{'
        return 123
    if key_code == 92:  # '\\' -> '|'
        return 124
    if key_code == 93:  # ']' -> '}'
        return 125
    if key_code == 48:  # '0' -> ')'
        return 41
    if key_code == 49:  # '1' -> '!'
        return 33
    if key_code == 50:  # '2' -> '@'
        return 64
    if key_code == 51:  # '3' -> '#'
        return 35
    if key_code == 52:  # '4' -> '$'
        return 36
    if key_code == 53:  # '5' -> '%'
        return 37
    if key_code == 54:  # '6' -> '^'
        return 94
    if key_code == 55:  # '7' -> '&'
        return 38
    if key_code == 56:  # '8' -> '*'
        return 42
    if key_code == 57:  # '9' -> '('
        return 40
    return key_code


struct GpuInspectorStats(Copyable, Movable):
    var attached: Bool
    var device_name: String
    var render_w: Int
    var render_h: Int
    var output_w: Int
    var output_h: Int
    var frame_index: Int
    var total_vertices: Int
    var total_triangles: Int
    var total_meshlets: Int
    var culled_meshlet_draws: Int
    var submitted_instances: Int
    var vsm_enabled: Bool
    var vsm_cached_hits: Int
    var vsm_rendered_pages: Int
    var vsm_mapped_pages: Int
    var has_ray_query: Bool
    var has_bda: Bool
    var has_side_queue: Bool
    var blas_count: Int
    var tlas_active: Bool
    var rg_passes: Int
    var rg_aliased_kib: Int
    var rg_unaliased_kib: Int
    var rg_total_gpu_us: Int
    var surfcache_kib: Int
    var streamed_kib: Int
    var staging_kib: Int
    var geom_kib: Int
    var pso_cache_active: Bool
    var pipeline_count: Int
    var pso_cache_file_bytes: Int
    var validation_errors: Int
    var vk_error: String

    def __init__(out self):
        self.attached = False
        self.device_name = String()
        self.render_w = 0
        self.render_h = 0
        self.output_w = 0
        self.output_h = 0
        self.frame_index = 0
        self.total_vertices = 0
        self.total_triangles = 0
        self.total_meshlets = 0
        self.culled_meshlet_draws = 0
        self.submitted_instances = 0
        self.vsm_enabled = False
        self.vsm_cached_hits = 0
        self.vsm_rendered_pages = 0
        self.vsm_mapped_pages = 0
        self.has_ray_query = False
        self.has_bda = False
        self.has_side_queue = False
        self.blas_count = 0
        self.tlas_active = False
        self.rg_passes = 0
        self.rg_aliased_kib = 0
        self.rg_unaliased_kib = 0
        self.rg_total_gpu_us = 0
        self.surfcache_kib = 0
        self.streamed_kib = 0
        self.staging_kib = 0
        self.geom_kib = 0
        self.pso_cache_active = False
        self.pipeline_count = 0
        self.pso_cache_file_bytes = -1
        self.validation_errors = 0
        self.vk_error = String()


@fieldwise_init
struct MemoryPanelSample(Copyable, Movable):
    var live_kib: Int
    var peak_kib: Int
    var vram_kib: Int
    var rss_mib: Int
    var tag_bytes: Array[Int, MEM_TAGS]

    @staticmethod
    def capture() -> Self:
        var tags = Array[Int, MEM_TAGS](fill=0)
        for tag in range(MEM_TAGS):
            tags[tag] = mem_live(tag)
        return Self(mem_total(W_CPU_LIVE) // 1024, mem_total(W_CPU_PEAK) // 1024,
                    mem_total(W_VRAM_LIVE) // 1024, Int(process_rss_bytes() // (1024 * 1024)), tags^)


struct FlintDevOverlays(Resource, Movable):
    """Unified ECS `Resource` DevTools overlay (profiler, memory, GPU inspector, console).
    Reads and mutates the shared ECS `CVarRegistry` directly — zero duplicate CVar state.
    Interactive CVar tuning is consolidated into F6 `TweakPanel` (#026); `show_cvars` is a
    deprecated compatibility field that routes F5 to the bound `TweakPanel`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.devtools.FlintDevOverlays")
    var console: DevConsole
    var _bound_cvars_addr: Int
    var _bound_tweaks_addr: Int
    var clipboard_buffer: String
    var clipboard_copy_dirty: Bool
    var show_profiler: Bool
    var show_memory: Bool
    var show_gpu_inspector: Bool
    var show_cvars: Bool  # Deprecated (#026): retired F5 CVar overlay; mirrors/routes to F6 TweakPanel.
    var cvar_cursor: Int  # Deprecated (#026): legacy F5 cursor retained for compatibility only.
    var tick_us: Int
    var render_us: Int
    var fps: Int
    var active_backend_name: String
    var gpu_stats: GpuInspectorStats
    var memory_sample: Optional[MemoryPanelSample]

    def __init__(out self):
        self.console = DevConsole()
        self._bound_cvars_addr = 0
        self._bound_tweaks_addr = 0
        self.clipboard_buffer = String()
        self.clipboard_copy_dirty = False
        self.show_profiler = False
        self.show_memory = False
        self.show_gpu_inspector = False
        self.show_cvars = False
        self.cvar_cursor = 0
        self.tick_us = 0
        self.render_us = 0
        self.fps = 60
        self.active_backend_name = "SIMD-CPU"
        self.gpu_stats = GpuInspectorStats()
        self.memory_sample = None
        self.console.say("FLINT ENGINE DEV CONSOLE READY - TYPE 'LIST' OR 'LOG'")

    def has_bound_cvars(self) -> Bool:
        return self._bound_cvars_addr != 0

    def bind_cvars(mut self, mut reg: CVarRegistry):
        """Binds this overlay directly to the live ECS `CVarRegistry` resource and registers
        built-in console `ConCommand`s (`list`/`log`/`mem`/`reset`/`crash`)."""
        self._bound_cvars_addr = Int(Pointer(to=reg))
        _ = register_builtin_console_commands(reg)

    def unbind_cvars(mut self):
        self._bound_cvars_addr = 0

    def has_bound_tweaks(self) -> Bool:
        return self._bound_tweaks_addr != 0

    def bind_tweaks(mut self, mut panel: TweakPanel):
        """Binds the unified F6 `TweakPanel` so F5 routes directly to `TweakPanel` (#026)."""
        self._bound_tweaks_addr = Int(Pointer(to=panel))
        self.show_cvars = panel.visible

    def unbind_tweaks(mut self):
        self._bound_tweaks_addr = 0

    def set_clipboard(mut self, text: String):
        """Sets the clipboard text used by `Ctrl+V` / `Cmd+V` paste in `DevConsole` (#026)."""
        self.clipboard_buffer = text

    def consume_clipboard_copy(mut self) -> Tuple[Bool, String]:
        """Returns `(True, copied_text)` once after `Ctrl+C`/`Cmd+C` in `DevConsole` so the
        runtime can publish it to the OS clipboard (#026)."""
        if not self.clipboard_copy_dirty:
            return (False, String())
        self.clipboard_copy_dirty = False
        return (True, self.clipboard_buffer)

    def has_visible_overlay(self) -> Bool:
        """True when any DevTools overlay panel (console, profiler, memory, GPU inspector, or
        bound `TweakPanel`) is currently visible."""
        if self.console.open or self.show_profiler or self.show_memory or self.show_gpu_inspector:
            return True
        if self._bound_tweaks_addr != 0:
            ref tw = Pointer[TweakPanel, ImmutAnyOrigin](unsafe_from_address=self._bound_tweaks_addr)[unsafe_offset=0]
            return tw.visible
        return self.show_cvars

    def sync_aaa_renderer(mut self, ren: FlintAaaVulkanRenderer):
        self.gpu_stats.attached = True
        self.gpu_stats.device_name = ren.vk.device_name
        self.gpu_stats.render_w = ren.render_w
        self.gpu_stats.render_h = ren.render_h
        self.gpu_stats.output_w = ren.output_w
        self.gpu_stats.output_h = ren.output_h
        self.gpu_stats.frame_index = ren.frame_index
        self.gpu_stats.total_vertices = ren.geom.total_vertices()
        self.gpu_stats.total_triangles = ren.geom.total_triangles()
        self.gpu_stats.total_meshlets = ren.geom.total_meshlets()
        self.gpu_stats.culled_meshlet_draws = ren.last_culled_meshlet_draws
        self.gpu_stats.submitted_instances = len(ren.frame_instances)
        self.gpu_stats.vsm_enabled = ren.enable_vsm
        self.gpu_stats.vsm_cached_hits = ren.vsm.cached_hits_last_frame
        self.gpu_stats.vsm_rendered_pages = ren.vsm.newly_rendered_pages_last_frame
        var mapped = 0
        for i in range(len(ren.vsm.phys_to_virtual)):
            if ren.vsm.phys_to_virtual[i] >= 0:
                mapped += 1
        self.gpu_stats.vsm_mapped_pages = mapped
        self.gpu_stats.has_ray_query = ren.vk.has_ray_query
        self.gpu_stats.has_bda = ren.vk.has_bda
        self.gpu_stats.has_side_queue = ren.vk.has_side_queue()
        self.gpu_stats.blas_count = len(ren.mesh_blas)
        self.gpu_stats.tlas_active = ren.frame_tlas.handle != 0
        self.gpu_stats.rg_passes = len(ren.render_graph.passes)
        self.gpu_stats.rg_aliased_kib = ren.render_graph.aliased_peak_bytes // 1024
        self.gpu_stats.rg_unaliased_kib = ren.render_graph.unaliased_transient_bytes // 1024
        self.gpu_stats.rg_total_gpu_us = Int(ren.render_graph.total_gpu_ms * 1000.0)
        self.gpu_stats.surfcache_kib = ren.buf_surfcache.size // 1024
        self.gpu_stats.streamed_kib = ren.streamer.streamed_bytes_total // 1024
        self.gpu_stats.staging_kib = ren.buf_staging.size // 1024
        self.gpu_stats.geom_kib = (ren.buf_vertices.size + ren.buf_indices.size + ren.buf_meshlets.size) // 1024
        self.gpu_stats.pso_cache_active = ren.vk.pipeline_cache != 0
        self.gpu_stats.pipeline_count = len(ren.vk.pipelines)
        self.gpu_stats.pso_cache_file_bytes = file_size("build/vk_pso.cache")
        self.gpu_stats.validation_errors = ren.vk.validation_errors() if ren.vk.messages != 0 else 0
        self.gpu_stats.vk_error = ren.vk.error
        if ren.active:
            self.active_backend_name = "VULKAN-AAA-RT" if ren.vk.has_ray_query else "VULKAN-AAA"

    def move_cvar_cursor(mut self, delta: Int, cvars: CVarRegistry):
        var n = len(cvars.interactive_slider_indices())
        if n <= 0:
            self.cvar_cursor = 0
            return
        self.cvar_cursor = (self.cvar_cursor + delta) % n
        if self.cvar_cursor < 0:
            self.cvar_cursor += n

    def move_cvar_cursor(mut self, delta: Int):
        if self._bound_cvars_addr != 0:
            ref reg = Pointer[CVarRegistry, MutAnyOrigin](unsafe_from_address=self._bound_cvars_addr)[unsafe_offset=0]
            self.move_cvar_cursor(delta, reg)

    def adjust_cvar_slider(mut self, direction: Int, mut cvars: CVarRegistry):
        var ids = cvars.interactive_slider_indices()
        if self.cvar_cursor < 0 or self.cvar_cursor >= len(ids):
            return
        var cid = ids[self.cvar_cursor]
        var m = cvars.meta(cid)
        var bounds = cvars.slider_bounds(cid)
        var h = CVarHandle(cid)
        if m.kind == CVAR_TYPE_BOOL:
            var cur = cvars.get_bool(h)
            if direction == 0:
                _ = cvars.set_bool(h, not cur)
            elif direction > 0:
                _ = cvars.set_bool(h, True)
            else:
                _ = cvars.set_bool(h, False)
        else:
            if direction == 0:
                _ = cvars.reset_to_default(h)
            else:
                var cur = cvars.get_float(h)
                var next_v = cur + Float32(direction) * bounds[2]
                next_v = max(bounds[0], min(bounds[1], next_v))
                _ = cvars.set_float(h, next_v)

    def adjust_cvar_slider(mut self, direction: Int):
        if self._bound_cvars_addr != 0:
            ref reg = Pointer[CVarRegistry, MutAnyOrigin](unsafe_from_address=self._bound_cvars_addr)[unsafe_offset=0]
            self.adjust_cvar_slider(direction, reg)

    def _toggle_f5_tweaks_compat(mut self):
        """Routes legacy F5 toggle directly to the unified F6 `TweakPanel` when bound (#026)."""
        if self._bound_tweaks_addr != 0:
            ref tw = Pointer[TweakPanel, MutAnyOrigin](unsafe_from_address=self._bound_tweaks_addr)[unsafe_offset=0]
            tw.visible = not tw.visible
            self.show_cvars = tw.visible
        else:
            self.show_cvars = not self.show_cvars

    def _pump_console_input(
        mut self,
        mut input: InputState,
        mut cvars: CVarRegistry,
        clipboard_text: String = "",
    ):
        """Feeds `InputState` UTF-8 text, clipboard paste (`Ctrl+V`/`Cmd+V`), and named control
        keys into `self.console` without polling ASCII `32..310` (#026)."""
        var ctrl = (
            input.key_down(KEY_LEFT_CTRL)
            or input.key_down(KEY_RIGHT_CTRL)
            or input.key_down(KEY_LEFT_SUPER)
            or input.key_down(KEY_RIGHT_SUPER)
        )
        if ctrl and input.key_pressed(KEY_V):
            var clip = clipboard_text if clipboard_text.byte_length() > 0 else self.clipboard_buffer
            if clip.byte_length() > 0:
                self.console.paste(clip)
            return
        if ctrl and input.key_pressed(KEY_C):
            self.clipboard_buffer = self.console.line
            self.clipboard_copy_dirty = True
            return

        # Explicit named navigation & editing keys (zero 32..310 polling)
        if input.key_pressed(KEY_ESCAPE):
            self.console.key(KEY_ESCAPE, cvars)
            return
        if input.key_pressed(KEY_ENTER):
            self.console.key(KEY_ENTER, cvars)
        if input.key_pressed(KEY_TAB):
            self.console.key(KEY_TAB, cvars)
        if input.key_pressed(KEY_HOME):
            self.console.key(KEY_HOME, cvars)
        if input.key_pressed(KEY_END):
            self.console.key(KEY_END, cvars)
        if input.key_pressed_or_repeat(KEY_BACKSPACE):
            self.console.key(KEY_BACKSPACE, cvars)
        if input.key_pressed_or_repeat(KEY_DELETE):
            self.console.key(KEY_DELETE, cvars)
        if input.key_pressed_or_repeat(KEY_LEFT):
            self.console.key(KEY_LEFT, cvars)
        if input.key_pressed_or_repeat(KEY_RIGHT):
            self.console.key(KEY_RIGHT, cvars)
        if input.key_pressed_or_repeat(KEY_UP):
            self.console.key(KEY_UP, cvars)
        if input.key_pressed_or_repeat(KEY_DOWN):
            self.console.key(KEY_DOWN, cvars)
        if input.key_pressed_or_repeat(KEY_PAGE_UP):
            self.console.key(KEY_PAGE_UP, cvars)
        if input.key_pressed_or_repeat(KEY_PAGE_DOWN):
            self.console.key(KEY_PAGE_DOWN, cvars)

        # Prefer OS/IME UTF-8 text input (`text_input_utf8` / `ime_commit`) directly (#026).
        var utf8_text = (
            input.text_input_utf8
            if input.text_input_utf8.byte_length() > 0
            else input.ime_commit
        )
        if utf8_text.byte_length() > 0:
            self.console.insert_text(utf8_text)
        elif not ctrl:
            # Headless/synthetic fallback when tests inject printable ASCII physical keys without UTF-8 events.
            var shift = input.key_down(KEY_LEFT_SHIFT) or input.key_down(KEY_RIGHT_SHIFT)
            for key_code in range(32, 127):
                if key_code != KEY_GRAVE and input.key_pressed(key_code):
                    var mapped = map_console_key_with_shift(key_code, shift)
                    self.console.key(mapped, cvars, shift=shift)

    def handle_input(
        mut self,
        mut input: InputState,
        mut cvars: CVarRegistry,
        clipboard_text: String = "",
    ) -> Bool:
        """Processes `~`, `F2`-`F4`, F5->`TweakPanel` routing, and UTF-8/clipboard `DevConsole` input (#026)."""
        if input.key_pressed(KEY_GRAVE):
            self.console.open = not self.console.open
            return self.console.open

        if self.console.open:
            self._pump_console_input(input, cvars, clipboard_text)
            return True

        if input.key_pressed(KEY_F2):
            self.show_profiler = not self.show_profiler
        if input.key_pressed(KEY_F3):
            self.show_memory = not self.show_memory
        if input.key_pressed(KEY_F4):
            self.show_gpu_inspector = not self.show_gpu_inspector
        if input.key_pressed(KEY_F5):
            self._toggle_f5_tweaks_compat()
        # Deprecated compatibility shim when no F6 TweakPanel is bound.
        if self.show_cvars and self._bound_tweaks_addr == 0:
            if input.key_pressed(KEY_UP):
                self.move_cvar_cursor(-1, cvars)
            if input.key_pressed(KEY_DOWN):
                self.move_cvar_cursor(1, cvars)
            if input.key_pressed(KEY_LEFT) or input.key_pressed(KEY_MINUS):
                self.adjust_cvar_slider(-1, cvars)
            if input.key_pressed(KEY_RIGHT) or input.key_pressed(KEY_EQUAL):
                self.adjust_cvar_slider(1, cvars)
            if input.key_pressed(KEY_ENTER):
                self.adjust_cvar_slider(0, cvars)
        return False

    def handle_input(mut self, mut input: InputState, clipboard_text: String = "") -> Bool:
        """Processes `~`, `F2`-`F4`, F5->`TweakPanel` routing, and console typing using the bound `CVarRegistry`."""
        if self._bound_cvars_addr != 0:
            ref reg = Pointer[CVarRegistry, MutAnyOrigin](unsafe_from_address=self._bound_cvars_addr)[unsafe_offset=0]
            return self.handle_input(input, reg, clipboard_text)
        if input.key_pressed(KEY_GRAVE):
            self.console.open = not self.console.open
            return self.console.open
        if self.console.open:
            return True
        if input.key_pressed(KEY_F2):
            self.show_profiler = not self.show_profiler
        if input.key_pressed(KEY_F3):
            self.show_memory = not self.show_memory
        if input.key_pressed(KEY_F4):
            self.show_gpu_inspector = not self.show_gpu_inspector
        if input.key_pressed(KEY_F5):
            self._toggle_f5_tweaks_compat()
        return False

    def render(self, mut canvas: SimdCanvas):
        if self._bound_cvars_addr != 0:
            ref reg = Pointer[CVarRegistry, MutAnyOrigin](unsafe_from_address=self._bound_cvars_addr)[unsafe_offset=0]
            self.render(canvas, reg)
            return
        self._render_common_panels(canvas)
        self._render_tweaks_or_retired_banner(canvas)

    def _render_tweaks_or_retired_banner(self, mut canvas: SimdCanvas):
        """Renders the unified F6 `TweakPanel` when bound; retires the redundant F5 CVar slider UI (#026)."""
        if self._bound_tweaks_addr != 0:
            ref tw = Pointer[TweakPanel, MutAnyOrigin](unsafe_from_address=self._bound_tweaks_addr)[unsafe_offset=0]
            if tw.visible:
                tw.render(canvas)
            return
        if self.show_cvars:
            var top_off = 232 if self.console.open else 46
            var cx = max(12, canvas.width - 406)
            var cy = top_off + (216 if self.show_memory else 0)
            canvas.draw_panel(cx, cy, 392, 56, 0x140E1E, 0xC792EA)
            canvas.draw_rect_dim(cx + 2, cy + 2, 388, 52, 0x140E1E)
            canvas.draw_text(cx + 10, cy + 10, "CVAR TUNING MOVED TO TWEAK PANEL [F6]", 0xC792EA, 1)
            canvas.draw_text(cx + 10, cy + 30, "F5 OVERLAY RETIRED - BIND TWEAKPANEL OR PRESS F6", 0xFFD479, 1)

    def _render_common_panels(self, mut canvas: SimdCanvas):
        var top_off = 232 if self.console.open else 46
        if self.show_profiler:
            var px = 14
            var py = top_off
            canvas.draw_panel(px, py, 372, 118, 0x0B121C, 0x4AD295)
            canvas.draw_rect_dim(px + 2, py + 2, 368, 114, 0x0B121C)
            canvas.draw_text(px + 10, py + 10, "FLINT PROFILER [F2]", 0x4AD295, 2)
            canvas.draw_text(
                px + 10, py + 34,
                "BACKEND: " + self.active_backend_name + "  |  FPS: " + String(self.fps),
                0xF2F5F8, 1,
            )
            canvas.draw_text(
                px + 10, py + 52,
                "SIM TICK: " + String(self.tick_us) + " US  |  RENDER: " + String(self.render_us) + " US",
                0xFFD479, 1,
            )
            canvas.draw_text(
                px + 10, py + 70,
                "TRIANGLES: " + String(canvas.triangles_drawn) + "  |  SPRITES: " + String(canvas.sprites_drawn),
                0xB8C7D8, 1,
            )
            var bar_w = min(340, max(4, (self.render_us * 340) // 16667))
            canvas.draw_rect(px + 10, py + 92, 340, 10, 0x1E2A38)
            canvas.draw_rect(px + 10, py + 92, bar_w, 10, UInt32(0x4AD295) if bar_w < 260 else UInt32(0xF49E38))

        if self.show_memory:
            var mx = canvas.width - 364
            var my = top_off
            var sample = self.memory_sample.value().copy() if self.memory_sample else MemoryPanelSample.capture()
            canvas.draw_panel(mx, my, 350, 210, 0x0C1420, 0x58B4FF)
            canvas.draw_rect_dim(mx + 2, my + 2, 346, 206, 0x0C1420)
            canvas.draw_text(mx + 10, my + 10, "FLINT MEMORY BUDGETS [F3]", 0x58B4FF, 2)
            canvas.draw_text(
                mx + 10, my + 34,
                "CPU LIVE: " + String(sample.live_kib) + " KIB  |  PEAK: " + String(sample.peak_kib) + " KIB",
                0xF2F5F8, 1,
            )
            canvas.draw_text(
                mx + 10, my + 50,
                "VRAM LIVE: " + String(sample.vram_kib) + " KIB  |  OS RSS: " + String(sample.rss_mib) + " MIB",
                0xFFD479, 1,
            )
            var row_y = my + 72
            var shown = 0
            for tag in range(MEM_TAGS):
                var tag_bytes = sample.tag_bytes[tag]
                if tag_bytes > 0 and shown < 8:
                    canvas.draw_text(
                        mx + 14, row_y,
                        mem_tag_key(tag).upper() + ": " + String(tag_bytes // 1024) + " KIB",
                        0xC8D6E5, 1,
                    )
                    row_y += 16
                    shown += 1

        if self.show_gpu_inspector:
            var gx = 14
            var gy = top_off + (124 if self.show_profiler else 0)
            canvas.draw_panel(gx, gy, 436, 186, 0x08101C, 0x82AAFF)
            canvas.draw_rect_dim(gx + 2, gy + 2, 432, 182, 0x08101C)
            canvas.draw_text(gx + 10, gy + 10, "GPU BUFFER INSPECTOR [F4]", 0x82AAFF, 2)
            if self.gpu_stats.attached:
                var bda_tag = String("BDA") if self.gpu_stats.has_bda else String("SW")
                var vsm_tag = String("ON") if self.gpu_stats.vsm_enabled else String("OFF")
                var rt_tag = String("VK_RAY_QUERY") if self.gpu_stats.has_ray_query else String("OFF")
                var tlas_tag = String("LIVE") if self.gpu_stats.tlas_active else String("NONE")
                var q_tag = String("SIDE_Q") if self.gpu_stats.has_side_queue else String("MAIN_Q")
                var pso_tag = String("ACTIVE") if self.gpu_stats.pso_cache_active else String("NONE")
                var disk_tag = String(self.gpu_stats.pso_cache_file_bytes // 1024) + "K" if self.gpu_stats.pso_cache_file_bytes >= 0 else String("NONE")
                var status_ok = self.gpu_stats.vk_error.byte_length() == 0 and self.gpu_stats.validation_errors == 0
                var status_str = String("OK") if status_ok else String("ERR: " + self.gpu_stats.vk_error)
                var status_col = UInt32(0x4AD295) if status_ok else UInt32(0xFF6B6B)
                var vram_kib = mem_total(W_VRAM_LIVE) // 1024
                canvas.draw_text(
                    gx + 10, gy + 34,
                    "VISBUFFER: " + String(self.gpu_stats.render_w) + "X" + String(self.gpu_stats.render_h) + " R32G32 -> " + String(self.gpu_stats.output_w) + "X" + String(self.gpu_stats.output_h) + " [" + bda_tag + "]",
                    0xC8D6E5, 1,
                )
                canvas.draw_text(
                    gx + 10, gy + 50,
                    "MESHLETS: " + String(self.gpu_stats.culled_meshlet_draws) + "/" + String(self.gpu_stats.total_meshlets) + " (" + String(MESHLET_MAX_TRIS) + "T/" + String(MESHLET_MAX_VERTS) + "V) INST:" + String(self.gpu_stats.submitted_instances),
                    0xC8D6E5, 1,
                )
                canvas.draw_text(
                    gx + 10, gy + 66,
                    "VSM " + String(VSM_VIRTUAL_RES) + ": " + vsm_tag + " HIT:" + String(self.gpu_stats.vsm_cached_hits) + " NEW:" + String(self.gpu_stats.vsm_rendered_pages) + " MAP:" + String(self.gpu_stats.vsm_mapped_pages) + "/" + String(VSM_PHYS_TILE_COUNT),
                    0xFFD479, 1,
                )
                canvas.draw_text(
                    gx + 10, gy + 82,
                    "RT/AS: " + rt_tag + " | BLAS:" + String(self.gpu_stats.blas_count) + " | TLAS:" + tlas_tag,
                    UInt32(0x4AD295) if self.gpu_stats.has_ray_query else UInt32(0xB8C7D8), 1,
                )
                canvas.draw_text(
                    gx + 10, gy + 98,
                    "RG: " + String(self.gpu_stats.rg_aliased_kib) + "K/" + String(self.gpu_stats.rg_unaliased_kib) + "K (" + String(self.gpu_stats.rg_passes) + "P " + String(self.gpu_stats.rg_total_gpu_us) + "US) SC:" + String(self.gpu_stats.surfcache_kib) + "K",
                    0xC8D6E5, 1,
                )
                canvas.draw_text(
                    gx + 10, gy + 114,
                    "STAGING: " + String(self.gpu_stats.staging_kib) + "K (" + q_tag + ") | GEOM:" + String(self.gpu_stats.geom_kib) + "K STRM:" + String(self.gpu_stats.streamed_kib) + "K",
                    0x58B4FF, 1,
                )
                canvas.draw_text(
                    gx + 10, gy + 130,
                    "PSO CACHE: " + pso_tag + " (" + String(self.gpu_stats.pipeline_count) + " PSOS) | DISK:" + disk_tag,
                    UInt32(0x4AD295) if self.gpu_stats.pso_cache_active else UInt32(0xFFD479), 1,
                )
                canvas.draw_text(
                    gx + 10, gy + 148,
                    "STATUS: " + status_str + " | F:" + String(self.gpu_stats.frame_index) + " VAL:" + String(self.gpu_stats.validation_errors) + " VRAM:" + String(vram_kib) + "K",
                    status_col, 1,
                )
            else:
                var pso_disk_bytes = file_size("build/vk_pso.cache")
                var pso_disk_str = String(pso_disk_bytes // 1024) + " KIB" if pso_disk_bytes >= 0 else String("NOT FOUND (build/vk_pso.cache)")
                var vram_kib = mem_total(W_VRAM_LIVE) // 1024
                var tgt_kib = mem_live(MEM_GPU_TARGETS) // 1024
                var tex_kib = mem_live(MEM_GPU_TEXTURES) // 1024
                var shd_kib = mem_live(MEM_GPU_SHADERS) // 1024
                var msh_kib = mem_live(MEM_GPU_MESHES) // 1024
                canvas.draw_text(gx + 10, gy + 34, "NO AAA RENDERER ATTACHED (BACKEND: " + self.active_backend_name + ")", 0xFFD479, 1)
                canvas.draw_text(gx + 10, gy + 50, "CANVAS: " + String(canvas.width) + "X" + String(canvas.height) + " | TRIS: " + String(canvas.triangles_drawn) + " | SPRITES: " + String(canvas.sprites_drawn), 0xC8D6E5, 1)
                canvas.draw_text(gx + 10, gy + 66, "MESHLET SPEC: " + String(MESHLET_MAX_TRIS) + " TRIS / " + String(MESHLET_MAX_VERTS) + " VERTS MAX", 0xC8D6E5, 1)
                canvas.draw_text(gx + 10, gy + 82, "VSM CONFIG: " + String(VSM_VIRTUAL_RES) + " VIRT / " + String(VSM_PHYS_TILE_COUNT) + " PHYS PAGES (IDLE)", 0xFFD479, 1)
                canvas.draw_text(gx + 10, gy + 98, "VRAM LIVE: " + String(vram_kib) + " KIB | TARGETS: " + String(tgt_kib) + " KIB", 0x58B4FF, 1)
                canvas.draw_text(gx + 10, gy + 114, "GPU MEM: TEX:" + String(tex_kib) + "K SHD:" + String(shd_kib) + "K MSH:" + String(msh_kib) + "K", 0x58B4FF, 1)
                canvas.draw_text(gx + 10, gy + 130, "PSO DISK CACHE: " + pso_disk_str, UInt32(0x4AD295) if pso_disk_bytes >= 0 else UInt32(0xB8C7D8), 1)
                canvas.draw_text(gx + 10, gy + 148, "STATUS: " + self.active_backend_name + " | RENDER: " + String(self.render_us) + " US | FPS: " + String(self.fps), 0x4AD295, 1)

        if self.console.open:
            var ch = CONSOLE_PANEL_HEIGHT
            canvas.draw_rect(0, 0, canvas.width, ch, 0x0A1018)
            canvas.draw_rect(0, 0, canvas.width, 2, 0xF49E38)
            canvas.draw_rect(0, ch - 2, canvas.width, 2, 0xF49E38)
            var total_log = len(self.console.log)
            var win = console_visible_log_window(total_log, ch, self.console.scroll_offset)
            var header = String("FLINT DEV CONSOLE [~ TO CLOSE]")
            if total_log > (win[1] - win[0]):
                header += " [" + String(win[0] + 1) + "-" + String(win[1]) + "/" + String(total_log) + "]"
            canvas.draw_text(14, 10, header, 0xF49E38, 2)
            var ly = CONSOLE_LOG_TOP_Y
            var max_chars = max(8, (canvas.width - 32) // 6)
            for i in range(win[0], win[1]):
                if ly + 10 > ch - 32:
                    break
                var row_txt = _ov_clip_utf8_cols(self.console.log[i], max_chars)
                canvas.draw_text(16, ly, row_txt, 0xCFD9E4, 1)
                ly += CONSOLE_LOG_LINE_H
            canvas.draw_rect(12, ch - 30, canvas.width - 24, 22, 0x162232)
            var prompt_x = 18
            var prompt_y = ch - 23
            canvas.draw_text(prompt_x, prompt_y, "> " + self.console.line, 0xFFE082, 2)
            var caret_x = console_caret_x(prompt_x, self.console.line, self.console.cursor, 2)
            if caret_x < canvas.width - 14:
                canvas.draw_rect(caret_x, ch - 26, 2, 16, 0xFFE082)

    def render_ui(
        self,
        mut ui: UiDrawList,
        width: Int,
        height: Int,
        font_slot: Int = -1,
        font: SdfFont = SdfFont(),
    ) -> Int:
        """Projects visible DevTools overlays (`DevConsole`, profiler, memory, GPU inspector, and
        bound `TweakPanel`) into `UiDrawList` (zero work when all overlays are closed, #026)."""
        if width <= 0 or height <= 0 or not self.has_visible_overlay():
            return 0
        var before = ui.count()
        var top_off = 232 if self.console.open else 46

        if self.show_profiler:
            var px = 14
            var py = top_off
            ui.add_rect(
                Float32(px),
                Float32(py),
                Float32(372),
                Float32(118),
                _ov_argb(0x0B121C, 232),
                corner_radius=Float32(6.0),
                border_width=Float32(1.0),
                border_color=_ov_argb(0x4AD295, 255),
            )
            _ov_draw_ui_text(ui, px + 10, py + 10, "FLINT PROFILER [F2]", 0x4AD295, 2, font_slot, font)
            _ov_draw_ui_text(
                ui,
                px + 10,
                py + 34,
                "BACKEND: " + self.active_backend_name + "  |  FPS: " + String(self.fps),
                0xF2F5F8,
                1,
                font_slot,
                font,
            )
            _ov_draw_ui_text(
                ui,
                px + 10,
                py + 52,
                "SIM TICK: " + String(self.tick_us) + " US  |  RENDER: " + String(self.render_us) + " US",
                0xFFD479,
                1,
                font_slot,
                font,
            )
            var bar_w = min(340, max(4, (self.render_us * 340) // 16667))
            ui.add_rect(Float32(px + 10), Float32(py + 92), Float32(340), Float32(10), _ov_argb(0x1E2A38, 255))
            ui.add_rect(
                Float32(px + 10),
                Float32(py + 92),
                Float32(bar_w),
                Float32(10),
                _ov_argb(UInt32(0x4AD295) if bar_w < 260 else UInt32(0xF49E38), 255),
            )

        if self.show_memory:
            var mx = max(12, width - 364)
            var my = top_off
            var sample = self.memory_sample.value().copy() if self.memory_sample else MemoryPanelSample.capture()
            ui.add_rect(
                Float32(mx),
                Float32(my),
                Float32(350),
                Float32(210),
                _ov_argb(0x0C1420, 232),
                corner_radius=Float32(6.0),
                border_width=Float32(1.0),
                border_color=_ov_argb(0x58B4FF, 255),
            )
            _ov_draw_ui_text(ui, mx + 10, my + 10, "FLINT MEMORY BUDGETS [F3]", 0x58B4FF, 2, font_slot, font)
            _ov_draw_ui_text(
                ui,
                mx + 10,
                my + 34,
                "CPU LIVE: " + String(sample.live_kib) + " KIB  |  PEAK: " + String(sample.peak_kib) + " KIB",
                0xF2F5F8,
                1,
                font_slot,
                font,
            )
            _ov_draw_ui_text(
                ui,
                mx + 10,
                my + 50,
                "VRAM LIVE: " + String(sample.vram_kib) + " KIB  |  OS RSS: " + String(sample.rss_mib) + " MIB",
                0xFFD479,
                1,
                font_slot,
                font,
            )
            var row_y = my + 72
            var shown = 0
            for tag in range(MEM_TAGS):
                var tag_bytes = sample.tag_bytes[tag]
                if tag_bytes > 0 and shown < 8:
                    _ov_draw_ui_text(
                        ui,
                        mx + 14,
                        row_y,
                        mem_tag_key(tag).upper() + ": " + String(tag_bytes // 1024) + " KIB",
                        0xC8D6E5,
                        1,
                        font_slot,
                        font,
                    )
                    row_y += 16
                    shown += 1

        if self.show_gpu_inspector:
            var gx = 14
            var gy = top_off + (124 if self.show_profiler else 0)
            ui.add_rect(
                Float32(gx),
                Float32(gy),
                Float32(436),
                Float32(186),
                _ov_argb(0x08101C, 232),
                corner_radius=Float32(6.0),
                border_width=Float32(1.0),
                border_color=_ov_argb(0x82AAFF, 255),
            )
            _ov_draw_ui_text(ui, gx + 10, gy + 10, "GPU BUFFER INSPECTOR [F4]", 0x82AAFF, 2, font_slot, font)
            if self.gpu_stats.attached:
                _ov_draw_ui_text(
                    ui,
                    gx + 10,
                    gy + 34,
                    "VISBUFFER: " + String(self.gpu_stats.render_w) + "X" + String(self.gpu_stats.render_h) + " -> " + String(self.gpu_stats.output_w) + "X" + String(self.gpu_stats.output_h),
                    0xC8D6E5,
                    1,
                    font_slot,
                    font,
                )
                _ov_draw_ui_text(
                    ui,
                    gx + 10,
                    gy + 50,
                    "MESHLETS: " + String(self.gpu_stats.culled_meshlet_draws) + "/" + String(self.gpu_stats.total_meshlets) + " INST:" + String(self.gpu_stats.submitted_instances),
                    0xC8D6E5,
                    1,
                    font_slot,
                    font,
                )
                _ov_draw_ui_text(
                    ui,
                    gx + 10,
                    gy + 66,
                    "RG: " + String(self.gpu_stats.rg_passes) + "P " + String(self.gpu_stats.rg_total_gpu_us) + "US | F:" + String(self.gpu_stats.frame_index),
                    0xFFD479,
                    1,
                    font_slot,
                    font,
                )
            else:
                _ov_draw_ui_text(
                    ui,
                    gx + 10,
                    gy + 34,
                    "BACKEND: " + self.active_backend_name + " | " + String(width) + "X" + String(height),
                    0xFFD479,
                    1,
                    font_slot,
                    font,
                )

        if self.console.open:
            var ch = min(CONSOLE_PANEL_HEIGHT, height)
            ui.push_clip(0, 0, width, ch)
            ui.add_rect(Float32(0), Float32(0), Float32(width), Float32(ch), _ov_argb(0x0A1018, 240))
            ui.add_rect(Float32(0), Float32(0), Float32(width), Float32(2), _ov_argb(0xF49E38, 255))
            ui.add_rect(Float32(0), Float32(max(0, ch - 2)), Float32(width), Float32(2), _ov_argb(0xF49E38, 255))
            var total_log = len(self.console.log)
            var win = console_visible_log_window(total_log, ch, self.console.scroll_offset)
            var header = String("FLINT DEV CONSOLE [~ TO CLOSE]")
            if total_log > (win[1] - win[0]):
                header += " [" + String(win[0] + 1) + "-" + String(win[1]) + "/" + String(total_log) + "]"
            _ov_draw_ui_text(ui, 14, 10, header, 0xF49E38, 2, font_slot, font)
            var ly = CONSOLE_LOG_TOP_Y
            var max_chars = max(8, (width - 32) // 6)
            for i in range(win[0], win[1]):
                if ly + 10 > ch - 32:
                    break
                var row_txt = _ov_clip_utf8_cols(self.console.log[i], max_chars)
                _ov_draw_ui_text(ui, 16, ly, row_txt, 0xCFD9E4, 1, font_slot, font)
                ly += CONSOLE_LOG_LINE_H
            ui.add_rect(
                Float32(12),
                Float32(max(0, ch - 30)),
                Float32(max(16, width - 24)),
                Float32(22),
                _ov_argb(0x162232, 255),
                corner_radius=Float32(3.0),
            )
            var prompt_x = 18
            var prompt_y = max(0, ch - 23)
            _ov_draw_ui_text(ui, prompt_x, prompt_y, "> " + self.console.line, 0xFFE082, 2, font_slot, font)
            var caret_x = (
                console_caret_x_font(prompt_x, self.console.line, self.console.cursor, font, Float32(20.0))
                if (font_slot >= 0 and font.valid)
                else console_caret_x(prompt_x, self.console.line, self.console.cursor, 2)
            )
            if caret_x < width - 14:
                ui.add_rect(Float32(caret_x), Float32(max(0, ch - 26)), Float32(2), Float32(16), _ov_argb(0xFFE082, 255))
            ui.pop_clip()

        if self._bound_tweaks_addr != 0:
            ref tw = Pointer[TweakPanel, MutAnyOrigin](unsafe_from_address=self._bound_tweaks_addr)[unsafe_offset=0]
            if tw.visible:
                tw.render(ui, width, height, font_slot, font)
        elif self.show_cvars:
            var cx = max(12, width - 406)
            var cy = top_off + (216 if self.show_memory else 0)
            ui.add_rect(
                Float32(cx),
                Float32(cy),
                Float32(392),
                Float32(56),
                _ov_argb(0x140E1E, 232),
                corner_radius=Float32(6.0),
                border_width=Float32(1.0),
                border_color=_ov_argb(0xC792EA, 255),
            )
            _ov_draw_ui_text(ui, cx + 10, cy + 10, "CVAR TUNING MOVED TO TWEAK PANEL [F6]", 0xC792EA, 1, font_slot, font)
            _ov_draw_ui_text(ui, cx + 10, cy + 30, "F5 OVERLAY RETIRED - BIND TWEAKPANEL OR PRESS F6", 0xFFD479, 1, font_slot, font)

        return max(0, ui.count() - before)

    def render(self, mut canvas: SimdCanvas, cvars: CVarRegistry):
        _ = cvars.count()
        self._render_common_panels(canvas)
        self._render_tweaks_or_retired_banner(canvas)
