"""Docked Studio CPU/GPU Flamegraph & `AaaRenderGraph` VRAM Aliasing Inspector (`flint.studio.profiler_panel`).

Renders inside `PANEL_PROFILER` via pure-Mojo `UiDrawList` with 3 synchronized views:
  1. 120-frame stacked CPU+GPU bar strip with 60 Hz / 120 Hz budget lines & baseline diff.
  2. Multi-lane Flamegraph stacking `DisplayEvent` CPU zones over `AaaGpuPassTiming` GPU passes
     plus a 1-click `[Send Bottleneck -> Agent]` action.
  3. `AaaRenderGraph` Transient VRAM Aliasing Matrix (`RgResourceDesc`, `RgAliasingMetrics`)
     and `VK_KHR_synchronization2` Barrier Inspector (`RgBarrierRecord`).
"""
from std.collections import List
from std.math import isfinite, max, min
from flint.app.engine_app import Resource
from flint.assets.json_write import json_quote
from flint.core.profiler import DisplayEvent
from flint.render.aaa_render_graph import (
    AaaGpuPassTiming,
    RgAliasingMetrics,
    RgBarrierRecord,
    RgPassNode,
    RgResourceDesc,
)
from flint.render.font import SdfFont
from flint.ui.context import UiContext
from flint.ui.draw_list import UI_FLAG_BORDER, UI_FLAG_TOP_BEVEL, UiDrawList
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme, rgba8, rgba8_with_alpha

comptime PROF_HISTORY_CAP: Int = 120
comptime MAX_HISTORY_SPANS_PER_FRAME: Int = 256

comptime PROF_TAB_FLAMEGRAPH: Int = 0
comptime PROF_TAB_VRAM_ALIASING: Int = 1
comptime PROF_TAB_BARRIERS: Int = 2

comptime PROF_ACT_NONE: Int = 0
comptime PROF_ACT_SEND_TO_AGENT: Int = 1
comptime PROF_ACT_CAPTURE_BASELINE: Int = 2


def _prof_fmt_1dp(v: Float32) -> String:
    var clamped = v if isfinite(v) else Float32(0.0)
    var neg = clamped < Float32(0.0)
    var av = -clamped if neg else clamped
    var scaled = Int(av * Float32(10.0) + Float32(0.5))
    return ("-" if neg else "") + String(scaled // 10) + "." + String(scaled % 10)


def _prof_fmt_2dp(v: Float64) -> String:
    var clamped = v if isfinite(v) else Float64(0.0)
    var neg = clamped < 0.0
    var av = -clamped if neg else clamped
    var scaled = Int(av * 100.0 + 0.5)
    var frac = scaled % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(scaled // 100) + "." + fs


def _prof_draw_text(
    mut dl: UiDrawList,
    font_slot: Int,
    font: SdfFont,
    text: String,
    x: Float32,
    y: Float32,
    size_px: Float32,
    color: UInt32,
):
    if text.byte_length() == 0:
        return
    if font.valid:
        dl.add_text(font_slot, font, text, x, y + size_px * Float32(0.82), size_px, color)
    else:
        dl.add_rect(
            x,
            y + size_px * Float32(0.22),
            Float32(text.byte_length()) * size_px * Float32(0.50),
            size_px * Float32(0.56),
            rgba8_with_alpha(color, 110),
            Float32(1.5),
        )


struct ProfilerFrameSample(Copyable, Movable):
    """Single frame's CPU + GPU timing sample plus historical flamegraph spans stored in the 120-frame ring."""
    var frame_index: Int
    var cpu_ms: Float32
    var gpu_ms: Float32
    var cpu_events: List[DisplayEvent]
    var cpu_zone_names: List[String]
    var gpu_passes: List[AaaGpuPassTiming]

    def __init__(out self, frame_index: Int = 0, cpu_ms: Float32 = 0.0, gpu_ms: Float32 = 0.0):
        self.frame_index = frame_index
        self.cpu_ms = cpu_ms
        self.gpu_ms = gpu_ms
        self.cpu_events = List[DisplayEvent]()
        self.cpu_zone_names = List[String]()
        self.gpu_passes = List[AaaGpuPassTiming]()

    def __init__(out self, *, copy: Self):
        self.frame_index = copy.frame_index
        self.cpu_ms = copy.cpu_ms
        self.gpu_ms = copy.gpu_ms
        self.cpu_events = copy.cpu_events.copy()
        self.cpu_zone_names = copy.cpu_zone_names.copy()
        self.gpu_passes = copy.gpu_passes.copy()


struct ProfilerPanelAction(Copyable, Movable):
    """User interaction returned by `draw_profiler_panel`."""
    var kind: Int
    var bottleneck_summary: String

    def __init__(out self, kind: Int = PROF_ACT_NONE, bottleneck_summary: String = ""):
        self.kind = kind
        self.bottleneck_summary = bottleneck_summary


struct ProfilerPanelState(Copyable, Movable, Resource):
    """Live state backing docked `PANEL_PROFILER` and `profiler.capture_frame_breakdown`."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F50524F46)

    var frames: List[ProfilerFrameSample]
    var ring_head: Int
    var ring_count: Int
    var frame_counter: Int
    var cpu_events: List[DisplayEvent]
    var cpu_zone_names: List[String]
    var gpu_passes: List[AaaGpuPassTiming]
    var rg_resources: List[RgResourceDesc]
    var rg_passes: List[RgPassNode]
    var rg_barriers: List[RgBarrierRecord]
    var aliasing: RgAliasingMetrics
    var active_tab: Int
    var paused: Bool
    var pause_on_spike_ms: Float32
    var budget_hz: Int
    var selected_frame: Int
    var selected_pass_idx: Int
    var has_baseline: Bool
    var baseline_gpu_ms: Float32
    var baseline_cpu_ms: Float32
    var flame_zoom: Float32
    var flame_pan_ms: Float32
    var is_panning_flame: Bool
    var hovered_span_tooltip: String
    var _empty_sample: ProfilerFrameSample

    def __init__(out self):
        self.frames = List[ProfilerFrameSample](capacity=PROF_HISTORY_CAP)
        self.ring_head = 0
        self.ring_count = 0
        self.frame_counter = 0
        self.cpu_events = List[DisplayEvent]()
        self.cpu_zone_names = List[String]()
        self.gpu_passes = List[AaaGpuPassTiming]()
        self.rg_resources = List[RgResourceDesc]()
        self.rg_passes = List[RgPassNode]()
        self.rg_barriers = List[RgBarrierRecord]()
        self.aliasing = RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0)
        self.active_tab = PROF_TAB_FLAMEGRAPH
        self.paused = False
        self.pause_on_spike_ms = Float32(0.0)
        self.budget_hz = 60
        self.selected_frame = -1
        self.selected_pass_idx = 0
        self.has_baseline = False
        self.baseline_gpu_ms = Float32(0.0)
        self.baseline_cpu_ms = Float32(0.0)
        self.flame_zoom = Float32(1.0)
        self.flame_pan_ms = Float32(0.0)
        self.is_panning_flame = False
        self.hovered_span_tooltip = String("")
        self._empty_sample = ProfilerFrameSample()

    def __init__(out self, *, copy: Self):
        self.frames = copy.frames.copy()
        self.ring_head = copy.ring_head
        self.ring_count = copy.ring_count
        self.frame_counter = copy.frame_counter
        self.cpu_events = copy.cpu_events.copy()
        self.cpu_zone_names = copy.cpu_zone_names.copy()
        self.gpu_passes = copy.gpu_passes.copy()
        self.rg_resources = copy.rg_resources.copy()
        self.rg_passes = copy.rg_passes.copy()
        self.rg_barriers = copy.rg_barriers.copy()
        self.aliasing = copy.aliasing
        self.active_tab = copy.active_tab
        self.paused = copy.paused
        self.pause_on_spike_ms = copy.pause_on_spike_ms
        self.budget_hz = copy.budget_hz
        self.selected_frame = copy.selected_frame
        self.selected_pass_idx = copy.selected_pass_idx
        self.has_baseline = copy.has_baseline
        self.baseline_gpu_ms = copy.baseline_gpu_ms
        self.baseline_cpu_ms = copy.baseline_cpu_ms
        self.flame_zoom = copy.flame_zoom
        self.flame_pan_ms = copy.flame_pan_ms
        self.is_panning_flame = copy.is_panning_flame
        self.hovered_span_tooltip = copy.hovered_span_tooltip
        self._empty_sample = copy._empty_sample.copy()

    def frame_count(self) -> Int:
        return self.ring_count

    def ring_slot(self, logical_idx: Int) -> Int:
        """Maps chronological frame index `0..ring_count-1` to its O(1) physical ring slot."""
        if logical_idx < 0 or logical_idx >= self.ring_count or len(self.frames) == 0:
            return -1
        return (self.ring_head + logical_idx) % len(self.frames)

    def latest_slot(self) -> Int:
        return self.ring_slot(self.ring_count - 1)

    def frame_at(self, logical_idx: Int) -> ref [ImmAnyOrigin] ProfilerFrameSample:
        var s = self.ring_slot(logical_idx)
        if s < 0 or s >= len(self.frames):
            return Pointer[ProfilerFrameSample, ImmAnyOrigin](
                unsafe_from_address=Int(Pointer(to=self._empty_sample))
            )[unsafe_offset=0]
        return Pointer[ProfilerFrameSample, ImmAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self.frames[s]))
        )[unsafe_offset=0]

    @staticmethod
    def _select_top_spans(events: List[DisplayEvent]) -> List[DisplayEvent]:
        """Caps historical per-frame spans to `MAX_HISTORY_SPANS_PER_FRAME` highest-cost spans in O(N log K)."""
        var n = len(events)
        if n <= MAX_HISTORY_SPANS_PER_FRAME:
            return events.copy()
        var k = MAX_HISTORY_SPANS_PER_FRAME
        var heap_dur = List[Float32](capacity=k)
        var heap_idx = List[Int](capacity=k)
        for i in range(k):
            var raw_d = events[i].end_ms - events[i].start_ms
            var d = raw_d if isfinite(raw_d) else Float32(0.0)
            heap_dur.append(d)
            heap_idx.append(i)
            var c = i
            while c > 0:
                var p = (c - 1) >> 1
                if heap_dur[p] <= heap_dur[c]:
                    break
                var td = heap_dur[p]
                var ti = heap_idx[p]
                heap_dur[p] = heap_dur[c]
                heap_idx[p] = heap_idx[c]
                heap_dur[c] = td
                heap_idx[c] = ti
                c = p
        for i in range(k, n):
            var raw_d = events[i].end_ms - events[i].start_ms
            var d = raw_d if isfinite(raw_d) else Float32(0.0)
            if d <= heap_dur[0]:
                continue
            heap_dur[0] = d
            heap_idx[0] = i
            var p = 0
            while True:
                var l = (p << 1) + 1
                if l >= k:
                    break
                var r = l + 1
                var sm = r if (r < k and heap_dur[r] < heap_dur[l]) else l
                if heap_dur[p] <= heap_dur[sm]:
                    break
                var td = heap_dur[p]
                var ti = heap_idx[p]
                heap_dur[p] = heap_dur[sm]
                heap_idx[p] = heap_idx[sm]
                heap_dur[sm] = td
                heap_idx[sm] = ti
                p = sm
        var keep = List[Bool](length=n, fill=False)
        for i in range(k):
            keep[heap_idx[i]] = True
        var out = List[DisplayEvent](capacity=k)
        for i in range(n):
            if keep[i]:
                out.append(events[i].copy())
        return out^

    def set_flame_window(mut self, zoom: Float32, pan_ms: Float32):
        self.flame_zoom = max(Float32(1.0), min(Float32(64.0), zoom)) if isfinite(zoom) else Float32(1.0)
        self.flame_pan_ms = max(Float32(0.0), pan_ms) if isfinite(pan_ms) else Float32(0.0)

    def reset_flame_window(mut self):
        self.flame_zoom = Float32(1.0)
        self.flame_pan_ms = Float32(0.0)
        self.is_panning_flame = False

    def active_cpu_events_ref(self) -> ref [ImmAnyOrigin] List[DisplayEvent]:
        """Zero-copy borrow of CPU flamegraph events for the selected historical frame or live frame."""
        var slot = self.ring_slot(self.selected_frame)
        if slot >= 0:
            return Pointer[List[DisplayEvent], ImmAnyOrigin](
                unsafe_from_address=Int(Pointer(to=self.frames[slot].cpu_events))
            )[unsafe_offset=0]
        return Pointer[List[DisplayEvent], ImmAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self.cpu_events))
        )[unsafe_offset=0]

    def active_cpu_zone_names_ref(self) -> ref [ImmAnyOrigin] List[String]:
        """Zero-copy borrow of CPU zone names for the selected historical frame or live frame."""
        var slot = self.ring_slot(self.selected_frame)
        if slot >= 0:
            return Pointer[List[String], ImmAnyOrigin](
                unsafe_from_address=Int(Pointer(to=self.frames[slot].cpu_zone_names))
            )[unsafe_offset=0]
        return Pointer[List[String], ImmAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self.cpu_zone_names))
        )[unsafe_offset=0]

    def active_gpu_passes_ref(self) -> ref [ImmAnyOrigin] List[AaaGpuPassTiming]:
        """Zero-copy borrow of GPU pass timings for the selected historical frame or live frame."""
        var slot = self.ring_slot(self.selected_frame)
        if slot >= 0:
            return Pointer[List[AaaGpuPassTiming], ImmAnyOrigin](
                unsafe_from_address=Int(Pointer(to=self.frames[slot].gpu_passes))
            )[unsafe_offset=0]
        return Pointer[List[AaaGpuPassTiming], ImmAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self.gpu_passes))
        )[unsafe_offset=0]

    def active_cpu_events(self) -> List[DisplayEvent]:
        """Returns CPU flamegraph events for the selected historical frame (if any) or live frame."""
        return self.active_cpu_events_ref().copy()

    def active_cpu_zone_names(self) -> List[String]:
        return self.active_cpu_zone_names_ref().copy()

    def active_gpu_passes(self) -> List[AaaGpuPassTiming]:
        return self.active_gpu_passes_ref().copy()

    def push_frame(
        mut self,
        cpu_ms: Float32,
        gpu_ms: Float32,
        pass_timings: List[AaaGpuPassTiming],
        aliasing: RgAliasingMetrics,
    ):
        """Records a live frame sample into the O(1) fixed ring buffer (capped to top-cost spans)."""
        if self.paused:
            return
        self.frame_counter += 1
        var safe_cpu = max(Float32(0.0), cpu_ms) if isfinite(cpu_ms) else Float32(0.0)
        var safe_gpu = max(Float32(0.0), gpu_ms) if isfinite(gpu_ms) else Float32(0.0)
        var sample = ProfilerFrameSample(self.frame_counter, safe_cpu, safe_gpu)
        sample.cpu_events = Self._select_top_spans(self.cpu_events)
        sample.cpu_zone_names = self.cpu_zone_names.copy()
        if len(pass_timings) > 0:
            self.gpu_passes = pass_timings.copy()
        sample.gpu_passes = self.gpu_passes.copy()

        if self.ring_count < PROF_HISTORY_CAP:
            if len(self.frames) < PROF_HISTORY_CAP:
                self.frames.append(sample^)
            else:
                var dst = (self.ring_head + self.ring_count) % PROF_HISTORY_CAP
                self.frames[dst] = sample^
            self.ring_count += 1
        else:
            # O(1) ring overwrite — zero list shifting!
            self.frames[self.ring_head] = sample^
            self.ring_head = (self.ring_head + 1) % PROF_HISTORY_CAP
            if self.selected_frame == 0:
                self.selected_frame = -1
            elif self.selected_frame > 0:
                self.selected_frame -= 1

        if aliasing.transient_resource_count > 0 or aliasing.unaliased_bytes > 0:
            self.aliasing = aliasing
        if self.pause_on_spike_ms > Float32(0.0) and safe_gpu >= self.pause_on_spike_ms:
            self.paused = True
            self.selected_frame = self.ring_count - 1

    def sync_render_graph_snapshot(
        mut self,
        resources: List[RgResourceDesc],
        passes: List[RgPassNode],
        barriers: List[RgBarrierRecord],
        aliasing: RgAliasingMetrics,
    ):
        """Copies compiled `AaaRenderGraph` transient intervals & sync2 barrier records."""
        self.rg_resources = resources.copy()
        self.rg_passes = passes.copy()
        self.rg_barriers = barriers.copy()
        self.aliasing = aliasing

    def set_cpu_flamegraph(mut self, events: List[DisplayEvent], zone_names: List[String]):
        self.cpu_events = events.copy()
        self.cpu_zone_names = zone_names.copy()

    def seed_canonical_if_empty(mut self, gpu_ms: Float32 = Float32(4.6)):
        """Seeds canonical `AaaRenderGraph` pass & VRAM aliasing telemetry when headless."""
        if len(self.gpu_passes) > 0 and len(self.rg_resources) > 0:
            return
        var scale = max(Float32(0.5), gpu_ms) / Float32(4.6)

        self.gpu_passes.clear()
        self.gpu_passes.append(AaaGpuPassTiming("VisBufferCull", UInt64(520_000), Float64(0.52 * scale)))
        self.gpu_passes.append(AaaGpuPassTiming("HzbPyramid", UInt64(310_000), Float64(0.31 * scale)))
        self.gpu_passes.append(AaaGpuPassTiming("VsmShadows", UInt64(1_150_000), Float64(1.15 * scale)))
        self.gpu_passes.append(AaaGpuPassTiming("DeferredLighting", UInt64(1_420_000), Float64(1.42 * scale)))
        self.gpu_passes.append(AaaGpuPassTiming("SvgfGiDenoise", UInt64(680_000), Float64(0.68 * scale)))
        self.gpu_passes.append(AaaGpuPassTiming("TsrPostTonemap", UInt64(520_000), Float64(0.52 * scale)))

        self.cpu_zone_names.clear()
        self.cpu_zone_names.append("ECS.Update")
        self.cpu_zone_names.append("Physics.Step")
        self.cpu_zone_names.append("Render.CullSubmit")
        self.cpu_zone_names.append("Studio.UiEmit")
        self.cpu_events.clear()
        self.cpu_events.append(DisplayEvent(0, 0, 0, Float32(0.0), Float32(0.65)))
        self.cpu_events.append(DisplayEvent(1, 0, 1, Float32(0.65), Float32(1.45)))
        self.cpu_events.append(DisplayEvent(2, 1, 0, Float32(1.45), Float32(2.35)))
        self.cpu_events.append(DisplayEvent(3, 0, 0, Float32(2.35), Float32(2.85)))

        self.rg_passes.clear()
        self.rg_passes.append(RgPassNode("VisBufferCull", 0))
        self.rg_passes.append(RgPassNode("HzbPyramid", 1))
        self.rg_passes.append(RgPassNode("VsmShadows", 0))
        self.rg_passes.append(RgPassNode("DeferredLighting", 0))
        self.rg_passes.append(RgPassNode("SvgfGiDenoise", 1))
        self.rg_passes.append(RgPassNode("TsrPostTonemap", 0))

        self.rg_resources.clear()
        var r0 = RgResourceDesc("VisBuffer64", 16 * 1024 * 1024, True, True)
        r0.first_pass = 0
        r0.last_pass = 3
        r0.aliased_offset_bytes = 0
        var r1 = RgResourceDesc("HzbMipChain", 8 * 1024 * 1024, True, True)
        r1.first_pass = 1
        r1.last_pass = 2
        r1.aliased_offset_bytes = 16 * 1024 * 1024
        var r2 = RgResourceDesc("VsmPageScratch", 12 * 1024 * 1024, True, True)
        r2.first_pass = 2
        r2.last_pass = 3
        r2.aliased_offset_bytes = 24 * 1024 * 1024
        var r3 = RgResourceDesc("SvgfHistoryTmp", 16 * 1024 * 1024, True, True)
        r3.first_pass = 4
        r3.last_pass = 5
        r3.aliased_offset_bytes = 0
        var r4 = RgResourceDesc("HdrColorBuffer", 16 * 1024 * 1024, True, True)
        r4.first_pass = 3
        r4.last_pass = 5
        r4.aliased_offset_bytes = 16 * 1024 * 1024
        self.rg_resources.append(r0^)
        self.rg_resources.append(r1^)
        self.rg_resources.append(r2^)
        self.rg_resources.append(r3^)
        self.rg_resources.append(r4^)

        self.rg_barriers.clear()
        self.rg_barriers.append(RgBarrierRecord(1, 0, 0x800, 0x100, 0x800, 0x20, True, True, 2, 5, False))
        self.rg_barriers.append(RgBarrierRecord(3, 0, 0x800, 0x100, 0x80, 0x20, False, True, 2, 5, False))
        self.rg_barriers.append(RgBarrierRecord(4, 3, 0x800, 0x100, 0x800, 0x20, True, True, 0, 1, True))
        self.rg_barriers.append(RgBarrierRecord(5, 4, 0x400, 0x100, 0x800, 0x20, False, True, 2, 5, False))

        self.aliasing = RgAliasingMetrics(
            68 * 1024 * 1024,
            36 * 1024 * 1024,
            32 * 1024 * 1024,
            Float32(32.0 / 68.0),
            5,
            len(self.rg_barriers),
        )

    def capture_baseline(mut self):
        var ls = self.latest_slot()
        if ls >= 0:
            ref last = self.frames[ls]
            self.baseline_cpu_ms = last.cpu_ms
            self.baseline_gpu_ms = last.gpu_ms
            self.has_baseline = True

    def identify_bottleneck(self) -> String:
        """Returns a concise summary of the heaviest GPU pass for agent handoff."""
        ref passes = self.active_gpu_passes_ref()
        if len(passes) == 0:
            return "No GPU pass timings captured yet"
        var best_i = 0
        var best_ms = passes[0].gpu_ms if isfinite(passes[0].gpu_ms) else Float64(0.0)
        for i in range(1, len(passes)):
            var gm = passes[i].gpu_ms if isfinite(passes[i].gpu_ms) else Float64(0.0)
            if gm > best_ms:
                best_ms = gm
                best_i = i
        ref p = passes[best_i]
        return (
            "Top GPU pass bottleneck: "
            + p.pass_name
            + " ("
            + _prof_fmt_2dp(p.gpu_ms)
            + " ms); VRAM aliasing saved "
            + _prof_fmt_1dp(Float32(self.aliasing.saved_bytes) / Float32(1024.0 * 1024.0))
            + " MiB ("
            + _prof_fmt_1dp(self.aliasing.savings_ratio * Float32(100.0))
            + "%)"
        )

    def total_gpu_pass_ms(self) -> Float64:
        var s = Float64(0.0)
        for i in range(len(self.gpu_passes)):
            s += self.gpu_passes[i].gpu_ms
        return s

    def to_breakdown_json(self) -> String:
        """Serializes live frame timings, GPU passes, VRAM aliasing & barriers for MCP v2."""
        var passes_s = String("[")
        for i in range(len(self.gpu_passes)):
            if i > 0:
                passes_s += ","
            passes_s += (
                '{"pass_name":'
                + json_quote(self.gpu_passes[i].pass_name)
                + ',"gpu_ns":'
                + String(self.gpu_passes[i].gpu_ns)
                + ',"gpu_ms":'
                + _prof_fmt_2dp(self.gpu_passes[i].gpu_ms)
                + "}"
            )
        passes_s += "]"

        var res_s = String("[")
        for i in range(len(self.rg_resources)):
            if i > 0:
                res_s += ","
            ref r = self.rg_resources[i]
            res_s += (
                '{"name":'
                + json_quote(r.name)
                + ',"size_bytes":'
                + String(r.size_bytes)
                + ',"first_pass":'
                + String(r.first_pass)
                + ',"last_pass":'
                + String(r.last_pass)
                + ',"aliased_offset_bytes":'
                + String(r.aliased_offset_bytes)
                + ',"is_image":'
                + ("true" if r.is_image else "false")
                + "}"
            )
        res_s += "]"

        var ls = self.latest_slot()
        var latest_cpu = self.frames[ls].cpu_ms if ls >= 0 else Float32(0.0)
        var latest_gpu = self.frames[ls].gpu_ms if ls >= 0 else Float32(self.total_gpu_pass_ms())
        return (
            '{"ok":true,"frame_count":'
            + String(self.ring_count)
            + ',"latest_cpu_ms":'
            + _prof_fmt_2dp(Float64(latest_cpu))
            + ',"latest_gpu_ms":'
            + _prof_fmt_2dp(Float64(latest_gpu))
            + ',"total_pass_gpu_ms":'
            + _prof_fmt_2dp(self.total_gpu_pass_ms())
            + ',"budget_hz":'
            + String(self.budget_hz)
            + ',"bottleneck":'
            + json_quote(self.identify_bottleneck())
            + ',"aliasing":{"unaliased_bytes":'
            + String(self.aliasing.unaliased_bytes)
            + ',"aliased_peak_bytes":'
            + String(self.aliasing.aliased_peak_bytes)
            + ',"saved_bytes":'
            + String(self.aliasing.saved_bytes)
            + ',"savings_ratio":'
            + _prof_fmt_2dp(Float64(self.aliasing.savings_ratio))
            + ',"transient_resource_count":'
            + String(self.aliasing.transient_resource_count)
            + ',"compiled_barrier_count":'
            + String(self.aliasing.compiled_barrier_count)
            + '},"gpu_passes":'
            + passes_s
            + ',"transient_resources":'
            + res_s
            + "}"
        )


def _pass_color(idx: Int) -> UInt32:
    var k = idx % 6
    if k == 0:
        return rgba8(56, 189, 248, 220)   # sky
    if k == 1:
        return rgba8(168, 85, 247, 220)   # violet
    if k == 2:
        return rgba8(251, 146, 60, 220)   # amber
    if k == 3:
        return rgba8(52, 211, 153, 220)   # emerald
    if k == 4:
        return rgba8(244, 114, 182, 220)  # pink
    return rgba8(96, 165, 250, 220)       # blue


def draw_profiler_panel(
    mut ui: UiContext,
    mut state: ProfilerPanelState,
    rect: RectF,
    theme: StudioTheme,
) -> ProfilerPanelAction:
    """Renders the docked CPU/GPU Flamegraph & `AaaRenderGraph` VRAM Aliasing Inspector."""
    var act = ProfilerPanelAction()
    if rect.w < Float32(120.0) or rect.h < Float32(90.0):
        return act^

    var dl_x = rect.x
    var dl_y = rect.y
    var mx = ui.mouse_x
    var my = ui.mouse_y
    var pressed = ui.mouse_pressed_l
    var font_slot = ui.font_slot

    ui.draw_list.push_clip(Int(rect.x), Int(rect.y), Int(rect.right()), Int(rect.bottom()))
    ui.draw_list.add_rect(rect.x, rect.y, rect.w, rect.h, theme.l0_canvas, Float32(0.0))

    # 1. Top Toolbar (26 px): Tabs + Pause + Budget + Baseline + Send to Agent
    var bar_h = Float32(26.0)
    ui.draw_list.add_rect(dl_x, dl_y, rect.w, bar_h, theme.l1_shell, Float32(0.0))
    ui.draw_list.add_line(dl_x, dl_y + bar_h, rect.right(), dl_y + bar_h, Float32(1.0), theme.border_subtle)

    var cx = dl_x + Float32(6.0)
    var by = dl_y + Float32(3.0)
    var bh = Float32(20.0)
    var tab_labels = List[String](capacity=3)
    tab_labels.append("Flamegraph")
    tab_labels.append("VRAM Aliasing")
    tab_labels.append("Barriers")
    for ti in range(3):
        var tw = Float32(76.0) if ti != 1 else Float32(92.0)
        var tr = RectF(cx, by, tw, bh)
        var active = state.active_tab == ti
        var hov = tr.contains(mx, my)
        var bg = theme.accent_soft if active else (theme.l3_hover if hov else theme.l2_card)
        var bdr = theme.accent_primary if active else theme.border_subtle
        ui.draw_list.add_rect_styled(tr.x, tr.y, tr.w, tr.h, bg, bdr, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER | UI_FLAG_TOP_BEVEL)
        _prof_draw_text(ui.draw_list, font_slot, ui.font, tab_labels[ti], tr.x + Float32(7.0), tr.y + Float32(4.0), Float32(11.0), theme.text_primary if active else theme.text_secondary)
        if hov and pressed:
            state.active_tab = ti
        cx += tw + Float32(4.0)

    # Pause/Live toggle
    var pause_r = RectF(cx + Float32(4.0), by, Float32(52.0), bh)
    var pause_hov = pause_r.contains(mx, my)
    ui.draw_list.add_rect_styled(
        pause_r.x, pause_r.y, pause_r.w, pause_r.h,
        theme.accent_soft if state.paused else (theme.l3_hover if pause_hov else theme.l2_card),
        theme.border_control, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
    )
    _prof_draw_text(ui.draw_list, font_slot, ui.font, "Paused" if state.paused else "Live", pause_r.x + Float32(7.0), pause_r.y + Float32(4.0), Float32(10.5), theme.text_primary)
    if pause_hov and pressed:
        state.paused = not state.paused
    cx = pause_r.right() + Float32(4.0)

    # Budget Hz toggle
    var hz_r = RectF(cx, by, Float32(46.0), bh)
    var hz_hov = hz_r.contains(mx, my)
    ui.draw_list.add_rect_styled(hz_r.x, hz_r.y, hz_r.w, hz_r.h, theme.l3_hover if hz_hov else theme.l2_card, theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
    _prof_draw_text(ui.draw_list, font_slot, ui.font, String(state.budget_hz) + "Hz", hz_r.x + Float32(7.0), hz_r.y + Float32(4.0), Float32(10.5), theme.text_secondary)
    if hz_hov and pressed:
        state.budget_hz = 120 if state.budget_hz == 60 else 60
    cx = hz_r.right() + Float32(4.0)

    # Capture Baseline toggle button
    if rect.right() - cx >= Float32(188.0):
        var bl_r = RectF(cx, by, Float32(62.0), bh)
        var bl_hov = bl_r.contains(mx, my)
        ui.draw_list.add_rect_styled(
            bl_r.x, bl_r.y, bl_r.w, bl_r.h,
            theme.accent_soft if state.has_baseline else (theme.l3_hover if bl_hov else theme.l2_card),
            theme.accent_primary if state.has_baseline else theme.border_subtle,
            Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER,
        )
        _prof_draw_text(ui.draw_list, font_slot, ui.font, "Baseline", bl_r.x + Float32(7.0), bl_r.y + Float32(4.0), Float32(10.5), theme.text_primary if state.has_baseline else theme.text_secondary)
        if bl_hov and pressed:
            state.capture_baseline()
            act.kind = PROF_ACT_CAPTURE_BASELINE
        cx = bl_r.right() + Float32(4.0)

    # Send Bottleneck to Gameplay Coder Agent button
    if rect.right() - cx >= Float32(120.0):
        var ag_w = Float32(116.0)
        var ag_r = RectF(rect.right() - ag_w - Float32(6.0), by, ag_w, bh)
        var ag_hov = ag_r.contains(mx, my)
        ui.draw_list.add_rect_styled(ag_r.x, ag_r.y, ag_r.w, ag_r.h, theme.l3_hover if ag_hov else theme.l2_card, theme.accent_primary, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
        _prof_draw_text(ui.draw_list, font_slot, ui.font, "Ask Agent Fix", ag_r.x + Float32(10.0), ag_r.y + Float32(4.0), Float32(10.5), theme.accent_primary)
        if ag_hov and pressed:
            act.kind = PROF_ACT_SEND_TO_AGENT
            act.bottleneck_summary = state.identify_bottleneck()

    # 2. 120-Frame Stacked CPU + GPU Bar Strip (height = 42 px)
    var strip_y = dl_y + bar_h + Float32(4.0)
    var strip_h = Float32(40.0)
    var strip_r = RectF(dl_x + Float32(6.0), strip_y, max(Float32(40.0), rect.w - Float32(12.0)), strip_h)
    ui.draw_list.add_rect_styled(strip_r.x, strip_r.y, strip_r.w, strip_r.h, theme.l1_shell, theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)

    var budget_ms = Float32(1000.0) / Float32(max(30, state.budget_hz))
    var max_ms = max(budget_ms * Float32(1.4), Float32(18.0))
    var budget_y = strip_r.bottom() - (budget_ms / max_ms) * (strip_r.h - Float32(4.0))
    ui.draw_list.add_line(strip_r.x + Float32(2.0), budget_y, strip_r.right() - Float32(2.0), budget_y, Float32(1.0), rgba8(250, 204, 21, 160))

    var nf = state.ring_count
    if nf > 0:
        var col_w = max(Float32(1.5), (strip_r.w - Float32(4.0)) / Float32(PROF_HISTORY_CAP))
        for fi in range(nf):
            var rslot = state.ring_slot(fi)
            if rslot < 0:
                continue
            ref fr = state.frames[rslot]
            var bx = strip_r.x + Float32(2.0) + Float32(PROF_HISTORY_CAP - nf + fi) * col_w
            var gpu_h = min(strip_r.h - Float32(4.0), (fr.gpu_ms / max_ms) * (strip_r.h - Float32(4.0)))
            var cpu_h = min(strip_r.h - Float32(4.0) - gpu_h, (fr.cpu_ms / max_ms) * (strip_r.h - Float32(4.0)))
            var is_sel = fi == state.selected_frame
            var gcol = rgba8(250, 204, 21, 240) if is_sel else (rgba8(52, 211, 153, 210) if fr.gpu_ms <= budget_ms else rgba8(248, 113, 113, 225))
            ui.draw_list.add_rect(bx, strip_r.bottom() - Float32(2.0) - gpu_h, max(Float32(1.0), col_w - Float32(0.5)), gpu_h, gcol, Float32(0.0))
            if cpu_h > Float32(0.5):
                ui.draw_list.add_rect(bx, strip_r.bottom() - Float32(2.0) - gpu_h - cpu_h, max(Float32(1.0), col_w - Float32(0.5)), cpu_h, rgba8(96, 165, 250, 175), Float32(0.0))
            if pressed and strip_r.contains(mx, my) and mx >= bx and mx < bx + col_w:
                state.selected_frame = fi

    # 3. Synchronized Tab Body
    var body_y = strip_r.bottom() + Float32(6.0)
    var body_h = max(Float32(24.0), rect.bottom() - body_y - Float32(6.0))
    var body_r = RectF(dl_x + Float32(6.0), body_y, max(Float32(40.0), rect.w - Float32(12.0)), body_h)
    ui.draw_list.add_rect_styled(body_r.x, body_r.y, body_r.w, body_r.h, theme.l1_shell, theme.border_subtle, Float32(4.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)

    if state.active_tab == PROF_TAB_FLAMEGRAPH:
        # Zero-copy multi-lane flamegraph: borrows ring-buffered CPU/GPU spans with zero per-tick
        # list cloning, supports horizontal mouse drag pan, wheel/button zoom, and hover tooltips.
        var label_w = Float32(66.0)
        var track_x = body_r.x + label_w
        var track_w = max(Float32(40.0), body_r.w - label_w - Float32(8.0))
        var row_h = Float32(13.0)

        # Pass 1: Zero-copy scan of time bounds and max stack depths (NaN/Inf-hardened)
        var total_gpu = Float64(0.0)
        var cpu_span_max = Float32(0.5)
        var max_depth_main = 0
        var max_worker_tid = 0
        var max_depth_worker = 0
        ref scan_gpu = state.active_gpu_passes_ref()
        for pi in range(len(scan_gpu)):
            var gm = scan_gpu[pi].gpu_ms
            if isfinite(gm) and gm > Float64(0.0):
                total_gpu += gm
        cpu_span_max = Float32(max(Float64(0.5), total_gpu)) if isfinite(total_gpu) else Float32(0.5)
        ref scan_cpu = state.active_cpu_events_ref()
        for ci in range(len(scan_cpu)):
            ref ev = scan_cpu[ci]
            if isfinite(ev.end_ms) and ev.end_ms > cpu_span_max:
                cpu_span_max = ev.end_ms
            if ev.lane == 0:
                if ev.depth > max_depth_main:
                    max_depth_main = ev.depth
            else:
                if ev.lane > max_worker_tid:
                    max_worker_tid = ev.lane
                if ev.depth > max_depth_worker:
                    max_depth_worker = ev.depth
        cpu_span_max = max(Float32(1.0), cpu_span_max) if isfinite(cpu_span_max) else Float32(1.0)

        # Pass 2: Interactive zoom buttons, wheel zoom, and horizontal mouse drag pan (`flame_pan_ms`)
        var zctrl_y = body_r.y + Float32(3.0)
        var zctrl_h = Float32(15.0)
        var zout_r = RectF(body_r.right() - Float32(78.0), zctrl_y, Float32(22.0), zctrl_h)
        var zin_r = RectF(body_r.right() - Float32(53.0), zctrl_y, Float32(22.0), zctrl_h)
        var zrst_r = RectF(body_r.right() - Float32(28.0), zctrl_y, Float32(22.0), zctrl_h)
        var hit_zctrl = zout_r.contains(mx, my) or zin_r.contains(mx, my) or zrst_r.contains(mx, my)

        var cur_zoom = max(Float32(1.0), min(Float32(64.0), state.flame_zoom)) if isfinite(state.flame_zoom) else Float32(1.0)
        var safe_pan = max(Float32(0.0), state.flame_pan_ms) if isfinite(state.flame_pan_ms) else Float32(0.0)
        state.flame_zoom = cur_zoom
        state.flame_pan_ms = safe_pan
        var cur_dur = max(Float32(1.0e-5), cpu_span_max / cur_zoom)
        var cur_max_pan = max(Float32(0.0), cpu_span_max - cur_dur)
        var cur_start = min(cur_max_pan, safe_pan)

        ui.draw_list.add_rect(zout_r.x, zout_r.y, zout_r.w, zout_r.h, theme.l2_card, Float32(2.0))
        _prof_draw_text(ui.draw_list, font_slot, ui.font, "-", zout_r.x + Float32(8.0), zout_r.y + Float32(2.0), Float32(10.0), theme.text_primary)
        if pressed and zout_r.contains(mx, my):
            state.set_flame_window(cur_zoom * Float32(0.5), cur_start)
        ui.draw_list.add_rect(zin_r.x, zin_r.y, zin_r.w, zin_r.h, theme.l2_card, Float32(2.0))
        _prof_draw_text(ui.draw_list, font_slot, ui.font, "+", zin_r.x + Float32(7.0), zin_r.y + Float32(2.0), Float32(10.0), theme.text_primary)
        if pressed and zin_r.contains(mx, my):
            state.set_flame_window(cur_zoom * Float32(2.0), cur_start)
        ui.draw_list.add_rect(zrst_r.x, zrst_r.y, zrst_r.w, zrst_r.h, theme.l2_card, Float32(2.0))
        _prof_draw_text(ui.draw_list, font_slot, ui.font, "1x", zrst_r.x + Float32(5.0), zrst_r.y + Float32(2.0), Float32(9.0), theme.text_secondary)
        if pressed and zrst_r.contains(mx, my):
            state.reset_flame_window()

        var track_r = RectF(track_x, body_r.y + Float32(18.0), track_w, max(Float32(20.0), body_r.h - Float32(22.0)))
        if track_r.contains(mx, my) and not hit_zctrl and isfinite(ui.mouse_wheel) and ui.mouse_wheel != Float32(0.0):
            var old_z = max(Float32(1.0), min(Float32(64.0), state.flame_zoom)) if isfinite(state.flame_zoom) else Float32(1.0)
            var z_fac = Float32(1.25) if ui.mouse_wheel > Float32(0.0) else Float32(0.8)
            var new_z = max(Float32(1.0), min(Float32(64.0), old_z * z_fac))
            var rel_u = max(Float32(0.0), min(Float32(1.0), (mx - track_x) / track_w))
            var t_anchor = cur_start + rel_u * cur_dur
            var new_dur = max(Float32(1.0e-5), cpu_span_max / new_z)
            var new_pan = min(max(Float32(0.0), cpu_span_max - new_dur), max(Float32(0.0), t_anchor - rel_u * new_dur))
            state.set_flame_window(new_z, new_pan)

        if not ui.mouse_down_l:
            state.is_panning_flame = False
        if pressed and track_r.contains(mx, my) and not hit_zctrl:
            state.is_panning_flame = True
        if state.is_panning_flame and ui.mouse_down_l and isfinite(ui.mouse_delta_x) and ui.mouse_delta_x != Float32(0.0):
            var z_now = max(Float32(1.0), min(Float32(64.0), state.flame_zoom)) if isfinite(state.flame_zoom) else Float32(1.0)
            var dur_now = max(Float32(1.0e-5), cpu_span_max / z_now)
            var mp_now = max(Float32(0.0), cpu_span_max - dur_now)
            var d_ms = -(ui.mouse_delta_x / track_w) * dur_now
            var base_pan = max(Float32(0.0), state.flame_pan_ms) if isfinite(state.flame_pan_ms) else Float32(0.0)
            var next_pan = min(mp_now, max(Float32(0.0), base_pan + d_ms))
            state.set_flame_window(z_now, next_pan)

        var zoom = max(Float32(1.0), min(Float32(64.0), state.flame_zoom)) if isfinite(state.flame_zoom) else Float32(1.0)
        var view_dur_ms = max(Float32(1.0e-5), cpu_span_max / zoom)
        var max_pan = max(Float32(0.0), cpu_span_max - view_dur_ms)
        var raw_pan = max(Float32(0.0), state.flame_pan_ms) if isfinite(state.flame_pan_ms) else Float32(0.0)
        var view_start_ms = min(max_pan, raw_pan)
        var view_end_ms = view_start_ms + view_dur_ms
        var frame_ref_ms = max(Float32(0.001), cpu_span_max)

        # Pass 3: Zero-copy draw of CPU Main, Worker Threads, and GPU Pass lanes
        var main_y = body_r.y + Float32(20.0)
        var main_rows = min(6, max_depth_main + 1)
        var main_h = Float32(main_rows) * row_h + Float32(4.0)
        var worker_y = main_y + main_h + Float32(4.0)
        var worker_h = (Float32(min(4, max_depth_worker + 1)) * row_h + Float32(4.0)) if max_worker_tid > 0 else Float32(0.0)
        var lane_h = Float32(18.0)
        var gpu_y = worker_y + (worker_h + Float32(4.0) if worker_h > Float32(0.0) else Float32(0.0))
        var hover_tip = String("")

        ref cur_cpu_events = state.active_cpu_events_ref()
        ref cur_zone_names = state.active_cpu_zone_names_ref()
        ref cur_gpu_passes = state.active_gpu_passes_ref()

        # Lane 1: CPU Main (true depth stacking: depth 0..max_depth_main)
        _prof_draw_text(ui.draw_list, font_slot, ui.font, "CPU Main", body_r.x + Float32(6.0), main_y + Float32(2.0), Float32(10.0), theme.text_secondary)
        for ci in range(len(cur_cpu_events)):
            ref ev = cur_cpu_events[ci]
            if ev.lane != 0 or not isfinite(ev.start_ms) or not isfinite(ev.end_ms) or ev.end_ms <= view_start_ms or ev.start_ms >= view_end_ms:
                continue
            var cl_s = max(ev.start_ms, view_start_ms)
            var cl_e = min(ev.end_ms, view_end_ms)
            var sx = track_x + ((cl_s - view_start_ms) / view_dur_ms) * track_w
            var sw = max(Float32(3.0), ((cl_e - cl_s) / view_dur_ms) * track_w - Float32(1.0))
            var d_clamped = min(5, max(0, ev.depth))
            var sy = main_y + Float32(d_clamped) * row_h
            var zname = cur_zone_names[ev.zone] if (ev.zone >= 0 and ev.zone < len(cur_zone_names)) else ("zone#" + String(ev.zone))
            ui.draw_list.add_rect(sx, sy, sw, row_h - Float32(1.5), _pass_color(ev.zone), Float32(2.0))
            if sw >= Float32(34.0):
                _prof_draw_text(ui.draw_list, font_slot, ui.font, zname, sx + Float32(3.0), sy + Float32(1.0), Float32(9.0), rgba8(15, 23, 42, 245))
            if RectF(sx, sy, sw, row_h - Float32(1.5)).contains(mx, my):
                var dur_ms = max(Float32(0.0), ev.end_ms - ev.start_ms)
                var pct = min(Float32(100.0), (dur_ms / frame_ref_ms) * Float32(100.0))
                hover_tip = (
                    zname
                    + " | lane=CPU Main | depth="
                    + String(ev.depth)
                    + " | "
                    + _prof_fmt_2dp(Float64(dur_ms))
                    + " ms ("
                    + _prof_fmt_1dp(pct)
                    + "% of frame)"
                )

        # Lane 2: Worker Threads (thread > 0, true depth stacking)
        if max_worker_tid > 0:
            _prof_draw_text(ui.draw_list, font_slot, ui.font, "Workers", body_r.x + Float32(6.0), worker_y + Float32(2.0), Float32(10.0), theme.text_secondary)
            for ci in range(len(cur_cpu_events)):
                ref ev = cur_cpu_events[ci]
                if ev.lane <= 0 or not isfinite(ev.start_ms) or not isfinite(ev.end_ms) or ev.end_ms <= view_start_ms or ev.start_ms >= view_end_ms:
                    continue
                var cl_s = max(ev.start_ms, view_start_ms)
                var cl_e = min(ev.end_ms, view_end_ms)
                var sx = track_x + ((cl_s - view_start_ms) / view_dur_ms) * track_w
                var sw = max(Float32(3.0), ((cl_e - cl_s) / view_dur_ms) * track_w - Float32(1.0))
                var d_clamped = min(3, max(0, ev.depth))
                var sy = worker_y + Float32(d_clamped) * row_h
                var zname = cur_zone_names[ev.zone] if (ev.zone >= 0 and ev.zone < len(cur_zone_names)) else ("zone#" + String(ev.zone))
                ui.draw_list.add_rect(sx, sy, sw, row_h - Float32(1.5), _pass_color(ev.zone + ev.lane), Float32(2.0))
                if sw >= Float32(34.0):
                    _prof_draw_text(ui.draw_list, font_slot, ui.font, zname, sx + Float32(3.0), sy + Float32(1.0), Float32(9.0), rgba8(15, 23, 42, 245))
                if RectF(sx, sy, sw, row_h - Float32(1.5)).contains(mx, my):
                    var dur_ms = max(Float32(0.0), ev.end_ms - ev.start_ms)
                    var pct = min(Float32(100.0), (dur_ms / frame_ref_ms) * Float32(100.0))
                    hover_tip = (
                        zname
                        + " | lane=Worker#"
                        + String(ev.lane)
                        + " | depth="
                        + String(ev.depth)
                        + " | "
                        + _prof_fmt_2dp(Float64(dur_ms))
                        + " ms ("
                        + _prof_fmt_1dp(pct)
                        + "% of frame)"
                    )

        # Lane 3: GPU Pass lane
        _prof_draw_text(ui.draw_list, font_slot, ui.font, "GPU Pass", body_r.x + Float32(6.0), gpu_y + Float32(3.0), Float32(10.0), theme.text_secondary)
        if len(cur_gpu_passes) == 0:
            _prof_draw_text(
                ui.draw_list, font_slot, ui.font,
                "No live VkQueryPool GPU pass timings yet (headless/software or waiting for GPU query)",
                track_x, gpu_y + Float32(3.0), Float32(9.5), theme.text_muted,
            )
        else:
            var g_cursor_ms = Float32(0.0)
            for pi in range(len(cur_gpu_passes)):
                ref gp = cur_gpu_passes[pi]
                var safe_gms = Float32(gp.gpu_ms) if (isfinite(gp.gpu_ms) and gp.gpu_ms > Float64(0.0)) else Float32(0.0)
                var gp_s = g_cursor_ms
                var gp_e = g_cursor_ms + safe_gms
                g_cursor_ms = gp_e
                if gp_e <= view_start_ms or gp_s >= view_end_ms:
                    continue
                var cl_s = max(gp_s, view_start_ms)
                var cl_e = min(gp_e, view_end_ms)
                var gx = track_x + ((cl_s - view_start_ms) / view_dur_ms) * track_w
                var pw = max(Float32(4.0), ((cl_e - cl_s) / view_dur_ms) * track_w - Float32(1.5))
                ui.draw_list.add_rect(gx, gpu_y, pw, lane_h, _pass_color(pi), Float32(3.0))
                if pw >= Float32(42.0):
                    _prof_draw_text(ui.draw_list, font_slot, ui.font, gp.pass_name, gx + Float32(3.0), gpu_y + Float32(3.0), Float32(9.5), rgba8(15, 23, 42, 245))
                if RectF(gx, gpu_y, pw, lane_h).contains(mx, my):
                    var pct = min(Float32(100.0), (Float32(gp.gpu_ms) / frame_ref_ms) * Float32(100.0))
                    hover_tip = (
                        gp.pass_name
                        + " | lane=GPU | depth=0 | "
                        + _prof_fmt_2dp(gp.gpu_ms)
                        + " ms ("
                        + _prof_fmt_1dp(pct)
                        + "% of frame)"
                    )

        state.hovered_span_tooltip = hover_tip
        if state.hovered_span_tooltip.byte_length() > 0:
            var tip_w = min(body_r.w - Float32(16.0), Float32(state.hovered_span_tooltip.byte_length()) * Float32(5.6) + Float32(14.0))
            var tip_x = min(body_r.right() - tip_w - Float32(4.0), max(body_r.x + Float32(4.0), mx + Float32(8.0)))
            var tip_y = max(body_r.y + Float32(2.0), my - Float32(22.0))
            ui.draw_list.add_rect_styled(tip_x, tip_y, tip_w, Float32(18.0), theme.l2_card, theme.accent_primary, Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
            _prof_draw_text(ui.draw_list, font_slot, ui.font, state.hovered_span_tooltip, tip_x + Float32(6.0), tip_y + Float32(3.0), Float32(9.5), theme.text_primary)

        if gpu_y + Float32(24.0) < body_r.bottom():
            var footer = state.identify_bottleneck()
            var sel_slot = state.ring_slot(state.selected_frame)
            var lat_slot = state.latest_slot()
            if sel_slot >= 0:
                ref sfr = state.frames[sel_slot]
                var updated_footer = "Frame #" + String(sfr.frame_index) + " CPU " + _prof_fmt_1dp(sfr.cpu_ms) + "ms | GPU " + _prof_fmt_1dp(sfr.gpu_ms) + "ms — " + footer
                footer = updated_footer^
            elif state.has_baseline and lat_slot >= 0:
                ref lfr = state.frames[lat_slot]
                var d_gpu = lfr.gpu_ms - state.baseline_gpu_ms
                footer += " | vs base " + ("+" if d_gpu >= Float32(0.0) else "") + _prof_fmt_1dp(d_gpu) + "ms"
            _prof_draw_text(ui.draw_list, font_slot, ui.font, footer, body_r.x + Float32(6.0), gpu_y + Float32(22.0), Float32(10.0), theme.text_primary)

    elif state.active_tab == PROF_TAB_VRAM_ALIASING:
        # X = pass index (0..N-1), Y = aliased transient heap offset (0..aliased_peak_bytes)
        var hdr = (
            "OffsetAllocator Transient VRAM: Peak "
            + _prof_fmt_1dp(Float32(state.aliasing.aliased_peak_bytes) / Float32(1048576.0))
            + " MiB vs Unaliased "
            + _prof_fmt_1dp(Float32(state.aliasing.unaliased_bytes) / Float32(1048576.0))
            + " MiB (Saved "
            + _prof_fmt_1dp(state.aliasing.savings_ratio * Float32(100.0))
            + "%)"
        )
        _prof_draw_text(ui.draw_list, font_slot, ui.font, hdr, body_r.x + Float32(6.0), body_r.y + Float32(4.0), Float32(10.5), theme.text_primary)
        var mat_x = body_r.x + Float32(8.0)
        var mat_y = body_r.y + Float32(22.0)
        var mat_w = max(Float32(40.0), body_r.w - Float32(16.0))
        var mat_h = max(Float32(20.0), body_r.h - Float32(28.0))
        var n_pass = max(1, len(state.rg_passes))
        var peak = max(1, state.aliasing.aliased_peak_bytes)
        for ri in range(len(state.rg_resources)):
            ref rr = state.rg_resources[ri]
            if not rr.transient or rr.size_bytes <= 0:
                continue
            var x0 = mat_x + (Float32(max(0, rr.first_pass)) / Float32(n_pass)) * mat_w
            var x1 = mat_x + (Float32(min(n_pass, max(rr.first_pass + 1, rr.last_pass + 1))) / Float32(n_pass)) * mat_w
            var y0 = mat_y + (Float32(rr.aliased_offset_bytes) / Float32(peak)) * mat_h
            var rh = max(Float32(6.0), (Float32(rr.size_bytes) / Float32(peak)) * mat_h - Float32(1.0))
            ui.draw_list.add_rect_styled(x0, y0, max(Float32(8.0), x1 - x0 - Float32(1.5)), rh, _pass_color(ri), theme.border_strong, Float32(3.0), Float32(1.0), Float32(1.0), UI_FLAG_BORDER)
            if x1 - x0 >= Float32(50.0) and rh >= Float32(12.0):
                _prof_draw_text(ui.draw_list, font_slot, ui.font, rr.name, x0 + Float32(4.0), y0 + Float32(2.0), Float32(9.5), rgba8(15, 23, 42, 245))
    else:
        # Sync2 Barriers list
        var row_y = body_r.y + Float32(5.0)
        for bi in range(len(state.rg_barriers)):
            if row_y + Float32(16.0) > body_r.bottom():
                break
            ref br = state.rg_barriers[bi]
            var line = (
                "Pass #"
                + String(br.pass_index)
                + " res="
                + String(br.resource_id)
                + (" [ALIAS]" if br.is_aliasing_barrier else "")
                + (" [ASYNC_HANDOFF]" if br.cross_queue_handoff else "")
                + " layout "
                + String(br.old_layout)
                + "->"
                + String(br.new_layout)
            )
            _prof_draw_text(ui.draw_list, font_slot, ui.font, line, body_r.x + Float32(8.0), row_y, Float32(10.0), theme.text_secondary)
            row_y += Float32(16.0)

    ui.draw_list.pop_clip()
    return act^
