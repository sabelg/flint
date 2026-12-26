"""Combat timeline interaction in viewport pixels, consolidated onto `TimelinePanelState`."""
from flint.anim.combat_timing import CombatTiming
from flint.platform.input import InputState
from flint.studio.timeline_panel import TimelinePanelState


struct CombatTimeline(Movable):
    var left: Int
    var right: Int
    var top: Int
    var lane: Int
    var selected: Int
    var dragging: Int
    var changed: Bool
    var timeline: TimelinePanelState

    def __init__(out self, left: Int, right: Int, top: Int, lane: Int, source_path: String = ""):
        self.left = left
        self.right = right
        self.top = top
        self.lane = lane
        self.selected = 0
        self.dragging = -1
        self.changed = False
        self.timeline = TimelinePanelState("CombatTiming", 60, Float32(2.0))
        self.timeline.combat_source_path = source_path

    def bind_preset(mut self, timing: CombatTiming, source_path: String = ""):
        """Binds `timing` (and optional `.json` path for two-way write-back) through `TimelinePanelState`."""
        self.timeline.bind_combat_timing(timing, source_path)

    def save_preset(self, path_override: String = "") -> Bool:
        """Persists edited combat markers via `TimelinePanelState.save_combat_timing_json`."""
        return self.timeline.save_combat_timing_json(path_override)

    def x(self, timing: CombatTiming, frame: Float32) -> Int:
        if timing.end <= 0 or self.right <= self.left:
            return self.left
        return self.left + Int(
            min(Float32(timing.end), max(Float32(0), frame))
            / Float32(timing.end)
            * Float32(self.right - self.left)
            + 0.5
        )

    def row(self, index: Int) -> Int:
        return self.top + self.lane * index

    def input(
        mut self, mut timing: CombatTiming, inp: InputState, x: Int, y: Int
    ) -> Int:
        """Return the frame to preview, or -1. Delegates marker edits through `TimelinePanelState`."""
        self.changed = False
        self.timeline.bind_combat_timing(timing)
        if inp.key_pressed(258):
            self.selected = (self.selected + 1) % 3
        self.timeline.combat_selected_marker = self.selected
        var nudge = Int(inp.key_pressed(262)) - Int(inp.key_pressed(263))
        var target = -1
        if nudge:
            target = timing.marker(self.selected) + nudge
        if (
            self.lane > 0
            and self.right > self.left
            and inp.mouse_pressed(0)
            and x >= self.left - 6
            and x <= self.right + 6
            and y >= self.top - self.lane // 2
            and y < self.row(3) + self.lane // 2
        ):
            self.dragging = (y - self.top + self.lane // 2) // self.lane
            if self.dragging < 3:
                self.selected = self.dragging
                self.timeline.combat_selected_marker = self.selected
        if not inp.mouse_down(0) and not inp.mouse_pressed(0):
            self.dragging = -1
        if self.dragging >= 0:
            if self.right <= self.left or timing.end <= 0:
                self.dragging = -1
            else:
                target = max(
                    0,
                    min(
                        timing.end,
                        Int(
                            Float32(x - self.left)
                            * Float32(timing.end)
                            / Float32(self.right - self.left)
                            + 0.5
                        ),
                    ),
                )
                if self.dragging == 3:
                    self.timeline.playhead_sec = Float32(target) / Float32(max(1, timing.fps))
                    return target
        if nudge or self.dragging >= 0:
            var before = timing.marker(self.selected)
            self.timeline.begin_timeline_tx("Combat Marker Edit")
            _ = self.timeline.move_combat_marker(self.selected, target)
            self.timeline.sync_to_combat_timing(timing)
            # Preserve exact edge clamp if caller's `CombatTiming` uses tighter bounds
            timing.move_marker(self.selected, target)
            self.timeline.bind_combat_timing(timing)
            self.changed = timing.marker(self.selected) != before
            return timing.marker(self.selected)
        return -1
