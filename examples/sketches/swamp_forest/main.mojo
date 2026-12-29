"""Swamp Forest (`《沼泽森林》`) — Pure-Mojo 1.2 Native Vulkan Showcase (`examples/sketches/swamp_forest/main.mojo`).

Usage:
  Interactive Vulkan window (39s choreographed tour; hold WASD to explore freely):
    bash tools/flint.sh sketch examples/sketches/swamp_forest/main.mojo

  Multi-keyframe Vulkan verification shots matching the 4 reference video beats
  (`swamp_01s.png`, `swamp_12s.png`, `swamp_27s.png`, `swamp_37s.png`):
    /tmp/flint-swamp-forest --swamp-shots /tmp/swamp_shots
"""
from std.collections import List
from std.sys import argv
from flint.platform.os import make_dirs
from flint.sketch import Stage3D

from scene import (
    TOUR_DURATION_SEC,
    build_swamp_scene,
    update_swamp_frame,
)


def main() raises:
    var args = argv()
    var shots_dir = String("")
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--swamp-shots" and i + 1 < len(args):
            shots_dir = String(args[i + 1])
            i += 2
            continue
        i += 1

    var headless = shots_dir.byte_length() > 0
    var stage = Stage3D(
        "Swamp Forest",
        width=1280,
        height=720,
        mood="golden_hour",
        headless=headless,
    )
    var state = build_swamp_scene(stage)

    if shots_dir.byte_length() > 0:
        _ = make_dirs(shots_dir)
        for _ in range(30):
            _ = stage.step(Float32(1.0 / 30.0))
        var times: List[Float32] = [Float32(1.0), Float32(12.0), Float32(27.0), Float32(37.0)]
        var names: List[String] = ["swamp_01s.png", "swamp_12s.png", "swamp_27s.png", "swamp_37s.png"]
        for k in range(len(times)):
            # Step several frames at each timestamp so spring-damped collision reeds settle into bent pose
            for _ in range(12):
                update_swamp_frame(stage, state, times[k], Float32(0.05), True)
                _ = stage.step(Float32(1.0 / 30.0))
            var out_path = shots_dir + "/" + names[k]
            var ok = stage.capture_shot(out_path)
            print("[swamp_forest] shot", names[k], "t=", times[k], "ok=", ok)
        return

    var t = Float32(0.0)
    var dt = Float32(1.0 / 60.0)
    while stage.step(dt):
        t += dt
        if t > TOUR_DURATION_SEC:
            t -= TOUR_DURATION_SEC
        update_swamp_frame(stage, state, t, dt, True)
