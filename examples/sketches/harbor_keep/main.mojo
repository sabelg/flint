"""Medieval Harbor Keep — Pure-Mojo 1.2 Vulkan & WebGPU Gallery Showcase
(`examples/sketches/harbor_keep/main.mojo`).

Usage:
  Flint Art Gallery / native interactive window:
    bash tools/flint.sh sketch examples/sketches/harbor_keep/main.mojo

  Multi-keyframe Vulkan verification shots (`harbor_00s.png`, `harbor_04s.png`, `harbor_08s.png`):
    /tmp/flint-harbor-keep --harbor-shots /tmp/harbor_shots

  Full 9-second PNG frame sequence (`frame_0000.png`..):
    /tmp/flint-harbor-keep --harbor-frames /tmp/harbor_frames --fps 24
"""
from std.collections import List
from std.sys import argv
from flint.core.math import Vec3
from flint.platform.os import make_dirs
from flint.sketch import Stage3D

from scene import (
    DOLLY_DURATION_SEC,
    apply_dolly_frame,
    build_harbor_scene,
)


def _pad4(n: Int) -> String:
    var s = String(n)
    while s.byte_length() < 4:
        s = String("0", s)
    return s^


def _parse_int(s: String, fallback: Int) -> Int:
    try:
        return Int(s)
    except:
        return fallback


def main() raises:
    var args = argv()
    var shots_dir = String("")
    var tour_dir = String("")
    var frames_dir = String("")
    var fps = 24
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--harbor-shots" and i + 1 < len(args):
            shots_dir = String(args[i + 1])
            i += 2
            continue
        if a == "--tour-shots" and i + 1 < len(args):
            tour_dir = String(args[i + 1])
            i += 2
            continue
        if a == "--harbor-frames" and i + 1 < len(args):
            frames_dir = String(args[i + 1])
            i += 2
            continue
        if a == "--fps" and i + 1 < len(args):
            fps = max(1, min(60, _parse_int(String(args[i + 1]), 24)))
            i += 2
            continue
        i += 1

    var custom_headless = (shots_dir.byte_length() > 0) or (tour_dir.byte_length() > 0) or (frames_dir.byte_length() > 0)
    var stage = Stage3D(
        "Harbor Keep",
        width=1280,
        height=720,
        mood="golden_hour",
        headless=custom_headless,
    )
    var state = build_harbor_scene(stage)

    if shots_dir.byte_length() > 0:
        _ = make_dirs(shots_dir)
        for _ in range(45):
            _ = stage.step(Float32(1.0 / 30.0))
        var times = List[Float32]()
        var names = List[String]()
        times.append(Float32(0.0)); names.append(String("harbor_00s.png"))
        times.append(Float32(4.5)); names.append(String("harbor_04s.png"))
        times.append(Float32(8.5)); names.append(String("harbor_08s.png"))
        for k in range(len(times)):
            apply_dolly_frame(stage, state, times[k])
            var out_path = shots_dir + "/" + names[k]
            var ok = stage.capture_shot(out_path)
            print("[harbor_keep] shot", names[k], "t=", times[k], "ok=", ok)
        return

    if tour_dir.byte_length() > 0:
        _ = make_dirs(tour_dir)
        for _ in range(30):
            _ = stage.step(Float32(1.0 / 30.0))
        var eyes = List[Vec3]()
        var targets = List[Vec3]()
        var names = List[String]()
        var shots = List[Int]()
        # 1. Pier & Hanseatic Crane (eye-level)
        eyes.append(Vec3(Float32(-5.5), Float32(3.38), Float32(19.6)))
        targets.append(Vec3(Float32(7.0), Float32(4.2), Float32(15.2)))
        names.append(String("d1_pier_crane.png")); shots.append(1)
        # 2. Seafront Quay & Fishmarket
        eyes.append(Vec3(Float32(8.8), Float32(3.35), Float32(10.5)))
        targets.append(Vec3(Float32(4.5), Float32(3.1), Float32(-6.0)))
        names.append(String("d2_quay_fishmarket.png")); shots.append(2)
        # 3. Shipwright's Slipway & Viking Hull Skeleton
        eyes.append(Vec3(Float32(3.4), Float32(3.32), Float32(-8.2)))
        targets.append(Vec3(Float32(-1.4), Float32(2.6), Float32(-14.2)))
        names.append(String("d3_shipwright_yard.png")); shots.append(3)
        # 4. Market Square (Well, Guildhall, Tavern, Blacksmith Forge)
        eyes.append(Vec3(Float32(19.4), Float32(5.90), Float32(16.8)))
        targets.append(Vec3(Float32(28.5), Float32(6.5), Float32(12.2)))
        names.append(String("d4_market_square.png")); shots.append(4)
        # 4b. Market Square looking toward Tavern & Well
        eyes.append(Vec3(Float32(27.0), Float32(5.90), Float32(10.2)))
        targets.append(Vec3(Float32(24.0), Float32(6.2), Float32(21.5)))
        names.append(String("d4b_tavern_well.png")); shots.append(4)
        # 5. Stepped Grande Rue & St. Jude's Cliffside Chapel
        eyes.append(Vec3(Float32(21.2), Float32(8.35), Float32(-5.2)))
        targets.append(Vec3(Float32(15.5), Float32(11.8), Float32(-22.0)))
        names.append(String("d5_grande_rue_chapel.png")); shots.append(5)
        # 6. Barbican Gatehouse Archway looking into Castle Inner Bailey
        eyes.append(Vec3(Float32(15.5), Float32(19.30), Float32(-45.2)))
        targets.append(Vec3(Float32(15.5), Float32(19.8), Float32(-58.0)))
        names.append(String("d6a_gatehouse_arch.png")); shots.append(6)
        # 6b. Inside Castle Inner Bailey Courtyard (Barracks, Keep, Archery Butts, Banners)
        eyes.append(Vec3(Float32(20.5), Float32(19.30), Float32(-56.8)))
        targets.append(Vec3(Float32(4.0), Float32(21.0), Float32(-60.5)))
        names.append(String("d6b_castle_bailey.png")); shots.append(6)
        # 7. Castle Chemin de Ronde Battlement Panorama overlooking Town & Bay!
        eyes.append(Vec3(Float32(5.6), Float32(26.25), Float32(-54.6)))
        targets.append(Vec3(Float32(6.5), Float32(7.0), Float32(12.0)))
        names.append(String("d7_battlement_vista.png")); shots.append(7)
        for k in range(len(eyes)):
            stage.set_camera(eyes[k], targets[k], fov_deg=Float32(56.0))
            _ = stage.step(Float32(1.0 / 30.0))
            var out_path = tour_dir + "/" + names[k]
            var ok = stage.capture_shot(out_path)
            print("[harbor_keep] tour shot", names[k], "ok=", ok)
        _ = shots
        return

    if frames_dir.byte_length() > 0:
        _ = make_dirs(frames_dir)
        for _ in range(45):
            _ = stage.step(Float32(1.0 / 30.0))
        var total = Int(DOLLY_DURATION_SEC * Float32(fps))
        for f in range(total):
            var t = Float32(f) / Float32(fps)
            apply_dolly_frame(stage, state, t)
            var out_path = frames_dir + "/frame_" + _pad4(f) + ".png"
            _ = stage.capture_shot(out_path)
            if (f % 24) == 0 or f == total - 1:
                print("[harbor_keep] frame", f + 1, "/", total, "t=", t)
        return

    # Standard Flint Sketch / Art Gallery web-export & interactive execution path
    stage.run()
