#!/usr/bin/env python3
"""Track C Fair-Fight Benchmark: Flint Native Vulkan 1.3 vs Browser Stock Three.js r187 WebGPU.

Compares Flint's native `FlintAaaVulkanRenderer` (using `flint.render.sota_perf_bench` hardware
Vulkan timestamp queries) against unmodified Stock Three.js r187 `WebGPURenderer` loading the
exact same glTF/GLB scene (Sponza / Bistro / Forest) at matched resolution (1280x720) and exact
canonical camera from `/home/user/flint-models/_scenes/CAMERAS.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_SCENES_DIR = Path("/home/user/flint-models/_scenes")
DEFAULT_THREE_DIR = Path(
    "/home/user/.gemini/antigravity/brain/161d210b-3f50-44d8-ae52-2269adabbc41/scratch/bench-deps/three-r187"
)
DEFAULT_MANIFEST = Path("/home/user/flint/pixi.toml")

CANONICAL_SCENES: Dict[str, Dict[str, Any]] = {
    "sponza": {
        "rel_path": "sponza_khronos/Sponza.gltf",
        "eye": [9.50, 1.70, -0.40],
        "target": [-9.00, 3.60, 0.20],
        "sun_dir": [0.18, 0.95, 0.25],
        "fov_y": 60.0,
        "exposure": 3.0,
    },
    "bistro": {
        "rel_path": "bistro/BistroInterior_Wine.glb",
        "eye": [8.47, 2.00, -16.09],
        "target": [8.47, 2.80, 8.01],
        "sun_dir": [0.30, 0.86, -0.41],
        "fov_y": 60.0,
        "exposure": 2.5,
    },
    "forest": {
        "rel_path": "forest/Forest.glb",
        "eye": [-13.00, 1.60, -13.00],
        "target": [4.00, 1.20, 3.00],
        "sun_dir": [0.42, 0.55, 0.72],
        "fov_y": 60.0,
        "exposure": 1.2,
    },
}

MOJO_DRIVER_TEMPLATE = """\"\"\"Ephemeral Track C Native Vulkan 1.3 benchmark driver.\"\"\"
from std.collections import List
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.sota_perf_bench import (
    SOTA_BENCH_PRESET_DEFAULT,
    SOTA_BENCH_PRESET_HIGH,
    SOTA_BENCH_STATIC,
    SotaBenchCharacters,
    sota_bench_load_scene,
    sota_bench_run,
    sota_bench_upload_scene,
    sota_fmt,
)


def main():
    var scene_name = "{scene_name}"
    var scene_path = "{scene_path}"
    var width = {width}
    var height = {height}
    var warmup = {warmup}
    var frames = {frames}
    var preset = {preset_const}

    var scene = sota_bench_load_scene(scene_name, scene_path)
    if not scene.loaded:
        print("TRACK_C_ERROR scene_load_failed " + scene_path)
        return

    var ren = FlintAaaVulkanRenderer(width=width, height=height, tsr_scale=1.0)
    if not ren.active:
        print("TRACK_C_ERROR vulkan_renderer_inactive")
        ren.shutdown()
        return

    var uploaded = sota_bench_upload_scene(ren, scene, max_tex_dim=1024, build_lods=True)
    if not uploaded:
        print("TRACK_C_ERROR scene_upload_failed")
        ren.shutdown()
        return

    var chars = SotaBenchCharacters()
    var res = sota_bench_run(ren, scene, chars, SOTA_BENCH_STATIC, preset, frames, warmup)
    if not res.ok:
        print("TRACK_C_ERROR bench_run_failed")
        ren.shutdown()
        return

    # Compute mean luma and non-black ratio from sRGB output pixels (0xAABBGGRR or 0xAARRGGBB)
    var non_black = 0
    var luma_sum: Float64 = 0.0
    var total_px = len(res.pixels)
    for i in range(total_px):
        var px = res.pixels[i]
        var r = Float64((px >> 16) & 0xFF) / 255.0
        var g = Float64((px >> 8) & 0xFF) / 255.0
        var b = Float64(px & 0xFF) / 255.0
        var y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        luma_sum += y
        if y > 0.015:
            non_black += 1
    var mean_luma = luma_sum / Float64(max(1, total_px))
    var non_black_ratio = Float64(non_black) / Float64(max(1, total_px))

    var passes_json = String("{{")
    for i in range(len(res.passes)):
        if i > 0:
            passes_json += ", "
        passes_json += "\\"" + res.passes[i].name + "\\": " + sota_fmt(res.passes[i].median_ms, 4)
    passes_json += "}}"

    var out = String("TRACK_C_JSON {{")
    out += "\\"scene\\": \\"" + scene.name + "\\", "
    out += "\\"width\\": " + String(res.width) + ", "
    out += "\\"height\\": " + String(res.height) + ", "
    out += "\\"frames\\": " + String(res.frames) + ", "
    out += "\\"unique_tris\\": " + String(scene.unique_tris) + ", "
    out += "\\"drawn_tris\\": " + String(scene.drawn_tris) + ", "
    out += "\\"draw_count\\": " + String(scene.draw_count) + ", "
    out += "\\"load_ms\\": " + sota_fmt(scene.load_s * 1000.0, 2) + ", "
    out += "\\"upload_ms\\": " + sota_fmt(scene.upload_s * 1000.0, 2) + ", "
    out += "\\"gpu_median_ms\\": " + sota_fmt(res.gpu_ms, 4) + ", "
    out += "\\"gpu_p95_ms\\": " + sota_fmt(res.gpu_p95_ms, 4) + ", "
    out += "\\"period_ms\\": " + sota_fmt(res.period_ms, 4) + ", "
    out += "\\"cpu_ms\\": " + sota_fmt(res.cpu_ms, 4) + ", "
    out += "\\"record_ms\\": " + sota_fmt(res.record_ms, 4) + ", "
    out += "\\"vram_mb\\": " + sota_fmt(res.vram_mb, 2) + ", "
    out += "\\"mean_luma\\": " + sota_fmt(mean_luma, 4) + ", "
    out += "\\"non_black_ratio\\": " + sota_fmt(non_black_ratio, 4) + ", "
    out += "\\"passes_ms\\": " + passes_json
    out += "}}"
    print(out)
    ren.shutdown()
"""


def run_native_vulkan(
    flint_root: Path,
    manifest_path: Path,
    scene_name: str,
    scene_path: Path,
    width: int,
    height: int,
    warmup: int,
    frames: int,
    preset: str,
    opt_level: str = "O1",
) -> Dict[str, Any]:
    preset_const = "SOTA_BENCH_PRESET_HIGH" if preset == "high" else "SOTA_BENCH_PRESET_DEFAULT"
    code = MOJO_DRIVER_TEMPLATE.format(
        scene_name=scene_name,
        scene_path=str(scene_path),
        width=width,
        height=height,
        warmup=warmup,
        frames=frames,
        preset_const=preset_const,
    )
    with tempfile.TemporaryDirectory(prefix="flint_track_c_") as tmpdir:
        src_path = Path(tmpdir) / f"track_c_{scene_name}.mojo"
        bin_path = Path(tmpdir) / f"track_c_{scene_name}_bin"
        src_path.write_text(code, encoding="utf-8")

        build_cmd = [
            "pixi",
            "run",
            "--manifest-path",
            str(manifest_path),
            "mojo",
            "build",
            "-I",
            str(flint_root / "src"),
            "-I",
            str(flint_root / "tests"),
            f"-{opt_level}",
            "--fp-mode",
            "contract=off",
            "--Werror",
            str(src_path),
            "-o",
            str(bin_path),
        ]
        build_proc = subprocess.run(build_cmd, capture_output=True, text=True)
        if build_proc.returncode != 0:
            raise RuntimeError(
                f"Mojo Track C build failed ({build_proc.returncode}):\n{build_proc.stdout}\n{build_proc.stderr}"
            )

        run_proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
        if run_proc.returncode != 0:
            raise RuntimeError(
                f"Native Vulkan Track C run failed ({run_proc.returncode}):\n{run_proc.stdout}\n{run_proc.stderr}"
            )

        for line in run_proc.stdout.splitlines():
            if line.startswith("TRACK_C_ERROR"):
                raise RuntimeError(f"Native Vulkan Track C driver error: {line}")
            if line.startswith("TRACK_C_JSON "):
                return json.loads(line[len("TRACK_C_JSON ") :])

        raise RuntimeError(f"Missing TRACK_C_JSON line in native output:\n{run_proc.stdout}")


def run_three_gltf(
    flint_root: Path,
    three_dir: Path,
    scenes_dir: Path,
    scene_name: str,
    spec: Dict[str, Any],
    width: int,
    height: int,
    warmup: int,
    frames: int,
    chrome_path: str,
    png_dir: str,
    allow_swiftshader: bool,
) -> Dict[str, Any]:
    runner = Path(__file__).resolve().parent / "run_fair_fight.mjs"
    payload = {
        "sceneName": scene_name,
        "gltfUrl": f"/scenes/{spec['rel_path']}",
        "eye": spec["eye"],
        "target": spec["target"],
        "sunDir": spec["sun_dir"],
        "fovY": spec["fov_y"],
        "exposure": spec["exposure"],
        "warmup": warmup,
        "frames": frames,
        "width": width,
        "height": height,
    }
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_path = tf.name
    try:
        cmd = [
            "node",
            str(runner),
            "--flint-root",
            str(flint_root),
            "--three-dir",
            str(three_dir),
            "--scenes-dir",
            str(scenes_dir),
            "--chrome",
            chrome_path,
            "--out",
            out_path,
            "--track-c-gltf-json",
            json.dumps(payload),
        ]
        if png_dir:
            cmd.extend(["--png-dir", png_dir])
        if allow_swiftshader:
            cmd.append("--allow-swiftshader")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Three.js glTF Track C run failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        return json.loads(Path(out_path).read_text(encoding="utf-8"))
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)


def parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track C: Flint Native Vulkan 1.3 vs Stock Three.js r187 WebGPU")
    ap.add_argument("--scene", default="sponza", choices=["sponza", "bistro", "forest", "all"])
    ap.add_argument("--flint-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument(
        "--three-dir",
        type=Path,
        default=Path(os.environ.get("FLINT_THREE_DIR", str(DEFAULT_THREE_DIR))),
    )
    ap.add_argument(
        "--scenes-dir",
        type=Path,
        default=Path(os.environ.get("FLINT_SCENES_DIR", str(DEFAULT_SCENES_DIR))),
    )
    ap.add_argument("--preset", choices=["default", "high"], default="default")
    ap.add_argument("--opt-level", choices=["O1", "O2", "O3"], default="O1")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    ap.add_argument("--png-dir", default="")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip-native", action="store_true")
    ap.add_argument("--skip-three", action="store_true")
    ap.add_argument("--allow-swiftshader", action="store_true")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    scene_names = ["sponza", "bistro", "forest"] if args.scene == "all" else [args.scene]
    entries: List[Dict[str, Any]] = []

    for name in scene_names:
        spec = CANONICAL_SCENES[name]
        scene_path = args.scenes_dir / spec["rel_path"]
        if not scene_path.exists():
            raise FileNotFoundError(f"Scene asset not found: {scene_path}")

        native_res = None
        three_res = None

        if not args.skip_native:
            print(f"[Track C] Running Flint Native Vulkan 1.3 on {name} ({args.width}x{args.height})...")
            native_res = run_native_vulkan(
                args.flint_root,
                args.manifest_path,
                name,
                scene_path,
                args.width,
                args.height,
                args.warmup,
                args.frames,
                args.preset,
                args.opt_level,
            )
            print(
                f"  -> Native Vulkan: GPU={native_res['gpu_median_ms']:.3f}ms "
                f"(p95={native_res['gpu_p95_ms']:.3f}ms), period={native_res['period_ms']:.3f}ms, "
                f"VRAM={native_res['vram_mb']:.1f}MB, tris={native_res['drawn_tris']}"
            )

        if not args.skip_three:
            print(f"[Track C] Running Browser Stock Three.js r187 WebGPU on {name} ({args.width}x{args.height})...")
            three_res = run_three_gltf(
                args.flint_root,
                args.three_dir,
                args.scenes_dir,
                name,
                spec,
                args.width,
                args.height,
                args.warmup,
                args.frames,
                args.chrome,
                args.png_dir,
                args.allow_swiftshader,
            )
            t_gpu = three_res["timings"]["gpuPassSumMs"]["median"]
            t_cpu = three_res["timings"]["cpuSubmitMs"]["median"]
            print(
                f"  -> Three.js WebGPU: GPU={t_gpu:.3f}ms, CPU={t_cpu:.3f}ms, "
                f"tris={three_res['triangleCount']}"
            )

        speedup = None
        if native_res and three_res:
            n_ms = native_res.get("gpu_median_ms")
            t_ms = three_res["timings"]["gpuPassSumMs"].get("median")
            if n_ms and t_ms and n_ms > 0:
                speedup = t_ms / n_ms

        entries.append(
            {
                "scene": name,
                "scenePath": str(scene_path),
                "camera": spec,
                "nativeVulkan": native_res,
                "threeWebGpu": three_res,
                "speedupThreeOverNative": speedup,
            }
        )

    report = {
        "schemaVersion": 1,
        "track": "C",
        "config": {
            "width": args.width,
            "height": args.height,
            "warmup": args.warmup,
            "frames": args.frames,
            "preset": args.preset,
        },
        "scenes": entries,
    }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved Track C JSON report: {args.out}")
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
