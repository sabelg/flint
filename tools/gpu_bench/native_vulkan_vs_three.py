#!/usr/bin/env python3
"""Track C Fair-Fight Benchmark: Flint Native Vulkan 1.3 vs Browser Stock Three.js r187 WebGPU.

Compares Flint's native `FlintAaaVulkanRenderer` (using `flint.render.sota_perf_bench` hardware
Vulkan timestamp queries) against unmodified Stock Three.js r187 `WebGPURenderer` loading the
exact same glTF/GLB scene (Sponza / Bistro / Forest) at matched resolution (1280x720) and exact
canonical camera from `/home/user/flint-models/_scenes/CAMERAS.md`.

Supports Dual-Arm Track C Proof:
- Track C1 (`--arm matched`): Matched PBR Parity (`SOTA_BENCH_PRESET_MATCHED_PBR`: direct PBR +
  single VSM sun shadow + bloom + AgX; no RT/SVGF/TSR/Atmo/GTAO/SSR) vs Stock Three.js r187.
- Track C2 (`--arm aaa`): Full AAA Showcase (`SOTA_BENCH_PRESET_DEFAULT` or `SOTA_BENCH_PRESET_HIGH`).
- `--arm both` (default): Runs BOTH C1 Matched PBR and C2 Full AAA alongside Stock Three.js r187,
  captures verified PNGs (`native_<scene>_<arm>.png`, `three_<scene>.png`), asserts zero geometry
  overflow and non-black luminance (`meanLuma > 0.05`, `nonBlackRatio > 0.20`) on BOTH engines,
  and computes exact pure-Python PNG visual parity (`meanLumaNative`, `meanLumaThree`, `lumaRatio`,
  `rmse`, `psnrDb`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

MOJO_DRIVER_SOURCE = """\"\"\"Reusable Track C Native Vulkan 1.3 benchmark driver (compiled once per run).\"\"\"
from std.collections import List
from std.sys import argv
from flint.assets.image import write_png
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.sota_perf_bench import (
    SOTA_BENCH_PRESET_DEFAULT,
    SOTA_BENCH_PRESET_HIGH,
    SOTA_BENCH_PRESET_MATCHED_PBR,
    SOTA_BENCH_STATIC,
    SotaBenchCharacters,
    sota_bench_geometry_mb,
    sota_bench_load_scene,
    sota_bench_run,
    sota_bench_upload_scene,
    sota_fmt,
)


def _parse_int(s: String, fallback: Int) -> Int:
    var n = s.byte_length()
    if n == 0:
        return fallback
    var val = 0
    var neg = False
    var start = 0
    if s[byte=0] == "-":
        neg = True
        start = 1
    for i in range(start, n):
        var c = ord(s[byte=i])
        if c < 48 or c > 57:
            return fallback
        val = val * 10 + (c - 48)
    return -val if neg else val


def _json_escape(s: String) -> String:
    var out = String("")
    var n = s.byte_length()
    for i in range(n):
        var ch = s[byte=i]
        if ch == "\\\\":
            out += "\\\\\\\\"
        elif ch == "\\"":
            out += "\\\\\\""
        else:
            out += ch
    return out


def main():
    var args = argv()
    if len(args) < 10:
        print("TRACK_C_ERROR usage_missing_args")
        return

    var scene_name = String(args[1])
    var scene_path = String(args[2])
    var width = _parse_int(String(args[3]), 1280)
    var height = _parse_int(String(args[4]), 720)
    var warmup = _parse_int(String(args[5]), 20)
    var frames = _parse_int(String(args[6]), 60)
    var arm_name = String(args[7])
    var preset_name = String(args[8])
    var png_path = String(args[9])

    var preset = SOTA_BENCH_PRESET_DEFAULT
    if preset_name == "matched":
        preset = SOTA_BENCH_PRESET_MATCHED_PBR
    elif preset_name == "high":
        preset = SOTA_BENCH_PRESET_HIGH

    var scene = sota_bench_load_scene(scene_name, scene_path)
    if not scene.loaded:
        print("TRACK_C_ERROR scene_load_failed " + scene_path)
        return

    var geom_mb = sota_bench_geometry_mb(scene)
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

    var overflow_meshes = 0
    for e in scene.uploaded.mesh_entries:
        if e.mesh_id < 0:
            overflow_meshes += 1

    # Enable pipelined deferred readback during timed frames (capture_readback=False in loop,
    # synchronous capture_readback=True on final verification frame inside sota_bench_run).
    ren.deferred_readback = True

    var chars = SotaBenchCharacters()
    var res = sota_bench_run(ren, scene, chars, SOTA_BENCH_STATIC, preset, frames, warmup)
    if not res.ok:
        print("TRACK_C_ERROR bench_run_failed")
        ren.shutdown()
        return

    var png_written = False
    if png_path.byte_length() > 0:
        png_written = write_png(png_path, res.pixels, res.width, res.height, stamped=False)

    # Compute mean luma and non-black ratio from sRGB output pixels (0xAARRGGBB)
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

    var passes_json = String("{")
    for i in range(len(res.passes)):
        if i > 0:
            passes_json += ", "
        passes_json += "\\"" + _json_escape(res.passes[i].name) + "\\": " + sota_fmt(res.passes[i].median_ms, 4)
    passes_json += "}"

    var out = String("TRACK_C_JSON {")
    out += "\\"arm\\": \\"" + _json_escape(arm_name) + "\\", "
    out += "\\"preset\\": \\"" + _json_escape(preset_name) + "\\", "
    out += "\\"scene\\": \\"" + _json_escape(scene.name) + "\\", "
    out += "\\"width\\": " + String(res.width) + ", "
    out += "\\"height\\": " + String(res.height) + ", "
    out += "\\"frames\\": " + String(res.frames) + ", "
    out += "\\"pipelined\\": " + ("true" if res.pipelined else "false") + ", "
    out += "\\"unique_tris\\": " + String(scene.unique_tris) + ", "
    out += "\\"drawn_tris\\": " + String(scene.drawn_tris) + ", "
    out += "\\"draw_count\\": " + String(scene.draw_count) + ", "
    out += "\\"uploaded_meshes\\": " + String(len(scene.uploaded.mesh_entries)) + ", "
    out += "\\"geometry_mb\\": " + String(geom_mb) + ", "
    out += "\\"geometry_overflow_meshes\\": " + String(overflow_meshes) + ", "
    out += "\\"load_ms\\": " + sota_fmt(scene.load_s * 1000.0, 2) + ", "
    out += "\\"upload_ms\\": " + sota_fmt(scene.upload_s * 1000.0, 2) + ", "
    out += "\\"gpu_median_ms\\": " + sota_fmt(res.gpu_ms, 4) + ", "
    out += "\\"gpu_p95_ms\\": " + sota_fmt(res.gpu_p95_ms, 4) + ", "
    out += "\\"period_ms\\": " + sota_fmt(res.period_ms, 4) + ", "
    out += "\\"cpu_ms\\": " + sota_fmt(res.cpu_ms, 4) + ", "
    out += "\\"wait_ms\\": " + sota_fmt(res.wait_ms, 4) + ", "
    out += "\\"record_ms\\": " + sota_fmt(res.record_ms, 4) + ", "
    out += "\\"submit_ms\\": " + sota_fmt(res.submit_ms, 4) + ", "
    out += "\\"retire_ms\\": " + sota_fmt(res.retire_ms, 4) + ", "
    out += "\\"vram_mb\\": " + sota_fmt(res.vram_mb, 2) + ", "
    out += "\\"mean_luma\\": " + sota_fmt(mean_luma, 4) + ", "
    out += "\\"non_black_ratio\\": " + sota_fmt(non_black_ratio, 4) + ", "
    out += "\\"png_written\\": " + ("true" if png_written else "false") + ", "
    out += "\\"png_path\\": \\"" + _json_escape(png_path if png_written else String("")) + "\\", "
    out += "\\"passes_ms\\": " + passes_json
    out += "}"
    print(out)
    ren.shutdown()
"""


# ---------------------------------------------------------------------------------------------
# Pure-stdlib PNG decoder & visual parity verifier (zlib + struct, zero external dependencies)
# ---------------------------------------------------------------------------------------------
def decode_png_rgb(path: Path) -> Tuple[int, int, bytearray]:
    """Decode an 8-bit RGB or RGBA PNG into packed RGB bytes `(width, height, rgb_bytes)`."""
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature in {path}")

    pos = 8
    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    idat_parts: List[bytes] = []

    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        start = pos + 8
        end = start + length
        if end + 4 > len(data):
            break
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", data[start : start + 13]
            )
            if interlace != 0:
                raise ValueError(f"Interlaced PNG unsupported: {path}")
        elif ctype == b"IDAT":
            idat_parts.append(data[start:end])
        elif ctype == b"IEND":
            break
        pos = end + 4

    if bit_depth != 8 or color_type not in (2, 6):
        raise ValueError(
            f"Unsupported PNG format in {path}: bit_depth={bit_depth}, color_type={color_type}"
        )

    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_parts))
    if len(raw) < height * (stride + 1):
        raise ValueError(f"Truncated PNG image data in {path}")

    rgb = bytearray(width * height * 3)
    prev = bytearray(stride)
    curr = bytearray(stride)
    r_off = 0

    for y in range(height):
        flt = raw[r_off]
        r_off += 1
        row_raw = raw[r_off : r_off + stride]
        r_off += stride

        if flt == 0:
            curr[:] = row_raw
        elif flt == 1:
            for x in range(bpp):
                curr[x] = row_raw[x]
            for x in range(bpp, stride):
                curr[x] = (row_raw[x] + curr[x - bpp]) & 0xFF
        elif flt == 2:
            for x in range(stride):
                curr[x] = (row_raw[x] + prev[x]) & 0xFF
        elif flt == 3:
            for x in range(bpp):
                curr[x] = (row_raw[x] + (prev[x] >> 1)) & 0xFF
            for x in range(bpp, stride):
                curr[x] = (row_raw[x] + ((curr[x - bpp] + prev[x]) >> 1)) & 0xFF
        elif flt == 4:
            for x in range(bpp):
                curr[x] = (row_raw[x] + prev[x]) & 0xFF
            for x in range(bpp, stride):
                a = curr[x - bpp]
                b = prev[x]
                c = prev[x - bpp]
                p = a + b - c
                pa = abs(p - a)
                pb = abs(p - b)
                pc = abs(p - c)
                if pa <= pb and pa <= pc:
                    pr = a
                elif pb <= pc:
                    pr = b
                else:
                    pr = c
                curr[x] = (row_raw[x] + pr) & 0xFF
        else:
            raise ValueError(f"Invalid PNG scanline filter {flt} in {path}")

        row_out = y * width * 3
        if bpp == 3:
            rgb[row_out : row_out + width * 3] = curr
        else:
            # Strip alpha channel quickly with slice steps
            rgb[row_out : row_out + width * 3 : 3] = curr[0::4]
            rgb[row_out + 1 : row_out + width * 3 : 3] = curr[1::4]
            rgb[row_out + 2 : row_out + width * 3 : 3] = curr[2::4]

        prev[:] = curr

    return width, height, rgb


def compare_pngs(native_png: Path, three_png: Path) -> Dict[str, Any]:
    """Compare Native Vulkan PNG vs Three.js WebGPU PNG in pure stdlib Python."""
    w1, h1, rgb1 = decode_png_rgb(native_png)
    w2, h2, rgb2 = decode_png_rgb(three_png)
    if w1 != w2 or h1 != h2:
        return {
            "error": f"Dimension mismatch {w1}x{h1} vs {w2}x{h2}",
            "bothNonBlank": False,
        }

    inv255 = 1.0 / 255.0
    total_px = w1 * h1
    sq_err = 0.0
    luma_n = 0.0
    luma_t = 0.0
    nb_n = 0
    nb_t = 0
    sampled = 0

    # Stride-2 subsampling (matches Track B comparePngDataUrls)
    for i in range(0, total_px, 2):
        o = i * 3
        r1 = rgb1[o] * inv255
        g1 = rgb1[o + 1] * inv255
        b1 = rgb1[o + 2] * inv255
        r2 = rgb2[o] * inv255
        g2 = rgb2[o + 1] * inv255
        b2 = rgb2[o + 2] * inv255
        dr = r1 - r2
        dg = g1 - g2
        db = b1 - b2
        sq_err += (dr * dr + dg * dg + db * db) / 3.0
        y1 = 0.2126 * r1 + 0.7152 * g1 + 0.0722 * b1
        y2 = 0.2126 * r2 + 0.7152 * g2 + 0.0722 * b2
        luma_n += y1
        luma_t += y2
        if y1 > 0.015:
            nb_n += 1
        if y2 > 0.015:
            nb_t += 1
        sampled += 1

    mse = sq_err / max(1, sampled)
    rmse = math.sqrt(mse)
    psnr_db = 20.0 * math.log10(1.0 / rmse) if rmse > 1e-6 else 99.0
    mean_n = luma_n / max(1, sampled)
    mean_t = luma_t / max(1, sampled)
    nb_ratio_n = nb_n / max(1, sampled)
    nb_ratio_t = nb_t / max(1, sampled)
    return {
        "width": w1,
        "height": h1,
        "meanLumaNative": mean_n,
        "meanLumaThree": mean_t,
        "lumaRatio": (mean_n / mean_t) if mean_t > 1e-5 else None,
        "nonBlackNative": nb_ratio_n,
        "nonBlackThree": nb_ratio_t,
        "rmse": rmse,
        "psnrDb": psnr_db,
        "bothNonBlank": (
            mean_n > 0.05 and mean_t > 0.05 and nb_ratio_n > 0.20 and nb_ratio_t > 0.20
        ),
    }


def build_native_driver(
    flint_root: Path,
    manifest_path: Path,
    opt_level: str,
    tmpdir: Path,
) -> Path:
    src_path = tmpdir / "track_c_driver.mojo"
    bin_path = tmpdir / "track_c_driver_bin"
    src_path.write_text(MOJO_DRIVER_SOURCE, encoding="utf-8")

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
    print(f"[Track C] Building Native Vulkan 1.3 driver (-{opt_level}, --Werror)...")
    build_proc = subprocess.run(build_cmd, capture_output=True, text=True)
    if build_proc.returncode != 0:
        raise RuntimeError(
            f"Mojo Track C build failed ({build_proc.returncode}):\n{build_proc.stdout}\n{build_proc.stderr}"
        )
    return bin_path


def run_native_vulkan_arm(
    bin_path: Path,
    scene_name: str,
    scene_path: Path,
    width: int,
    height: int,
    warmup: int,
    frames: int,
    arm_name: str,
    preset_name: str,
    png_path: Path,
) -> Dict[str, Any]:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(bin_path),
        scene_name,
        str(scene_path),
        str(width),
        str(height),
        str(warmup),
        str(frames),
        arm_name,
        preset_name,
        str(png_path),
    ]
    run_proc = subprocess.run(cmd, capture_output=True, text=True)
    if run_proc.returncode != 0:
        raise RuntimeError(
            f"Native Vulkan Track C ({scene_name}/{arm_name}) failed ({run_proc.returncode}):\n"
            f"{run_proc.stdout}\n{run_proc.stderr}"
        )

    for line in run_proc.stdout.splitlines():
        if line.startswith("TRACK_C_ERROR"):
            raise RuntimeError(f"Native Vulkan Track C driver error ({scene_name}/{arm_name}): {line}")
        if line.startswith("TRACK_C_JSON "):
            res = json.loads(line[len("TRACK_C_JSON ") :])
            overflow = int(res.get("geometry_overflow_meshes", -1))
            if overflow != 0:
                raise RuntimeError(
                    f"ZERO-CHEAT GEOMETRY AUDIT FAILED ({scene_name}/{arm_name}): "
                    f"geometry_overflow_meshes={overflow} (expected 0)"
                )
            mean_luma = float(res.get("mean_luma", 0.0))
            non_black = float(res.get("non_black_ratio", 0.0))
            if mean_luma <= 0.05 or non_black <= 0.20:
                raise RuntimeError(
                    f"TRACK C VISUAL AUDIT FAILED on Native Vulkan ({scene_name}/{arm_name}): "
                    f"mean_luma={mean_luma:.4f} (need >0.05), non_black_ratio={non_black:.4f} (need >0.20)"
                )
            if not res.get("png_written") or not png_path.exists():
                raise RuntimeError(
                    f"Native Vulkan Track C failed to write verification PNG: {png_path}"
                )
            return res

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
    png_dir: Path,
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
    png_dir.mkdir(parents=True, exist_ok=True)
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
            "--png-dir",
            str(png_dir),
            "--out",
            out_path,
            "--track-c-gltf-json",
            json.dumps(payload),
        ]
        if allow_swiftshader:
            cmd.append("--allow-swiftshader")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Three.js glTF Track C run failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        res = json.loads(Path(out_path).read_text(encoding="utf-8"))
        vis = res.get("visual") or {}
        mean_luma = float(vis.get("meanLuma") or 0.0)
        non_black = float(vis.get("nonBlackRatio") or 0.0)
        if mean_luma <= 0.05 or non_black <= 0.20:
            raise RuntimeError(
                f"TRACK C VISUAL AUDIT FAILED on Three.js WebGPU ({scene_name}): "
                f"meanLuma={mean_luma:.4f} (need >0.05), nonBlackRatio={non_black:.4f} (need >0.20)"
            )
        rc = res.get("renderCounts") or {}
        if int(rc.get("triangles") or 0) <= 0:
            raise RuntimeError(
                f"ZERO-CHEAT WORK AUDIT FAILED on Three.js WebGPU ({scene_name}): renderCounts={rc}"
            )
        return res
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
    ap.add_argument("--arm", choices=["matched", "aaa", "both"], default="both")
    ap.add_argument("--preset", choices=["default", "high"], default="default")
    ap.add_argument("--opt-level", choices=["O1", "O2", "O3"], default="O3")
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
    run_arms = ["matched", "aaa"] if args.arm == "both" else [args.arm]
    entries: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="flint_track_c_") as tmp_str:
        tmpdir = Path(tmp_str)
        effective_png_dir = Path(args.png_dir).resolve() if args.png_dir else (tmpdir / "pngs")
        effective_png_dir.mkdir(parents=True, exist_ok=True)

        native_bin: Optional[Path] = None
        if not args.skip_native:
            native_bin = build_native_driver(
                args.flint_root,
                args.manifest_path,
                args.opt_level,
                tmpdir,
            )

        for name in scene_names:
            spec = CANONICAL_SCENES[name]
            scene_path = args.scenes_dir / spec["rel_path"]
            if not scene_path.exists():
                raise FileNotFoundError(f"Scene asset not found: {scene_path}")

            native_matched: Optional[Dict[str, Any]] = None
            native_aaa: Optional[Dict[str, Any]] = None
            three_res: Optional[Dict[str, Any]] = None

            if not args.skip_native and native_bin is not None:
                for arm in run_arms:
                    preset_name = "matched" if arm == "matched" else args.preset
                    png_path = effective_png_dir / f"native_{name}_{arm}.png"
                    arm_tag = "C1 Matched PBR" if arm == "matched" else f"C2 Full AAA ({preset_name})"
                    print(
                        f"[Track C | {arm_tag}] Running Flint Native Vulkan 1.3 on {name} "
                        f"({args.width}x{args.height}, -{args.opt_level})..."
                    )
                    res = run_native_vulkan_arm(
                        native_bin,
                        name,
                        scene_path,
                        args.width,
                        args.height,
                        args.warmup,
                        args.frames,
                        arm,
                        preset_name,
                        png_path,
                    )
                    if not args.png_dir:
                        res["png_path"] = ""
                    print(
                        f"  -> Native Vulkan ({arm}): GPU={res['gpu_median_ms']:.3f}ms "
                        f"(p95={res['gpu_p95_ms']:.3f}ms), period={res['period_ms']:.3f}ms, "
                        f"VRAM={res['vram_mb']:.1f}MB, tris={res['drawn_tris']:,}, "
                        f"overflow={res['geometry_overflow_meshes']}, "
                        f"luma={res['mean_luma']:.3f}, nonBlack={res['non_black_ratio']:.3f}"
                    )
                    if arm == "matched":
                        native_matched = res
                    else:
                        native_aaa = res

            three_png_path = effective_png_dir / f"three_{name}.png"
            if not args.skip_three:
                print(
                    f"[Track C] Running Browser Stock Three.js r187 WebGPU on {name} "
                    f"({args.width}x{args.height})..."
                )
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
                    effective_png_dir,
                    args.allow_swiftshader,
                )
                if not args.png_dir and three_res.get("visual"):
                    three_res["visual"]["pngPath"] = ""
                t_gpu = three_res["timings"]["gpuPassSumMs"]["median"]
                t_cpu = three_res["timings"]["cpuSubmitMs"]["median"]
                t_vis = three_res.get("visual") or {}
                t_rc = three_res.get("renderCounts") or {}
                print(
                    f"  -> Three.js WebGPU: GPU={t_gpu:.3f}ms, CPU={t_cpu:.3f}ms, "
                    f"tris={three_res['triangleCount']:,} (rendered={t_rc.get('triangles', 0):,}), "
                    f"luma={t_vis.get('meanLuma', 0.0):.3f}, nonBlack={t_vis.get('nonBlackRatio', 0.0):.3f}"
                )

            def _speedup(nv: Optional[Dict[str, Any]], tw: Optional[Dict[str, Any]]) -> Optional[float]:
                if not nv or not tw:
                    return None
                n_ms = nv.get("gpu_median_ms")
                t_ms = tw.get("timings", {}).get("gpuPassSumMs", {}).get("median")
                if n_ms and t_ms and n_ms > 0:
                    return float(t_ms) / float(n_ms)
                return None

            vis_matched: Optional[Dict[str, Any]] = None
            vis_aaa: Optional[Dict[str, Any]] = None
            if three_res and three_png_path.exists():
                matched_png = effective_png_dir / f"native_{name}_matched.png"
                if native_matched and matched_png.exists():
                    vis_matched = compare_pngs(matched_png, three_png_path)
                    print(
                        f"  -> Visual Parity (C1 Matched vs Three): "
                        f"luma={vis_matched['meanLumaNative']:.3f}/{vis_matched['meanLumaThree']:.3f} "
                        f"(ratio={vis_matched['lumaRatio']:.2f}), "
                        f"RMSE={vis_matched['rmse']:.4f}, PSNR={vis_matched['psnrDb']:.2f}dB"
                    )
                aaa_png = effective_png_dir / f"native_{name}_aaa.png"
                if native_aaa and aaa_png.exists():
                    vis_aaa = compare_pngs(aaa_png, three_png_path)
                    print(
                        f"  -> Visual Parity (C2 AAA vs Three):     "
                        f"luma={vis_aaa['meanLumaNative']:.3f}/{vis_aaa['meanLumaThree']:.3f} "
                        f"(ratio={vis_aaa['lumaRatio']:.2f}), "
                        f"RMSE={vis_aaa['rmse']:.4f}, PSNR={vis_aaa['psnrDb']:.2f}dB"
                    )

            primary_native = native_matched if native_matched is not None else native_aaa
            primary_speedup = _speedup(primary_native, three_res)
            primary_vis = vis_matched if vis_matched is not None else vis_aaa

            entries.append(
                {
                    "scene": name,
                    "scenePath": str(scene_path),
                    "camera": spec,
                    "nativeVulkan": primary_native,
                    "nativeVulkanMatched": native_matched,
                    "nativeVulkanAaa": native_aaa,
                    "threeWebGpu": three_res,
                    "speedupThreeOverNative": primary_speedup,
                    "speedupThreeOverNativeMatched": _speedup(native_matched, three_res),
                    "speedupThreeOverNativeAaa": _speedup(native_aaa, three_res),
                    "visualParity": primary_vis,
                    "visualParityMatched": vis_matched,
                    "visualParityAaa": vis_aaa,
                }
            )

    report = {
        "schemaVersion": 2,
        "track": "C",
        "config": {
            "width": args.width,
            "height": args.height,
            "warmup": args.warmup,
            "frames": args.frames,
            "arm": args.arm,
            "preset": args.preset,
            "optLevel": args.opt_level,
            "deferredReadback": True,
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
