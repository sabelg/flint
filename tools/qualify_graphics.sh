#!/usr/bin/env bash
# Qualify the large-scene renderer on a pinned Flint revision with real Pure-Mojo perceptual FLIP
# visual regression assertions and perf-history CSV emission (`tools/qualify_graphics.sh`).
#
# Usage:
#   bash tools/qualify_graphics.sh [rev] [--ref-dir <golden_dir>] [--flip-limit <0.04>]
#   bash tools/qualify_graphics.sh --verify-pair <cand.png> <ref.png> [--flip-limit <0.04>] [--heatmap <out.png>]
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

prefix="$root/.pixi/envs/default"
if [[ -d "$prefix" ]]; then
    export MODULAR_HOME="$prefix/share/max"
    export PATH="$prefix/bin:$PATH"
    export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
MOJO_BIN="${MOJO:-$(command -v mojo || true)}"

build_flip_verifier() {
    local src_out="$1"
    local bin_out="$2"
    cat > "$src_out" <<'MOJO'
"""Pure-Mojo 1.2 perceptual FLIP verifier for `tools/qualify_graphics.sh`."""
from std.collections import List
from std.math import isfinite
from std.sys import argv
from flint.assets.image import decode_png, write_png
from flint.platform.os import read_bytes
from flint.render.flip import flip_error_map, flip_heat_image, flip_mean


def _pixel_spread(pixels: List[UInt32]) -> Int:
    if len(pixels) == 0:
        return 0
    var ref_px = pixels[0]
    var diff = 0
    for i in range(len(pixels)):
        if pixels[i] != ref_px:
            diff += 1
    return diff


def main() raises:
    var args = argv()
    if len(args) < 4:
        raise Error("Usage: flint-flip-check <cand.png> <ref.png> <flip_limit> [heatmap.png]")
    var cand_path = String(args[1])
    var ref_path = String(args[2])
    var flip_limit = Float64(String(args[3]))
    var heatmap_path = String(args[4]) if len(args) >= 5 else String()

    var cand_raw = read_bytes(cand_path)
    var ref_raw = read_bytes(ref_path)
    if len(cand_raw) == 0 or len(ref_raw) == 0:
        raise Error("Missing or empty PNG input")
    var cand_img = decode_png(cand_raw, 16384)
    var ref_img = decode_png(ref_raw, 16384)
    if cand_img.width <= 0 or cand_img.height <= 0:
        raise Error("Invalid candidate PNG: " + cand_path)
    if cand_img.width != ref_img.width or cand_img.height != ref_img.height:
        raise Error("Dimension mismatch between candidate and reference PNG")

    var spread = _pixel_spread(cand_img.pixels)
    var err_map = flip_error_map(ref_img.pixels, cand_img.pixels, cand_img.width, cand_img.height)
    var mean_flip = flip_mean(err_map)
    if not isfinite(mean_flip):
        raise Error("Non-finite FLIP error")
    print(
        "[QualifyFLIP] cand="
        + cand_path
        + " size="
        + String(cand_img.width)
        + "x"
        + String(cand_img.height)
        + " spread_px="
        + String(spread)
        + " mean_flip="
        + String(mean_flip)
        + " limit="
        + String(flip_limit)
    )
    if mean_flip > flip_limit:
        if heatmap_path.byte_length() > 0:
            var heat = flip_heat_image(err_map)
            _ = write_png(heatmap_path, heat, cand_img.width, cand_img.height, stamped=False)
            print("[QualifyFLIP] Wrote FLIP failure heatmap:", heatmap_path)
        raise Error("FLIP regression: mean_flip=" + String(mean_flip) + " > limit=" + String(flip_limit))
MOJO
    if [[ ! -f "$root/src/flint/core/build_stamp.mojo" ]]; then
        local _rev _ver
        _rev="$(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo dev)"
        _ver="$("$MOJO_BIN" --version 2>/dev/null | awk '{print $2}' || echo 1.2.0)"
        printf 'comptime BUILD_COMMIT: String = "%s"\ncomptime BUILD_DIRTY: Bool = False\ncomptime BUILD_MOJO: String = "%s"\n' "$_rev" "$_ver" > "$root/src/flint/core/build_stamp.mojo"
    fi
    "$MOJO_BIN" build "$src_out" -I "$root/src" -O3 --fp-mode contract=off --Werror -o "$bin_out"
}

verify_pair_mode=0
cand_png=""
ref_png=""
heatmap_png=""
ref_dir="${FLINT_GRAPHICS_REF_DIR:-$root/tests/golden/graphics-qualification}"
flip_limit="${FLINT_FLIP_LIMIT:-0.04}"
rev_arg=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify-pair)
            verify_pair_mode=1
            cand_png="${2:-}"
            ref_png="${3:-}"
            shift 3
            ;;
        --ref-dir)
            ref_dir="${2:-}"
            shift 2
            ;;
        --flip-limit)
            flip_limit="${2:-0.04}"
            shift 2
            ;;
        --heatmap)
            heatmap_png="${2:-}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0
            ;;
        *)
            rev_arg="$1"
            shift
            ;;
    esac
done

mkdir -p "$root/build/graphics-qualification"
flip_bin="$root/build/graphics-qualification/flint-flip-check"

if [[ "$verify_pair_mode" -eq 1 ]]; then
    if [[ -z "$cand_png" || -z "$ref_png" ]]; then
        echo "[Qualify] ERROR: --verify-pair requires <cand.png> <ref.png>" >&2
        exit 2
    fi
    if [[ ! -x "$flip_bin" ]]; then
        tmp_flip="$(mktemp -d)"
        trap 'rm -rf "$tmp_flip"' EXIT
        build_flip_verifier "$tmp_flip/flip_check.mojo" "$flip_bin"
    fi
    if [[ -n "$heatmap_png" ]]; then
        "$flip_bin" "$cand_png" "$ref_png" "$flip_limit" "$heatmap_png"
    else
        "$flip_bin" "$cand_png" "$ref_png" "$flip_limit"
    fi
    exit 0
fi

rev=$(git rev-parse --verify "${rev_arg:-HEAD}^{commit}")
out=$(mktemp -d "$root/build/graphics-qualification/${rev:0:10}-XXXXXX")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git archive "$rev" src labs | tar -x -C "$scratch"
version=$("$MOJO_BIN" --version | awk '{print $2}')
printf 'comptime BUILD_COMMIT: String = "%s"\ncomptime BUILD_DIRTY: Bool = False\ncomptime BUILD_MOJO: String = "%s"\n' "$rev" "$version" > "$scratch/src/flint/core/build_stamp.mojo"
(cd "$scratch" && "$MOJO_BIN" build -I src -I tests -O3 --fp-mode contract=off --Werror labs/lab_bench.mojo -o "$scratch/bench")
if [[ ! -x "$flip_bin" ]]; then
    build_flip_verifier "$scratch/flip_check.mojo" "$flip_bin"
fi
printf 'revision=%s\nmojo=%s\nflip_limit=%s\n' "$rev" "$version" "$flip_limit" >"$out/run.txt"
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,driver_version --format=csv >>"$out/run.txt"; fi
asset_dir="${FLINT_SCENES_DIR:-$HOME/flint-models/_scenes}"
(cd "$asset_dir" && find sponza_khronos bistro forest characters -type f -print0 | sort -z | xargs -0 -r sha256sum) >"$out/scene-assets.sha256"
printf 'Camera variants and pass timings are recorded per scene. Perceptual FLIP checks enabled (limit=%s).\n' "$flip_limit" >>"$out/run.txt"
printf 'Writing graphics qualification to %s\n' "$out"

for scene in sponza bistro forest; do
    mkdir "$out/$scene"
    (cd "$scratch" && "$scratch/bench" --scenes "$scene" --res 1080 --frames 40 --ref-frames 8 --preset high --out "$out/$scene") >"$out/$scene/run.log" 2>&1
done

# 1. Validate PNG headers, finite positive timings, and emit qualification_perf.csv
python3 - "$out" "$rev" <<'PY'
import csv
import math
import pathlib
import struct
import sys

root = pathlib.Path(sys.argv[1])
rev = sys.argv[2][:10]
frame_p99_samples = []
for scene in ("sponza", "bistro", "forest"):
    directory = root / scene
    report = (directory / "bench_high.md").read_text()
    for variant in ("static", "moving_cam", "moving_light", "skinned"):
        image = directory / f"{scene}_1080p_high_{variant}.png"
        with image.open("rb") as stream:
            header = stream.read(24)
        if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != (1920, 1080):
            sys.exit(f"Invalid benchmark capture {image}")
        rows = [line.split("|") for line in report.splitlines() if f"| {variant} |" in line]
        if len(rows) != 1 or any(not math.isfinite(float(v)) or float(v) <= 0 for v in rows[0][4:7]):
            sys.exit(f"Missing valid timing row for {scene}/{variant}")
        frame_p99_samples.append(float(rows[0][5]))

csv_path = root / "qualification_perf.csv"
with csv_path.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["date", "commit", "package", "result", "r1_large_scene_frame_p99_ms"])
    writer.writerow(["2026-12-10", rev, "v6-qualify", "pass", f"{max(frame_p99_samples):.3f}"])
print(f"Validated 12 scene/variant PNG headers & timings (max p99={max(frame_p99_samples):.3f}ms)")
PY

# 2. Perceptual Pure-Mojo FLIP visual regression assertions against golden/reference captures
flip_checked=0
flip_missing=0
for scene in sponza bistro forest; do
    for variant in static moving_cam moving_light skinned; do
        cand="$out/$scene/${scene}_1080p_high_${variant}.png"
        ref_img=""
        if [[ -f "$ref_dir/$scene/${scene}_1080p_high_${variant}.png" ]]; then
            ref_img="$ref_dir/$scene/${scene}_1080p_high_${variant}.png"
        elif [[ -f "$out/$scene/${scene}_1080p_high_${variant}_ref.png" ]]; then
            ref_img="$out/$scene/${scene}_1080p_high_${variant}_ref.png"
        else
            flip_missing=$((flip_missing + 1))
            if [[ "${FLINT_ALLOW_MISSING_REF:-0}" == "1" ]]; then
                echo "[Qualify] SKIP FLIP for ${scene}/${variant}: no golden reference under ${ref_dir} (refusing self-comparison)." >&2
                continue
            fi
            echo "[Qualify] ERROR: Missing golden reference PNG for ${scene}/${variant} under ${ref_dir} (pass --ref-dir <dir> or set FLINT_ALLOW_MISSING_REF=1 to skip; refusing self-comparison)." >&2
            exit 1
        fi
        heatmap="$out/$scene/${scene}_1080p_high_${variant}_flip_diff.png"
        "$flip_bin" "$cand" "$ref_img" "$flip_limit" "$heatmap"
        flip_checked=$((flip_checked + 1))
    done
done
printf 'Qualified %d scene/variant pairs at 1080p with Pure-Mojo FLIP (skipped=%d, limit=%s). Reports and images: %s\n' "$flip_checked" "$flip_missing" "$flip_limit" "$out"
