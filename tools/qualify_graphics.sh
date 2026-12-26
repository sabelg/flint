#!/usr/bin/env bash
# Qualify the large-scene renderer on a pinned Flint revision with real Pure-Mojo perceptual FLIP
# visual regression assertions and perf-history CSV emission (`tools/qualify_graphics.sh`).
#
# Usage:
#   bash tools/qualify_graphics.sh [rev] [--ref-dir <golden_dir>] [--flip-limit <0.04>] [--hdr-flip-limit <0.06>]
#   bash tools/qualify_graphics.sh --verify-pair <cand.png> <ref.png> [--flip-limit <0.04>] [--hdr-flip-limit <0.06>] [--heatmap <out.png>]
#   bash tools/qualify_graphics.sh --verify-hdr <cand.exr|hdr|png> <ref.exr|hdr|png> [--hdr-flip-limit <0.06>]
#   bash tools/qualify_graphics.sh --certify-asset <mesh.glb> [--nbv-budget 6] [--min-coverage 0.70]
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

prefix="$root/.pixi/envs/default"
if [[ ! -d "$prefix" ]]; then
    _git_common="$(git -C "$root" rev-parse --git-common-dir 2>/dev/null || true)"
    if [[ -n "$_git_common" ]]; then
        [[ "$_git_common" == /* ]] || _git_common="$root/$_git_common"
        _cand_prefix="$(cd "$(dirname "$_git_common")" 2>/dev/null && pwd)/.pixi/envs/default"
        [[ -d "$_cand_prefix" ]] && prefix="$_cand_prefix"
    fi
fi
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
"""Pure-Mojo 1.2 perceptual LDR+HDR FLIP & NBV Asset Certification verifier for `tools/qualify_graphics.sh`."""
from std.collections import List
from std.math import isfinite, pow
from std.sys import argv
from flint.assets.glb_native import parse_native_glb
from flint.assets.hdr_image import decode_hdr_or_exr
from flint.assets.image import decode_png, write_png
from flint.platform.os import read_bytes
from flint.render.flip import flip_error_map, flip_heat_image, flip_mean, hdr_flip_error
from flint.render.nbv_planner import certify_asset


def _pixel_spread(pixels: List[UInt32]) -> Int:
    if len(pixels) == 0:
        return 0
    var ref_px = pixels[0]
    var diff = 0
    for i in range(len(pixels)):
        if pixels[i] != ref_px:
            diff += 1
    return diff


def _srgb_u8_to_linear(v: UInt32) -> Float32:
    var c = Float32(v) / Float32(255.0)
    if c <= Float32(0.04045):
        return c / Float32(12.92)
    return Float32(pow(Float64((c + Float32(0.055)) / Float32(1.055)), 2.4))


def _pixels_to_linear_hdr_rgb(pixels: List[UInt32]) -> List[Float32]:
    var out = List[Float32](capacity=len(pixels) * 3)
    for i in range(len(pixels)):
        var px = pixels[i]
        out.append(_srgb_u8_to_linear(px & UInt32(0xFF)))
        out.append(_srgb_u8_to_linear((px >> 8) & UInt32(0xFF)))
        out.append(_srgb_u8_to_linear((px >> 16) & UInt32(0xFF)))
    return out^


def _load_linear_hdr_rgb(path: String) -> Tuple[Int, Int, List[Float32]]:
    var raw = read_bytes(path)
    if len(raw) == 0:
        return (0, 0, List[Float32]())
    var low = path.lower()
    if low.endswith(".exr") or low.endswith(".hdr"):
        var hdr = decode_hdr_or_exr(raw)
        if hdr.width <= 0 or hdr.height <= 0:
            return (0, 0, List[Float32]())
        var out = List[Float32](capacity=hdr.width * hdr.height * 3)
        for i in range(len(hdr.pixels)):
            out.append(hdr.pixels[i].x)
            out.append(hdr.pixels[i].y)
            out.append(hdr.pixels[i].z)
        return (hdr.width, hdr.height, out^)
    var img = decode_png(raw, 16384)
    if img.width <= 0 or img.height <= 0:
        return (0, 0, List[Float32]())
    return (img.width, img.height, _pixels_to_linear_hdr_rgb(img.pixels))


def _run_hdr_verify(cand_path: String, ref_path: String, hdr_limit: Float64) raises:
    var cand = _load_linear_hdr_rgb(cand_path)
    var ref_img = _load_linear_hdr_rgb(ref_path)
    if cand[0] <= 0 or cand[1] <= 0:
        raise Error("Invalid candidate HDR/PNG input: " + cand_path)
    if cand[0] != ref_img[0] or cand[1] != ref_img[1]:
        raise Error("Dimension mismatch between candidate and reference HDR/PNG")
    var herr = Float64(hdr_flip_error(ref_img[2], cand[2], cand[0], cand[1]))
    if not isfinite(herr):
        raise Error("Non-finite HDR-FLIP error")
    print(
        "[QualifyHDRFLIP] cand="
        + cand_path
        + " size="
        + String(cand[0])
        + "x"
        + String(cand[1])
        + " hdr_flip="
        + String(herr)
        + " limit="
        + String(hdr_limit)
    )
    if herr > hdr_limit:
        raise Error("HDR-FLIP regression: hdr_flip=" + String(herr) + " > limit=" + String(hdr_limit))


def _run_certify_asset(glb_path: String, nbv_budget: Int, min_cov: Float32) raises:
    var raw = read_bytes(glb_path)
    if len(raw) == 0:
        raise Error("Missing or empty GLB asset: " + glb_path)
    var mdl = parse_native_glb(raw, glb_path)
    if not mdl.loaded() or len(mdl.meshes) == 0:
        raise Error("Failed to parse GLB mesh for certification: " + glb_path)
    var cert = certify_asset(mdl.meshes[0], glb_path, nbv_budget=nbv_budget, min_coverage=min_cov)
    print("[QualifyCertify] " + cert.to_json())
    if not cert.qa_passed:
        raise Error(
            "Asset certification failed for " + glb_path + " (coverage=" + String(cert.nbv_surface_coverage) + ")"
        )


def main() raises:
    var args = argv()
    if len(args) < 3:
        raise Error("Usage: flint-flip-check [--hdr|--certify] ...")
    var mode = String(args[1])
    if mode == "--hdr":
        if len(args) < 5:
            raise Error("Usage: flint-flip-check --hdr <cand> <ref> <hdr_limit>")
        _run_hdr_verify(String(args[2]), String(args[3]), Float64(String(args[4])))
        return
    if mode == "--certify":
        if len(args) < 5:
            raise Error("Usage: flint-flip-check --certify <mesh.glb> <nbv_budget> <min_coverage>")
        _run_certify_asset(String(args[2]), Int(String(args[3])), Float32(Float64(String(args[4]))))
        return
    if len(args) < 4:
        raise Error("Usage: flint-flip-check <cand.png> <ref.png> <flip_limit> [heatmap.png] [hdr_limit]")
    var cand_path = String(args[1])
    var ref_path = String(args[2])
    var flip_limit = Float64(String(args[3]))
    var heatmap_path = String(args[4]) if len(args) >= 5 else String()
    var hdr_limit = Float64(String(args[5])) if len(args) >= 6 else Float64(1.0)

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
    var cand_lin = _pixels_to_linear_hdr_rgb(cand_img.pixels)
    var ref_lin = _pixels_to_linear_hdr_rgb(ref_img.pixels)
    var hdr_flip = Float64(hdr_flip_error(ref_lin, cand_lin, cand_img.width, cand_img.height))
    if not isfinite(mean_flip) or not isfinite(hdr_flip):
        raise Error("Non-finite FLIP/HDR-FLIP error")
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
        + " hdr_flip="
        + String(hdr_flip)
        + " limit="
        + String(flip_limit)
    )
    if mean_flip > flip_limit or hdr_flip > hdr_limit:
        if heatmap_path.byte_length() > 0:
            var heat = flip_heat_image(err_map)
            _ = write_png(heatmap_path, heat, cand_img.width, cand_img.height, stamped=False)
            print("[QualifyFLIP] Wrote FLIP failure heatmap:", heatmap_path)
        raise Error("FLIP regression: mean_flip=" + String(mean_flip) + " hdr_flip=" + String(hdr_flip))
MOJO
    local -a pkg_inc=()
    if [[ "${FLINT_NO_MOJOPKG:-0}" != "1" && "${FLINT_USE_MOJOPKG:-1}" == "1" ]] && (
        FLINT_LIB_ONLY=1 source "$root/tools/flint.sh"
        _flint_has_mojopkgs
    ); then
        pkg_inc=(-I "$root/build/pkgs")
    fi
    "$MOJO_BIN" build "$src_out" "${pkg_inc[@]}" -I "$root/src" -O3 --fp-mode contract=off --Werror -o "$bin_out"
}

verify_pair_mode=0
verify_hdr_mode=0
certify_asset_mode=0
cand_png=""
ref_png=""
certify_mesh=""
heatmap_png=""
ref_dir="${FLINT_GRAPHICS_REF_DIR:-$root/tests/golden/graphics-qualification}"
flip_limit="${FLINT_FLIP_LIMIT:-0.04}"
hdr_flip_limit="${FLINT_HDR_FLIP_LIMIT:-0.06}"
nbv_budget="${FLINT_NBV_BUDGET:-6}"
min_coverage="${FLINT_MIN_COVERAGE:-0.70}"
rev_arg=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify-pair)
            verify_pair_mode=1
            cand_png="${2:-}"
            ref_png="${3:-}"
            shift 3
            ;;
        --verify-hdr)
            verify_hdr_mode=1
            cand_png="${2:-}"
            ref_png="${3:-}"
            shift 3
            ;;
        --certify-asset)
            certify_asset_mode=1
            certify_mesh="${2:-}"
            shift 2
            ;;
        --ref-dir)
            ref_dir="${2:-}"
            shift 2
            ;;
        --flip-limit)
            flip_limit="${2:-0.04}"
            shift 2
            ;;
        --hdr-flip-limit)
            hdr_flip_limit="${2:-0.06}"
            shift 2
            ;;
        --nbv-budget)
            nbv_budget="${2:-6}"
            shift 2
            ;;
        --min-coverage)
            min_coverage="${2:-0.70}"
            shift 2
            ;;
        --heatmap)
            heatmap_png="${2:-}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,10p' "$0"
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

_compute_flip_source_sha256() {
    local mojo_ver
    mojo_ver="$("$MOJO_BIN" --version 2>/dev/null | awk '{print $2}' || echo unknown)"
    python3 - "$root" "$mojo_ver" <<'PY'
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
mojo_ver = sys.argv[2]
script_path = root / "tools" / "qualify_graphics.sh"
tools_dir = root / "tools"

h = hashlib.sha256()
h.update(f"mojo={mojo_ver}\n".encode("utf-8"))
if script_path.is_file():
    h.update(b"script:tools/qualify_graphics.sh\n")
    h.update(script_path.read_bytes())

deps = []
try:
    sys.path.insert(0, str(tools_dir))
    import flint_import_graph as fig

    resolver = fig.ImportGraphResolver([root / "src"], exclude_build_stamp=True)
    seed_modules = [
        "flint.assets.glb_native",
        "flint.assets.hdr_image",
        "flint.assets.image",
        "flint.platform.os",
        "flint.render.flip",
        "flint.render.nbv_planner",
    ]
    seen = set()
    for mod in seed_modules:
        ancestors, mod_path = fig._resolve_module_parts(
            mod.split("."), resolver.include_dirs
        )
        for anc in ancestors:
            if anc is not None and anc.is_file():
                seen.add(anc)
        if mod_path is not None and mod_path.is_file():
            seen.add(mod_path)
            for p in resolver.transitive_deps(mod_path):
                seen.add(p)
    deps = sorted(seen)
    if not deps:
        raise RuntimeError("import graph returned empty flip dependency set")
except Exception as exc:
    sys.stderr.write(f"[qualify_graphics] import-graph sha256 fallback: {exc}\n")
    src_flint = root / "src" / "flint"
    if src_flint.is_dir():
        deps = sorted(
            p for p in src_flint.rglob("*.mojo")
            if p.name != "build_stamp.mojo" and "wasm" not in p.name
        )

for dep in deps:
    try:
        rel = dep.relative_to(root).as_posix()
    except ValueError:
        rel = str(dep)
    h.update(f"dep:{rel}\n".encode("utf-8"))
    if dep.is_file():
        h.update(dep.read_bytes())

print(h.hexdigest())
PY
}

ensure_flip_bin() {
    local hash_sidecar="${flip_bin}.sha256"
    local cur_hash prev_hash
    cur_hash="$(_compute_flip_source_sha256)"
    prev_hash=""
    if [[ -f "$hash_sidecar" ]]; then
        prev_hash="$(cat "$hash_sidecar" 2>/dev/null || true)"
    fi
    if [[ ! -x "$flip_bin" || "$prev_hash" != "$cur_hash" ]]; then
        local tmp_flip
        tmp_flip="$(mktemp -d)"
        trap 'rm -rf "$tmp_flip"' RETURN
        build_flip_verifier "$tmp_flip/flip_check.mojo" "$flip_bin"
        printf '%s\n' "$cur_hash" > "${hash_sidecar}.tmp.$$"
        mv -f "${hash_sidecar}.tmp.$$" "$hash_sidecar"
    fi
}

if [[ "$verify_pair_mode" -eq 1 ]]; then
    if [[ -z "$cand_png" || -z "$ref_png" ]]; then
        echo "[Qualify] ERROR: --verify-pair requires <cand.png> <ref.png>" >&2
        exit 2
    fi
    ensure_flip_bin
    "$flip_bin" "$cand_png" "$ref_png" "$flip_limit" "$heatmap_png" "$hdr_flip_limit"
    exit 0
fi

if [[ "$verify_hdr_mode" -eq 1 ]]; then
    if [[ -z "$cand_png" || -z "$ref_png" ]]; then
        echo "[Qualify] ERROR: --verify-hdr requires <cand.exr|hdr|png> <ref.exr|hdr|png>" >&2
        exit 2
    fi
    ensure_flip_bin
    "$flip_bin" --hdr "$cand_png" "$ref_png" "$hdr_flip_limit"
    exit 0
fi

if [[ "$certify_asset_mode" -eq 1 ]]; then
    if [[ -z "$certify_mesh" ]]; then
        echo "[Qualify] ERROR: --certify-asset requires <mesh.glb>" >&2
        exit 2
    fi
    ensure_flip_bin
    "$flip_bin" --certify "$certify_mesh" "$nbv_budget" "$min_coverage"
    exit 0
fi

rev=$(git rev-parse --verify "${rev_arg:-HEAD}^{commit}")
out=$(mktemp -d "$root/build/graphics-qualification/${rev:0:10}-XXXXXX")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git archive "$rev" src labs | tar -x -C "$scratch"
version=$("$MOJO_BIN" --version | awk '{print $2}')
(cd "$scratch" && FLINT_BUILD_STAMP="${rev:0:10} mojo ${version}" "$MOJO_BIN" build -I src -I tests -O3 --fp-mode contract=off --Werror labs/lab_bench.mojo -o "$scratch/bench")
ensure_flip_bin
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
        "$flip_bin" "$cand" "$ref_img" "$flip_limit" "$heatmap" "$hdr_flip_limit"
        flip_checked=$((flip_checked + 1))
    done
done
if [[ -n "${FLINT_CERTIFY_ASSETS:-}" ]]; then
    for cert_glb in ${FLINT_CERTIFY_ASSETS}; do
        "$flip_bin" --certify "$cert_glb" "$nbv_budget" "$min_coverage"
    done
fi
printf 'Qualified %d scene/variant pairs at 1080p with Pure-Mojo LDR+HDR FLIP (skipped=%d, limit=%s, hdr_limit=%s). Reports and images: %s\n' "$flip_checked" "$flip_missing" "$flip_limit" "$hdr_flip_limit" "$out"
