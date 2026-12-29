#!/usr/bin/env bash
# Run from anywhere inside a Flint checkout. The optional second argument
# supplies the soundtrack only. Without it the film is rendered silently.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../.." && pwd)
mode=${1:-film}
soundtrack=${2:-}
if [[ -n $soundtrack ]]; then
    soundtrack=$(realpath "$soundtrack")
fi
if [[ -n ${FIT:-} ]]; then FIT=$(realpath "$FIT"); fi
cd "$root"
out=${OUT:-build/dawn/rebuild}
mkdir -p "$out"
flags=(-I src -I tests -I "$src" -O3 --fp-mode contract=off --Werror)
pixi run mojo build "${flags[@]}" "$src/bake_rig.mojo" -o "$out/bake"
if [[ $mode == fit ]]; then
    [[ -d $soundtrack ]] || { echo 'Pass the directory of 1920x1080 calibration frames' >&2; exit 2; }
    "$out/bake" "$out/unfitted.glb" --unfitted
    pixi run mojo build "${flags[@]}" "$src/refine.mojo" -o "$out/refine"
    "$out/refine" "$out/unfitted.glb" "$soundtrack" "$out/calibration.txt" --check | tee "$out/fit.log"
    FIT="$out/calibration.txt"
fi
calibration=()
if [[ -n ${FIT:-} ]]; then calibration=("$FIT"); fi
"$out/bake" "$out/traveler.glb" "${calibration[@]}"
case "$mode" in
    rig|fit) exit 0 ;;
    film) count=1039; width=2304 ;;
    orbit) count=288; width=1920 ;;
    *) echo 'Usage: render.sh rig|orbit|film|fit [soundtrack or frame directory]' >&2; exit 2 ;;
esac
pixi run mojo build "${flags[@]}" "$src/film.mojo" -o "$out/render"
mkdir -p "$out/$mode"
jobs=${JOBS:-6}
for ((start=0;start<count;start+=16)); do
    stop=$((start+16))
    if ((stop>count)); then stop=$count; fi
    "$out/render" "$out/traveler.glb" "$start" "$stop" "$width" "$out/$mode" "$mode" "${calibration[@]}" &
    pids+=("$!")
    if ((${#pids[@]}>=jobs || stop==count)); then
        for pid in "${pids[@]}"; do wait "$pid"; done
        pids=()
    fi
done
# Only the delivery encode needs an external media tool.
audio=(-an)
if [[ -n $soundtrack && $mode == film ]]; then
    audio=(-i "$soundtrack" -map 0:v:0 -map 1:a:0 -c:a aac -b:a 192k -t 43.291667)
fi
"${FFMPEG:-ffmpeg}" -v error -y -framerate 24 -i "$out/$mode/%d.png" "${audio[@]}" \
    -frames:v "$count" -vf scale=1920:1080:flags=lanczos:out_color_matrix=bt709 \
    -c:v libx264 -preset fast -crf 16 -pix_fmt yuv420p -colorspace bt709 \
    -color_primaries bt709 -color_trc bt709 -movflags +faststart "$out/$mode.mp4"
