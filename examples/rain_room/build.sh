#!/usr/bin/env bash
# Rebuild from the v37 repository. No generated assets are required as inputs.
set -euo pipefail
d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$d/../.."
out="${RAIN_OUT:-$PWD/build/rain_room}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
if [[ -x .pixi/envs/default/bin/mojo ]];then
    prefix="$PWD/.pixi/envs/default"
    export PATH="$prefix/bin:$PATH" MODULAR_HOME="$prefix/share/max" LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
fi
build() {
    mojo build -I src -I tests -I "$d" -O3 --fp-mode contract=off --Werror "$1" -o "$out/$2"
}
cli() { python3 tools/flint_cli.py unrender multiview "$@"; }
build "$d/main.mojo" room
"$out/room" "$d/room.views" "$out"
python3 "$d/build_walk.py" "$out"
python3 "$d/package_web.py" "$out"
if [[ "${1:-}" == --minimal ]]; then exit 0; fi
node "$d/capture.cjs" "$out"
node "$d/thumbs.cjs" "$out"
python3 "$d/package_web.py" "$out"
cli "$d/room.views" --out "$out/layout" --max-check-px 1
cli "$d/objects.views" --out "$out/study" --images "$out/plates" --panels "$d/window.panels" --max-check-px 2.25
if [[ "${1:-}" == --verify || "${1:-}" == --native ]];then
    build tests/test_flint_v5_multiview_fit.mojo test-fit
    "$out/test-fit"
    build "$d/verify_export.mojo" verify-export
    "$out/verify-export" "$out/study/surfaces.glb"
    node "$d/check.cjs" "$out"
    node "$d/check_pc.cjs" "$out"
    node "$d/check_sound.cjs" "$out"
    node "$d/check_storm.cjs" "$out"
    node "$d/check_window.cjs" "$out"
    node "$d/check_wind.cjs" "$out"
    node "$d/review_check.cjs" "$out"
    if cli "$out/modified.views" --max-check-px 2.25 --out "$out/negative" >"$out/negative.log" 2>&1;then
        echo "An error in an independent view passed the threshold." >&2
        exit 1
    fi
    python3 "$d/check_fit.py" "$out"
fi
if [[ "${1:-}" == --native ]];then
    build "$d/native.mojo" native
    mkdir -p "$out/vk"
    "$out/native" "$d/room.views" "$out/vk"
fi
echo "Ready at $out/RainRoom.html and $out/RainRoomPC.html"
