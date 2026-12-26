#!/usr/bin/env bash
# Rebuild the WebGPU Tier-1 + Scene v7 + WASM AudioWorklet gallery pages.
set -euo pipefail
gallery="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$gallery/../.."
out="$PWD/build/art-gallery"
web=--web-hosted
while (( $# )); do
    case "${1:-}" in
        --hosted) web=--web-hosted; shift ;;
        --single-file) web=--web; shift ;;
        *) echo "Usage: bash examples/art_gallery/build.sh [--hosted|--single-file]" >&2; exit 2 ;;
    esac
done
mkdir -p "$out/remix" "$PWD/build/wasm"

# Auto-build freestanding wasm32 AudioWorklet so every gallery page ships live procedural audio + u_audio[4]
audio_wasm="$PWD/build/wasm/audio_worklet.wasm"
if [[ ! -f "$audio_wasm" || "src/flint/audio/wasm_worklet.mojo" -nt "$audio_wasm" ]]; then
    mojo_bin="$(command -v mojo || true)"
    if [[ -z "$mojo_bin" && -x "$PWD/.pixi/envs/default/bin/mojo" ]]; then
        mojo_bin="$PWD/.pixi/envs/default/bin/mojo"
    fi
    if [[ -n "$mojo_bin" ]]; then
        python3 tools/sketch_wasm.py --mode audio-worklet "$mojo_bin" src/flint/audio/wasm_worklet.mojo "$audio_wasm"
    fi
fi
if [[ -f "$audio_wasm" ]]; then
    export FLINT_AUDIO_WASM="$audio_wasm"
fi

cp tools/flint-viewer.mjs "$gallery/embed.html" "$out/"
cp "$gallery/index.html" "$gallery/phone-test.html" "$gallery/phone-test.mjs" "$out/"
cp -R "$gallery/thumbs" "$out/"
cp "$gallery/alder-pass.html" "$out/"
cp -R "$gallery/yokohama-bay" "$gallery/fern-stall" "$gallery/oxford-district" "$out/"
python3 tools/flint_cli.py figure build examples/figure/wren.flfig --out "$out/wren.glb"
python3 examples/figure/package.py "$out/wren.glb" examples/figure/wren.json "$out/wren.html" --link wren.glb
tavi_report=$(mktemp)
python3 tools/flint_cli.py figure build examples/figure/tavi.flfig --out "$out/tavi.glb" > "$tavi_report"
python3 examples/figure/package.py "$out/tavi.glb" examples/figure/tavi.json "$out/tavi.html" --report "$tavi_report" --link tavi.glb
rm -f "$tavi_report"
python3 tools/flint_cli.py figure build examples/figure/vesna.flfig --out "$out/vesna.glb"
python3 examples/figure/package.py "$out/vesna.glb" examples/figure/vesna.json "$out/vesna.html" --link vesna.glb
mkdir -p "$out/films"
cp "$gallery/films/alder-pass.mp4" "$gallery/films/alder-pass-mobile.mp4" "$out/films/"
cp "$gallery/scanner.html" "$gallery/acting.html" "$out/"
cp -R "$gallery/scan" "$gallery/deepsong-assets" "$out/"
python3 "$gallery/remix_runtime.py" decoder "$out"
cp "$gallery/deepsong.html" "$out/"

bake() {
    local page="$1" source="$2"
    shift 2
    bash tools/flint.sh sketch "examples/sketches/$source" --release "$web" \
        --out "$out/$page.html" "$@"
    python3 "$gallery/remix.py" "$out/remix/$page.zip" "examples/sketches/$source" "$@"
}
bash examples/sketches/biomes/build.sh "$out" "$web"
bake living-worlds 09_living_worlds.mojo
FLINT_PLANAR_TEXTURES=1 FLINT_MOBILE_TEXTURE_CAP=1024 bake fern-exchange fern_exchange/main.mojo
FLINT_MOBILE_TEXTURE_CAP=512 bake crown-of-salt saltcrown/main.mojo
FLINT_MOBILE_TEXTURE_CAP=512 bake harbor-keep harbor_keep/main.mojo
# Keep the tree cutouts and tiled roofs at their authored resolution from the first frame.
(web=--web; bake three-rivers three_rivers/main.mojo)
bake last-negative last_negative/main.mojo
bake pocket-post pocket_post/main.mojo
bake versewood versewood/main.mojo
bake ion-ribbon ion_ribbon/main.mojo
bake switchyard switchyard/main.mojo
bake dust-run dust_run/main.mojo
bake maroon-glade maroon_glade/main.mojo
bake asset-studio learn/asset_studio/main.mojo
bake first-prop learn/first_prop/main.mojo
bake work-light learn/work_light/main.mojo
bake bellkeepers-coast bellkeepers_coast/main.mojo
bake saltline saltline/main.mojo
bake ember-bloom ember_bloom/main.mojo
bake tidal-loom tidal_loom/main.mojo
bake v12-studio v12_studio/main.mojo
bake hilux-2005 hilux_2005/main.mojo
bake group-controls learn/group_controls/main.mojo
bake orrery-of-tides orrery_of_tides.mojo --frames 96 --fps 24
bake painted-vessel painted_vessel.mojo --frames 48 --fps 24
bash examples/sketches/sunset_farm/build.sh "$out/sunset-farm.html" "$web"
python3 "$gallery/remix.py" "$out/remix/sunset-farm.zip" examples/sketches/sunset_farm/main.mojo


# The standalone engine build can run offline. A matched benchmark additionally
# needs the pinned Three.js package described in docs/research/matched-belfry.
if [[ -n "${FLINT_BENCH_THREE:-}" ]]; then
    python3 docs/research/matched-belfry/prepare.py --three "$FLINT_BENCH_THREE" --out "$out/renderer-lab"
elif [[ ! -f "$out/renderer-lab/index.html" ]]; then
    python3 - "$out/index.html" <<'PYINDEX'
from pathlib import Path
import sys
p=Path(sys.argv[1])
p.write_text(p.read_text().replace('<a href="renderer-lab/index.html">Compare Flint and Three.js on this device</a>', ''))
PYINDEX
fi
