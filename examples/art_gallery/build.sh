#!/usr/bin/env bash
# Rebuild the offline pages served by the gallery.
set -euo pipefail
gallery="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$gallery/../.."
out="$PWD/build/art-gallery"
mkdir -p "$out"
cp "$gallery/index.html" "$out/"
cp -R "$gallery/thumbs" "$out/"

bake() {
    local page="$1" source="$2"
    shift 2
    bash tools/flint.sh sketch "examples/sketches/$source" --release --web \
        --out "$out/$page.html" "$@"
}
bake ember-bloom ember_bloom/main.mojo
bake tidal-loom tidal_loom/main.mojo
bake v12-studio v12_studio/main.mojo
bake hilux-2005 hilux_2005/main.mojo
bake group-controls learn/group_controls/main.mojo
bake orrery-of-tides orrery_of_tides.mojo --frames 96 --fps 24
bake painted-vessel painted_vessel.mojo --frames 48 --fps 24
bash examples/sketches/sunset_farm/build.sh "$out/sunset-farm.html"
