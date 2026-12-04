#!/usr/bin/env bash
# Rebuild the offline pages served by the gallery.
set -euo pipefail
gallery="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$gallery/../.."
out="$PWD/build/art-gallery"
web=--web
if [[ "${1:-}" == "--hosted" ]]; then web=--web-hosted; shift; fi
if (( $# )); then echo "Usage: bash examples/art_gallery/build.sh [--hosted]" >&2; exit 2; fi
mkdir -p "$out/remix"
cp tools/flint-viewer.mjs "$gallery/embed.html" "$out/"
cp "$gallery/index.html" "$gallery/phone-test.html" "$gallery/phone-test.mjs" "$out/"
cp -R "$gallery/thumbs" "$out/"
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
