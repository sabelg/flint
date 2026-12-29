#!/usr/bin/env bash
# Build the generated twin of a compiled world as one offline page.
#   build.sh <world folder> <out.html> [--ui page.html] [flint sketch options]
# The world folder comes from tools/spatial/worldgen/compile_world.py. The entity database named in the
# world's site file supplies each object's attributes with their provenance for the inspector.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
world="$(cd -- "${1:?world folder}" && pwd)"
out="${2:?output page}"
shift 2
page="$here/controls.html"
if [[ "${1:-}" == --ui ]]; then
    page="$2"
    shift 2
fi
cd "$here/../../.."
ui="$(mktemp)"
trap 'rm -f "$ui"' EXIT
"${FLINT_SPATIAL_PYTHON:-python3}" -B tools/spatial/worldgen/page_data.py "$world" "$here/assets" "$page" "$ui"
FLINT_TWIN_WORLD="$world" bash tools/flint.sh sketch examples/sketches/spatial_twin/main.mojo --web --release --web-ui "$ui" --out "$out" "$@"
