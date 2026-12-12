#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
out="${1:-build/art-gallery}"
mode="${2:---web}"
mkdir -p "$out"
source_dir=examples/sketches/biomes
bash tools/flint.sh sketch "$source_dir/main.mojo" --release "$mode" --out "$out/biomes.html"
cp "$source_dir/art/items.png" "$out/biomes-items.png"
cp "$source_dir/art/LICENSE-Biomes.txt" "$out/biomes-license.txt"
python3 "$source_dir/terrain/server_region.py" "$out/biomes.region"
cp examples/art_gallery/transfer/biomes-garden.mjs "$out/biomes-garden.mjs"
