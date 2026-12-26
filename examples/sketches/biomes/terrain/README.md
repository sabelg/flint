# Biomes river crossing terrain

This 64 × 48 × 64 region occupies upstream world coordinates `[-32, 32) × [18, 66) × [-24, 40)` (x, y, z). It includes the cobblestone bridge, its oak fence rails, the river, birch trees, gravel paths, soil and basalt strata. Flint's local spawn stands on the western bridge approach at (17.5, 15, 29.5). Heights and distances are in block units.

Outside the editable area, a 320 × 320 meter horizon follows the same snapshot, including its ridgelines, buildings, tree canopies, and water. The horizon mesh retains separate ground, trunks, canopies, and roofs with air between them. It keeps one-meter voxels at the editable boundary, then samples neighboring columns at two-, four-, and eight-meter intervals. Ground, foliage, water and buildings share the playable terrain atlas. Only faces visible from the editable region are included on the outer side of distant geometry.

The source is the official [Biomes development snapshot of May 16, 2026](https://github.com/ill-inc/biomes-game/releases/tag/data-snapshot-2026-05-16). Its SHA-256 is `ac211539b14b29d2a07a405f6b763583722666319d2aa9bf9ca056aad4180033`. The importer reads the seed, diff, water level and shape components of the 18 intersecting shards. The shipped data contains terrain values and shape indices. Water occupies a cell when the upstream water level is positive and the terrain cell is empty. Flint uses a uniform water surface within those cells. Ground plants and tree species retain the upstream registry order using compact IDs 129–190.

The shapes follow the upstream [eight-subvoxel shape definitions](https://github.com/ill-inc/biomes-game/blob/669da235acbc5ec19720b047889c4aaa1c013ce2/src/galois/js/assets/shapes.ts) and [axis transforms](https://github.com/ill-inc/biomes-game/blob/669da235acbc5ec19720b047889c4aaa1c013ce2/src/galois/py/assets/impl/shapes.py). The bridge includes rotated oak fence pieces and shaped approaches. Each face rectangle covers exactly its exposed subvoxels. Full cube and Workbench step orientations are also available.

## Rebuild from the upstream archive

Run these commands from the Flint repository root. The checked-in modules work offline. Rebuilding them requires Node, msgpackr, Python 3 and zstd. The horizon baker also needs NumPy.

```bash
dir=examples/sketches/biomes/terrain
cache=build/biomes
mkdir -p "$cache"
curl -fL https://github.com/ill-inc/biomes-game/releases/download/data-snapshot-2026-05-16/biomes_data_snapshot.tar.gz -o "$cache/snapshot.tgz"
echo 'ac211539b14b29d2a07a405f6b763583722666319d2aa9bf9ca056aad4180033  build/biomes/snapshot.tgz' | sha256sum -c
npm install --prefix "$cache" --no-save msgpackr@2.1.4
tar -xzOf "$cache/snapshot.tgz" backup.json | NODE_PATH="$PWD/$cache/node_modules" node "$dir/extract_shards.cjs" > "$cache/crossing.ndjson"
python3 "$dir/import_region.py" "$cache/crossing.ndjson" "$dir/data.mojo"
python3 "$dir/import_shapes.py" "$cache/crossing.ndjson" "$dir/shapes.mojo"
tar -xzOf "$cache/snapshot.tgz" backup.json | NODE_PATH="$PWD/$cache/node_modules" node "$dir/extract_shards.cjs" --surroundings > "$cache/surroundings.ndjson"
python3 "$dir/import_backdrop.py" "$cache/surroundings.ndjson" "$dir/backdrop.mojo"
```

The uncompressed local cell bytes, in y/z/x traversal order, have FNV-1a (32-bit) fingerprint `1909758617`. The decoder and the compiled Mojo accessor produce the same value for all 196,608 cells.
