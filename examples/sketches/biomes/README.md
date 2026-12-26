# Biomes in Flint

River Crossing is a playable port of one 64 × 48 × 64 region from the public Biomes backup. World coordinates start at (−32, 18, −24). A 320 m landscape sampled from the surrounding shards completes the view. The water volume, terrain edits and fitted rails come from the snapshot. The player can dig into the ground beneath the bridge, collect blocks, and build on either bank.

The browser edition runs the Mojo movement, collision, ray traversal and mesh updates in WebAssembly. Flint draws the scene. WASD or the touch stick moves the player. Drag or use arrow keys to look. Space jumps, E mines, F places, B assembles a Workbench, and C crafts lumber at it. The hotbar selects collected materials. Each solo visit restores the player's last position, inventory, station and terrain edits from this browser.

Three oak logs assemble the 1 × 1 × 3 Workbench on level ground along the +Z axis. This edition fits the blueprint's shapes in one action. Mining the workstation returns its three logs. Oak, birch, rubber and sakura logs each yield four matching lumber at the Workbench. The shared gallery edition accepts up to four invited explorers per crossing. The server checks their inventories and block changes, and serializes edits to the same world. A room expires after 14 days without use.

The original MMO extends well beyond this crossing. Remaining systems include streaming the full world, the full Bikkie item and recipe catalog, character customization and animation, NPC behavior, quests, additional crops, fishing, combat, and persistent MMO accounts. Water and foliage use simplified Flint materials.

The browser also supports wheat farming. Use Farm or G on wild Switch Grass for the original 5% wheat-seed chance. Till soil, plant under open sky, and harvest after two real hours of sun. Crops, their growth clocks and harvests persist in solo and shared worlds. Tilling uses one contextual action.

## Run

From the repository root:

```sh
bash examples/sketches/biomes/build.sh
python3 -m http.server 8000 --directory build/art-gallery
```

Open http://localhost:8000/biomes.html for solo play. Rooms use the gallery Worker and its existing R2 bucket. For the native Linux game build and run:

```sh
pixi run mojo build -I src -I examples/sketches/biomes --Werror --fp-mode contract=off -O3 examples/sketches/biomes/native.mojo -o build/biomes-native
./build/biomes-native
```

Native play supports keyboard movement, mining, placement and the Workbench. Keys 1–4 select oak, stone, grass and oak lumber. Browser saves and hosted rooms are available in the gallery edition.

## Source

The world comes from the 2026-05-16 snapshot. See [terrain provenance](terrain/README.md) for the extraction and cell checks. The [block atlas](art/import_art.py), [Workbench](art/workbench.py), [visitor](art/import_visitor.py), and [blueprint](blueprints.mojo) retain their upstream provenance. Biomes is credited to Global Illumination, Inc. [Original software and assets](https://github.com/ill-inc/biomes-game/tree/669da235acbc5ec19720b047889c4aaa1c013ce2) · [MIT license](art/LICENSE-Biomes.txt)
