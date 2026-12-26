# Three Rivers

A playable Flint settlement builder inspired by [Meng To’s village-builder demonstration](https://x.com/MengTo/status/2129456210156126579). Its settlements, architecture, residents and gameplay are authored for Flint. The scenery uses photographed surface materials, a captured sky and layered foliage. [Material credits](materials/CREDITS.md)

Open the exhibit from the Flint Art Gallery. Tap the ground in Overview to walk your villager. Drag to orbit, pinch or scroll to zoom, and use the activity bar or keys 1 through 7. Overview or Escape returns to the wide view. Film tour follows four moving shots over 24 seconds. End tour, Escape or a drag returns control to the player. The Atlas changes landscape or architecture. Each of the three landscapes saves its own settlement in this browser.

The orchard, upper lane, west lane and east bank each accept a cottage or granary. Homes increase gathering yields and granaries increase harvests. Plant and harvest three crop varieties, reel in fish during a bite, follow the boar's trail, and use the hearth to cook from your stores. Trade cooked meals for coins and use coins to purchase building materials. The camera follows the selected job. The cook stirs until the meal is ready, including when another villager is working.

Build the standalone page from the repository root.

```bash
bash tools/flint.sh sketch examples/sketches/three_rivers/main.mojo --release --web --out build/web/three-rivers.html
```

The scene geometry lives in `craft.mojo` with the terrain and vegetation in `valley.mojo` and the horizon in `scenery.mojo`. Settlement rules and animated actors run in `behavior.mojo` as WebAssembly. `main.web.html` provides the accessible controls, camera stations and per-valley saves.

The three character files in `people/` are editable glTF 2.0 skins with embedded textures, walk cycles and activity clips. Work clips sample the same task clock as the handheld tools so restored activities resume at the correct pose.
