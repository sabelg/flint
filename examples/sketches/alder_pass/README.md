# Alder Pass

A nine-second shot for testing whether an agent can revise an editable object, retain the camera and lighting, and show the difference in a rendered film. The mountain-valley composition was inspired by [rewind’s reference](https://x.com/rewind02/status/2129912167889830372). The video uses original Flint geometry for the terrain, chalets, ridges, grass, conifer branches and chimney plumes.

`before.json` and `after.json` share the same GLB, lighting and `descent.flseq`. The revision changes one coordinate of the **Gate boulder**. The review landmark is the midpoint of the front gable's roof ridge on **Chalet 1**. In the GLB coordinate system, positive X moves the boulder to camera-left on this shot.

## Run the pilot

Run these commands from the engine checkout. Each render writes a new directory. FFmpeg with libx264 is needed for the MP4.

```bash
bash tools/flint.sh render-sequence examples/sketches/alder_pass/before.json output/alder-before
bash tools/flint.sh render-sequence examples/sketches/alder_pass/after.json output/alder-after
bash tools/flint.sh render-sequence examples/sketches/alder_pass/after.json output/alder-frames --sample 0 106 118 130 215
```

From a Studio agent with this checkout open, call `director.render_sequence` with the following arguments for a review halfway through the changed visibility interval.

```json
{"job":"examples/sketches/alder_pass/after.json","output":"output/alder-agent-review","frame":118}
```

Request the same frame from the original job in another output directory. Omit `frame` to render the film. A job that is still running blocks this MCP call. Each output includes the resolved settings and source hashes in `render.json`.

## Regenerate and measure

The GLB contains editable named nodes and embeds its textures. To regenerate it, build and run the Mojo authoring program in the project's Pixi environment.

```bash
pixi run mojo build examples/sketches/alder_pass/build_scene.mojo -I src -I tests -O3 --fp-mode contract=off --Werror -o build/alder-scene
build/alder-scene examples/sketches/alder_pass/valley.glb
python3 examples/sketches/alder_pass/measure_reveal.py
```

The measurement script requires NumPy. It intersects the camera-to-gable segment with the exported boulder triangles at all 216 frame times. It checks that the landmark starts covered, stays visible after its reveal, and clears 24 frames earlier in the revision. Use `--fit` to solve the horizontal move again after changing the camera or geometry. Visibility here measures this specific roof landmark. Other buildings may already be visible beside the rock.

## Detailed cut

The detailed scene adds a weathered pasture fence, irregular nearby firs, tiled roofs, timber balconies and a gliding raven. The shot uses the revised boulder placement and the original camera keys, sun and HDR environment. The second Director track in `flight.flseq` controls the raven’s local translation, rotation and scale. Its target ID is bound to the named mesh in `detailed.json`.

```bash
build/alder-scene examples/sketches/alder_pass/alder-detailed.glb --detailed
bash tools/flint.sh render-sequence examples/sketches/alder_pass/detailed.json output/alder-detailed
```

## Materials

The foreground rock uses Poly Haven’s [Boulder 01](https://polyhaven.com/a/boulder_01), packed from the 1K glTF distribution. The meadow and mountain rock use [Rocky Terrain 02](https://polyhaven.com/a/rocky_terrain_02). The evergreen sprays use the diffuse and alpha maps from [Fir Tree 01](https://polyhaven.com/a/fir_tree_01), combined into a 768-pixel atlas. The terrain maps, model and photographs are [CC0](https://polyhaven.com/license). The distant canopy, sky panorama and HDR lighting come from the [Three Rivers materials](../three_rivers/materials/CREDITS.md).

## Downhill overlook

The overlook follows the reference's downhill camera move. The village is visible from the first frame. The shot is 218 frames at 24 fps. The GLB contains separate chalets, roof finishes, stone foundations, both foreground outcrops, three layers of alpine peaks, distant foothills, and fir groves at several elevations. The camera keys are in `overlook.flseq`.

Build from the engine checkout in the Mojo 1.2 environment. The included GLB can also be rendered directly. Add `--blockout` after a separate destination GLB to regenerate the layout study.

```bash
shot=examples/sketches/alder_pass
pixi run mojo build "$shot/build_overlook.mojo" -I "$shot" -I src -I tests -O3 --fp-mode contract=off --Werror -o build/alder-overlook-author
build/alder-overlook-author "$shot/overlook.glb"
bash tools/flint.sh render-sequence "$shot/overlook.json" build/alder-overlook-native --frames-only
pixi run mojo build "$shot/finish_overlook.mojo" -I "$shot" -I src -I tests -O3 --fp-mode contract=off --Werror -o build/alder-overlook-finish
python3 "$shot/finish_film.py" build/alder-overlook-finish build/alder-overlook-native output/alder-overlook-film
```

The finishing pass reads the same camera and mesh transforms to depth-test drifting mist and rising smoke, then applies directional shadows and the display grade. Move or scale a `Mist pocket` node to change its volume. Each `Smoke` node anchors a plume at a chimney. The film receipt records the asset, camera, finishing source, executable, and MP4 hashes.

The earth and scree textures incorporate Poly Haven's [Brown Mud Rocks 01](https://polyhaven.com/a/brown_mud_rocks_01) and [Rock Face 03](https://polyhaven.com/a/rock_face_03). The sky uses [Kloofendal 48d Partly Cloudy Pure Sky](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky). The canopy atlas contains two orthographic views baked from [Fir Tree 01](https://polyhaven.com/a/fir_tree_01). These assets are licensed [CC0](https://polyhaven.com/license).

## Cinematic overlook

The cinematic cut uses the same 24 fps camera track and an editable limestone skyline above a surveyed valley. The camera passes the high-resolution trail soil, juniper sprays and wildflowers before opening onto the spruce canopy, dry-stone walls, bell tower and hillside chalets. Distances beyond the village are compressed to fit the film set. The atmospheric pass recovers the survey distance for the haze at the head of the valley.

The 481 × 240 terrain grid looks northeast at 63° from 48.68818° N, 113.97579° W in Montana. The four `mcdonald-*.png` maps store elevation angle, altitude and the two terrain gradients in their red and green channels. Elevation samples span 1.05–39.5 km from the survey position. The summit caps and foreground are authored in Mojo. United States 3DEP, GMTED2010 and SRTM terrain data courtesy of the U.S. Geological Survey, distributed through Mapzen Terrain Tiles. [Dataset](https://registry.opendata.aws/terrain-tiles/) · [Attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)

The review compares ten scene and lighting takes with ten combinations of haze density, highlight warmth, saturation, midpoint contrast and toe lift. Every combination has renders at frames 0, 106 and 215. The regional comparison weights sky, peaks, horizon, forest, village, trail and east flank equally. The review sheet also includes the previous film at the same frame times.

Variation 61 uses scene take 6 and finish 0. To rebuild it, compile both Mojo programs with the commands in the preceding section, then run the following from the checkout root.

```bash
shot=examples/sketches/alder_pass
build/alder-overlook-author "$shot/cinematic-overlook.glb" --cinematic 6
bash tools/flint.sh render-sequence "$shot/cinematic-overlook.json" build/alder-cinematic-native --frames-only
python3 "$shot/finish_film.py" build/alder-overlook-finish build/alder-cinematic-native output/alder-cinematic-film --job "$shot/cinematic-overlook.json" --look 0
```

### Trail sun and drifting mist

Use the `sunbreak` finish on the cinematic overlook for a diagonal patch of morning light across the trail bend. The shadow map gates the direct light. The mist pass integrates wind-driven density through ellipsoids around the scene's `Mist pocket` nodes and stops each view ray at the depth of the terrain, roofs or alpha-tested spruce branches. Moving or scaling a pocket in the scene changes where the mist gathers. Chimney plumes rise independently.

After compiling the finisher and rendering the native frames as above, run the lighting revision.

```bash
python3 "$shot/finish_film.py" build/alder-overlook-finish build/alder-cinematic-native output/alder-sunbreak --job "$shot/cinematic-overlook.json" --look sunbreak
```

### Three-second trail study

The study follows frames 144–215 of the original descent at 24 fps. The camera and drifting mist use the original shot time. The study adds an eroded runoff channel, shale deposits, spruce boughs that cast shadows on the trail, a clearing with young trees, two new village buildings and successive blue-grey spurs in the middle of the valley. The longer barn replaces the two overlapping chalets at the front of the settlement. The bell tower and pale gable mark the opposite end of the village.

```bash
shot=examples/sketches/alder_pass
build/alder-overlook-author "$shot/trail-study.glb" --trail-study
bash tools/flint.sh render-sequence "$shot/trail-study.json" build/alder-study-native --sample $(seq 144 215)
python3 "$shot/finish_film.py" build/alder-overlook-finish build/alder-study-native output/alder-study-film --job "$shot/trail-study.json" --look woodland --frame-range 144 215
```

### Morning pass

The morning pass pairs a warm limestone face on the right summit with darker spruce below it. Narrow mist pockets move behind the first row of trees. Three chalet roofs catch grazing light beyond the diagonal opening across the trail. The camera uses the original 218-frame descent.

```bash
shot=examples/sketches/alder_pass
build/alder-overlook-author "$shot/morning-pass.glb" --morning-pass
bash tools/flint.sh render-sequence "$shot/morning-pass.json" build/alder-morning-native --frames-only
python3 "$shot/finish_film.py" build/alder-overlook-finish build/alder-morning-native output/alder-morning-film --job "$shot/morning-pass.json" --look morning
```

### Layered middle ridges

The ridgeline take adds four overlapping spurs to the morning pass. Edit the crest heights in `interlocking_spurs` to move the shoulders and saddles across the valley. The terrain blends into the surveyed flanks. Spruce roots follow the reshaped triangles, and the far slopes take on a cooler color with distance.

```bash
shot=examples/sketches/alder_pass
build/alder-overlook-author "$shot/ridgeline.glb" --ridgeline
bash tools/flint.sh render-sequence "$shot/ridgeline.json" build/alder-ridgeline-native --frames-only
python3 "$shot/finish_film.py" build/alder-overlook-finish build/alder-ridgeline-native output/alder-ridgeline-film --job "$shot/ridgeline.json" --look morning
```

### Broad valley floor

The valley-floor take opens a glacial shelf behind the village. The width tapers upstream, where two low spurs project into the meadow. Four editable `Valley inversion` nodes set the positions and extents of the pooled mist. The morning finish integrates each volume up to the first visible surface.

```bash
shot=examples/sketches/alder_pass
build/alder-overlook-author "$shot/valley-floor.glb" --valley-floor
bash tools/flint.sh render-sequence "$shot/valley-floor.json" build/alder-valley-native --frames-only
python3 "$shot/finish_film.py" build/alder-overlook-finish build/alder-valley-native output/alder-valley-film --job "$shot/valley-floor.json" --look morning
```

### Natural light

This take reshapes the limestone skyline around the reference silhouettes and raises a spruce-covered moraine behind the village. The upper canopy clears the low mist. The trailhead outcrop uses a joint-fracture field and geodesic moss growth over the scanned rock, and the small trail stones use a separate 1,800-face mesh. Wind-combed grass catches grazing light along the verge.

The natural finish fits distance-dependent haze from two reference patches across frames 0, 106 and 215. The median near and far linear-luminance contrasts are 0.116 and 0.083. The assumed survey ranges of 2.2 km and 8 km give an extinction coefficient of approximately 0.0566 per kilometre. These ranges describe the scene scale used for the fit.

```bash
shot=examples/sketches/alder_pass
build/alder-overlook-author "$shot/natural-light.glb" --natural-light
bash tools/flint.sh render-sequence "$shot/natural-light.json" build/alder-natural-native --frames-only
python3 "$shot/finish_film.py" build/alder-overlook-finish build/alder-natural-native output/alder-natural-film --job "$shot/natural-light.json" --look natural
```

### Editable landscape takes

From the Flint repository root, save a JSON object with the controls you want to change. An empty object reproduces the natural-light scene. The following take raises the wooded moraine six metres and lifts the four pooled mist volumes two metres.

```json
{"ridge_height_m": 6, "mist_height_m": 2}
```

```bash
python3 tools/art_landscape.py schema
python3 tools/art_landscape.py preview take.json build/alder-take-frame --frame 106 --width 768
python3 tools/art_landscape.py preview take.json build/alder-take-mist --frame 106 --width 768 --solo mist
python3 tools/art_landscape.py export take.json build/alder-take.glb
```

Use a fresh destination for each take. The preview directory contains a PNG and a receipt with its camera frame, control values, content hashes and cache hits. Changing only mist height or switching solo layers reuses the underlying scene capture. The schema also exposes valley-floor width in metres, spruce height as a multiplier, rock moss growth in years, and a deterministic moss seed. The canopy and ridge solos show visible geometry, the mist solo shows pooled valley mist, and the moss solo shows the colony mask on the trailhead rocks.
