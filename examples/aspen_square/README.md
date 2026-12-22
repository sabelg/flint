# Aspen Square · Two seasons in Flint v37

Open AspenSquare.html in a current browser. Flint requests hardware WebGPU first. WebGL 2 is the compatibility path when the browser cannot provide a suitable device. The [WebGPU rendering notes](../../docs/ASPEN_WEBGPU_V37.md) cover shader builds, performance and presentation measurements. The walkthrough is a single local file. It works offline, including the textures, the compiled Mojo walking controller, the room directory and optional ambient sound. Use the browser, as many file viewers disable scripts.

The [parallel visibility measurements](../../docs/ASPEN_PARALLEL_VISIBILITY_V37.md) compare the WebGPU walking build with the previous fixed-quality release. The [engine integration notes](../../docs/WEBGPU_FRAME_PACING_V37.md) explain the worker, secondary views and upload handling. Open `walking-test.html` over HTTP or HTTPS and select **Repeat** for a longer test. **Save data** exports each walk, the first and last FPS for each route, queue and visibility statistics, and the actual render size. A slow display takes longer to complete the same number of frames.

The [v37 capture and performance notes](../../docs/RECONSTRUCTION_V37.md) cover the fountain and lounge reconstructions, editable room exports and measurements. Building also creates `stream/index.html` with predictive room delivery. Serve the `stream` folder over HTTP or HTTPS. Open `walking-test.html` from the same host to measure walking and turning on the current device.

## Open on a phone

The single HTML page is the same for both input modes. For a phone whose file viewer blocks JavaScript, extract the distribution on a computer with Python 3. In that folder run `python3 serve.py --lan` and open the printed Wi-Fi address on your phone. On Windows use `py serve.py --lan`. Use a trusted network. Anyone who can reach that port can request the walkthrough while the command is running. Stop it with Ctrl+C. Without `--lan` the helper only accepts connections from the computer itself.

The sliders button lets you choose Smooth or High detail. Smooth is the touch default. The switch changes the shadow resolution, pixel budget, reflections, distant geometry and material resolution. The web build requests 512-pixel maps on Smooth or 1,024-pixel maps on High detail. Use `?economy` to keep only the 512-pixel set even on desktop. Landscape gives a wider view of the rooms.

### Walking and turning

See [the 60 Hz motion profile](../../docs/ASPEN_SQUARE_60FPS.md) for the deployed-site measurements, GPU pass timings, and the local full-quality experiments.

**While moving** now defaults to **Full detail** (`?fixed`). Walking, turning and zooming retain the selected pixel budget, geometry, material maps, bloom, lens effects and live reflections. Select **Adaptive** (`?auto`) to permit temporary reductions in motion or **Performance** (`?fast`) to start with the lower motion budget. These optional modes restore the selected detail after three quiet frames and for saved photographs.

On a phone, Full detail keeps the normal Smooth resolution, textures and effects. Use `?fixed&high` for the High preset on a phone with enough GPU memory. Full detail updates reflections from the current camera on every frame. A clipped depth pass draws the building shell before shading the reflections. The renderer checks both the main camera and its reflection before skipping objects and keeps a margin for the reflection filter around the horizon.

The browser keeps the canvas at its normal size. In Adaptive and Performance modes it projects a recent floor reflection into the current view while the camera stays close, and updates the pool and nearby wall mirrors separately. While moving, the renderer uses the suite and upper Cooper hall openings to skip objects behind solid walls. The same Mojo movement, contact checks, door animation and modeled terrain remain active.

The [walking test](https://flint-aspen-square.netlify.app/walking-test.html) measures the animation timestamps of new rendered frames. It shows FPS, p95, p99 and the count of intervals longer than 25 ms per walk. **Save data** downloads the raw intervals and viewport details locally. On 120, 180 and 240 Hz displays the frame clock targets 60 Hz. Use `?nativeRate` to follow every browser callback. A browser cannot raise the refresh rate of a 30 Hz display.

See [Flint frame delivery](../../docs/FRAME_DELIVERY_V37.md) for the engine APIs, validation and measured frame times.

## Seasons, lens and photographs

The opening view is a summer evening. Open the sliders and select Summer to change to Winter. In winter the snow button toggles the falling flakes. The sun button changes between bright light and dusk. The three lens choices give natural center focus, a shallower focus effect and a sharp view throughout. Pause to let fine edges settle. Save a photo takes a fresh multisample snapshot without the controls.

The terminal aspen leaf spray, [nine framed prints](Prints.md) and Oushak rug are generated texture assets. The [collection art notes](Collection-art.md) document the additional generated carpets, shop displays and nine high country prints. The branches, trunks, leaves on bent surfaces, architecture and furnishings are placed in the 3D model. The hotel photographs were used as visual reference only.

## Getting around

Walk up Cooper Avenue and through the middle of the canopy. Walk straight past reception to the courtyard. The lift is on the left, opposite the stairs. The Durant lift is across the courtyard. Approach the lift and press E or tap its button, then choose a level. The lift changes levels with a short fade. You can also walk up the stair flights. Suite doors slide automatically.

Use WASD, Shift for a faster walk, drag or arrow keys to look and the wheel to zoom. On a touch screen, move with the left thumb and drag the view with the right. Choose Explore or press M to open the directory. The interactive floor map shows your position on the selected floor. Select any of the 100 suites, use the 28 saved views, or navigate with the bracket keys. H hides the interface and Escape restores it. The sliders button opens controls for sound, lighting, snow, full screen and saving a picture.

The web package includes a suite gallery under `/suites/` with four previews per suite. Search by number or design name, or narrow the results to one building. The Bedrooms and Balconies tabs open the first bedroom or balcony. Choose a second balcony or any additional bedroom in Explore. The Floor plans tab draws the actual modeled partitions and furniture footprints with the entrance on the left. Selecting a diagram starts at the door. Open a suite and use the previous and next arrows or bracket keys to cycle through the rooms in numerical order. Pick a saved view in Explore to return to sightseeing. The standalone file includes the room directory but omits the separate gallery.

The file accepts `?room=404&deck=1&day` for a balcony, `?room=215` for the living area, `?room=215&entry` for the doorway, `?room=110&bed=4` for the fourth bedroom, `?view=2` (zero-based), `?day`, `?low`, `?high`, `?winter`, `?nobloom` and `?clay`. Try the Alpine bedroom at `?view=16`, Studio kitchen at `?view=17`, Reading nook at `?view=18` or Hearthside at `?view=19`. The additional exterior views are Market windows at `?view=20`, Spa garden at `?view=21`, Cooper portico at `?view=22` and Durant row at `?view=23`. Use views 24–27 for the check-in desk, espresso bar, café gallery and boardroom. Append `&day` to start in daylight. Capture mode hides the controls and renders on demand.

## Reconstruction scope

This independent interpretation models the Cooper and Durant buildings with their central circulation, street frontages, heated pool, two spas, lobby, meeting room, fitness area, garages, shops and 100 apartments. Both seasons share one model. The summer setting adds three-dimensional branching aspens, planters, flowering borders and alpine meadows. Winter brings back conifers, snow and steam. The adjacent streets contain original, non-enterable neighboring lodges, with seasonal terrain and forest behind them. The distant ranges use measured elevations and an original terrain shader. The near slopes match the modeled town. Water and surrounding scenery are boundaries of the walking area.

The [archived survey](https://www.aspensquarehotel.com/sites/default/files/files/ArticlesofIncorporation_Units.pdf#page=3) informed the two footprints, four and three above-grade floors, basements, corridors and balconies. The [guest map](https://www.estinaspen.com/wp-content/uploads/2024/10/Aspen-Square-Condo-Map-Breakdown-of-100-units.pdf) and [hotel fact sheet](https://www.aspensquarehotel.com/sites/default/files/asq_hotel_room_fact_sheet_2023_10.19.23.pdf) informed the numbered suite register. Room types total 66 studios, five one-bedroom units, 23 two-bedroom units and six special residences. The [seven plans](https://www.aspensquarehotel.com/stay/floorplans), [gallery](https://www.aspensquarehotel.com/the-property/gallery), [Studio 215](https://tour.truplace.com/property/1424/45585/) and [Suite 119](https://tour.truplace.com/property/1424/45586/) informed the interior designs. Hotel photos and tour assets are excluded from the build.

The 3.2 m floor spacing, outlines, room combinations, private layouts and surfaces are approximations. The joined bays assigned to 220, 314 and 418 are inferred. Furnishings, retail identities, stair routing and the unseen parts of service areas are interpretive. Staff and mechanical spaces are simplified. The result is for visual exploration only. For further alignment, obtain an up-to-date measured survey and overlapping images of each floor and its individual interiors.

## Elevations and mountain rendering

The included `elevations.dem` is a local resampling of the USGS [3D Elevation Program](https://www.usgs.gov/3dep-product-news) [1/3 arc-second tile n40w107](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n40w107/USGS_13_n40w107.tif). The approximate hotel origin is 39.187572° N, 106.817302° W. The elevation at that point is 2,417.42 m. The DEM’s local frame uses metres with +X west and +Z north. Heights are relative to the origin. In the first 190 m, the resampling blends into the street model. This alignment, the immediate surroundings, land cover, ski clearings, cloud cover and seasonal snow are artistic approximations.

`mountain.mojo` builds a Flint NativeMesh with 1,024 bearings and 193 rings. Ring spacing increases with distance out to 14.5 km. High detail draws 393,216 terrain triangles. Smooth draws 98,304 from the same grid. The browser decodes the compact mesh, projects it with the active camera and renders the same topography in planar reflections. Glazing samples a reflection probe rendered from the mesh. The mountain colors and sky come from shaders. There is no background photograph. The two detail levels fit the roots of 10,031 conifers to their respective triangles and bake a filtered mountain shadow map.

No elevation download is needed to build or explore the hotel. To regenerate just the numeric DEM from the original GeoTIFF, run `python3 examples/aspen_square/elevation.py /path/to/USGS_13_n40w107.tif` with NumPy and Pillow. The output consists of little-endian unsigned 16-bit elevations, in sixteenths of a metre with a 512 m offset, ordered by ring then bearing.

## Individual layouts

Each studio combines a service core with its own arrangement of the fireplace, sleeping space and privacy walls. The larger residences use different bedroom approaches, dressing bays, bathroom entrances, dividing walls and dining alcoves. Individual door leaves, transoms, ceiling layouts, window surrounds, balconies, hearths, kitchen cabinets, beds, baths and vanities vary across the collection. Common structural bays, fixtures, standard trim profiles, home appliances and some furniture shapes recur. Unseen spaces are original designs. Floor diagrams depict this interactive model and should never be used as building plans.

Run `python3 examples/aspen_square/plans.py build/aspen` to export all 100 diagrams. The output includes `plans.json` with 4,950 comparisons. The script reads the built scene, aligns the corridor entrances, and checks 10 cm occupancy cells for internal walls, screens, full-height cabinets and chimney breasts. It also tests left-right reflections of equal-sized units. Palette, suite ID, cameras and loose furniture do not contribute. A separate check rejects furniture footprint intersections deeper than 29 mm on both axes. This is a collision-box test, so fine trim, artwork and props need visual review.

The Mojo assembly audit fixes the origin, handedness and architectural envelope across the design register. For each family it compares sorted lists of primitive IDs and three extents rounded to the millimetre. This ignores colors, materials, positions, rotations and construction order. The audit covers one standardized example per brief and all five secondary slider and balcony designs. Each interior family must preserve its collision boundaries. These checks establish differences in construction, while many individual pieces still use the same mesh. The audit also compares all 40 neighboring elevations with dimensions rounded to 10 cm after excluding small ornaments, snow and foliage.

## Source and checks

Rebuild in the Flint v37 checkout with its pinned Mojo 1.3 and WASM linker. The source archive can be placed under examples/aspen_square in that checkout. Both renderers use the repository's touch handler in tools/sketch_walk.js. The minimal build needs no photo downloads or external art tools. Tests and captures use Node with Playwright, Chrome and Sharp. Set CHROME to override the executable. Set ASPEN_OUT to change the build directory.

```sh
bash examples/aspen_square/build.sh
bash examples/aspen_square/build.sh --audit
bash examples/aspen_square/build.sh --verify
bash examples/aspen_square/build.sh --native
node examples/aspen_square/capture.cjs build/aspen
node examples/aspen_square/lenses.cjs build/aspen
node examples/aspen_square/detail_check.cjs build/aspen
node examples/aspen_square/visibility_check.cjs build/aspen
node examples/aspen_square/motion_check.cjs build/aspen
node examples/aspen_square/motion_quality_check.cjs build/aspen
node examples/aspen_square/motion_visibility_check.cjs build/aspen
node examples/aspen_square/terrain_check.cjs build/aspen
node examples/aspen_square/portal_check.cjs build/aspen
node examples/aspen_square/settings_check.cjs build/aspen
node examples/aspen_square/tour.cjs build/aspen
```

The last command uses FFmpeg with H.264 support to make a silent preview. For a local gallery photo, run `bash examples/aspen_square/build.sh --compare /path/to/corridor.jpg 3` after capture. The optional fit.cjs samples 60 lens, pitch and camera position combinations. The normalized image error is a framing and lighting diagnostic for the particular photograph. It says nothing about dimensional accuracy elsewhere.

Mojo builds the instanced NativeMesh geometry, lamp positions, camera views, occupancy volume and walking bounds. The browser handles input, passes nearby collision shapes to WebAssembly, clusters lights and presents the scene with ambient occlusion, directional shadows and planar reflections. The native Vulkan inspector renders a cutaway of Studio 215 with simplified materials. The browser walkthrough has the finished presentation shaders.

For a local, paired WebGL 2 comparison, run `node examples/aspen_square/walk_bench.cjs build/aspen-previous build/aspen` with the previous and current portable walkthroughs in those directories. Use a hardware-accelerated Chrome with WebGL 2 timer queries. The test alternates the previous release, Adaptive and Performance on the same paths with 24 frames per view. It checks matching final camera poses and output sizes, and records timings in `walking-comparison.json`. Elapsed time includes a GPU completion read per batch. The GPU p95 uses individual frame queries. The elapsed p95 uses averages for the 128 paths. This measures render throughput with presentation disabled. Both layouts run on the host GPU, including touch emulation.

To compare Full detail against the previous Full detail and Performance paths, run `node examples/aspen_square/walk_bench.cjs build/aspen-previous build/aspen --full`. The output is `full-comparison.json`. Run `node examples/aspen_square/fidelity_check.cjs build/aspen-previous build/aspen` to check the complete color buffer for three moving frames per path in both layouts. The comparison uses the same browser, model and clock, with the previous Full detail as the reference. For a separate timing check with the interactive render loop, run `node examples/aspen_square/cadence_check.cjs build/aspen`. Browser animation callbacks give a measure of frame scheduling. They do not measure display scanout.

The verification build checks the metric envelope, watertight component meshes, building and kitchen mating contracts and core clearance. The browser check rasterizes the collision set at 12 cm spacing with a 21.2 cm player radius. It checks paths from both buildings' landings to thresholds, kitchens, bed areas, bathrooms and decks, crosses every front door through the Mojo controller, and walks every central stair flight in both directions. It exercises the directory, map, lifts, controls, keyboard and emulated touch. The counts and reachability results are in access.json. The design-envelope IoU test checks consistency of the model dimensions against a rectified design plate. It is not a measured match to a property photograph.


The packed surface maps and artist credits are in [textures](textures/CREDITS.md). Normal runtime and builds use the included WebP files. The optional packer expects the original 1K source maps and Poly Haven library metadata. Pass the source folder to `pack_materials.cjs` and run it again with `hd` as its second argument to rebuild both tiers. See [the refinement notes](Refinements.md) for the rendering changes and verification scope.


## Publishing the walkthrough

After building, run these commands with the same output folder. They render the three sets of previews and derive the floor diagrams from the collision model before packaging.

```sh
node examples/aspen_square/collection_check.cjs build/aspen
node examples/aspen_square/bedroom_check.cjs build/aspen
node examples/aspen_square/balcony_check.cjs build/aspen
python3 examples/aspen_square/package_netlify.py build/aspen
```

The packaging script verifies the compressed model, separates and hashes the texture assets and writes a deployable archive at `build/aspen/netlify/AspenSquare-web.zip`. Only the current release files enter the archive. The portable HTML remains self-contained.

To check a hosted version, pass its root URL with a trailing slash as a second argument to both `verify.cjs` and `gallery_check.cjs`. The latter checks the four sets of 100 preview links, both building filters, room searches and the return path from the 3D walkthrough. Use an existing output directory for captures. The same checks exercise the four new room shortcuts on desktop and emulated touch screens, including landscape navigation. The detail test covers two seasons for all 100 suite entries plus all 28 views in daylight and dusk in both seasons for each device profile. These are rendering and navigation checks. They do not establish photographic accuracy.

### Optional offline gallery

After packaging the web version, run `python3 examples/aspen_square/portable_gallery.py build/aspen` and `node examples/aspen_square/portable_check.cjs build/aspen`. Open the resulting `AspenSquare-Explore.html` in a browser and select Explore, then Browse all 100 suites. This larger single file contains the search filters and previews as well as the full model. The public web package downloads gallery previews separately and uses smaller thumbnail images to reduce data transfer. The 3D model and its material maps are identical.
