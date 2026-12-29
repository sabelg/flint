# Farm Sector 01 — Phase III: Semantic World Generation

Phase III implements the approved "Approach A — Semantic Twin". The photogrammetry of Phases I and II stays the
source of terrain, positions, scale and identity; the picture on screen is generated from entity descriptions.
Gaussian splatting is out of scope and no reconstruction job was rerun.

Proof-of-concept sector: 58 × 40 m between the round water tank and the camera pole (site frame east −80…−22,
north 3…43), drawn with an apron of ground around it as context.

## Where things are

| What | Where |
|---|---|
| Compiler, profiles, model recipes, server, tests | `tools/spatial/worldgen/` |
| World sketch and page (Flint Sketch, web) | `examples/sketches/spatial_twin/` |
| Renderer options added | `tools/sketch_web.html`, `tools/sketch_shadows.js` |
| Entity database of this phase | `<data>/phase3/scene.db` (copy of the Phase II database, extended) |
| Site description | `<data>/phase3/site.json` (copy: `tools/spatial/worldgen/sites/farm-sector-01.site.json`) |
| Compiled world | `<data>/phase3/world/` |
| Served page | `<data>/phase3/site/index.html` |
| Evidence | `<data>/phase3/evidence/` |

`<data>` is `/home/user/FlintProjects/farm-sector-01/capture-2026-12-28`. Captures, databases, compiled worlds and
evidence stay outside Git. Phase I (`<data>/scene`, port 8795) and Phase II (`<data>/phase2`, port 8796) are
untouched: Phase III only reads the Phase II rasters and inventory and works on its own copy of the database.

## Preview

Unit `flint-spatial-twin` (user service, loopback only) serves the page and the design API on port 8797:

    systemd-run --user --unit flint-spatial-twin python tools/spatial/worldgen/serve.py <data>/phase3/site --db <data>/phase3/scene.db --port 8797

From the MacBook:

    ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8795:127.0.0.1:8795 -L 127.0.0.1:8796:127.0.0.1:8796 -L 127.0.0.1:8797:127.0.0.1:8797 user@100.73.237.104

then http://127.0.0.1:8797/ (generated twin), http://127.0.0.1:8796/ (Phase II), http://127.0.0.1:8795/ (Phase I).
The Compare button needs port 8796 forwarded too. URL parameters: `state=scan|twin|studio`, `mode=walk|air`,
`select=<code>`, `compare=1`.

## One database, three states

The entity database stays the single authority. Every entity keeps its UUID and code from Phase II; Phase III adds

- table `attribute(entity, name, value, unit, provenance, basis, updated)` — one row per attribute with its
  provenance: `measured`, `observed`, `user_confirmed`, `estimated`, `inferred` or `generated`, and the basis in words;
- table `generation(entity, profile, generator, params, seed, compiler, updated)` — how the object was generated;
- a `generated` representation and a new version per generated entity.

States of the same scene, not separate products:

- **Reality Scan** — the Phase II viewer over the same UUIDs (opened from the page, or side by side with Compare).
- **Generated Twin** — the compiled world as the database describes the property.
- **Design Studio** — the twin plus a design: move, rotate, scale, hide, remove, replace, add; undo and redo;
  designs are saved to the database as `proposal` rows through `/api/designs`, and can be exported and imported
  as files. A design never alters the entity it refers to. Removing an object removes its mesh and its soil basin;
  nothing of it is painted on the ground.

Current database: 336 entities; 101 generated; 808 attribute rows (measured 101, observed 226, user-confirmed 59,
estimated 188, inferred 67, generated 167). Positions are photogrammetric with drone-GPS scale; no dimension has
been checked with a tape, and the inspector says so.

## Pipeline

    make_assets.py <downloads> examples/sketches/spatial_twin/assets --fetch --leaf-rgb 76 112 40 --canopy-rgb 58 86 38 --sun-bearing 215
    compile_world.py <site.json> <world folder>
    examples/sketches/spatial_twin/build.sh <world folder> <out.html>
    serve.py <site folder> --db <scene.db> --port 8797
    node test_twin.mjs http://127.0.0.1:8797/ <evidence folder> <playwright-core>
    node evidence.mjs <twin url> <scan url> <views.json> <out>;  python compose_evidence.py <out> <views.json> <originals> <sheets>

`compile_world.py` is the semantic scene compiler. It is not specific to this farm:

1. **Site description** (`site.json`): database, rasters, sector, confirmations by people, site evidence per entity,
   exclusions with reasons, ground colours, scatter layers, design library.
2. **Profiles** (`profiles/*.json`), one per class: which entity categories it matches, the attributes it needs,
   where each value may come from in order of preference (site evidence, entity attributes, default) with the
   provenance each source carries, limits, derived values, and what the generator receives.
3. **Generators**: `sapling` and `canopy` (procedural trees through Flint's botany module), `plant`, `solid`
   (a Flint Model recipe in `models/*.flmodel`, filled with the resolved dimensions), `line` (hoses).
4. **Terrain** from the measured elevation model on a 0.5 m grid. Cells without measurement, cells under large
   crowns and narrow reconstruction spikes are filled from their surroundings and smoothed, so unmeasured ground
   carries no invented relief.
5. **Ground** from tiling PBR materials. The orthophoto contributes only low-frequency shares of green cover, dry
   cover and bare soil per cell; no photographic pixel is displayed, so nothing is stretched and no object is
   baked into the ground.
6. **Scatter**: grass tufts and stones as GPU instances, by cover class, kept clear of objects and basins.
7. Output: `world.json`, `heights.bin`, `tint.bin`, `scatter-N.bin`, model meshes and `report.json`, and the
   attribute and generation rows in the database.

Profiles: `citrus_young_grafted`, `broadleaf_tree`, `small_plant`, `water_tank_round`, `ibc_tote`, `camera_pole`,
`container_group`, `hose_line`. A new class is a new profile (and a recipe if it is a manufactured object); a new
site is a new `site.json`.

World frame: x east, y up, z north, metres, origin at the sector centre. Flint's camera is left-handed (x to the
right when looking along z); glTF meshes are mirrored in z on import for that reason. An earlier build of this
phase had z pointing south and showed the sector mirrored; rendering the twin from the stored camera poses of
photographs exposed it, and those matched views are now part of the evidence.

## Renderer changes (web)

Options added to the presentation object of `tools/sketch_web.html`, all off unless requested:

- `shadowMapSize` — shadow map resolution (4096 here);
- `skyImage`, `skyGain`, `skyHaze` — panorama sky at full resolution instead of the 64 px probe;
- `foliageWind {strength, speed, minCutoff}` — vertex sway on cutout surfaces;
- `foliage {translucency, coverage, coverageFrom}` — two-sided leaf lighting (leaves seen from below no longer
  turn black) and alpha coverage that keeps thin foliage present at distance.

The page batches scatter instances on the GPU through the existing page hook (one draw per layer).
`tools/spatial/model.py` accepts a `scale` design operation.

## What the sector contains

Generated: round water tank, IBC tote on its pallet, camera pole with arm, dome camera and the solar panel,
blue drum and water jugs beside the tank, hose from tank to tote, 59 young grafted Persian limes, 3 trees in the
sector and 5 context trees in the apron, 29 small plants; 170,347 ground instances.

Differences from the brief, reported rather than adjusted:

- The brief expects about twelve young citrus trees. The database holds 59 lime entities inside the sector, each
  detected in the photographs, and all are generated. No tree was added or dropped to reach a number.
- The species is user-confirmed ("grafted Persian lime", property operator); the trees' branching and leaves are
  generated for the class and marked `generated` — they are not each tree's actual branches.
- The solar panel stands on the ground beside the pole, as in the photographs, not on the arm.
- Not generated, with the reason kept in `report.json`: the parked vehicle and the drone landing marker
  (transient), two unidentified objects (`OBJECT-001`, `OBJECT-006`) and one plant without a matching profile.
- Tree line, buildings and fence beyond the sector are not modelled; the horizon there is sky. The apron ends
  where the proof of concept ends.
- 28 % of terrain cells (mostly in the apron) are filled rather than measured.
- The sun stands at bearing 215°, computed from the capture time (19:38 UTC) and the site latitude; the sky
  panorama fixes its elevation at 48° against a computed 45°.
- Lime heights come from mask heights in the photographs (median 0.92 m): estimates, not measurements.

## Evidence

`<data>/phase3/evidence/`:

- `views/` — ground and aerial screenshots of the twin and of the Phase II scan from the same cameras;
- `comparisons/*--photograph-vs-twin.jpg` — photographs MAX_0075, MAX_0093, MAX_0102 beside the twin rendered
  from each photograph's stored pose, cropped to the calibrated field of view (25.9° vertical);
- `comparisons/*--twin-vs-reality-scan.jpg` — twin beside Phase II for nine cameras;
- `interaction/01…11.png` — selection, move/rotate/scale, removal, undo, replacement, added object, saved
  design, comparison split.

Checks: `test_twin.mjs` 19 of 19 (rendering, attributes on all 101 objects, picking, identity, provenance, move,
remove, undo, redo, replace, add, design saved to and restored from the database, twin unaffected by a design,
comparison, no page errors). `test_scene.py`, `test_model.py`, `test_phase2.py` pass unchanged.

## Measurements (ThinkStation, headless Chrome, 1600 × 900)

| | |
|---|---|
| Frame rate, ground and aerial views | 60 fps (display-capped) |
| Frame rate at 3200 × 1800 (photograph views) | 31 fps |
| Compile | about 20 s; page build about 10 s |
| Page | 40 MB, self-contained (textures, sky, meshes embedded) |
| Triangles in manufactured objects | 9,424 |
| Phase III data outside Git | 213 MB (served page 40 MB, downloads 40 MB, evidence and logs the rest) |
| Assets in the sketch folder | 6.4 MB, ignored by Git, rebuilt by `make_assets.py --fetch` |

Frame rate on the MacBook over the tunnel has not been measured.

## External assets

Poly Haven, CC0 1.0: `withered_grass`, `grass_ground`, `red_laterite_soil_stones`, `bark_brown_02` (1k maps) and
the sky `kloofendal_48d_partly_cloudy_puresky`. Leaf sprigs and the tuft atlas are drawn by `make_assets.py`.
The register with source, licence and change per file is `examples/sketches/spatial_twin/assets/ASSETS.json`.
No AI-generated mesh and no model training were used.

## Limitations

- Ground cover reads as separate tufts on sand; the real ground is a mat of dry grass. Closest remaining gap
  to the photographs at ground level.
- No screen-space ambient occlusion and a single shadow map: contact shading under small plants is weak.
- Moving an object with a basin leaves a lighter patch where it stood until the page is reloaded with the design.
- Trees are class-typical, not individual likenesses; the mature trees are generic broadleaf forms.
- The Reality Scan state is the Phase II viewer in a frame, not a mode of the same renderer.
- Only the proof-of-concept sector is compiled; the rest of the farm waits for approval of this result.
