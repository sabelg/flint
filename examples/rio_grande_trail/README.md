# Rio Grande Trail: a path-traced bicycle ride

About 640 metres of the Rio Grande Trail beside the Roaring Fork, just below Aspen, Colorado, in
autumn. The ground, the river, the path and the trees come from open survey data. Flint's path tracer
draws one picture for every 30 cm of trail, and a web page plays them in step with the pedals.

**Ride it:** https://flint-rio-grande-trail.netlify.app

This folder makes the scene, the pictures and the films. The page that plays them is in
`examples/flint_place/trail_ride/` on the `examples/flint-place` branch.

## Steps

| Step | Script | Result |
| :--- | :--- | :--- |
| Survey data to clean layers | `fetch.py`, `site_.py`, `trees.py`, `prep.py`, `far.py`, `long.py` | `layers.npz`, `layers_long.npz` |
| The scene | `ride.py` (uses `world.py`, `plants.py`, `slopes.py`, `riverwork.py`, `sky.py`, `pack.py`) | `trail.bin` (1.7 GB), `water.bin`, `sky.hdr` |
| Split it in two for the full ride | `halves.py` | `half0/`, `half1/` |
| Build the renderer | `build.sh` | `bin/shoot` |
| Stills | `run.sh`, `look.sh`, developed by `grade.py` | `look/` |
| Camera path of the ride | `bike/path_long.py`, `bike/meter_long.py` | `long.bin`, `long.json` |
| Every picture of the ride | `night.sh` | `bikehd/` (8.8 GB) |
| Handlebars and hands | `bike/bar.py`, `bike/barshot.sh`, `bike/barout.py` | `bar/bars.png` |
| Colour, distance and what is hidden behind the trees, in one picture | `bike/pack_dir.py` | `bikepack/` |
| Films in five qualities | `enc/all.sh`, `enc/low.sh`, `enc/pieces.py` | `enc/*.mp4`, `trail.js` |

`env.sh` holds the paths. Set `E`, `PY`, `FF` and `FLINT_OIDN_DIR` to match your machine.

## Before you try it

- These are working scripts from one machine (Radeon RX 9070 XT, 16 GB), not a one-command build.
  Rebuilding the scene with `ride.py` was checked from this folder; the survey steps and the whole
  night of rendering were not run again.
- The survey tiles, the trail line (`rio_grande.json`, from OpenStreetMap) and two Poly Haven pictures
  (`art/grass_path_2.jpg`, `art/rock_face.jpg`) are not in the repository and must be downloaded first.
- Light through leaves and scenes this large need the renderer changes on this branch.
- Pack the long ride with `RIDE=long.bin` set, or the layer behind near things uses the wrong path.

## Sources

Ground, trees and aerial photograph near the trail: City of Aspen GIS (CC BY 4.0), changed. Distant
ground: USGS 3DEP, and its colours: USDA NAIP photographs from USGS. Trail line: © OpenStreetMap
contributors (ODbL). Pictures: Poly Haven (CC0).
