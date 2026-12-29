# Flint Place: ride through a real town in the browser

Turns open map data into a town you can cycle, walk, drive and fly through. Mojo compiled to WebAssembly
does the riding, driving and walking; the drawing is hand-written WebGPU. There is no Three.js and no other
library in the page.

The first town is Aspen, Colorado, in autumn:

- **Open world:** https://flint-aspen-ride.netlify.app
- **Film ride along the Rio Grande Trail:** https://flint-rio-grande-trail.netlify.app

## What is in this folder

| Path | What it is |
| :--- | :--- |
| `make.sh` | Builds a place from start to finish: `bash make.sh aspen` |
| `quick.sh` | Places things, landmarks and paint again in about 10 seconds |
| `facades.py` | Builds real house fronts from `aspen/facades.txt`, measured in street photographs |
| `drivesground.py` | Turns garden into driveway, parking pad or patio where the County's air photo shows pavement |
| `realcars.py` | Parks cars where the air photo shows them (`aspen/realcars.txt`) |
| `garages.py`, `details.py` | Garage doors where a driveway meets the wall; mats, lamps, numbers, steps, pots, carts at the doors |
| `las.py`, `scan.py`, `roofs.py` | Read the City's laser scan and put the measured machines, vents and chimneys on the roofs |
| `citymap.py`, `wires.py` | Read the City's own drawn map (outlines, roof lines, street edges, walks, driveways) and turn the roof lines into roof faces |
| `newhouses.py`, `accuracy.py` | Rebuild houses from the drawn roofs and the height map, keep whichever fits the height map better, and list what is still wrong |
| `years.py`, `dating.py`, `countymap.py`, `oldphotos.py` | Give a house without a photo the look of its time: County building years, condominium papers, and the City's air photos since 1968 for the rest |
| `slopefronts.py` | Fits hand-drawn fronts to the true walls of a house with a sloped roof; `aspen/slopeskip.txt` names those that stay as they were |
| `recut.py` | Cuts one flat old roof into the steps the height map shows, behind fronts that stay as they are; `cut`, `open` and `whole` lines in `aspen/newhouses.txt` rule single places |
| `curbside.py` | Puts signs that stand in the road back to the curb, and keeps the middle line of a street clear of houses |
| `snowdepth.py`, `wintersat.py`, `snowmap.py` | Where winter snow lies deep, and which sunny slopes stay partly bare |
| `register.py` | Five old houses drawn after their National Register files |
| `cityregister.py` | 161 old and modern houses drawn on the City's measured walls, after its registers AspenVictorian and AspenModern (looked at, nothing copied) |
| `cityground.py`, `curbgap.py` | Put the City's street edges, lots, walks and driveways into the ground; open the curb where a driveway crosses |
| `citywater.py`, `skitrails.py`, `plow.py` | The City's rivers, ponds, footbridges and golf course; groomed ski trails; which streets are ploughed first in winter |
| `parkthings.py`, `lifts.py` | Park signs with their words, cans, benches, bus stops, mile posts, parking for the disabled; lifts the first bake left out, and their stations |
| `buses.py` | Real bus lines, stops and trips from the open timetable (GTFS) |
| `season.py`, `trails.py`, `winter.py` | Things of each season; signs, boards and steps on the trails |
| `river.py`, `spruce.py`, `needletwig.py` | Level water, better spruces from afar and up close |
| `rebuild.sh`, `city.sh` | Run all of these in the right order |
| `player/speed.js` | Speed test on the device itself: open the page with `?speed&full&time` |
| `player/report.js` | The flag button: tap what is wrong, send a note through Netlify Forms |
| `aspen/` | The recipe for Aspen: map area, shops, wall colours, landmarks, guided rides |
| `player/` | The page: `world.mojo` (physics, built with `flint web build` by `build_wasm.py`), `flint_place.js` and `shaders.js` (renderer), models and sound |
| `bake_*.py`, `things.py`, `blocks.py`, `paint.py`, ... | Turn the map data into the files the page loads |
| `check.py`, `shots.py`, `sh9.sh`, `robot.sh`, `ridecheck.py` | Pictures, speed and a robot cyclist that rides every street |
| `trail_ride/` | The page of the trail ride: it plays films in step with the pedals |

The downloads and the built town (about 150 MB) are not in the repository. Nor are the trail ride's
films and pictures, or the scripts that rendered them, so `trail_ride/` does not run on its own.

## Build it

You need Linux, Chrome with WebGPU, Flint's own `pixi` environment for Mojo 1.3, and a Python with
`numpy`, `scipy`, `opencv-python` and `rasterio`. Put `mojo` on your `PATH`, and set `PY` if that
Python is not your `python3`.

```bash
cd examples/flint_place
PY=/path/to/python bash make.sh aspen                 # everything
PY=/path/to/python bash make.sh aspen town check      # only some steps
```

This was developed on one machine and has not been built from an empty folder on a second one. The
close-up materials, the walking people and the ski runs are extra downloads into `free/`, which
`make.sh` does not fetch. The laser tiles (`PLACE/raw/las/*.las`) and the bus timetable
(`PLACE/raw/gtfs/rfta.zip`) are not fetched either; without the tiles the roofs keep their simple machines.

After `make.sh`, the City's and the County's maps go in with `bash city.sh aspen fetch fit`. Later changes need only `bash city.sh aspen`.
The page shows the city alone. Add `?life` to its address to bring back people, cars and buses.

`.agents/skills/flint-place/SKILL.md` explains each step, how to add a new town, and what we learned.

## Sources and licenses

Shop fronts, lettering, people and cars in the town are invented or our own drawing. Public photographs
were looked at for colours and shapes; none is copied.

- Buildings, fronts, trees and street furniture: City of Aspen GIS (CC BY 4.0), changed.
- Ground and roofs: Pitkin County aerial photograph, 2025, changed.
- Building shapes, roof lines, street edges, lots, walks, driveways, height map and roof colours: City of Aspen GIS, 2004-2024, changed.
- Some downtown fronts: drawn by hand after files the City published for public hearings.
- Water, bridges, golf, ski trails, park things and their words, bus stops, parking, snow plan, air photographs 1968-2024: City of Aspen GIS, changed.
- Winter snow: snow depth from the air, April 2023, City of Aspen GIS; contains modified Copernicus Sentinel data 2019-2026.
- Building years, condominium plats, mile posts: Pitkin County GIS, changed. Where no photograph shows a house, its wall material is
  typical for its year, not recorded.
- Machines, chimneys and skylights on the roofs: laser scan 2024, City of Aspen GIS, changed.
- Bus routes, stops and times: open timetable of the Roaring Fork Transportation Authority (winter 2026-27),
  changed. The buses in the town are not live.
- Where bears, moose and birds turn up: sightings shared through GBIF, places only, no names of observers.
- The old houses: National Register of Historic Places, National Park Service.
- Streets, trails and lifts: © OpenStreetMap contributors (ODbL).
- Shop names and places (`aspen/shops.txt`): Overture Maps Foundation (CDLA Permissive 2.0) and OpenStreetMap.
- Distant ground: USGS. Mountain colours: contains modified Copernicus Sentinel data 2023.
- Materials: ambientCG and Poly Haven (CC0). Walking people: Microsoft Rocketbox (MIT).
- Sounds in `player/`, from Wikimedia Commons, cut and cleaned: magpie (`s_bird.mp3`) by Jonathon Jongsma
  (CC BY-SA 4.0), freewheel (`s_wheel.mp3`) by Ludovic Péron (CC BY-SA 3.0), river by jackthemurray,
  people by eguobyte, footsteps on gravel (CC0). The two CC BY-SA sounds stay under those licenses.
- House fronts, garden walls, fences and lamps on East Cooper Avenue, Original Street, the road east and
  parts of Main Street, in `aspen/facades.txt`, `aspen/street.txt` and `aspen/treefix.txt`: drawn by hand
  from street photographs by muthu on Mapillary, 2 October 2019 (CC BY-SA 4.0), changed.
- **Non-commercial use only:** the red lodge on East Cooper Avenue, the plum-coloured house on East Hopkins
  Avenue and the blue shops on the Hyman mall, in `aspen/facades.txt`: drawn by hand after photographs by
  Joe Shlabotnik on Flickr, February 2025 (CC BY-NC-SA 2.0), changed. Take those three out, or draw them
  again from another source, before any commercial use.
- Lettering: Overpass (SIL Open Font License 1.1).
