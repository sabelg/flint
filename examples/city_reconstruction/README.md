# Reconstruct a district with Flint

Build a map location into named, articulated building parts. The district viewer has material, geometry, semantic and instance views. The slider opens doors about their hinges and raises sliding window sashes. Select a building to download its editable recipe, animated GLB or URDF package with collision meshes.

This independent implementation draws on *Building New York City with Agents*. The paper describes evidence grounding, a six-level building model, visual verification and reuse of architectural programs. [Project and interactive examples](https://kyleleey.github.io/city_agent_web/) · [Paper](https://arxiv.org/abs/2612.07444)

## Build the supplied block

From the repository root, run the following commands. The CLI uses the repository's Mojo toolchain and Python with Pillow.

```bash
python3 tools/flint_cli.py city reconstruct examples/city_reconstruction/district.geojson \
  --coordinates local --recipes examples/city_reconstruction/recipes.json \
  --jobs 3 --portable --out build/city-reconstruction/demo
```

Open `build/city-reconstruction/demo/portable.html` directly, or copy it to another device. For hosting, serve the output directory and open `index.html`. The hosted viewer loads its GLBs on demand. Districts with more than 24 sites use an extruded-footprint overview and load the detailed model when you select a building.

## Reconstruct a real location

```bash
python3 tools/flint_cli.py city reconstruct --address 'The Covered Market, Oxford, UK' \
  --span 65 --fetch-evidence --out build/city-reconstruction/oxford
```

An address resolves once through Nominatim. The span is the width of the surrounding square in metres. For a reproducible boundary, use `--bbox WEST SOUTH EAST NORTH`, or supply a local or remote GeoJSON FeatureCollection. The project records the imported map in `input.geojson`. OpenStreetMap ways and building multipolygons supply footprints, roads, benches and street lamps. Local-coordinate GeoJSON uses metres east and south. Geographic inputs use Flint's WGS84-to-local conversion and share a district origin.

The import keeps tagged measurements and identifies estimated heights and floor counts. Each building's `spec.json` records its footprint, courtyards, measurements and sources. Use `--fetch-evidence` to retrieve a description and an available Commons photograph for buildings with Wikidata tags. Use `--aerial-service` with a Web Mercator 256-pixel ArcGIS MapServer endpoint for cropped aerial imagery. The aerial comparison records the source tiles, attribution and approximate orthographic camera.

Supply your own street views, aerial images and facts with `--evidence evidence.json`. Key records by the exact feature ID. File paths are relative to the evidence JSON. A camera uses district coordinates in metres with Y up and a vertical field of view in degrees. A posed image gets a side-by-side reference and depth-tested Mojo rendering from that camera. Unposed photos remain available to the agent.

```json
{
  "exchange": [
    {"kind": "fact", "source": "Survey drawing A-12", "measured": {"height": 7.4, "levels": 2}},
    {"kind": "street", "source": "South entrance survey", "file": "south.jpg",
     "camera": {"eye": [6, 1.7, 22], "target": [6, 3, 5], "fov": 42}}
  ]
}
```

## Run a local agent and visual critic

Pass `--agent-model MODEL` for a local builder, `--grounder-model MODEL` to vet evidence and infer measurements, and `--critic-model VISION_MODEL` to review the generated images. These options use Ollama's local chat endpoint by default. A `--model-url` ending in `/v1` selects a compatible chat-completions server such as llama.cpp. Models receiving reference images or renders need vision support. Without model options the pipeline is deterministic.

For other agent hosts, `--agent`, `--grounder` and `--critic` accept executable commands. The host receives one JSON object on stdin and returns one JSON object on stdout. Its working directory contains the evidence and the latest review images. A builder returns a recipe with `facade`, optional per-edge `faces`, `zones` and `entrance`. A critic returns `{"defects": ["specific correction"]}` or an empty list for acceptance. Each round starts a fresh reviewer. The builder receives the last defects and render paths. `--rounds` bounds the loop. Failed verification leaves the previous published district available.

## Edit, verify and reuse architecture

The hierarchy runs from a footprint and its courtyards through massing zones, storey bands, facade bays, element families and individual shapes. A recipe can set the entrance edge, setbacks, window spacing, opening proportions, frames, sills, materials and repeating ornaments. An ornament can specify normalized XY contours with holes, which Flint extrudes into a named mesh. See [the supplied building recipes](recipes.json) for a projected brick course and an upper-storey setback.

Per-building output includes the input evidence, coarse specification, recipe, full parts program, URDF, GLB, verification report and reference renders. The native compiler checks extruded mesh topology. The builder checks storey and envelope dimensions, blocked openings and oriented part bounds at five joint positions. The latter is a sampled clearance check. The GLB retains named nodes and animation tracks. URDF geometry and joint axes use Z up. The URDF ZIP also includes the slab and ornament meshes it references.

```bash
python3 tools/flint_cli.py city evolve build/city-reconstruction/demo/district.json \
  --out build/city-reconstruction/families.json
python3 tools/flint_cli.py city reconstruct another-block.geojson \
  --library build/city-reconstruction/families.json --out build/city-reconstruction/another-block
python3 tools/flint_cli.py city evaluate candidate/district.json reference/district.json --grid 0.5
```

Evolution pools verified facade recipes from distinct sites by building usage. The deterministic merger uses median numerical parameters and retains recurring ornaments. An optional merger agent can synthesize new facade parameters and profiles. Pass `--baseline` with a matched district to expose weaker recipes to that agent. Every merged family must compile and pass the movement checks on its training sites before export.

Evaluation compares building IDs in a shared coordinate frame, reports missing or additional IDs, and measures footprint and roof-envelope volume overlap on a metric grid. An independently measured reference district is needed to interpret those scores as reconstruction accuracy.

Successful buildings are cached individually. Concurrent jobs share a per-building lock. Re-running after a failure can reuse verified results. Use `--rebuild` when changing an external model or agent executable under the same identifier. District manifests reference immutable asset directories so existing viewers can finish during a rebuild.

Run `python3 tests/test_city_reconstruction.py` for the district, repair-loop, reference-pairing, articulation, packaging, held-out family reuse and failed-rebuild regression.

## Smaller offline districts

Pack an existing portable district with its original artwork, animation, attribution and editable downloads. The output is a single HTML file that opens locally in a browser with WebGL 2 and gzip `DecompressionStream` support.

```sh
flint city pack original/portable.html --out smaller/district.html
flint city reconstruct examples/city_reconstruction/district.geojson --coordinates local --packed-portable --out build/packed-city
```

The packer stores duplicate files once, compares three byte orderings, and picks the one with the smallest gzip-compressed HTML payload. One ordering groups GLB JSON and binary sections across buildings. The reader restores the exact file bytes on demand from a single in-memory decompressed archive. The CLI reports both the standalone HTML size and the size with HTTP gzip. Use `--portable` for the original base64 representation. [GLB specification](https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/Specification.adoc) · [Browser compression streams](https://compression.spec.whatwg.org/)
