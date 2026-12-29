---
name: flint-immersive-map
description: Host-agnostic Pure-Mojo 1.3 3D vector map & globe core — PMTiles v3 Hilbert archive codec, MVT v2.1 protobuf decoder, Terrarium & Mapbox Terrain-RGB elevation decoders, Globe-to-Flat Mercator unroll, pyramid tile planner with exponential retry backoff, and priority 2D label/pin collision solver.
---

# Flint ImmersiveMap Core — Pure-Mojo 1.3 3D Vector Map & Globe Engine

Use this skill whenever a task involves cloud-native vector map archives (`.pmtiles` v3), Mapbox Vector Tiles (`.mvt`/`.pbf`), Terrarium/Terrain-RGB terrain elevation tiles, smooth 3D Earth-to-City unroll projections, pyramid tile fallback planning, or collision-free map label/POI layout.

## 1. Core Module (`src/flint/assets/immersive_map.mojo`)

| Subsystem | Key APIs | Spec / Guarantee |
| :--- | :--- | :--- |
| **PMTiles v3** | `pmtiles_zxy_to_id`, `pmtiles_id_to_zxy`, `pmtiles_write_archive`, `pmtiles_parse_header`, `pmtiles_lookup_tile` | Exact Hilbert `(z,x,y) <-> tile_id` bijection (`z=0..26`), 127-byte header, columnar RLE varint directories |
| **MVT v2.1** | `mvt_encode_tile`, `mvt_decode_tile`, `make_sample_city_mvt_layers` | Zero-dependency protobuf decoder with zigzag `MoveTo`/`LineTo`/`ClosePath` & exterior/hole ring winding |
| **Ground Relief** | `decode_terrarium_rgb`, `decode_mapbox_terrain_rgb`, `decode_relief_grid` | Exact metric elevation decoding (`< 5 mm` Terrarium, `< 0.1 m` Mapbox) + central-difference normals |
| **Globe Unroll** | `mercator_from_latlon`, `latlon_from_mercator`, `project_globe_unroll` | Continuous morph from 3D Earth sphere (`z <= 3.5`) into flat tangent Mercator plane (`z >= 7.0`) |
| **Frame Planner** | `plan_map_frame_tiles`, `TileLoadScheduler` | Antimeridian wrap, ancestor pyramid fallback (`0` blank holes), host-agnostic exponential retry backoff |
| **Label Solver** | `solve_label_collisions` | Priority-sorted 2D screen-space AABB collision rejection (`0` overlapping label boxes verified) |

## 2. Native CLI & MCP Subcommands (`35`-Command `flint-cad-v6`)

```bash
./build/flint-cad-v6 map-pmtiles-demo   # PMTiles v3 Hilbert archive + MVT v2.1 hole-winding + Terrarium decode
./build/flint-cad-v6 map-frame-plan     # Globe-to-Flat unroll + 9-tile pyramid fallback + priority label solver
```

## 3. Live Pure-Mojo WASM32 + WebGPU Studio
- `examples/flint_immersive_map/` (`https://flint-immersive-map.netlify.app`): Interactive 3D Globe ↔ Flat City Unroll, live PMTiles v3 Hilbert ID readout, MVT 3D buildings with flat/gabled/hipped/pyramidal roofs, Terrarium mountain relief, live priority label/POI collision HUD, and `.pmtiles` / `.geojson` / `.stl` export.
