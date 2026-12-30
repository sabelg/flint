---
name: flint-gis-terrain
description: Clean-room Pure-Mojo real-world GIS terrain & building modeling (`flint.assets.gis_terrain`, `flint.assets.city_gis`, `flint gis`, Studio MCP v2 `assets.gis_terrain`). Handles EPSG:4326<->3857 Web Mercator, Slippy Z/X/Y tiles, 2-point scale & elevation-unit sanity checks, binary SRTM .hgt & GeoTIFF DEM displacement + slope analysis, binary ESRI .shp & OSM XML Drop-to-Terrain, 2D Bowyer-Watson Delaunay TIN + dual Voronoi, and Georender .ppm/.tfw + unified .glb export.
---

# Flint Real-World GIS Terrain & OSM Buildings (`flint-gis-terrain`)

Use this skill whenever importing, generating, or verifying real-world terrain elevations (SRTM `.hgt`, GeoTIFF DEM), geographic vector footprints (ESRI `.shp`, OpenStreetMap `.osm` XML, GeoJSON, CityGML/PLATEAU), Delaunay TIN meshes, or georeferenced nadir orthophotos (`.ppm` + `.tfw`).

## Mandatory Pre-Flight Scale & CRS Guard
1. **Two-Point Geodesic Scale Check:** Verify local ENU distance against true Haversine distance (`scale_err_pct < 0.05%`).
2. **Elevation Unit Sanity Check:** Reject mismatched feet-vs-meters height scales (`unit_mismatch_caught = true`) and verify Earth-curvature sagitta drop for wide extents.
3. **Drop-to-Terrain Snapping:** Always snap extruded `.shp`/`.osm` building foundations to the minimum corner bilinear terrain elevation (`floating_after == 0`).

## CLI & Studio MCP Commands
```bash
# Run full GIS terrain + OSM Drop-to-Terrain + Delaunay TIN + Georender (.ppm/.tfw) + .glb export
flint gis all --dir /tmp/gis_out

# Focused sub-modes
flint gis crs
flint gis dem
flint gis osm
flint gis delaunay
flint gis georender --dir /tmp/gis_out
```
- **Studio MCP v2 Tool:** `assets.gis_terrain` (`{"mode": "crs"|"dem"|"osm"|"delaunay"|"georender"|"all", "out_dir": "..."}`)
- **Pure-Mojo Core:** [gis_terrain.mojo](file:///home/user/flint-unified/src/flint/assets/gis_terrain.mojo) & [city_gis.mojo](file:///home/user/flint-unified/src/flint/assets/city_gis.mojo)
