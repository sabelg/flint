# Farm terrain

Download the [terrain kit](farm-terrain-kit.zip), extract it, and open `farm-terrain.html` in a WebGL 2 browser. Use **Overhead** to see the site layout. **Land use** shows three trial plots inset from visible field margins, an interpreted access corridor, tree and shrub cover, and two visible roof footprints. Other ground is unclassified. The plot edges are planning examples. They do not establish ownership, soil suitability or crop type.

In **Simulate field work**, choose a plot, select **Frame plot**, then **Till plot** and **Sow rows**. The affected area changes in the aerial view. **Reset plot** restores the original image. Each browser keeps its own plot states when local storage is available. These operations demonstrate field layout and work state. They do not predict growth, yields or soil compaction. **Show canopy proxies** adds illustrative crowns over clusters of vegetation. Tree heights and individual tree locations have not been surveyed.

## Reconstruction and uncertainty

The aerial surface comes from the main continuous flight in `Video from Alberto (1).mp4`. The other clips supplied visual context. The low passes did not register reliably with this flight, so the small rocks and deep ruts visible in close-ups have no assigned positions in this surface.

The reconstruction used 74 frames at two-second intervals, SIFT feature matching, COLMAP camera adjustment and 15,183 triangulated landmarks. Median landmark reprojection error was 0.75 image pixels. This measures image alignment, not ground accuracy. Dense optical flow on calibrated frame pairs supplied 158,562 additional triangulated samples after forward/backward, parallax, reprojection and sparse-neighbour checks. Flying vegetation, small baselines and changes in camera angle make some of these samples poor ground-height observations.

A robust fit to exposed soil in the overview frame defines the local reference plane. Candidate soil and low-saturation ground samples from the overlapping aerial sector were checked using alternating stereo baselines, neighbourhood spread and height agreement. Supported cells cover about 7% of this footprint. The other heights are smoothly interpolated. See **Height support** to identify them. The aerial texture is a mosaic projected from 11 registered viewpoints. Foliage edges and obscured ground can have seams or stretching.

The grid and aerial imagery describe the visible scene at filming time. The origin and orientation are local. No GPS, surveyed vertical datum, property boundary, soil tests, water measurements or reference distance were supplied. Do not infer field acreage, absolute elevations, slope-to-horizontal, drainage direction, irrigation requirements or yield from the model alone.

## Terrain data

| File | Use |
| --- | --- |
| `farm-terrain.glb` | One textured, Y-up terrain mesh with 20,072 vertices and 39,552 triangles. Coordinates use the same uncalibrated local units as Flint. |
| `relative-height.csv` | Height samples in 104 rows by 193 columns, matching the binary grid. |
| `land-use.png` | 8-bit raster of land-use codes. See `metadata.json` for the legend. |
| `height-support.png` | White cells have nearby agreeing height estimates. Dark cells use interpolation. |
| `metadata.json` | Grid spacing, reconstruction counts, local units and mask definitions. |
| `examples/sketches/farm_terrain/` | Flint sketch, binary collider input, canopy proxy locations and aerial texture. |

The model spans **100 × 53.646 local units**. The cell spacing is 100/192 local units on both X and Z. Vertex (column 0, row 0) lies at X = −50 and Z = −26.823. X increases across columns and Z increases down rows. The masks label the cell from (column, row) to (column + 1, row + 1). Ignore the repeated terminal row and column in the mask images. When comparing with the flight footage, use the viewer's overhead orientation. The raster files follow the engine's local axes.

For a known real distance between two model landmarks, multiply all three model axes by the real horizontal distance divided by the landmarks' horizontal model distance. This gives a metric scale. It does not independently establish the direction of gravity. Proper drainage simulations also need independent elevation control.

## Use in Flint

Copy the included sketch directory into a Flint v5 checkout, then run from the repository root:

```sh
bash tools/flint.sh sketch examples/sketches/farm_terrain/main.mojo --web --release --out build/web/farm-terrain.html
```

`FarmTerrain` loads the 4-byte little-endian grid header (UInt16 columns and rows), followed by four bytes per vertex in row-major order. The first two encode height as (UInt16 − 32768) / 256. Byte three is the land-use code. Byte four is the support flag (0 or 1). The loader builds a Flint `HeightfieldCollider`. The visual mesh and the collider use the same grid origin, spacing, samples and triangle diagonal. A simulation can use `ground.sample_height_and_normal(x, z)` for contact and use the land mask to restrict field work.
