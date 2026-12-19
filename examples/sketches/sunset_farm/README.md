# Sunset Farm, Amherst

Walk through the fields around 20 Brigham Lane, Amherst, Massachusetts. The growers and the town Agricultural Commission describe Sunset Farm as a 10-acre market farm. The mapped address parcel, 11C-334, is assessed at 6.56 acres. The full operating boundary could not be verified. The 352 m square scene includes neighboring land for context. The locator outlines only the address parcel.

## Explore and edit

Build from the Flint repository root with `bash examples/sketches/sunset_farm/build.sh`. Open `build/web/sunset-farm.html` in a WebGL 2 browser. The page includes its images, geometry, survey and WebAssembly and runs offline after download.

Use WASD or the arrow keys to walk, Shift to move faster, and drag to look. On a phone, walk with the joystick and drag the landscape to turn. Tap the aerial locator to travel. **Map** shows an overhead view. Tap a modeled object or find it by name under **Edit**. Move it horizontally, rotate it, scale it, tint it, hide it or restore it. Edits are saved in this browser on this device. Undo and redo step through changes during this visit. **Place object on locator map** lets you drag its orange marker to a new location. **Export edits** downloads a versioned JSON file. **Import edits** restores it on another device and can itself be undone. Each file identifies one property and its authored object IDs. Older Sunset edits migrate from their original survey indices on first load.

Each of the nine buildings, 38 planting beds and 111 trees is editable. A bed is one object, including its plants. The terrain and features visible only in the aerial image are fixed. The simulation provides exterior exploration and planting-layout experiments. Crop yields, underground utilities, building interiors and equipment inventories have no supporting site measurements here.

## Source data and precision

| Layer | Source and interpretation |
|---|---|
| Farm identity and acreage | [Growers’ directory listing](https://www.buylocalfood.org/directory/listing/sunset-farm), [Massachusetts farm exchange](https://massnrc.org/farmexchange/Business/Details/374), [Amherst Agricultural Commission farm tour](https://www.amherstma.gov/DocumentCenter/View/2708/Ag-Commission-Farm-Festival-brochure?bidId=). |
| Ground photograph | [MassGIS 2025 aerial imagery](https://www.mass.gov/info-details/massgis-data-2025-aerial-imagery), [2025 tile service](https://tiles.arcgis.com/tiles/hGdibHYSPO59RG1h/arcgis/rest/services/Massachusetts_Aerial_Imagery_2025/MapServer). The original north-up excerpt is in `aerial.jpg`. The walking surface fills mapped roof areas with estimated ground so a moved building leaves no second roof. Original photo shadows and stationary background features can remain visible. |
| Terrain | [USGS 3DEP elevation service](https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer). Float32 bare-earth raster, bilinear export to 89 × 89 samples on a 4 m grid. Elevations span 49.98–77.42 m across the view. The stored centimetre units describe encoding precision. |
| Footprints and parcel | [MassGIS building structures](https://services1.arcgis.com/hGdibHYSPO59RG1h/arcgis/rest/services/Building_Structures/FeatureServer/0) and [tax parcels](https://services1.arcgis.com/hGdibHYSPO59RG1h/arcgis/rest/services/Massachusetts_Property_Tax_Parcels/FeatureServer/0). `survey.json` records structure IDs, individual footprints, and the address parcel ring. Roof heights, shapes, openings and siding are modeled estimates. |
| Soil survey | [USDA NRCS SSURGO map-unit polygons](https://apps.geo.fpac.usda.gov/nrcs-geodata/rest/services/soils/cg_soils/MapServer/0). The locator can display survey units. Opening **Ground & sources** shows the unit and elevation underfoot. The editor reports them at each object’s current location. Map units represent soil survey areas and can contain local inclusions. |
| Planting | Field envelopes and tree belts were traced from the aerial. Individual bed spacing, stem locations, crop types and summer canopy appearance are illustrative. The vegetation atlas was generated with ImageGen from a prompt for isolated broadleaf and poplar trees, kale and marigolds. |

The local origin is 42.37820571° N, 72.5287826° W. Positive X goes west and positive Z goes south. EPSG:3857 distances were multiplied by the cosine of the origin latitude. X extends from −132 to 220 m and Z from −164 to 188 m. The elevation grid starts at the northeast corner, with X varying fastest. Each little-endian unsigned 16-bit value in `heights.bin` stores centimetres. Both walking and rendering use the same triangle diagonal.

`objects.bin` is the native sketch's compact geometry input. Each survey record has an explicit `meshIndex` linking its geometry to its permanent `id`. A survey can change display names or reorder records while retaining existing edits. Records contain a kind byte, signed little-endian centimetre X/Z/elevation, a 16-bit payload length, and the payload. Buildings store local triangle vertices and RGB. Beds store signed half-length vectors and a planting style. Trees store canopy radius and a variation seed. Flint builds, lights and renders the meshes in `main.mojo`.

## Import another property

The Hartwell Tavern example covers 128 m × 128 m inside Minute Man National Historical Park in Lincoln, Massachusetts. Its north-up aerial, elevation samples, and two attributed building footprints are bundled as source data. The importer needs Python 3 and Pillow. Run from the repository root.

```sh
python3 tools/import_farm_property.py examples/sketches/sunset_farm/properties/hartwell/property.json build/properties/hartwell
bash examples/sketches/sunset_farm/build.sh --property build/properties/hartwell build/web/hartwell.html
```

Open the resulting HTML file to explore, inspect and move the structures. **Ground & sources** explains the extent of the map. Select a structure to see its MassGIS identifier and which geometry was estimated. See the [Hartwell input and attribution](properties/hartwell/README.md).

To import another site, copy the Hartwell descriptor and supply a square, north-up elevation raster whose sample centers cover the vertex extent, in metres. Supply a square north-up aerial covering those same outer vertex positions. `origin` uses WGS 84 longitude and latitude. `gridOrigin` is the northeast grid vertex in local west/south metres, and `step` is the vertex spacing. The tool accepts 3–257 samples per axis. It records a vertical offset so elevations shown in the editor keep their source datum. Centimetre geometry records support anchors within ±327.67 m on each local axis. Choose a local origin within the site. Complete any nodata interpolation before importing.

Give every object a permanent ID, name and source description. Buildings take an unclosed simple footprint and an estimated or measured height in metres. For a tree, use `"kind":"tree"` with a `position` pair, radius in metres and byte-sized variation seed. A planting bed takes a `position`, a nonzero `halfVector` pointing to one end, and a byte-sized `crop` style. Optional `parcel` and `soils` use the same local coordinates as the footprints. The original aerial stays on the locator. The terrain image fills modeled roofs with an estimate of surrounding ground to support moving structures.

## Replay browser edits on desktop

Set the property directory and pass the exported edits file to the native sketch. Both paths accept absolute paths. Omit `FLINT_FARM_PROPERTY` for Sunset Farm.

```sh
FLINT_FARM_PROPERTY=build/properties/hartwell FLINT_FARM_SCENARIO=hartwell-tavern-lincoln.edits.json \
  bash tools/flint.sh sketch examples/sketches/sunset_farm/main.mojo --shots --out build/hartwell-edited.png
```

Both targets apply east/south displacement in metres, world yaw in degrees, uniform scale, tint and visibility. Moving keeps an object's original clearance above the triangulated terrain. The browser walkthrough also checks buildings' transformed footprints before admitting the walker. Native replay applies the saved scene at launch.

<details>
<summary>Vegetation atlas production note</summary>

The built-in ImageGen tool generated [foliage.png](foliage.png). The following prompt was used.

> A square atlas for a farm simulation, photographic natural materials, orthographic front view, genuine transparent background. In the upper left 50% x 50% cell one whole mature broadleaf New England maple with a wide irregular canopy and a trunk down to the bottom of its cell. Upper right cell one whole slender tall poplar. Lower left cell one mature leafy kale plant viewed at low eye level against transparent background. Lower right cell one flowering stand of yellow marigolds with leaves and small flower heads. Four isolated cutouts clearly separated, all leafy green summer specimens, evenly lit, no ground plane, no shadow on the backdrop, no lettering or grid lines, each plant fully within its quadrant. Sharp natural leaf texture, warm daylight, no outlines.

</details>
