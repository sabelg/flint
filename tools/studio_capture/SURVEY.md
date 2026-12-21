# Survey in Flint Studio

Choose Survey from a metric capture or open the existing review route with the #contours fragment. The initial orthographic fit may rotate the long axis across the screen. Press N on the compass for north up. Frame refits, and a projection change preserves the current focus. Click to read a cell, Shift-click to start a section, or choose a tool. Hover over the chart to find the corresponding station. Measurements are temporary and reset when changing elevation sources. Save the profile CSV before switching.

## Evidence boundary

The private bridge reads products of Ready flights. The worker has no input from editor transforms, immersion settings or environmental completion. The registered DTM, DSM, orthophoto, GLB, camera frame, sampled dense cloud, GPS priors and existing contours remain read-only. The worker stores derived files under the project survey cache with a separate directory per flight, input file signature and surface. One worker runs at a time. Deploy the three line modules from the same Three.js release as the viewer using stage.sh in a fresh staging directory. Use the existing capture Python environment with NumPy, SciPy, OpenCV, rasterio and scikit-image.

- Survey uses the same averaged raster as the existing contour generator, capped at 1536 pixels on the long axis. Coordinates refer to pixel centers in a projected metric CRS. Invalid cells remain gaps. Mesh triangles spanning height changes over the larger of 0.65 m and 3.5 cell widths are hidden to reduce stretched faces. This can hide genuine steep features. Raster downloads retain them.
- The photo layer uses the embedded photographic texture from the terrain GLB. Download the source orthomosaic for full resolution. Source downloads remain separate from analysis exports.
- The smoothed DTM applies a five-cell square median, then a mask-normalized Gaussian with a nominal 0.22 m sigma bounded to 0.7–8 cells. The filter can suppress small real features. The confidence flags refer to the input grid.
- Contours reuse precomputed DTM records for compatible intervals. Other requests use the same masked marching squares. Every fifth level is an index. Screen labels are decluttered. Custom intervals accept 0.01–1000 m at millimetre increments, subject to limits on levels, vertices and execution time. Vertical accuracy remains independent of interval choice.
- Color ramps saturate at the stated limits. Elevation uses the second and 98th percentiles. Slope is the length of the horizontal elevation gradient, displayed as percent grade or the angle of its arctangent. A missing neighbor can prevent a slope estimate.
- Distance reports plan length and straight 3D chords between marks. Elevations are nearest-cell samples. Profiles sample at intervals no larger than the smaller pixel dimension and preserve gaps. Area is horizontal polygon area. Cut and fill sum cell-center height differences relative to the chosen level, times cell area, over included ground cells. The included area can differ from the polygon area. These estimates omit excluded cells, curvature and soil expansion.

## Confidence and water

Flag bits can overlap. Bit 1 marks edges, 2 local median deviations over 0.15 m or half a cell, whichever is larger, 4 insufficient matching dense samples within 0.4 m horizontally and 0.25 m vertically, 8 absolute DSM–DTM differences above 0.75 m, 16 fewer than three potential views, and 32 direction sensitivity. Checks requiring other products run only where those products exist. View counts use projected camera corner rays on a median-height plane. They cannot account for occlusion. GSD estimates use camera height above that plane and focal length in pixels. Neither a high count nor the absence of warnings establishes accuracy.

D8 excludes ground cells with any of bits 1–16 and follows strictly decreasing height by steepest grade. Values 1–8 start east and increase clockwise. Zero indicates a flat or pit. Accumulation includes each cell's own area in square metres. A second pass with 1.5-cell Gaussian smoothing tests direction stability. Traces stop at local minima and masked boundaries. No sink filling, rainfall, soil infiltration, culverts, flow rate or flood prediction is modeled. Gaps can truncate catchments. DSM drainage and volumes are disabled.

## Exports and regression checks

Contour GeoJSON stores longitude and latitude with estimated height in properties. CSV and 3D polyline DXF use projected metres. Derived GeoTIFFs carry source, units, transform, CRS and flag definitions. Source elevation products preserve their original resolution. No independent control means horizontal and vertical accuracy remain unknown.

Run the following from this directory in the capture environment. The browser checks require a forwarded private socket, a completed metric flight with camera positions and a writable output directory. Override STUDIO for a different forwarded origin.

```sh
python test_survey.py
node review_test.cjs "$FLIGHT" "$OUTPUT"
node explore_test.cjs "http://127.0.0.1:8766/?project=$FLIGHT"
```

The numerical checks cover an anisotropic plane, flow conservation and masked gaps, pixel-center contours, non-destructive filtering, relief differences and georeferenced round trips. A separate validation run used an existing 600 × 600 m subset of USGS California Gaps B23 1 m elevation and USDA NAIP imagery with 96.32 m relief. The release also passed workstation Chrome interaction checks on a low-relief drone capture. Physical MacBook testing and independent field accuracy checks remain outstanding.
