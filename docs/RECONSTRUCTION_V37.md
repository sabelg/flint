# Surface capture and room delivery in Flint v37

This workflow takes overlapping, rectified photographs of a bounded surface, produces a lit mesh, and records where capture needs improvement. The [sparse survey workflow](multiview.md) remains useful for aligning landmarks. [Aspen Square](../examples/aspen_square/README.md) applies dense capture to two public areas and uses room indexing throughout the property.

## Run a reconstruction

Use the repository's Mojo 1.2 environment. The Mojo solver reads JPEG or PNG files. The Python front end builds it, selects inputs and packages results. It does not require a model download.

~~~sh
python3 tools/flint_cli.py unrender reconstruct examples/aspen_square/fountain.capture \
  --images /path/to/rectified-photos --out build/fountain
python3 tools/flint_cli.py unrender reconstruct examples/aspen_square/lounge.capture \
  --images /path/to/rectified-photos --out build/lounge
~~~

Open `patch.png` and `patch-guidance.png` together. Inspect `capture.json` before cutting holes. A dark window, shadow, painting or fireplace can produce the same segmentation. Repeat with `--cut` only after reviewing every proposed rectangular opening. The supplied Aspen fountain recipe was reviewed with cutting enabled. The hearth was modeled separately from its wall.

| Input line | Meaning |
|---|---|
| `patch width height nx ny relief steps threshold` | Width, height and maximum displacement in metres, grid dimensions in samples, half the search interval count and the dark-region threshold in linear luminance. A nonzero search evaluates `2 × steps + 1` depths. |
| `view filename eyeX eyeY eyeZ X Y Z u v ...` | One row per image, at least two images. Each trailing group pairs a model position in metres with a top-left-origin pixel in that file. Use rectified pinhole images, ASCII paths without spaces and consistent crop coordinates. |
| `repeats low high` | Optional vertical pattern count between two frequencies across the patch. The upper bound cannot exceed half the grid width. |
| `light X Y Z` | Optional calibrated incident direction scaled by irradiance, one per image in view order. Use three or more independent directions, fixed exposure and zero relief. Light space has Y up. |

Patch coordinates start at the upper left. X goes right, Y goes down and positive Z points toward the camera. Mesh export flips Y. Use `0 0 0` as the eye with at least six noncoplanar controls to solve the projective camera. For a planar fit supply a camera centre with positive Z and at least four noncollinear controls on Z = 0. Camera calibration uses marked controls. It does not discover correspondences automatically. Four exact marks alone give no independent evidence of scale. Always reserve additional dimensions and views to check the result.

The [binary COLMAP importer](../src/flint/assets/sfm_io.mojo) rejects unknown camera layouts and truncated arrays. [Studio](../src/flint/studio/mcp_assets.mojo) resolves noncontiguous IDs, checks observation links and can refine rectified imported tracks, retaining the original if the pixel error increases. This import path and the control-point CLI are separate entry points.

## Read the results

* **Guidance** uses orange for one usable source or none, yellow for weak parallax, blue for a retained plane and green for accepted stereo depth. Step sideways to widen a weak baseline and retain intermediate views. Check occlusions and lighting before adding samples. Depth risk estimates the effect of one pixel of disparity error with the selected camera pair. Camera calibration and scale can introduce larger errors.
* **Geometry** comes from [local plane sweep](../src/flint/render/surface_capture.mojo) with a truncated 3 × 3 photometric cost. Uncertain samples retain the plane prior. The GLB smooths displacement with confidence weights. A patch is a single-valued height field. Reconstruct each side of a corner separately. Occluded surfaces and complete room volumes require other observations.
* **Appearance** uses overlapping midtones to level exposures in linear light. The algorithm selects a source by projected sampling scale, incidence and clipping, then blends agreeing samples. `patch.glb` contains lit material, color texture, occlusion/roughness/metallic texture and vertex normals. Roughness is a prior based on color disagreement. Without calibrated lights, shadows and reflected illumination can remain. With known light vectors the Lambertian solve estimates diffuse color and normals at valid pixels.
* **Interchange** uses `patch.surface` with five little-endian UInt32 values for the tag `0x50414346`, version 1, payload bytes excluding the 12-byte header, width and height. Each row-major sample contains eight Float32 values for XYZ, linear RGB, roughness and confidence, then two UInt32 values for support count and mask (0 missing, 1 surface, 2 dark). The GLB and source-derived image products belong in the authoring workspace unless their distribution is permitted.

## Apply the result to an explorable scene

[RoomCell and DetailIndex](../src/flint/render/room_pages.mojo) classify modeled collision volumes by size and room membership. The resulting editable boxes are geometric proposals. They cannot identify the model of a sofa or recover a hidden suite from hotel photos. Room 0 collects public or ambiguous volumes. Use the generated JSON for inspection or export named GLB nodes in world space.

~~~sh
out="$PWD/build/aspen-recon"
# Optional after inspecting your captures. These replace the two authored recipes.
python3 examples/aspen_square/cook_fountain.py build/fountain
python3 examples/aspen_square/cook_lounge.py build/lounge
# Existing recipes also build without the original images.
ASPEN_OUT="$out" bash examples/aspen_square/build.sh --verify
ASPEN_OUT="$out" bash examples/aspen_square/build.sh --audit
mojo build -I src -I tests -O3 --fp-mode contract=off --Werror tools/room_layout.mojo -o "$out/room-layout"
"$out/room-layout" "$out/aspen.bin.rooms" "$out/layout.glb"
"$out/room-layout" "$out/aspen.bin.rooms" "$out/studio215-layout.glb" 215
python3 examples/aspen_square/pack_stream.py "$out"
python3 -m http.server 8791 --bind 127.0.0.1 --directory "$out/stream"
~~~

Open [the local walkthrough](http://127.0.0.1:8791/?fixed&day) for a fixed-resolution walk, or [the walking test](http://127.0.0.1:8791/walking-test.html) to record four routes. A phone requires a reachable HTTP or HTTPS host. The local server command above binds only to this computer. The standalone `AspenSquare.html` includes all room data and can be opened offline.

* **Hybrid detail.** [GaussianLayer](../src/flint/render/gaussian_layer.mojo) writes oriented ellipses with opacity and optional cyclic travel. [The browser pass](../tools/gaussian_webgl.js) sorts the visible layer by depth and blends against the mesh depth buffer. Aspen has 2,409 authored samples for stone, spray and the falling water. These are procedural surface Gaussians. No radiance field was trained. Use `?fixed&day&nosplats` for comparison.
* **Streaming.** Normal rendering, interaction, geometry, shadow transforms and potentially window-visible furnishings remain resident. On a cell with an explicitly selected exterior Z face, the packer can defer a small interior object's material when a full-height partition blocks the entire cone to the window. Other cell orientations can keep these records resident. [The packer](../tools/room_delivery.py) operates on 60-byte instance records. It groups the last six floats by room and batch and emits version 2 gzip pages. [The loader](../tools/room_stream.js) predicts from position, facing and velocity, cancels stale requests, validates payload lengths and checks SHA-256 when Web Crypto is available. It retries after failure and limits concurrent loads to three. Aspen retains up to ten pages on desktop and six on coarse pointers.
* **Scope.** The common shell is 7,449,223 compressed bytes. The 100 pages total 20,648 bytes for 1,403 of 162,936 instances. The compressed current scene with all records interleaved is 7,850,110 bytes. Most of the size improvement comes from lossless byte reordering. These figures exclude the HTML, material library and request overhead. They do not measure startup time.

## Aspen capture provenance

The hotel photographs served as authoring references. The packaged viewer carries the reconstructed proportions, aggregate colors, local relief and authored geometry. Models of private rooms remain interpretations. Estimated camera centres, wall sizes and the local coordinate frames in the capture files are design inputs.

| Surface | Source photographs and result |
|---|---|
| [Fountain controls](../examples/aspen_square/fountain.capture) | [input4.jpg](https://www.aspensquarehotel.com/sites/default/files/sudmeier_220823_3838_fountain_crop.jpg) and [input5.jpg](https://www.aspensquarehotel.com/sites/default/files/sudmeier_220823_3827.jpg). Accepted 8,312 of 25,600 depth samples. Two openings and a narrow pier were modeled. [7.jpg](https://www.aspensquarehotel.com/sites/default/files/images/MP26Asquare103.jpg) was kept out of the fit. |
| [Lounge controls](../examples/aspen_square/lounge.capture) | [input18.jpg](https://www.aspensquarehotel.com/sites/default/files/sudmeier_211117_2931_hi_res.jpg) and [input19.jpg](https://www.aspensquarehotel.com/sites/default/files/sudmeier_211117_2875_2000.jpg). Accepted 33,572 of 44,544 depth samples. The dominant pattern gave 67 slats. The projected hearth opening spans about 2.13 model metres. |
| Other comparison photographs | [Entrance, 2.jpg](https://www.aspensquarehotel.com/sites/default/files/sudmeier_200805_5718_crop2_lobby_guest.jpg), [pool, 6.jpg](https://www.aspensquarehotel.com/sites/default/files/images/MP26Asquare39%20(1).jpg) and [corridor, 20.jpg](https://www.aspensquarehotel.com/sites/default/files/images/MP26Asquare282.jpg). |

No calibrated lighting series or independent survey dimensions were available for these surfaces. The calibrated material solver was checked with synthetic data. Aspen uses an estimated finish under its real-time lighting.


## Walking and image checks, 20 December 2026

Five paired runs compared the earlier full-detail build in `build/aspen-clear` with the new streamed scene. Chrome 157.0.8103.78 used the NVIDIA GB10 under Linux with the desktop open. The touch browser used Chrome's mobile viewport and input emulation on that same GPU. No physical phone or second GPU was tested.

Each run alternated build order by path across 100 suite arrivals and 28 public or saved views on each layout. For each path the test waited for the selected room data, warmed up five frames, walked or changed the view for 24 frames, and waited once for completion. GPU queries were read afterward. Both builds used matched cameras, fixed internal resolution and the same graphics preset per layout. The 61,440 timed frames exclude downloads and display presentation.

Values are in milliseconds, earlier → updated. Elapsed and GPU columns are the median across five runs of each run's median path mean. GPU p95 is the median of the five per-run individual frame p95 values. These are render timings, distinct from animation callback intervals.

| Layout | Elapsed | GPU | GPU p95 | Paths faster by median elapsed |
|---|---:|---:|---:|---:|
| Desktop at 1920 × 1080 | 6.654 → 6.683 | 6.546 → 6.570 | 8.019 → 8.053 | 67 / 128 |
| Touch emulation at 565 × 1223 | 2.571 → 2.621 | 2.468 → 2.524 | 5.428 → 5.466 | 61 / 128 |

Rendering was slightly slower overall. Variation between runs was larger than these differences. A desktop pass that overlapped native build work measured 9.15 ms for both versions. It is included in the summary and time series. Pooling all individual frames, desktop GPU p95 was 11.131 → 11.135 ms and p99 was 13.829 → 14.115 ms. Touch GPU p95 was 5.343 → 5.403 ms and p99 was 7.690 → 7.693 ms. There is no demonstrated speed advantage. Median per-run p95 room wait was 4.3 ms on both layouts over loopback. No room fetch failed during normal trials.

The separate continuous-motion check used the regular animation loop with forward movement and reversing turns. Fixed detail produced 30.0 callbacks/s on desktop and 30.2 on touch emulation. Across 360 intervals per layout, p95 was 36.1 ms at 1920 × 1080 and 40.9 ms at 568 × 1229 respectively. Callback cadence depends on browser scheduling and the desktop. An on-device measurement is required for phone thermals, actual refresh rate and touch latency.

**Streaming integrity.** All 768 sampled full-size moving frames (1,061,604,480 pixels) were identical between the new streamed and fully resident builds after room data arrived. This comparison isolates delivery. It does not compare the new art with the old art. A separate cold approach to suite 215 added 120 ms per detail request. The page arrived before the threshold on both layouts. Rapid cross-floor reversals canceled four requests per layout. Each run rejected an intentionally damaged page for room 404 and recovered on retry. Those checks test readiness and recovery independently of the warm pixel comparison.

**Photographic comparison.** The tester center-cropped the renders and photographs to 320 × 200 and measured normalized RGB root-mean-square error. Lower is better. These are approximate, fixed camera views. Different lenses, crops, light and furniture positions all affect error. There was no matched real walking video.

| View | Desktop before → after | Touch before → after | Interpretation |
|---|---:|---:|---|
| Fountain | 0.25028 → 0.23295 | 0.24822 → 0.23133 | Separate close-up, about 6.9% less error on desktop |
| Lounge | 0.28445 → 0.27720 | 0.28580 → 0.27817 | One input photograph, about 2.5% less error on desktop |
| Corridor | 0.21844 → 0.21844 | 0.21906 → 0.21906 | Unchanged |
| Entrance | 0.28282 → 0.28302 | 0.28256 → 0.28278 | Slightly worse |
| Pool, wide | 0.32482 → 0.32534 | 0.32262 → 0.32313 | Slightly worse |

These checks support a local improvement at the fountain and lounge. They cannot certify full photographic realism or establish the dimensions of private suites.

**Regression coverage.** The Mojo capture test recovered 1,587 of 1,600 known synthetic depths within 1 mm. It checks shifted cameras, a held-out control, degenerate inputs, lighting, conflicting tracks, window shielding and opening extraction. The existing multiview tests and all 16 Studio agent hardening suites passed. The hotel audit and browser tests covered all 100 suites, 200 door checks across both layouts, stairs, elevators, balconies and saved viewpoints. This was targeted validation. The complete repository gate was not run.

### Reproduce the browser checks

With the local server above running, use Chrome, Node, Playwright and Sharp. Set `CHROME` if Chrome is outside the test runner's default location. Supply the earlier offline build directory as `before`. For image checks put the gallery images named above in the indicated locations and compile `compare.mojo` with the same flags as the layout tool.

~~~sh
out="$PWD/build/aspen-recon"
before="$PWD/build/aspen-clear"
url=http://127.0.0.1:8791/
d=examples/aspen_square
node "$d/portal_check.cjs" "$out" "$url"
node "$d/stream_check.cjs" "$out" "$url"
node "$d/device_check.cjs" "$out" "$url"
ASPEN_SITE="$url" node "$d/fidelity_check.cjs" "$out" "$out" fixed final
for i in 1 2 3 4 5; do
  mkdir -p "$out/runs/$i"
  ASPEN_STREAM_URL="$url" node "$d/walk_bench.cjs" "$before" "$out/runs/$i"
done
python3 "$d/walk_summary.py" "$out"
node "$d/cadence_check.cjs" "$out" "$url"
mojo build -I src -I tests -O3 --fp-mode contract=off --Werror "$d/compare.mojo" -o "$out/compare"
# Put input19.jpg in $out and 2.jpg, 6.jpg, 7.jpg, 20.jpg in the reference directory.
node "$d/photo_check.cjs" "$before" "$out" /path/to/reference-directory "$url"
~~~
