# Aspen Square WebGPU performance in Flint v37

20 December 2026 · GB10 · Local verification

**GPU p95 fell 13.9%. Live frame pacing remained close to 60 FPS with occasional longer intervals.** The renderer keeps full detail while walking. This is the implementation follow-up to the [WebGPU research review](ASPEN_WEBGPU_X_REVIEW_V37.md).

## Applying the WebGPU review in Flint v37

The default Aspen renderer skips lighting calculations after the attenuation reaches zero, uses level-zero depth comparisons for single-mip shadow maps, reuses lens directions for a frame, skips bounce reads with zero weight and avoids reconstructing unused distant normals. It also reuses a typed array for dynamic uniform offsets. The camera, resolution, geometry, shadow maps, reflection frequency, bloom, focus controls and three-frame admission limit remain as before. No GPU-to-CPU wait was added to the walking loop.

### Reusable renderer controls

| Path | Implementation and use | Aspen decision |
|---|---|---|
| Source IDs | [FlintInstanceIds](../tools/flint_instance_ids.js) compiles a second vertex entry point and binds a persistent table of 15-float records. The per-instance input is a single 32-bit word offset. Keep the draw ordinal separate for surface identity. Invalidate edited records before changing the source. | `?instances=ids`. In the 504-frame suite and courtyard comparison the uploaded instance bytes fell from 253,703,460 to 16,914,104. That excludes initial residency and other upload classes. CPU packing still produces transforms for reflections. |
| Current-frame occlusion | [FlintOcclusionGPU](../tools/flint_occlusion_gpu.js) takes an ordered opaque prefix and an explicit policy for animated and eligible geometry. It reduces the prefix depth to 8 × 8 maxima and compacts the ID lists in original order. Coverage and shading consume the same indirect arguments. | `?hiz` includes the ID path. It retains edge, near-plane, large and animated instances. The compute passes raised GPU p95 in the four preliminary trials, so opt in only for testing. |
| Reflections | [FlintReceiverRect](../tools/frame_delivery.js) bounds the receiver in four directions. The original viewport and projection stay fixed. The scissor and secondary frustum account for motion, filter support, horizon and jitter. Water, missing bounds and uncertain projections keep the original area. | Wall mirrors use the rectangle by default. `?receiver=all` also scans floors. Those scans saved no texels on the sampled suite and courtyard routes. `?receiver=off` restores the previous behavior. |
| Material variants | The offline compiler separates verified opaque batches from mixed and cutout batches. The winner shader keeps the original fragment identity check. | `?tile=winners` retains the winner test. `?capture&tile=single` and `?capture&specialize=all` are diagnostic variants. Both produced image differences. In the large courtyard trial direct single-pass GPU p95 was 23.21 ms versus 12.25 ms with winners. |
| Stable copy commands | [FlintMaterialGPU](../tools/flint_material_gpu.js) keys copy bundles by the existing texture group and pipeline. Only invariant 2D copies use the cache. | `?bundles` enables the experiment. `?foldDepth` clears depth as part of the winner pass. Depth and HDR attachments must persist for later sampling. |
| Presentation diagnostics | [profile_present.cjs](../examples/aspen_square/profile_present.cjs) snapshots counters at the two measurement boundaries, identifies superseded retries, and offers `CANVAS_ONLY=1` and `SCHED_SAMPLE=1`. The canvas control changes the clear color while retaining navigation and the frame queue. | Combine scheduling samples with `TRACE=1` on Linux. [diagnose_pacing.py](../examples/aspen_square/diagnose_pacing.py) matches the sampled threads to Chrome trace events. Browser feedback, application frame timestamps and GPU time have different meanings. |

### What the physical display showed

The previous parallel-visibility build and the revised build ran 32 walks each, in two blocks with reversed layouts and routes. The desktop stayed open on the GB10. The monitor ran at 2560 × 1440 and 59.95 Hz. Each walk used the fixed preset and changed direction twice. The portrait and landscape runs used Chrome touch emulation on this computer.

| Mode | Previous FPS | Revised FPS | Previous gaps >25 ms | Revised gaps >25 ms | Revised p95 / p99 interval | Worst revised |
|---|---:|---:|---:|---:|---:|---:|
| 1920 × 1080 | 59.85 | 59.79 | 2 / 1,575 | 4 / 1,572 | 19.6 / 20.6 ms | 33.7 ms |
| 2462 × 1385 | 59.86 | 59.86 | 2 / 1,575 | 2 / 1,574 | 19.3 / 20.1 ms | 34.6 ms |
| 568 × 1229 | 59.83 | 59.91 | 4 / 1,576 | 4 / 1,578 | 22.1 / 23.6 ms | 41.0 ms |
| 1229 × 568 | 59.74 | 59.80 | 3 / 1,572 | 3 / 1,575 | 20.2 / 23.0 ms | 43.4 ms |
| Combined | 59.82 | 59.84 | 11 / 6,298 | 13 / 6,299 | 20.2 / 22.8 ms | 43.4 ms |

The combined application CPU p95 changed from 4.6 to 4.5 ms. The longest interval changed from 50 to 43.4 ms. The worker supplied 3,118 of 3,127 selections. Three admissions initially failed, two recovered before their deadlines and both were superseded by the next observed frame. Neither build sustained every refresh. Two repetitions cannot establish a reliable change in rare stalls.

In separate suite 215 traces, Chrome spent 41.94 ms of thread CPU time in a 43.50 ms GPU-process swap on the 1080p scene. The same-sized canvas control recorded 52.93 ms of thread CPU time in a 55.32 ms swap. Both tasks occurred about four seconds into their captures. Similar long swaps occurred at the larger size. The control had no application intervals over 25 ms, illustrating why swap duration alone cannot count lost scene frames. Per-thread Linux scheduler counters were accessible at about 5 ms intervals. The system prevented kernel-level tracing and sampled native stacks. No kernel settings changed. These observations do not identify the cause of every interruption.


### GPU time on matched camera poses

On Chrome 157 and the NVIDIA GB10, two replay blocks compared 6,336 matched poses per build. The first ran the previous renderer first and the second reversed the order. The replay verifies the pose, input frame index and graphics preset before aggregating. GPU timestamps span the first through last pass, including gaps between passes. Each route contains 198 frames. The harness advances six frames before yielding, so its CPU times and worker hit rates do not describe interactive pacing.

| Layout | Previous GPU p95 | Revised GPU p95 | Previous GPU p99 | Revised GPU p99 |
|---|---:|---:|---:|---:|
| Desktop | 10.745 ms | 9.421 ms | 12.416 ms | 11.581 ms |
| Large desktop | 14.640 ms | 13.469 ms | 15.658 ms | 14.208 ms |
| Portrait emulation | 4.650 ms | 4.621 ms | 6.060 ms | 5.628 ms |
| Landscape emulation | 5.567 ms | 5.253 ms | 7.885 ms | 7.611 ms |
| Combined | 11.817 ms | 10.174 ms | 14.808 ms | 13.637 ms |

The combined p95 was 13.9% lower. The first block went from 12.05 to 10.20 ms and the reverse block from 11.66 to 10.14 ms. Neither build exceeded 16.67 ms of measured GPU work in these replays. Both still showed long intervals during live walks. At the large size the mean post pass fell from 2.596 to 1.664 ms and the mean main color group from 3.431 to 2.861 ms. Mean reflection shading changed from 1.976 to 1.896 ms. The small portrait difference is too close to call a reliable improvement.

The separate color diagnostic introduced pass boundaries for timing. At the larger size mean winner shading ranged from 1.98 to 2.63 ms by route. Cutouts took 0.13 to 0.60 ms and glass 0.01 to 0.04 ms. The extra load and store work makes this diagnostic unsuitable for a direct end-to-end comparison with the normal renderer.

### What changed on screen

The baseline was the local `aspen-parallel37` build. At 0, 24, 50 and 83 frames into the route, the two renderers used identical positions, yaw, buffer sizes and fixed settings. The day and winter checks compared 128 image pairs at full resolution. Of 220,147,648 pixels, 380 had a channel difference. The largest change was 4 on a scale of 255. These sampled results do not guarantee identical output at every camera pose.

Another 64 stationary frame pairs exercised four mirror placements in desktop and portrait, including all eight desktop jitter phases. All HDR alpha tags matched. Of 88,693,504 final pixels, 374 differed by one level. The four-sided crop activated in the targeted mirror test. The four ordinary walking routes did not exercise it.

With `tile=winners&hiz&bundles&foldDepth&receiver=all`, the 24 HDR comparisons recorded 183,864 eligible instances, of which the compute pass rejected 50,607. The alpha tags matched, and 34 final pixels differed with a peak channel delta of 4. The synthetic occlusion test separately checks a single uncovered texel, an uneven final workgroup, shuffled input IDs, screen edges, near-plane crossings, animated materials, stable order and reuse across frames.

Both the default and combined experimental renderers visited all 100 suites on three layouts. Each configuration checked five views per suite, validated 22,079,732 selections against the reference filter, evicted 662 room entries and reported zero streaming or pipeline variant failures. The pointer test kept one keyboard movement plus mouse drag active on PC and two simultaneous contacts in touch emulation. The measured application rates were 59.70, 59.96, 59.70 and 59.75 FPS on desktop, large desktop, portrait and landscape respectively. Client-driven touch events ran for longer than the desktop gestures, so compare rates and interval distributions.

### Reproduction

Use the v37 checkout with its Mojo, glslc, naga-wasm, Chrome and Playwright environment. The first build command regenerates material checksums. Omit `--web` if the geometry has not been built. The scripts expect local HTTP servers for the two packaged builds and a hardware WebGPU browser. The two screen samples used the same default Chrome settings. GPU replay and parity used the same hardware Vulkan wrapper for both builds.

~~~sh
d=examples/aspen_square
base=build/aspen-parallel37
build=build/aspen-visibility37
out="$build/qa"
node "$d/compile_gpu.mjs"
ASPEN_OUT="$PWD/$build" bash "$d/build.sh" --web
python3 "$d/package_netlify.py" "$build"
node tests/js/test_material_pacing.cjs
node tests/js/test_frame_delivery.cjs "$build/walk.wasm"
node tests/js/test_instance_ids.cjs "$build/walk.wasm"
node tests/js/test_receiver_bounds.cjs
node tests/js/test_occlusion_gpu.cjs
url=http://127.0.0.1:8845/
node "$d/check_visibility_ahead.cjs" "$out/default-suites" "$url"
OPTIONS="tile=winners&hiz&bundles&foldDepth&receiver=all" node "$d/check_visibility_ahead.cjs" "$out/check-all" "$url"
PROBE_PATCH="$d/probes/color_cost.cjs" node "$d/profile_gpu_stages.cjs" "$out/colors" "$build/netlify/site" large,touch 3,215,0,2
for light in day winter; do
  CANDIDATE="$PWD/$build/AspenSquare.html" LIGHTING="$light" STEPS=84 node "$d/probe_parity.cjs" "$out/final-$light" "$base/AspenSquare.html" desktop,large,touch,landscape candidate
done
CANDIDATE="$PWD/$build/AspenSquare.html" HDR=1 MIRRORS=1 ROUTES=0,1,2,3 STEPS=8 node "$d/probe_parity.cjs" "$out/mirrors" "$base/AspenSquare.html" desktop,touch candidate
python3 "$d/diagnose_pacing.py" "$out/scene-trace" "$out/control-trace"
python3 "$d/summarize_walks.py" "$out"
~~~

For the full GPU comparison run the commands below after compiling both packages. The source paths in the documentation refer to the v37 checkout.

~~~sh
export PROBE_PATCH="$d/probes/prepare_cost.cjs"
node "$d/profile_gpu_stages.cjs" "$out/gpu-old" "$base/netlify/site" large,desktop,landscape,touch 0,3,215,2
node "$d/profile_gpu_stages.cjs" "$out/gpu-new" "$build/netlify/site" touch,landscape,desktop,large 2,215,3,0
node "$d/profile_gpu_stages.cjs" "$out/gpu-new-b" "$build/netlify/site" large,desktop,touch,landscape 0,215,2,3
node "$d/profile_gpu_stages.cjs" "$out/gpu-old-b" "$base/netlify/site" landscape,touch,desktop,large 3,2,215,0
python3 "$d/summarize_walks.py" "$out"
~~~

WebGL 2 fallback and WebGPU passed the separate 16-view cross-backend image check. The exported walking page was also tested on the restored 30 Hz desktop. Its downloadable results are a functional check only and are excluded from the 59.95 Hz measurements.

The QA archive includes the screen commands and paired raw metrics. The display helper verified restoration to 3840 × 2160 at 30 Hz. The screen run preceded changes confined to the experimental occlusion policy and restrictions on diagnostic query flags. The second GPU block used the final package. No physical phone was available. Thermal stability, mobile GPU performance and hardware presentation remain unverified.
