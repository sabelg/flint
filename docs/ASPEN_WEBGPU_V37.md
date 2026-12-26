# Aspen Square on WebGPU in Flint v37

[Explore the hotel](https://flint-aspen-square.netlify.app/?fixed&day) · [Walk and turn](https://flint-aspen-square.netlify.app/walking-test.html) · [Suite directory](https://flint-aspen-square.netlify.app/suites/)

Production deployment `6b27f23f9dbef6dc556064dc` uses the same site as the previous WebGL 2 release. WebGPU is the preferred renderer in the general sketch host and in Aspen. In the latter, the page requests a high-performance hardware adapter and compiles the offline material library before acquiring the visible GPU canvas. Unsupported devices retain WebGL 2. A WebGPU device loss or uncaptured validation error reloads into the compatibility path. A reload can reset the current walk.

The walking test shows the selected backend and records it in the downloaded JSON. For diagnostics use `?flintBackend=webgl2` to force the compatibility renderer or `?strictGpu` to make a missing WebGPU device or unsupported shader a test failure. Use HTTPS or localhost. A plain HTTP LAN address may prevent WebGPU access.

## Rendering changes

- The [material backend](../tools/flint_material_gpu.js) accepts the same draw stream as the previous renderer. It creates native WebGPU pipelines, cached material bindings, a dynamic uniform arena, mip chains, volume textures, lighting and reflection targets. The Mojo WASM controller and room selection logic remain shared. The browser needs no shader translator.
- The main opaque prepass records draw, instance and material in R32Uint. The material pass checks the winning record and uses the original rasterized texture coordinates and derivatives. Cutouts, glass and planar reflections retain their dedicated paths. Light records are read from storage in this pass to stay within 16 sampled textures. `?visibility=off` selects the conventional depth prepass.
- [FlintViewMeshlets](../tools/flint_view_meshlets.js) partitions indexed, static world-space terrain into blocks of up to 64 triangles. A compute shader checks conservative bounds separately for each primary and reflected view and emits the indirect indexed draw. It does not change the terrain detail level. Animated objects continue through the existing draw lists. Compare with `?meshlets=off`.
- Leaf coverage is resolved before opaque material noise samples. The alpha cutoffs, branch motion and shadow silhouettes are unchanged.
- The build computes the window lookup and strongest eight emitters per cell once from the same v6 scene. The indirect field and static geometry remain intact. Moving shadows, reflection cameras, time of day and fireplace flicker are evaluated at runtime.
- `?profileGpu` enables asynchronous timestamp queries when available. The diagnostic profiler can also record Chromium display feedback. Neither is required for normal play.

## Build and verification

The cached WGSL comes from the hotel's existing shader pairs. The build checks their source digests. After editing shader inputs or the converter, regenerate the archive with Node, `glslc` and the build-only `naga-wasm` package. No package installation is required for the cached shaders.

~~~sh
d=examples/aspen_square
out=build/aspen-gpu37
npm install --prefix "$out/compiler" --ignore-scripts --no-audit --no-fund naga-wasm@31.1.0
NODE_PATH="$PWD/$out/compiler/node_modules:$NODE_PATH" node "$d/compile_gpu.mjs"
ASPEN_OUT="$PWD/$out" bash "$d/build.sh"
node tests/js/test_frame_delivery.cjs "$out/walk.wasm"
for t in collection bedroom balcony detail settings; do
  EXPECT_BACKEND=webgpu node "$d/${t}_check.cjs" "$out" || exit 1
done
EXPECT_BACKEND=webgpu node "$d/verify.cjs" "$out"
python3 "$d/package_netlify.py" "$out"
~~~

Set `CHROME` to a browser with WebGPU support. For comparison with another browser use `GPU_CHROME` for the WebGPU executable and `CHROME` for the reference. The comparison tool accepts a URL or file for either build.

~~~sh
node "$d/backend_check.cjs" "$out/parity" "$out/AspenSquare.html" build/aspen-sixty/AspenSquare.html
python3 -m http.server 8817 --bind 127.0.0.1 --directory "$out/stream"
# In a second terminal with d and out set
TRACE=1 ON_SCREEN=1 node "$d/profile_present.cjs" "$out/physical" http://127.0.0.1:8817/ desktop,touch,large
python3 tools/flint_presentation.py "$out/physical/desktop-0.json.gz"
python3 tools/test_flint_presentation.py
~~~

The GB10 benchmarks used Chrome 157 with the profiler’s `FLINT_VULKAN=1` switch to explicitly enable WebGPU and Vulkan. A local file test with default flags exposed no hardware adapter and correctly selected WebGL 2. The production HTTPS URL selected NVIDIA WebGPU on a clean launch without GPU flags or a Vulkan driver override. A separate forced WebGL 2 test loaded the same suite.

## Measurements

Four 3.3-second walks with two changes of direction, following 14 warmup callbacks per route. The PC used an NVIDIA GB10 on a 2560 × 1440 desktop at 59.95 Hz. The monitor returned to 3840 × 2160 at 30 Hz after the run. Fixed quality, full live reflections, lens effects and bloom were enabled. The touch profile uses browser emulation on the same workstation.

| Profile | Route | Rendered ticks/s | Viz events/s | GPU p95 ms | Viz interval p95 ms | Viz gaps over 25 ms |
|---|---|---:|---:|---:|---:|---:|
| 1920 × 1080 | Entrance | 59.92 | 59.91 | 12.94 | 19.36 | 0 |
| 1920 × 1080 | Corridor | 59.92 | 59.61 | 9.38 | 18.80 | 2 |
| 1920 × 1080 | Suite 215 | 59.92 | 59.97 | 10.96 | 18.62 | 0 |
| 1920 × 1080 | Courtyard | 59.92 | 59.85 | 12.61 | 20.56 | 0 |
| 568 × 1229 touch | Entrance | 59.92 | 59.48 | 3.90 | 20.14 | 2 |
| 568 × 1229 touch | Corridor | 59.92 | 59.97 | 2.47 | 22.46 | 0 |
| 568 × 1229 touch | Suite 215 | 56.88 | 56.99 | 2.54 | 22.60 | 2 |
| 568 × 1229 touch | Courtyard | 59.61 | 59.50 | 2.87 | 21.53 | 1 |
| 2462 × 1385 | Entrance | 59.92 | 59.84 | 16.87 | 21.43 | 1 |
| 2462 × 1385 | Corridor | 59.61 | 59.61 | 13.53 | 20.62 | 1 |
| 2462 × 1385 | Suite 215 | 59.92 | 59.97 | 14.51 | 20.33 | 0 |
| 2462 × 1385 | Courtyard | 59.92 | 60.06 | 15.21 | 23.19 | 3 |

Viz events come from a single Chromium `Display::FrameDisplayed` track between capture marks. They reflect compositor feedback and can differ from animation timestamps. The measurements cannot establish physical panel scanout. At the largest render size, entrance GPU p95 exceeded one 60 Hz frame. Short tests on one desktop do not guarantee sustained 60 FPS.

Validation covered 100 suites, 129 bedroom cameras per input profile, 105 balconies per profile and season, 24 settings combinations and 312 lighting and room checks per profile. Sixteen matched captures against the previous release had mean absolute channel differences between 0.37 and 2.62 on an 8-bit scale. Shader translation, sampling and intermediate texture precision can produce differences.

## Phone capture

For Android 12 or newer, connect a device with USB debugging authorized, open the walking test in Chrome and start the test during the capture. Use `adb` and `trace_processor_shell` on the host. Change `--package` for other browsers.

~~~sh
python3 tools/flint_presentation.py walk.pftrace --android --capture 30 --package com.android.chrome
~~~

The tool joins browser surface tokens to SurfaceFlinger display frames, groups by layer and reports dropped and unmatched frames separately. It returns no rate when feedback is missing. See the [Perfetto FrameTimeline data model](https://perfetto.dev/docs/data-sources/frametimeline). No physical phone was connected for this release. The Android query was tested on a synthetic trace table.
