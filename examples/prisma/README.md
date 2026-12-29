# Prisma Studio in Flint v37

Build a parametric product, edit its materials, orbit it in a progressive MAX viewer, and export a render, an animation or an editable model. The engine code lives in [flint.prisma](../../src/flint/prisma/). It uses Mojo 1.3.0 and MAX 26.8.0, Flint's platform and asset APIs, and MAX GPU. The native executable has no Prisma C++, Manifold, JavaScript, Python or Blender runtime dependency.

## First render

Run these commands from the root of the v37 checkout with its Pixi environment installed. The shell entry point builds the native binary. The existing Flint CLI also accepts `flint prisma`. All paths in the sample photo settings resolve from the working directory. Choose new output names on each run. Writes never replace existing files.

```bash
bash tools/flint.sh prisma validate examples/prisma/espresso.json
build/flint-prisma view examples/prisma/takes/studio.json \
  --photo examples/prisma/takes/studio-photo.json --width 512 --spp 128
build/flint-prisma render examples/prisma/takes/studio.json \
  --photo examples/prisma/takes/studio-photo.json --width 512 --spp 128 \
  --out build/prisma-shots/espresso.png
```

**Viewer controls.** Drag or use arrow keys to orbit. Shift-drag, right-drag or Shift+arrows pan. The wheel zooms about the pointer from 0.5× to 5×. Use = and − for centered zoom, R, Home or 0 to reset and Escape to leave. The scene, textures and film stay on the device. Moving the camera resets the accumulation. The preview displays each sample without the still-image denoiser. Use `--frames 2` to close after two samples or `--headless --spp 4 --out build/prisma-shots/check.png` to capture without opening a window.

**Backend choices.** The viewer needs a MAX GPU. Still images and GIFs default to MAX. Choose `--backend cpu` for Flint's JobPool or specify a positive `--workers N` for a fixed CPU thread count including the caller. MAX failures surface as errors. The native particle studies use the CPU.

## Offline WebGPU on phone and desktop

Build a self-contained HTML viewer for a Studio document, or export the five original compute subjects together. Use the shell entry point after changing the Mojo browser runtime. It builds the module using Flint’s wasm32 toolchain and prepares the native exporter.

```bash
bash tools/flint.sh prisma web examples/prisma/takes/macro.json \
  --photo examples/prisma/takes/macro-photo.json --width 384 --spp 32 \
  --batch 2 --reference max --out build/prisma-shots/coffee.html
bash tools/flint.sh prisma gallery --width 384 --spp 16 \
  --reference cpu --out build/prisma-shots/gallery.html
```

Open the HTML in a WebGPU browser. For a phone, serve the file over HTTPS on a host you control. The file contains the selected scene data, compressed with LZ4, along with the shader, controls and optional reference images. It needs no network connection after loading. A precomputed reference remains visible on devices without WebGPU. A software adapter requires explicit activation and hides timing results. The gallery defaults to CPU references. A single scene defaults to `--reference none` and supports `cpu` and `max` too.

In free exploration, drag one finger to orbit. Pinch about the midpoint to zoom and slide two fingers to pan. On desktop, drag, Shift-drag, scroll, or focus the canvas and use the arrow keys. The Pan button also works with one finger. Reset restores the authored camera and material controls. The four sliders adjust exposure, roughness, absorption and aperture. Each change starts a new progressive accumulation. Save PNG captures the selected view. The reference button always shows the original camera. **Diff ×16** shows absolute RGB differences amplified sixteen times. Reset first for a renderer comparison.

The WebGPU path uses the native packed BVH, a WGSL path tracer and three guided filter passes. Mojo WebAssembly handles unpacking, gestures, camera transforms and sample ranges. A JavaScript host connects those exports to DOM events, WebGPU and PNG downloads. Unpacking uses a temporary WebAssembly instance so the viewer can release its large staging memory after upload. The scene limit is 256 MiB before compression. The active adapter’s binding and memory limits can be lower. The setup measurement includes device creation, shader compilation and upload. Elapsed time includes animation-frame scheduling and GPU queue completion. Neither number is a GPU timestamp.

### Command-line WebGPU captures

```bash
bash tools/flint.sh prisma preview examples/prisma/espresso.json --webgpu \
  --photo examples/prisma/control.json --width 192 --spp 8 \
  --progressive build/prisma-shots/web-stages --out build/prisma-shots/web.png
```

For `preview` or `render`, `--webgpu` is shorthand for `--backend webgpu`. This optional automation path uses Node with Playwright to run the same exported HTML in Chromium. Install Playwright where Node can resolve it and set `CHROME` to an absolute browser executable if needed. Chromium must expose a hardware WebGPU adapter. On some Linux systems that requires a graphical session. Mojo validates the captured PNG, converts it to PPM when requested and publishes the output. The same accumulation supplies intermediate 1, 4, 16 and 64 sample checkpoints below the requested count. EXR and in-memory benchmarks use the native MAX or CPU backends. Interactive HTML, CPU and MAX rendering work without Node or Playwright.

## Guided camera tours

The [espresso route](espresso-tour.json) takes 14 seconds and visits the whole machine, pressure gauge, pour, drip tray and lever. The gallery also includes a five-stop tour for each subject. All motion comes from live camera poses. The file contains no video frames.

```bash
bash tools/flint.sh prisma web examples/prisma/espresso.json \
  --tour examples/prisma/espresso-tour.json --photo examples/prisma/studio.json \
  --width 384 --spp 24 --batch 2 --reference max --out build/prisma-shots/tour.html
build/flint-prisma view examples/prisma/espresso.json \
  --tour examples/prisma/espresso-tour.json --photo examples/prisma/studio.json --at 7
```

Start with **Play** or move at your own pace. On the canvas, drag right or up to advance, or use the wheel. The browser offers a stop menu and timeline. Focus the canvas and press the arrow keys to change stops, Space to play or pause, or Home and End to jump to either end. The native viewer uses Left and Right. **Explore freely** or T starts free control at the current pose. **Resume tour** or T restores that point after exploring. The browser pauses playback when the tab becomes hidden. With reduced motion enabled in the browser or `FLINT_REDUCED_MOTION=1` in the native viewer, stop changes and wheel input take effect immediately. Playback always requires an explicit action.

Use `--at` for an exact tour time in `view`, `preview`, `render` or `benchmark`. The web export starts at the first stop. The separate `--time` option sets the model animation pose. The reference and difference views always use the starting camera as the comparison image.

### Reuse in a Flint scene

The route loader, interpolator and input controller are part of `flint.camera`. They work independently of Prisma, MAX and the browser. This example takes an already parsed `JsonDocument` and returns the camera at a requested time.

```mojo
from flint.camera.guided_tour import TourCursor, TOUR_SEEK
from flint.camera.tour_path import load_tour
from flint.core.json import JsonDocument
from flint.render.simd_canvas import Camera3D


def tour_camera(doc: JsonDocument, seconds: Float32, width: Int, height: Int) raises -> Camera3D:
    var route = load_tour(doc, doc.root)
    var cursor = TourCursor()
    _ = route.update(cursor, TOUR_SEEK, seconds)
    var pose = route.pose(cursor)
    return Camera3D(width, height, pose.eye, pose.target, pose.fov_deg)
```

For live playback, keep the route and cursor between frames. Send `TOUR_PLAY` once, then `TOUR_TICK` with elapsed seconds per frame. A tick advances at most 100 ms to limit jumps after a stall. Use `route.names[pose.stop]` for the current label. `route.sample_into` fills a reusable 16-float buffer for a custom renderer. The same controller also supports signed stop steps, fractional scrubs and pointer capture with normalized viewport coordinates.

A path needs 2–128 uniquely named stops. Each stop specifies arrival time `at` in seconds, optional `hold`, `eye` and `target` XYZ arrays in the scene's Y-up coordinates, and vertical `fov` in degrees. Start at zero, allow travel time after each hold and omit the last hold. In Studio the distances are millimeters. You can also build a route with `TourPath.add`. Position, target and projection scale ease along each straight segment. The loader rejects vertical sightline crossings. Place intermediate stops around walls and obstacles because the camera does no collision detection.

## Render with Flint

`flint.prisma.stage_scene.add_studio` opens a Studio model in a `Stage3D`, with its lights, sky, floor, camera and finishes. Flint's Vulkan path tracer then renders it with hardware ray tracing, and the parts are ordinary meshes for the real-time renderer too. Wood, brushed metal, glaze and the other patterns become 512² maps.

```bash
pixi run mojo build -I src -O3 --fp-mode contract=off examples/prisma/flint_render.mojo -o build/flint-studio-photo
build/flint-studio-photo examples/prisma/takes/studio.json examples/prisma/takes/studio-photo.json build/shot.png 1024 512
```

The photo is cleaned with [Intel Open Image Denoise](https://www.openimagedenoise.org) 2.x when its library is found in `$FLINT_OIDN_DIR/lib`, in `build/oidn/lib` or on the system. Unpack a release from its download page into `build/oidn`. Without it the photo is the plain average of the samples. Add a dispersion and `raw` to the command, for example `0 raw`, to skip the denoiser.

A last argument sets glass dispersion, for example 0.02. The two renderers differ on purpose in two places. Prisma's area lights hide the sky behind them, and its rough metals lose energy. `tests/test_flint_v5_prisma_stage.mojo` compares them where they should agree.

## Edit and exchange

```bash
build/flint-prisma inspect examples/prisma/dial.json
build/flint-prisma set examples/prisma/dial.json materials.shell.rough 0.14 \
  --out build/prisma-shots/gloss.json
build/flint-prisma diff examples/prisma/dial.json build/prisma-shots/gloss.json
build/flint-prisma export examples/prisma/espresso.json --time 2.5 \
  --out build/prisma-shots/lever.glb
build/flint-prisma import build/prisma-shots/lever.glb \
  --out build/prisma-shots/recovered.json
build/flint-prisma diff examples/prisma/espresso.json build/prisma-shots/recovered.json
build/flint-prisma export examples/prisma/bracket.json --out build/prisma-shots/bracket.obj
```

Author Studio v1 scenes in millimeters, Y up. The eight standard primitives support rounded edges, revolved profiles, extrusions, transported sweeps and real perforations. The nine finish presets, parent links, arrays, mirrors, quaternion motion and nested union, difference and intersection are supported. Booleans use Flint's planar B-Rep solver and require closed input solids. An iterative partition queue handles deeply faceted objects. Empty results and solids exceeding the work or face budgets are rejected. The document limit is 1 MiB. Expanded scenes have budgets of 2,048 parts, 256 materials, 1.5 million vertices and one million triangles.

GLB stores meters, indexed meshes, palette materials, animation, pose and checked Prisma source metadata. Import recovers that source from Prisma Studio GLBs. It does not infer parametric recipes from arbitrary third-party glTF files. OBJ carries the posed model. Photo lights, the backdrop, the reference image and the lens settings are render inputs, separate from the model. The extended shapes in the demonstration scenes require Flint to re-edit, while standard glTF viewers can display the baked geometry.

### Persistent editing

```bash
build/flint-prisma live examples/prisma/espresso.json <<'JSONL'
{"set":{"parts.boiler.material":"enamel","camera.fov":29}}
{"time":2.5}
{"inspect":true}
{"preview":{"width":256,"spp":4,"out":"build/prisma-shots/pose.png"}}
{"save":"build/prisma-shots/enamel.json"}
JSONL
```

The first line on stdout describes the loaded scene. Each subsequent line is a JSON response to one command. Edits use dotted paths and zero-based indices. An invalid transaction leaves the previous scene available. The `bvh` field reports reuse, refit or reconstruction of the acceleration structure. In live mode, pass a photo settings object as the value of `photo`.

## Images and motion

```bash
build/flint-prisma preview examples/prisma/triangle.json --backend cpu \
  --width 256 --spp 4 --out build/prisma-shots/triangle.ppm
build/flint-prisma render examples/prisma/takes/macro.json \
  --photo examples/prisma/takes/macro-photo.json --width 512 --spp 128 --batch 8 \
  --progressive build/prisma-shots/progress --out build/prisma-shots/coffee.exr
build/flint-prisma render examples/prisma/mira.json --guide examples/prisma/mira.ppm \
  --photo examples/prisma/mira-photo.json --width 512 --spp 128 --out build/prisma-shots/mira.png
build/flint-prisma animate examples/prisma/knot.json --photo examples/prisma/knot-photo.json \
  --width 320 --frames 50 --delay 8 --spp 12 --out build/prisma-shots/turn.gif
build/flint-prisma lab flow --time 0.4 --width 512 --out build/prisma-shots/flow.png
build/flint-prisma lab water --time 0.4 --width 512 --out build/prisma-shots/impact.png
```

| Scene in this directory | Settings | What to inspect |
| --- | --- | --- |
| triangle, dial, bracket, espresso | Fast or studio.json | Single face, repeats, nested cuts and motion |
| takes/studio, takes/morning, takes/macro | Corresponding takes/*-photo.json | Three editable Espresso V2 configurations |
| knot | knot-photo.json | Glazed trefoil, four-second loop |
| perfume, alloy | atelier-photo.json | Fluting, glass, meniscus and jewelry with HDR lighting |
| amber, marine | amber-photo.json, marine-photo.json | Warm and cool perfume studies with different cameras and finishes |
| alloy, lens | alloy-photo.json, grid-photo.json | Dark metal sweep and refractive diagnostic grid |
| lens, coins | lens-photo.json | Refraction, three-band dispersion and tilted discs |
| raspberry, strawberry | berry-photo.json | Berry POP surface details |
| nectar, ruby | berry-photo.json | Separate Néctar and Lab 01 botanical models |
| mira | mira-photo.json, mira-mask.json or mira-fibers.json with `--guide examples/prisma/mira.ppm` | Orthographic portrait, first-hit hair coverage and isolated strands |
| lab mist, lab flow, lab water | --time in seconds | Directional depth shadows, particle shear fields and fluid impact |

Fast uses `--depth`. Passing `--photo` selects the photographic integrator, whose settings control bounces, lights, HDRI, lens, exposure, floor, texture maps and filtering. The shared CPU and MAX kernels trace a binned surface-area BVH with skip links. The integrator combines explicit area and environment samples with material samples, anisotropic GGX, dielectric reflection, absorption and optional dispersion. Supply a plume to a still or viewer with `--vapor '{"base":[0,85,145],"height":85,"density":0.1,"seconds":1}'`.

PNG and P6 PPM use the display curve. EXR preserves unfiltered, scene-linear float RGB before exposure. MAX checkpoints write PPM samples at 1, 4, 16 and 64 when each is below the final sample count. GIF uses the authored motion starting at `--time`, and a frame delay in centiseconds. The native encoder holds up to 67,108,864 total frame pixels in memory. Lab water samples the 120 Hz solver at the nearest step from 0 to 0.8 seconds.

Set `orthographic_mm` to the width of the frame in millimeters for an orthographic camera. Omit focal length and f-stop for this projection. Use `mask` with a material name for first-hit sample coverage, or `fibers` with a material name for a shaded diagnostic. EXR retains the linear coverage. PNG applies the display curve. The four `backdrop` values are `amber`, `marine`, `alloy` and `grid`. They supply their own floor and background. See the example photo files for the corresponding lights.

## Reproduce the checks

```bash
pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror \
  tests/test_flint_v5_prisma.mojo -o build/test-prisma
build/test-prisma --max
pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror \
  tests/test_flint_v5_guided_tour.mojo -o build/test-guided-tour
build/test-guided-tour
for backend in max cpu
do
  build/flint-prisma benchmark examples/prisma/takes/studio.json \
    --photo examples/prisma/takes/studio-photo.json --width 256 --spp 32 \
    --runs 5 --backend "$backend"
done
```

Omit `--max` on a CPU-only test host. The benchmark parses the scene, builds the acceleration structure and prepares the lighting before timing. One untimed warm-up precedes the reported runs. Each timed run includes fresh dispatch and buffers, device transfers for MAX, rendering, guided filtering and in-memory PNG encoding. The file write and the per-backend determinism check are outside the timer.

On an NVIDIA GB10, the 410-part studio take with 119,472 triangles and nine bounces measured **220.56 ms median on MAX** and **410.76 ms on multithreaded Mojo CPU** over five runs each. This 1.86× ratio describes one offline workload. It measures neither browser frame rate nor performance versus the original C++ renderer.

The strict native tests exercise edit rollback, animation, GLB recovery and tamper rejection, through-hole topology, particles, optics, portrait guides, the viewer and image formats. At 64² and eight samples on the base espresso scene, the sum of absolute CPU–MAX linear RGB differences divided by the sum of absolute CPU RGB values was 0.001143. One and three CPU threads matched exactly. MAX batches of three and eight matched exactly.

The upstream Studio and CSG checks ran against the Flint executable. The photo checks used the CPU explicitly and read the integrator separately from the backend. The upstream CLI recovered Flint's animated espresso at 2.5 seconds. Flint recovered an upstream dial. Both round trips returned an empty source diff. At 512² and time 0.4, Lab Mist and Flow had mean absolute display errors of 0.00021 and 0.00134 per channel on a 0–255 scale versus the original Node scene generator and C++ renderer.

### Comparative runs

```bash
build/flint-prisma suite --backend max --runs 3
build/flint-prisma suite --backend cpu --workers 4 --runs 3
build/flint-prisma cycles examples/prisma/espresso.json \
  --photo examples/prisma/control.json --width 384 --spp 64 --workers 3 \
  --runs 3 --blender /absolute/path/to/blender --out build/prisma-shots/control
build/flint-prisma compare build/prisma-shots/control/cycles3.exr \
  build/prisma-shots/control/flint3.exr
```

The six-case suite times scene assembly, OBJ generation, packing, rendering, PPM encoding and hashing in memory. The still trefoil uses 512² at eight samples. The turntable uses 48 frames at 320² and four samples. Amber, Marine, Alloy and Lens use 256² and 16 uniform samples. Override `--width` and `--spp` for a smoke test. Each case must reproduce its warm-up digest on the selected backend. Different backends may differ numerically.

The optional Cycles control launches a separate factory-startup Blender process with automatic scripts disabled. Only the reference adapter runs under Blender’s Python interpreter. Use the neutral area-light configuration and an unposed model. By default both renderers use three CPU threads and one warm-up. Index zero is the warm-up. The measurements include EXR writes, exclude the initial import and use each renderer’s own material and transport implementation. Select `--backend max` to compare a MAX render with CPU Cycles. The shared display curve is applied by Mojo when reading linear files. The comparator also accepts same-sized PNGs and reports mean absolute error, root mean square error and mean absolute error on the central 60% by 80% crop in 8-bit RGB units.

### Browser regression

With Playwright and a WebGPU-capable Chromium installation available, run the following on a graphical desktop. Set `CHROME` to the browser executable when using a system installation. The test requires a hardware adapter, compares saved images to embedded references, checks the difference view, exercises touch and mouse gestures, switches gallery subjects and verifies exact reset. The phone viewport uses browser touch emulation. It also checks guided playback, touch scrubbing, reduced motion and pixel-identical handoff between guided and free cameras. To regenerate and test all 23 files on a MAX host, run `bash examples/prisma/verify_web.sh`. The script creates a new folder under `build/prisma` and saves a JSON Lines report alongside the HTML files.

```bash
node examples/prisma/verify_browser.mjs build/prisma-shots/coffee.html build/prisma-shots/gallery.html
```

## Source and boundaries

Adapted from [Mdx2025/prisma-render](https://github.com/Mdx2025/prisma-render), Copyright 2026 MDX, under [Apache-2.0](../../licenses/prisma-LICENSE.txt) with its [NOTICE](../../licenses/prisma-NOTICE.txt). The port was written against [f7a9171](https://github.com/Mdx2025/prisma-render/tree/f7a91712204d5c6326826a230018a159b6e488cd). The author licensed the project at [11b85d9](https://github.com/Mdx2025/prisma-render/tree/11b85d98d3), which leaves every source file the port used unchanged. The included [Brown Photostudio 02](https://polyhaven.com/a/brown_photostudio_02) by Sergej Majboroda is [CC0](https://polyhaven.com/license). Its 1K RGBE SHA-256 is `469abc5e6035b6c450bae8adbb448f8d1fa7c51d9e384e501516c28352c91b58`. The three takes and dial texture derive from the upstream Espresso preparation script. The synthetic Mira reference is the unpacked upstream portrait chart.

Flint supplies its own path tracer, window, mesh operations, encoders and acceleration structures. Its shaders, sampling, camera framing and light rigs can produce different pixels from Prisma. The Néctar recipe generates 136,956 fruit triangles, 26,390 style triangles and 147,513 fine hairs. The native Studio workflows and the WebGPU exporter share input files. The browser opens a baked pose. Editing a recipe or exporting a different animation time requires the native tool. The upstream WebGL viewer, Node/Dawn command-line runtime, historical result archives and pre-rendered films are not distributed with Flint. This integration leaves the renderer selection of other Flint projects unchanged.
