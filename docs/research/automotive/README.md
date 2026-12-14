# Automotive reconstruction controls

The control subject is the anonymous white SUV in 3DRealCar HQ200 capture `2024_09_26_09_10_53`. A Honda badge is visible. Model year, trim and dealership availability are unknown. The source includes 149 RGB images at 1920 × 1440, ARKit camera metadata, measured depth, confidence and a textured scanner OBJ. The scanner and its atlas are upstream reference data. Flint's independently generated silhouette, stereo and RGB-D surfaces are separate outputs. This capture has no matching part annotation or open-state evidence.

The authors distribute the dataset under Apache-2.0. Preserve their notice, license and the description of changes with redistributed derivatives. Fountain-P11 is an independent camera benchmark for local evaluation. Its photographs and all reference meshes must be acquired separately. [3DRealCar downloads](https://xiaobiaodu.github.io/3drealcar/download.html) · [Toolkit](https://github.com/xiaobiaodu/3DRealCar_Toolkit) · [Capture manifest](capture.json) · [NOTICE](NOTICE.txt) · [License](APACHE-2.0.txt)

## Reproduce the scanner and calibrated surface

Start in a Flint checkout with the [Python environment](../../../tools/automotive/README.md) active. Use a separate writable project directory on a disk with room for the extracted capture and intermediates. All paths below are relative to that directory. The downloader requests only the ZIP index range and 255,035,918 capture bytes. It checks their SHA-256 and all 2,963 member CRCs. If Drive is quota limited, reuse a verified range cache or obtain the same capture from the official distribution and verify the image and pose digests in capture.json.

```sh
FLINT=$(git rev-parse --show-toplevel)
A="$FLINT/tools/automotive"
R="$FLINT/docs/research/automotive"
export PYTHONPATH="$A${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p ../flint-capture-work
cd ../flint-capture-work
RAW=experiments/realcar/2024_09_26_09_10_53
CAP=experiments/capture-honda
ASSETS=public/visuals/realcar
EXP=experiments/gaussian-honda
python "$R/realcar_import_hq.py"
python "$A/prepare.py" "$RAW" "$CAP" --width 960
python "$R/realcar_import_scan.py" "$RAW" "$CAP/masks" "$ASSETS"
python "$A/surface.py" "$CAP/cameras.json" "$CAP/recon" --counts 6 12 24 48 96 134
cp "$CAP/recon/48/photo.glb" "$ASSETS/photo.glb"
python "$A/validate_surface.py" "$CAP/cameras.json" experiments/realcar/validation "$ASSETS/scan.glb" "$ASSETS/photo.glb"
python "$R/realcar_import_check_gaps.py"
python "$R/validate.py" scan 6 12 24 48 96 134
```

On Linux add `--masks /path/to/registered-pngs` to prepare.py or transfer the authorized, prepared capture folder and begin at scanner conversion. The raw archive does not contain the derived Apple Vision mattes. Preserve their hashes when comparing results across segmentation versions. The full-149 fit with refit_full.py is an optional delivery experiment with no independent held-out score.

## Reproduce the controls

COLMAP 4.2.1 and its global mapper, native CPU SIFT, geometric verifier and Poisson mesher were used on the Mac. Install the matching CLI before these commands. For control B, install `moderngl==5.13.0 glcontext==3.2.0` in this environment. The licensed Spectral GT RS control GLB has SHA-256 `e7b7f0d9de0c3bc3897c8134b1ceae5631b1da2690d336df18c3ea82e7238c73`. Set SPECTRAL to its absolute path. Add `--backend egl` for a Linux host with headless EGL. The checker stores RGB, depth, camera poses, foreground IDs and withheld views. [Spectral source, CC0](https://github.com/JaronKBragg7337/spectral-gt-rs) · [COLMAP tutorial](https://colmap.github.io/tutorial.html) · [COLMAP camera conventions](https://colmap.github.io/faq.html)

```sh
python "$R/controls_inputs.py"
python "$R/controls_sfm.py" fountain
python "$R/controls_render.py" --views 36 --model "$SPECTRAL" --license CC0-1.0
python "$R/controls_render.py" --views 72 --model "$SPECTRAL" --license CC0-1.0
python "$R/controls_sfm.py" --sequential spectral-calibrated
python "$R/controls_sfm.py" --sequential --mask spectral-calibrated spectral-calibrated-72
python "$R/controls_depth_check.py"
python "$R/controls_realcar.py"
python "$R/controls_realcar.py" --scene-features
for record in experiments/controls/honda*/*/shared.json; do
    python "$R/controls_blind.py" "$(dirname "$record")"
done
for db in experiments/controls/honda-scene/*/*/blind/database.db experiments/controls/honda-scene/*/134/database.db; do
    python "$R/controls_global.py" "$db"
done
python "$R/controls_blind_mesh.py" experiments/controls/honda-scene/*/134/blind/global/0-txt
cp experiments/controls/honda-blind-mesh/aligned.glb "$ASSETS/blind.glb"
python "$R/controls_stereo.py"
python "$R/controls_stereo_mesh.py"
python "$R/realcar_import_rgbd.py" "$RAW" "$CAP/cameras.json" experiments/realcar/tsdf
python "$R/controls_report.py"
```

Use a fresh workspace for a changed configuration, keep the result databases and logs with that experiment. Keep the scanner out of camera estimation, carving and texturing. The blind output is autonomous in SfM coordinates. A post-fit similarity from training camera centers places it in the metric evaluation frame. On interrupted runs, inspect the logged command and verify completed outputs before resuming.

## Brush and browser replay

Use the native release appropriate to the host and set BRUSH to the executable's absolute path. The measured version, source commit, Mac binary digest and timings are in [gaussian.json](baselines/gaussian.json). Its SH degree is zero. Brush optimizes on the GPU and exports PLY checkpoints. Converting an existing checkpoint and rendering it in a browser require no training job. The browser evaluator takes a local static URL serving the .splat in the fourth argument. Set CHROME_BIN and PLAYWRIGHT_PATH to the locally installed Chrome and playwright-core when required. [Brush 0.3.0](https://github.com/ArthurBrussee/brush/tree/v0.3.0)

```sh
python "$A/gaussian.py" prepare "$CAP/cameras.json" "$CAP/recon/48/hull.ply" "$EXP"
python "$A/gaussian.py" train "$EXP" "$BRUSH" --steps 3500 --prefix honda
python "$A/gaussian.py" export "$EXP/exports/honda_3500.ply" "$ASSETS/honda.splat"
python "$A/gaussian.py" evaluate "$EXP" 3500
# Start from the work directory in another shell, stop with Ctrl-C after replay.
# python -m http.server 4173 --bind 127.0.0.1 --directory public
node "$R/gaussian_validate.cjs" "$EXP" http://127.0.0.1:4173 /visuals/realcar/honda.splat
python "$A/gaussian.py" evaluate "$EXP" 3500 --web
python "$R/compare_appearance.py"
python "$A/gaussian_benchmark.py" "$CAP/cameras.json" "$CAP/recon" "$BRUSH" experiments/gaussian-study
```

## Measurements retained from the M4

All comparisons below use the original split. Fifteen interleaved photographs were withheld and the remaining 134 were available for training. Each reduced experiment used its recorded angular selection. The six subset runs used 750 Brush iterations each. The full checkpoint used 3,500 iterations at 512 × 384, a 16,000-point seed, a 75,000-splat cap and random seed 42. It trained for 159.37 s with a 1.00 GB peak process footprint and 301 MB peak RSS on an Apple M4 with 16 GB unified memory. The compact export contains 45,123 splats in 1,443,936 bytes. The historical Chrome orbit measured median 7.7 ms and p95 9.3 ms across 88 post-warmup frames at 1200 × 800. These timings exclude fetch and decode. [Command](baselines/brush-command.json) · [Split](baselines/brush-split.json) · [Subset scores](baselines/gaussian-subsets.json)

| Representation on the same real capture | Geometry | Foreground PSNR (dB) | Foreground SSIM |
| --- | --- | ---: | ---: |
| Imported scanner with published atlas | 60,495 triangles | 11.93 | .393 |
| Our 48-mask surface, supplied poses | 56,400 triangles | 13.48 | .438 |
| Our 48-mask surface, poses estimated from 134 photos | 47,524 triangles | 13.18 | .410 |
| Browser replay of our trained Brush checkpoint | 45,123 splats | 17.27 | .598 |

These scores compare rendered sRGB pixels with withheld photos composed on black. Foreground PSNR uses pixels with alpha above .95. Foreground SSIM uses 7×7 windows entirely within that region. Scanner texture may include evaluation images. The independent geometry raster test uses different resolution, compositing and mask boundaries; its numbers are recorded separately. The calibrated surface had silhouette IoU .951, median scan-to-surface distance 2.73 cm and 73.5% of sampled reference points within 5 cm. The RGB-D experiment produced 36,238 triangles and IoU .733. The stereo experiment produced 54,883 oriented points and a 118,277-triangle mesh with roof and glass holes. Per-view scores and sampled distances are preserved under baselines. [Common appearance protocol](baselines/appearance.json) · [Geometry](baselines/surface-48.json) · [RGB-D](baselines/rgbd.json)

| Training images | 6 | 12 | 24 | 48 | 96 | 134 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Largest blind global camera component | 0 | 0 | 9 | 17 | 61 | 134 |
| Splat foreground PSNR at 750 iterations (dB) | 13.50 | 15.40 | 16.11 | 16.44 | 16.52 | 16.47 |

Control A registered 11/11 cameras on Fountain-P11. The early synthetic sequences had ambiguous camera axes, relatively uniform materials and weak overlap. Corrected intrinsics alone still registered only 2/30; a textured, more continuous synthetic control registered 66/66. The real blind control registered 134/134 with 11,624 scene points, 0.606 px reprojection error and 8.22 cm camera-center RMS after similarity alignment. The three dealership series with 3–6 views registered zero cameras. The six-view series had only one geometrically verified pair with 37 correspondences in the repeated baseline. Apple Object Capture returned processError for the three-photo series. The retained dealership evidence is numerical. [Control records](baselines/controls.json)

The 48 calibrated views covered twelve azimuth sectors with a maximum gap of 12.8°, but elevations spanned only 9.4–12.6°. Roof, underbody, glass, cabin and hidden surfaces remain uncertain. The study does not establish a fleet-wide minimum. Capture overlapping rings at different heights, preserve intrinsics, and photograph each mechanical state separately. The field guide distinguishes tested counts from proposed pilot settings. [Capture guide](field-capture.md) · [Measured coverage](baselines/coverage.json)
