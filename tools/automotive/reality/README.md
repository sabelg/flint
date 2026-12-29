# Automotive Reality • measured single-state reconstruction

This research adapter consumes an operator-reviewed closed exterior in metric ARKit coordinates. Obtain processing rights first. The manifest checks prevent accidental cross-state fusion and byte drift. They cannot prove that a photographer identified a vehicle correctly.

Use the existing Automotive Python environment and set `PYTHONPATH=tools/automotive` from the repository root. Supply an unused run name under an existing capture workspace. Preserve originals. Provide `metadata/manifest-v2.json` containing `id`, `license` and ordered `frames`. Each row contains a unique JPEG basename in `source`, upright 4:3 `size`, `group` of `exterior-closed`, `role` of `training` or `validation`, and `image`, `pose`, `depth`, `confidence` objects with relative `path` and `sha256`. Depth is a registered millimetre PNG, confidence is 0–2 at depth resolution. Pose JSON supplies row-major `cameraPoseARFrame` and `intrinsics`. Reserve zero-based indices 4, 14, 24 and so on before fusion, following the shared Gaussian preparer. Keep separate workspaces for other states.

A reviewed configuration file specifies a unique `run`, metric lower and upper XYZ `bounds`, `step` in metres, and optional `tiles` per atlas side (default 5, at least 25 training images). Size the grid to fit available memory. The optional ground exclusion accepts `selection` with `yaw` in radians, lateral `offset`, Y `clearance` and `contacts` rectangles expressed as longitudinal center, half-length and inner/outer absolute lateral limits. It can cut away true surfaces. Inspect all four contact areas.

```sh
export PYTHONPATH=tools/automotive
python -m unittest reality.test_reality
python -m reality.pipeline "$CAPTURE" "$CONFIG" --brush "$BRUSH"
```

Pre-create `derived/frames`, `derived/meshes`, `derived/textures`, `derived/gaussians` and `exports`. Omitting Brush stops after GLB. A 960 × 720 mask is derived for each image. Training-only confidence-weighted signed distances produce a surface and an occlusion-scored atlas. The texture sidecar maps triangles to training cameras. Brush 0.3 trains degree-one splats from measured seeds. Preserve both compact buffers in order. View-dependent radiance includes the capture environment. Glass and roof geometry are particularly uncertain.

Optional `python -m reality.refine ROOT FRAMES TRAINING_RENDERS NEW_FRAMES` uses same-name 960 × 720 calibrated training renders on black, tracks image features with a forward-backward check and estimates bounded six-axis pose corrections. It leaves validation poses unchanged. Call `pipeline.optimize` with the new frame run and a fresh output name. Experimental `reality.trim` prunes packed splats against training silhouettes, which can also lose details.

For validation, render at every reserved pose and intrinsic matrix on black. Run `python -m reality.score GAUSSIAN_RUN VALIDATION_ROOT` with one folder of same-name PNGs per variant. The score uses a binary reference alpha above 127, foreground RGB PSNR, grayscale SSIM averaged inside the mask and approximate silhouette overlap from predicted channel maxima above 10. These masks can include pavement and exclude mirrors. Scores do not establish condition, mechanical accuracy or independent generalization after model selection. No hidden parts or open configurations are synthesized.
