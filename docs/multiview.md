# Flint v37 multi-view reconstruction

Use corresponding pixels in two or more rectilinear images to recover a sparse set of points in metres. Four corners measured in several images can also become a textured mesh. The solver runs in Mojo. Python invokes the compiler and packages files. The browser editor and the generated review both work offline.

For dense stereo, camera control fitting, exposure leveling, lit GLB output and room streaming see [Surface capture and room delivery](RECONSTRUCTION_V37.md).

## Start with the working example

Run from a Flint checkout with the Mojo 1.2 environment installed.

```sh
python3 tools/flint_cli.py unrender multiview examples/rain_room/room.views \
  --out build/room-survey --max-check-px 1
```

To reproduce the image study, run the [Rain Room build](../examples/rain_room/README.md) first. The supplied reference frames are already included in the release archive under `plates`.

```sh
python3 tools/flint_cli.py unrender multiview examples/rain_room/objects.views \
  --images build/rain_room/plates --panels examples/rain_room/window.panels \
  --out build/study --max-check-px 2.25
```

Open the generated `Review.html`. Choose a point, move between images, then drag in **3D survey** to inspect the camera baseline and the contributing rays. Crosses identify measurements, circles identify predictions. A withheld check shows a white cross. The numbers are Euclidean pixel errors. The solution JSON contains named XYZ coordinates, camera poses, inlier decisions and separate RMS values for fitting and held-out images. A PLY holds the accepted points. The optional GLB contains the requested textured patches. The review embeds the selected source images, so treat it as a copy of the originals when sharing.

## Use your own photographs

1. Pick overlapping, stationary views. Correct lens distortion first. Preserve the calibrated image dimensions, orientation and crop. Use a known scale, such as surveyed camera positions or a set of measured anchors. A larger baseline usually improves depth accuracy.
2. Open [the editor](../tools/multiview.html) or select **New survey** in a generated review. Add the images. Give each file a unique ASCII stem, such as `door_west.jpg`. Use a lowercase JPG, JPEG, PNG or WebP extension. A fresh project supplies placeholder poses. Replace them with your estimates under **Camera calibration and survey text** and click **Apply text**.
3. For a measured pose, omit anchors. For an approximate pose, use **Pose anchor** and enter the measured X Y Z values in metres in the landmark field. Place the same physical anchor in every camera being calibrated. Supply at least four distinct, noncollinear anchors per such camera. Six or more spread across depths are preferable. The lens remains fixed.
4. Enter a short landmark ID, select **Fit point**, click **Place on image**, and mark the feature. Repeat with the same ID in other views. Use the wheel to zoom and drag to pan. Reserve at least one camera with **Check only** to measure generalization. Choose identifiable corners and intersections that remain stationary. Reflections and soft silhouettes are unreliable.
5. Save the survey and run the command below. Reopen its new review. Investigate outliers, calibration and visibility before changing thresholds. The browser records edits locally and the native command recalculates the fit.

```sh
python3 tools/flint_cli.py unrender multiview edited.views \
  --images plates --out study --inlier-px 3 --max-check-px 3
```

## File format

Rows are separated by newlines and fields by whitespace. Start comment lines with `#`. Declare each camera before referencing it. Use IDs consisting of letters, digits, underscores, dots or dashes.

```text
# camera ID width height vertical_FOV eye_x eye_y eye_z yaw pitch roll
camera left 1280 720 60 -1 1.5 4 0 0 0
camera right 1280 720 60 1 1.5 4 0 0 0
camera extra 1280 720 60 0 1.5 4 0 0 0
# Optional calibration rows are "anchor camera X Y Z pixelX pixelY".
mark centre left 795.885 360
mark centre right 484.115 360
check centre extra 640 360
```

The origin is arbitrary. Axes are right-handed, Y up. At zero rotation the camera looks along negative Z. Positive yaw faces toward positive X and positive pitch looks up. All angles are degrees. Use top-left image coordinates with Y increasing down, square pixels and a centred principal point. To convert a measured focal length in pixels to vertical FOV, use `2 * atan(imageHeight / (2 * focalPixels))` in degrees.

The solver refines approximate poses using Flint's robust PnP. It tries ray pairs, rejects intersections behind the cameras or with under one degree of useful parallax, and ranks candidates by inlier count then squared pixel error. It accepts a least-squares ray refit when that improves the reprojection objective. Each camera contributes at most one vote per track. Large track sets cost more because all pairs are scored. Use a compact set of well-spaced keyframes. Two views cannot independently identify a bad observation. With three, multiple equally plausible pairs may require manual review. Held-out pixels never vote. The command returns failure for rejected tracks or a failed or absent requested check. Inspect the saved diagnostics even on failure.

## Textured surfaces

Supply `--panels path/to/scene.panels` with `--images` and `--out`. Each line is a name, a camera ID or `*`, then four landmark IDs in perimeter order. For example,

```text
window * upper_left upper_right lower_right lower_left
```

Use four visible corners of an approximately planar, convex surface. The automatic choice maximizes the smallest projected corner area among views in which all four corners are inliers. An explicit camera is useful to avoid obstructions. The surface baker reprojects each texel into the chosen photograph and bilinearly samples it. Each patch has an 8 × 8 grid, an embedded texture up to 512 pixels on its long side and a double-sided unlit material. Image dimensions must match the camera. The exporter does not guess hidden surfaces, remove occluders or separate lighting from albedo. A photograph of a window therefore textures a plane rather than reconstructing the skyline.

For procedural scenes, call `read_survey`, `solve` and `point(name)` from [multiview_project.mojo](../src/flint/render/multiview_project.mojo). The [apartment layout](../examples/rain_room/rain_layout.mojo) demonstrates using those measured dimensions to place architecture. Use `flint unrender residuals` for aligned render comparisons and `audit_walk_clearance` for navigable geometry.
