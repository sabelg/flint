# Flint Automotive offline tools

Run these native command-line tools on the processing machine. The web client loads finished GLB, optional 32-byte-per-record splats, camera and provenance metadata. The native engine and the web renderer build independently of these Python dependencies.

## Environment

Use Python 3.13 and a C compiler. The requirements pin the Python packages used on the M4. Install a native COLMAP 4.2.1 executable for automatic camera estimation. The CPU feature extractor, matcher and mapper settings are in estimate.py. The compiled pycolmap wheel alone does not install the CLI. CPU reconstruction and supplied masks work without training a GPU model. On macOS the automatic mask step uses swiftc and Apple Vision. On Linux supply externally prepared, registered foreground masks, or a calibrated manifest. Install an appropriate native Brush 0.3.0 separately for training. Browser splat display requires WebGL 2 even when Flint renders its mesh using WebGPU.

```sh
FLINT=$(git rev-parse --show-toplevel)
python3.13 -m venv "$FLINT/.flint/capture-env"
. "$FLINT/.flint/capture-env/bin/activate"
python -m pip install -r "$FLINT/tools/automotive/requirements.txt"
python "$FLINT/tools/automotive/test_capture.py"
```

## Prepare, reconstruct and export

```sh
python "$FLINT/tools/automotive/process.py" "$CAPTURE" \
  --work "$WORK" --id example --views 48 --credit "$SOURCE_CREDIT" \
  --license "$ASSET_LICENSE" --export-root "$DOCROOT"
```

Set the input and output paths and the actual credit and license of the capture. CAPTURE can be an ordered RGB directory, native ARKit frame_*.jpg and frame_*.json pairs, or a cameras.json file. A prepared file is a list of records with relative image and mask paths, a 3×3 K matrix for that image and a 4×4 OpenCV camera-to-world matrix. White is foreground and black is background. Masks and images must have matching geometry. ARKit poses are converted once. For estimated poses the training cameras determine a relative frame and scale. Supply a reference GLB with --reference only when its scale and frame match the input. Ordered blind runs rectify and rename images before segmentation. For portable masking of those runs use the rectified frame_XXXXX.png names and dimensions, or import a prepared manifest.

The output directory includes input hashes, camera data for raw inputs, coverage, masks, the training and holdout split, surface metrics, hull.ply, photo.glb and collection.json. A file lock serializes repeated work on the same input. Generated data belongs outside Git. An exported collection uses /visuals/runs/<slug>/collection.json under the selected document root. The returned slug can be passed to a compatible lab client in its capture query parameter. Keep provenance and the source license with exported artifacts.

surface.py can run several angular subset sizes. Gaussian preparation, Brush training, checkpoint conversion and held-out comparison are separate operations. export_geometry.py creates a shading proxy or applies an explicit alignment matrix. Object Capture's Swift entry point is an optional macOS RealityKit experiment. See the [control data, commands and measurements](../../docs/research/automotive/README.md).

## Web integration

Use the existing public viewer camera and pick methods. Load flint_automotive.js for rig creation, clips, pivots, component selection and interior stations. Load flint_capture_view.js for measured exteriors. Load flint_splats.js only when selecting a splat variant. FlintCaptureView.load(viewer, canvas, options) returns a model, an optional overlay, pickAt(u,v) in normalized coordinates, and dispose(). Supply the GLB and splat URLs in the same world frame, and matching handedness and field of view in splatOptions. Dispose the previous view before switching representations on one canvas. A splat-only representation has no geometric pick surface. The hybrid uses mesh intersection beneath a separately composited appearance layer. The current real capture has no validated joints. The [concept rig](../../docs/research/automotive/concept-rig.json) records the separate articulated control.
