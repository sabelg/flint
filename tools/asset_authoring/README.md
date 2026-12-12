# Offline asset authoring

Flint can compare two bindings for a character, generate a prop from a selected object in a photograph, and review a mesh or a Gaussian cloud from fixed cameras. Each command writes to a new stage directory. A failed provider run leaves the previous asset available. Python environments, checkpoints and external authoring tools stay outside the engine build.

## Rig a character

Run UniRig from the environment in which you installed it, or supply that environment’s interpreter with `--python`. The proposal step saves the rigged GLB and lists its joint names. Predicted joints can have numbered names, so inspect the hierarchy before identifying a shoulder, knee and hip.

```sh
flint charpipe auto-rig character.glb --unirig /path/to/UniRig \
  --propose-only --out work/proposal
flint charpipe auto-rig work/proposal/proposal.glb \
  --joints Shoulder.L Knee.L Hip.L --out work/bends
```

An existing Flint UniRig executable accepts `--unirig-bin /path/to/unirig --weights /path/to/onnx` and optional `--cpu`. An already skinned GLB can go directly to the comparison step. The input must have explicit inverse bind matrices and a skin for each mesh primitive. The bend clip rotates the shoulder around its local Z axis and the knee and hip around their local X axes. Check those axes on rigs from other exporters.

Open `proposal.glb` and `geodesic.glb` to play the same eight keys on each binding. Flint reloads each GLB, evaluates the skin, and renders the actual deformed triangles for `poses.png`. The contact sheet fits each pose to its cell for inspection. The report also measures mean absolute edge strain and counts posed triangle edges longer than twice their own rest length. Shared edges contribute one sample per incident triangle. [UniRig upstream](https://github.com/VAST-AI-Research/UniRig)

## Reconstruct and replace one prop

Provide an RGB photograph and an aligned selection mask. White selects foreground and black selects background. A transparent mask PNG can encode the selection in alpha. Both providers receive the same saved RGBA input.

```sh
flint picture-world generate --provider sam3d --repo /path/to/sam-3d-objects \
  --python /path/to/sam-env/bin/python --weights ~/flint-models/sam-3d-objects/checkpoints/pipeline.yaml \
  --photo desk.png --mask mug-mask.png --out work/mug-sam
flint picture-world generate --provider sf3d --repo /path/to/stable-fast-3d \
  --python /path/to/sf3d-env/bin/python --weights /path/to/sf3d-model \
  --photo desk.png --mask mug-mask.png --out work/mug-sf3d
```

For SAM 3D Objects, request access and download Meta's complete checkpoint directory after signing in to Hugging Face. This fetches the YAML configurations, structure and latent generators, encoders and decoders together. Meta documents a Linux x86-64 environment and an NVIDIA GPU with at least 32 GB. This machine is ARM64, so a provider installed on a supported workstation can also produce the GLB for Flint. [Official checkpoint files](https://huggingface.co/facebook/sam-3d-objects/tree/main/checkpoints) · [SAM installation](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md) · [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d)

```sh
hf auth login
hf download facebook/sam-3d-objects --include 'checkpoints/*' \
  --local-dir ~/flint-models/sam-3d-objects
```

In the picture-world project manifest, set the selected asset's `sourceMesh` to the approved GLB path relative to the manifest. Keep its existing `mesh` destination and placement. Then run `flint picture-world build --project project.json --asset mug`. Repeating the build verifies the existing output by content hash.

## Compare held-out cameras

Register the candidates in the reference coordinate system first. Supply undistorted, centered, square-pixel references from upright Y-up cameras, with dimensions up to 4096 pixels per side and vertical FOV between 15 and 120 degrees. Image paths are relative to the view manifest. For object-only references, prepare a consistent background and lighting. The score includes all pixels.

```json
{"views":[
  {"image":"front.png","eye":[0,0.5,3],"target":[0,0.5,0],"fov_y":50},
  {"image":"side.png","eye":[3,0.8,1],"target":[0,0.5,0],"fov_y":50}
]}
```

```sh
flint picture-world review --views held-out.json --asset work/mug-sam/asset.glb \
  --asset work/mug-sf3d/asset.glb --source-photo desk.png --out work/mug-review
```

Each candidate receives the same Flint cameras, per-view PNG captures, LDR-FLIP means, heatmaps and a worst-view score. The command checks recorded generation inputs when their stage reports are present. Use photographs excluded from inference for a reconstruction-quality measurement. Re-rendering a fixture from the same camera checks rendering reproducibility.

## Evaluate a low-poly candidate

MeshAnything V2 handles small props up to 1,600 faces. The command samples 8,192 oriented points from a single static prop and records their center and scale to map the generated vertices back to the source coordinates. A precomputed triangular OBJ or OFF in source-local coordinates can be supplied with `--candidate`. The geometry check measures the bidirectional envelope in source-local units. The camera check also detects changes in appearance. For topology-only review use clay reference images with matching shading. An out-of-tolerance or unresolved surface, or a view over the error budget, exits with status 1 and saves the candidate and report. [MeshAnything V2](https://github.com/buaacyw/MeshAnythingV2)

```sh
flint picture-world low-poly --source handle.glb --repo /path/to/MeshAnythingV2 \
  --python /path/to/mesh-env/bin/python --views handle-views.json \
  --tolerance 0.002 --max-flip 0.025 --out work/handle-low
```

## Review a Gaussian capture

Provide an undistorted COLMAP training dataset with `images/` and `sparse/0/`. Keep the held-out photographs outside its training images. Measure their camera poses in the same world coordinates as the trained cloud. The stage saves the trained PLY, Flint captures, heatmaps and scores. An existing INRIA PLY, SPLAT or SPZ can also be reviewed directly. [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)

```sh
flint picture-world splat --repo /path/to/gaussian-splatting --dataset /data/train \
  --python /path/to/gs-env/bin/python --views held-out.json --out work/trained
flint picture-world splat --cloud capture.ply --views held-out.json --out work/cloud-review
```

## Apply an external texture or run a ComfyUI stage

Save the edited image from Dream Textures. Apply a baked atlas with `--projection uv`, or project an orthographic image along local axes with `xy`, `xz` or `zy`. Planar projection covers the selected primitive's local bounds. Use the baked atlas for occlusion-sensitive or curved surfaces. The selected node gets its own material and mesh when the original is shared. [Dream Textures](https://github.com/carson-katri/dream-textures)

```sh
flint picture-world texture --source room.glb --node 4 --primitive 0 \
  --image edited-panel.png --projection xy --out work/panel
```

Export the ComfyUI workflow in API format and select a 3D Pack Save 3D Mesh node. The stage includes only that output and its dependencies and gives the GLB a new filename. Previously approved inputs can be loaded by the graph's Load 3D Mesh nodes. For a running local ComfyUI, add `--port 8188 --output-dir /path/to/ComfyUI/output` to submit the branch, wait for completion and import the GLB. [ComfyUI-3D-Pack](https://github.com/MrForExample/ComfyUI-3D-Pack)

```sh
flint picture-world comfy-stage --workflow prop-api.json --output-node 42 --out work/prop-stage
```

## Author and review a material

`picture-world material` writes a separate GLB for a single static, mesh-local prop. It accepts embedded textures, one primitive, and one mesh node with its transforms baked. It verifies positions and triangle indices after export. It runs locally with Flint’s Mojo compiler and Pillow. There are no model weights to install.

Start by explicitly setting material factors. A roughness of 1 is matte. For a spatially varying finish, pass a UV texture with roughness in green and metallic in blue using `--mr-atlas`. The factors multiply those channels.

```sh
flint picture-world material --source examples/sketches/sam3d_kidsroom/assets/plush.glb \
  --metallic 0 --roughness .96 --review --out build/plush-matte
```

To restore visible details, supply an orthographic reference. Paths in the JSON are relative to that file. The following camera looks from +Z with +X to image right and +Y up. Angles are in degrees, azimuth increases toward +X, and the square image spans `width_m` in the mesh’s metre coordinates.

```json
{"albedo":"reference.png","center":[0,0.16,0],"width_m":0.36,"azimuth_deg":0,"elevation_deg":0}
```

Use a square RGBA observation with foreground alpha or provide a separate `mask`. The RGB values should represent base color before the material’s base-color factor. An ordinary photograph can carry its original lighting into the texture. Use `--transfer detail` with a lit photo or approximate alignment to add local luminance detail (at most 16 byte levels per channel) while preserving the existing atlas colors. The default `albedo` mode directly restores color for well-aligned base-color maps. Optional `metal_rough` supplies an aligned RGB observation with roughness in green and metallic in blue. Optional `depth_mm` is an aligned 16-bit PNG of camera-axis distance in millimetres, with zero for unknown pixels. Supply `camera_distance_m` from camera to the reference centre and optionally `depth_tolerance_m` (default 0.01). Use a single non-overlapping, square float UV0 atlas. Tiled and transformed UVs need baking first.

```sh
scene=examples/sketches/sam3d_kidsroom
flint picture-world material --source "$scene/assets/plant.glb" \
  --transfer detail --reference "$scene/materials/plant/reference.json" --mr-atlas "$scene/materials/plant/mr.png" \
  --metallic 0 --roughness 1 --review --out build/plant-material
```

The alignment preview overlays the observation in red and the projected mesh in cyan. White is overlap. A silhouette IoU below `--min-iou` (default 0.8), or zero accepted texels, returns status 1 with a report and overlay. On acceptance the tool transfers foreground samples onto visible, front-facing texels and pads one pixel into adjacent empty UV space. Existing textures supply hidden surfaces. The observed-texels mask shows exactly where samples landed. `--review` renders front, side and back for both the source and result under two light directions. Review the face, outlines and material boundaries even when the silhouette passes.

### Experimental fit from calibrated photographs

`fit_capture.py` estimates one diffuse color and one roughness per labeled opaque dielectric region. It takes square, registered sRGB images from a fixed orthographic camera. It requires camera-space surface normals, region labels, calibrated neutral light directions, incident intensities, ambient levels and common exposure. Use a Python environment with NumPy and Pillow.

```sh
python tools/asset_authoring/fit_capture.py capture.json work/capture-fit
flint picture-world material --source object.glb \
  --reference work/capture-fit/reference.json --metallic 0 --roughness 1 \
  --review --out work/capture-review
```

The capture manifest points to a float camera-space normals array (`H × W × 3`, +Z toward camera), an 8-bit grayscale label PNG (0 for background), and a Flint orthographic camera JSON. For each frame supply `image`, `direction` (toward the light in the normals' coordinate system), `ambient` (linear diffuse multiplier), and `irradiance` (linear incident directional light). The fit assumes a GGX dielectric with normal-incidence reflectance 0.04 and excludes saturated and grazing samples. In `fit.json`, the near-optimal range spans sampled roughness values whose mean fit error is within one sRGB byte of the minimum. A broad range signals that the observations give little evidence for a precise finish. See the [research and evaluation notes](../../docs/MATERIAL_ESTIMATION.md).

### Complete hidden materials

Use Python 3.11 or newer with Pillow, NumPy and SciPy for these offline authoring commands. The grid fill and the comparison with Flint’s vertex diffusion run in Mojo. A local environment can be prepared with the following commands.

```sh
python3 -m venv build/atlas-env
. build/atlas-env/bin/activate
python -m pip install pillow numpy scipy
```

`complete-material` takes an opaque, static, UV-mapped prop in mesh-local coordinates. Supply a calibrated camera JSON in the format above with both `albedo` and `metal_rough`, or supply already registered UV images in the following format. The UV images and region labels must match `--size`. Albedo is sRGB. Green and blue are the effective linear roughness and metallic channels.

```json
{"albedo":"front-color.png","metal_rough":"front-mr.png","mask":"front-observed.png"}
```

```sh
flint picture-world complete-material --source prop.glb --size 512 \
  --observation front.json --observation side.json --regions materials.png \
  --out build/completed-prop
```

Each additional observation adds previously unseen texels. The first observation takes precedence on overlaps. `--regions` accepts 8-bit material IDs (1–255 on the surface). Alternatively, repeat `--height-split` with increasing fractions of the object's local Y extent. The default uses one material region. Labels should come from geometry, artist annotations or the visible observations. The fill averages observed samples on a 32³ local grid per region and interpolates from the nearest occupied cells. Local color influence halves at 7.5% of the normalized object extent, fading toward the same region’s observed median. The output contains the original geometry and UVs. In `region/coverage.png`, 255 marks observations, 128 marks inference, and 0 marks unseeded material or empty UV space. An unseeded surface uses neutral gray and a dielectric finish.

### Evaluate a withheld surface or compare a SUPRA-Tex run

```sh
flint picture-world hidden-back --source prop.glb --size 512 \
  --lod prop-lod1.glb --regions materials.png --review --provider-input --out build/front-test
```

This test samples the existing material with a 1024-pixel perspective camera at +Z. Only first-hit texels enter either completion method. The original texture supplies a synthetic reference for the missing surface. The report gives mean absolute RGB error on observed and withheld texels, withheld roughness and metallic error, and the error in color differences across UV seam pairs. All use 8-bit channel units and equal weight per sampled texel or pair. `--review` adds six fixed-camera renders per method and full-frame mean absolute RGB errors. `--lod` checks corresponding surface positions at shared UVs, applies each completed atlas to that LOD, and repeats the review. `--extra-view 90` evaluates a front-plus-side condition separately. Its smaller withheld mask changes the population being scored.

The optional provider package contains normalized geometry, the matched camera, a masked color image, albedo and packed metallic/roughness/alpha. Run the external existing-mesh entry point in its own environment, then import the resulting GLB for comparison. Choose the same source, size, labels and LOD as the front test.

```sh
python /path/to/SUPRA-Tex/texturing.py --pipeline /path/to/supra-release \
  --trellis-root /path/to/trellis-vaes --local-files-only \
  --input-dir build/front-test/provider-input --output build/supra-prop.glb \
  --seed 42 --attention sdpa --texture-size 1024
flint picture-world hidden-back --source prop.glb --size 512 \
  --lod prop-lod1.glb --regions materials.png --supra-glb build/supra-prop.glb \
  --review --out build/provider-comparison
```

Flint maps the provider export back to the input coordinate frame, samples its surface onto the source UVs and restores observed material bytes. It records distances and coverage for the transfer. The LOD shares the resulting atlas. A close pair of opposing surfaces can still be ambiguous during spatial transfer. [SUPRA-Tex existing-mesh workflow](https://github.com/Supra-3D/SUPRA-Tex/blob/main/docs/texturing.md)

### Correct the color of a selected fabric or finish

Paint a grayscale PNG on the source UV layout at the chosen atlas size. White takes Flint’s region fill, black keeps SUPRA’s color, and intermediate values feather the transition. Use the separate indexed `--regions` map to tell the native fill which observed samples belong to the same fabric. The color mask controls where to apply that estimate. It can cross the visible front safely. Flint locks observed texels and mixes RGB only where both methods inferred material. Alpha, roughness, metallic and coverage come from the rebaked provider asset.

```sh
flint picture-world complete-material --source prop.glb --observation front.json \
  --regions materials.png --supra-glb supra-prop.glb --color-mask fabric.png \
  --out build/prop-fabric
```

Use a donor generated from this mesh and its registered observations in the canonical provider frame. The command writes the native, provider and combined GLBs in `region/`, `supra/` and `combined/`. The report counts selected, eligible and modified hidden texels. To evaluate a textured asset, use the same options with `hidden-back --review --lod prop-lod1.glb` and omit `--observation`. That benchmark renders a synthetic front view and scores all methods against the existing texture.

### Native surface color completion

Pass `--native-fill surface` to `picture-world complete-material` to write `surface/asset.glb`. With `hidden-back` the same option adds a surface candidate beside vertex diffusion and region fill. It runs on the CPU in Mojo and needs no model downloads. For example, to compare the candidates on a textured prop:

```sh
flint picture-world hidden-back --source prop.glb --native-fill surface \
  --regions materials.png --review --out build/native-surface-review
```

The surface estimator fits visible RGB against mesh-local position, surface normal and exposure to 24 directions. It fits height bands within each material, with a whole-region estimate for sparsely sampled or unfamiliar surfaces. To recover small-scale variation it projects observed texture patches along three axes and blends them by the surface normal. Paint distinct region IDs when the object has different finishes. Material channels use the existing region fill. Pixels observed by a camera are locked, and a region without observations retains its unresolved coverage status. Use the default `--native-fill region` to reproduce the original fill.

### Evaluate with real held-out photographs

The Middlebury review requires scikit-image in the authoring environment. Download and extract the DinoSparseRing and TempleSparseRing archives from the [Middlebury dataset page](https://vision.middlebury.edu/mview/data/). Each run builds approximate geometry using eight silhouettes and assigns color using the first photo. The other eight photos supply independent target pixels. Start without a donor for a native comparison:

```sh
PYTHONPATH=tools python -m asset_authoring.middlebury_review \
  data/dinoSparseRing build/dino-review
```

The output includes `provider-input/`, `evaluation.json`, and a scored view in `held-out.jpg`. Run SUPRA-Tex on that provider input using the existing-mesh command above, then repeat the review with `--supra /path/to/dino.glb`. Use the matching archive and a distinct output directory for the temple. The camera masks, scored pixel counts, silhouette IoUs and transfer coverage are in the report. RGB measures photographed appearance under the capture lighting. Three-pixel differences measure local contrast; the energy ratio compares contrast magnitude and the gradient error also considers its direction. A uniform roughness and zero metallic are supplied to the provider because the photographs carry no measured material channels.

### Select color limits and detail from visible material

Use `--native-fill adaptive` on either material command. Flint withholds alternating blocks in mesh space from the visible samples, fits the remaining blocks, and swaps the halves. For each material it scores six candidates using color error and signed differences between nearby samples. The candidates combine smooth color, a 128-wide projection, or a 256-wide projection with optional 5th–95th percentile RGB limits. Flint uses the winning settings to refit all visible samples. The report records the projection width and color-limit choice for each region. Width zero selects the smooth fit. Regions with fewer than 32 scored samples in either half use the original surface settings.

```sh
flint picture-world hidden-back --source prop.glb --native-fill adaptive \
  --component-regions --review --out build/prop-component-review

flint picture-world complete-material --source prop.glb --observation front.json \
  --native-fill adaptive --regions materials.png --out build/prop-adaptive
```

`--component-regions` assigns an ID to each connected mesh piece after welding UV seams at normalized positions rounded to five decimal places. This works well for separately modeled finishes such as a bottle cap. Use an indexed atlas with `--regions` to share observations between separate pieces made of the same material. Inspect `coverage.png` for pieces with no observed samples. Black marks unresolved texels, gray marks inferred texels and white marks observed texels.

For a fresh photo split, pass the full Middlebury Ring capture and its corresponding SparseRing archive. The review selects 16 camera positions more than two degrees from all SparseRing azimuths, then uses eight alternating cameras for the hull and the other eight for scoring. The JSON records RGB error, signed gradient error, contrast ratio and signed alignment at one, three and seven pixels. Positive alignment means predicted differences tend to have the same direction as photographed differences.

```sh
PYTHONPATH=tools python -m asset_authoring.middlebury_review \
  data/dinoRing build/dino-fresh --exclude-sparse data/dinoSparseRing
```

### Select a material fill, inspect matches and plan another photograph

```sh
flint picture-world hidden-back --source prop.glb --native-fill selective \
  --match-components --suggest-view --material-lights --out build/prop-trial

flint picture-world complete-material --source prop.glb --observation front.json \
  --native-fill selective --match-components --suggest-view --out build/prop-material
```

The Mojo selector withholds each half of a material along its widest observed coordinate. It chooses the candidate with the lowest combined visible-side RGB error and refits using all observations. Candidates include region propagation, the surface and smooth fits, periodic detail, and the previous adaptive estimator. A region needs 32 scored samples on each side to support a choice. Smaller regions use propagation. A separate selection fits roughness and metallic together using the errors in their two channels. Observed samples take precedence throughout.

The repeat estimator compares phase across alternating cycles on the object axes and six diagonal coordinates. Two independent axial repeats can describe a weave. The report records the selected coordinates and periods in 8-bit normalized object coordinates. The authoring adapter first restores nearby observed colors on surfaces with aligned normals. It also tests reflection across a fitted plane near the camera’s front/back axis. Overlap between observed opposite sides supplies a color-agreement check before reflected colors are applied. `local_texels` and `transferred` distinguish these sources in the report.

`--match-components` aligns repeated or mirrored welded shapes along their principal axes, checks shape distances in both directions, and compares observed color and material values when enough samples exist. The report marks shape-only assignments and ambiguous donors. Inspect `components.png` for the original IDs and `regions.png` for the resulting groups. To edit individual decisions, pass `--component-overrides groups.json` with entries such as `{"7": 4, "12": 12}`. This assigns piece 7 to group 4 and keeps piece 12 independent. For fully painted region IDs, use `--regions`.

`--suggest-view` writes `confidence.png`. White identifies observed material. Inferred texels darken with increasing distance to the nearest observation in their material group. Black also marks unseeded regions and off-surface pixels. This map measures geometric support. The camera planner sums uncertainty over newly visible, unique texels at twelve azimuths around Y, with zero at +Z. The benchmark simulates the selected observation and reports before/after RGB error on both the originally hidden texels and those still hidden. A null score means the evaluation mask is empty.

`--material-lights` on `hidden-back` evaluates two neutral direct lights using the reference albedo and common mesh normals. Each light reports roughness-only, metallic-only and combined error over illuminated, camera-facing hidden texels. These are controlled GGX response measurements. For full scene renders, also pass `--review`.

### Validate fills across views and target a learned donor

```sh
flint picture-world complete-material --source prop.glb --observation front.json \
  --native-fill multiview --match-components --suggest-view --out build/prop-validated

flint picture-world hidden-back --source prop.glb --native-fill multiview \
  --compare-views --out build/prop-camera-trials

flint picture-world hidden-back --source prop.glb --native-fill multiview \
  --match-components --supra-glb supra-prop.glb --targeted-donor --out build/prop-donor-trial
```

A single registered observation is sufficient. `multiview` splits its visible samples by visibility from four simulated camera azimuths. In each usable direction Flint fits on one patch and scores the known colors it withheld. It compares adaptive, region, surface, selective and vertex diffusion. Diffusion uses seeds from one material at a time and uses region propagation where the vertex kernel lacks coverage. Nearby and validated reflected transfers apply to every candidate. Each material starts with adaptive. Switching requires support from at least two views, a majority of wins, and an average improvement above both 0.75 RGB levels and 5%. Uniform finishes can choose region propagation. Roughness and metallic use the selective material-channel fit.

`expected-error.png` encodes estimated absolute RGB error rounded to 0–255. Flint starts with distance to known material and disagreement between candidate colors. It adjusts that estimate using errors measured on held-out visible patches with the same support type, distance range and disagreement range. A validation fold is excluded when choosing which candidate to score on it for calibration. `confidence.png` maps lower estimated errors to brighter pixels and marks unresolved regions black. `provenance.png` uses 0 for off-surface, 1 for unresolved, 2 for inferred, 3 for reflected, 4 for local transfers and 5 for observed. Evaluation reports include actual hidden RGB errors by estimated-error band and support type. Error magnitudes can be biased when the back has a different finish.

`--compare-views` simulates all twelve camera azimuths in the hidden-back benchmark. Each trial starts from the same observations, adds only the samples visible from that angle, and refits the native estimator. The report gives the predicted recommendation, measured best angle, rank and excess RGB error. Trial errors use the original hidden set, the newly revealed set, and the still-hidden set. The final recommended angle is chosen before reading the target colors. Capture trials measure the native fit even when an external donor is supplied for the original observation.

`--targeted-donor` uses a SUPRA export registered to this mesh and its original observations. The command writes `targeted/asset.glb` and `donor-weight.png`. It protects observed color, local transfers and validated reflections. On inferred surfaces donor RGB weight rises linearly from zero at estimated error 18 to full strength at 42. Where accepted donor geometry supplies a previously unresolved texel it also supplies roughness and metallic. The benchmark compares native, donor and combined maps on the same hidden texels, including strong-edge placement and two reserved material-response lights.

### Choose color and finish independently

Use the registered material observation from a front view. The native selector runs on the CPU. An optional executable can generate a texture donor for this mesh. Flint invokes it once per usable fold and once with all observed texels. Each invocation receives an input directory and an output GLB path. The input contains geometry, conditioning RGBA, albedo and MRA in the same format as the existing-mesh SUPRA command above. Supply a registered lit color atlas with `--condition-atlas` when the conditioning photo differs from the estimated albedo. Donor mode currently supports one canonical front view. Native mode accepts multiple registered observations.

```sh
flint picture-world complete-material --source prop.glb --observation front.json \
  --size 256 --native-fill multiview --match-components --channel-select \
  --donor-runner /absolute/path/to/run-donor --condition-atlas front-photo.png \
  --out build/prop-channel-review
```

The runner can wrap the upstream CLI. Set the four environment variables to your local installation and weights, and make the wrapper executable.

```sh
#!/bin/sh
set -eu
exec "$SUPRA_PYTHON" "$SUPRA_ROOT/texturing.py" --pipeline "$SUPRA_MODEL" \
  --trellis-root "$TRELLIS_MODEL" --local-files-only --attention sdpa \
  --texture-size 1024 --decimation-target 50000 --seed 42 --input-dir "$1" --output "$2"
```

Flint withholds whole welded pieces where possible and splits a single dominant piece spatially. It removes withheld samples from all three images supplied to the donor. Native candidates include surface patches, vertex diffusion and the multiview estimate. A finish candidate must improve the mean error across roughness and metallic. Flint retains the incumbent when a fold regresses by more than one intensity level. A material with visible seeds needs validation with retained seeds. A completely unseen material can use proxy evidence from at least two other fully withheld materials. Observations and accepted local and reflected transfers are protected.

The selected GLB is `channel-select/asset.glb`. With a donor, `validated-donor/asset.glb` provides the registered donor comparison. When native completion leaves a channel unresolved and the donor covers it, Flint also writes `donor-review/asset.glb` with per-channel proposal masks. This preview changes only those unresolved channels. The original selected GLB and its acceptance masks retain the validation decision. The color and finish coverage masks indicate where values were supplied. For acceptance masks, fit a profile on textured controls using `hidden-back --native-fill multiview --channel-select` with identical donor mode. Create a JSON array of records with `object`, `family`, `split` (calibration or evaluation) and `report` (path relative to the manifest). Separate geometry and families across splits. For example:

```sh
flint picture-world calibrate-material --manifest manifest.json \
  --color-budget 35 --finish-budget 25 --out build/material-profile
```

Pass `--calibration build/material-profile/profile.json` on the next completion. White pixels in `color-accepted.png` and `finish-accepted.png` include observations and eligible estimates within that channel's empirical threshold. At least three calibration objects must contribute to a threshold. Budgets use absolute error in 8-bit channel levels. The report records each evaluation object's retained fraction, measured error, and threshold sweep.

### Compare materials under measured light

The optional Stanford-ORB evaluator requires NumPy, SciPy, Pillow and OpenEXR. Use the authors' `blender_LDR` photographs, masks and camera metadata alongside the `ground_truth` scans and camera-oriented environment maps. Supply RGB-derived `albedo.png` and `metal-rough.png` on the posed photo canvas. The finish map uses glTF channels G for roughness and B for metallic. [Stanford-ORB data layout](https://github.com/StanfordORB/Stanford-ORB#dataset-structure)

```sh
export PYTHONPATH=tools
python -m asset_authoring.orb_review prepare data/orb build/cup-input \
  --scene cup_scene007 --frame 0062 --maps build/cup-maps --size 256
flint picture-world complete-material --source build/cup-input/mesh.glb \
  --observation build/cup-input/observation.json --native-fill multiview \
  --size 256 --channel-select --out build/cup-native
python -m asset_authoring.orb_review next data/orb build/cup-next \
  --prepared build/cup-input --risk build/cup-native/expected-error.png
python -m asset_authoring.orb_review score data/orb build/cup-review \
  --prepared build/cup-input --asset build/cup-native/channel-select/asset.glb
```

Use repeated `--asset` arguments to compare candidates on exactly the same geometry and UVs. For the next photo, run `prepare` with its frame, its inferred maps and `--registered build/cup-input`, then pass both observation manifests to native completion. The scorer fits exposure once on the source photograph for each candidate. It records silhouette IoU, foreground RGB error and error on previously unseen surfaces for every available view. The report separately identifies cameras under the other lighting environments. It also reports foreground error for an opaque render that samples the exported texture padding at chart edges.

For independently estimated materials on an additional photograph, `prepare --registered build/cup-input --match-registered` optionally aligns estimates to the first view. It compares the two estimated maps at the same surface texels, splits their overlap along its widest spatial axis, and fits an additive offset per channel. Each half must reduce error on the other half by more than one intensity level. An overlap smaller than 64 texels leaves the new estimate unchanged. The output receipt lists the shared sample count, offsets and fold improvements. Compare this option with the unadjusted two-photo run under reserved lighting before adopting it for a material family.

### Compare independent material completions

These offline tools write a candidate GLB on the original UV atlas. Both commands take a new output directory. Use the Python environment configured for hidden material authoring.

```bash
PYTHONPATH=tools python -m asset_authoring.registered_views \
  run/channel-select/asset.glb generated-views.glb run/observed.png rebaked-views
PYTHONPATH=tools python -m asset_authoring.material_palette \
  run registered-field.npz palette-candidate
```

The view rebake accepts a static, opaque mesh with the same ordered triangle positions as the anchor. Vertices can split at seams. The generator can use rectangular atlases, with its material factors baked into its maps. White pixels in the binary observation mask retain their original color and finish.

The palette command reads the completion run's region labels, provenance and selected candidate. Supply two arrays in the NPZ. `positions` contains the normalized XYZ coordinates of `Atlas.xyz[Atlas.surface]` in row-major texel order. `features` contains five uint8 values per position, ordered as RGB, metallic, roughness. Sample the generator's predictions before replacing the front with measurements. For inferred and unresolved texels, the command takes the median measured PBR of up to 16 neighbors in that five-dimensional feature space. A region with fewer than 16 direct observations uses the object's measured palette. Direct, reflected and locally supported texels retain the existing maps. Coverage 128 labels a proposal. [Benchmarks and failure cases](../../docs/TEXTURE_COMPLETION_RESEARCH.md)

### Validate a measured-material generator

Use a completed `hidden-back` or registered `complete-material` run that has the multiview GLB, provenance and material regions. Prepare the source-only validation inputs in the authoring environment. For a photographed object, pass `--photo registered-photo-atlas.png` to use the registered source RGB as image conditioning. Without it, the front image is synthesized from measured albedo.

```bash
flint picture-world material-challenge prepare run prepared
```

Run the GPU worker in the upstream TRELLIS.2 environment with the 512 image-to-texture flow, texture encoder and decoder, shape encoder and DINOv3 installed locally. The four options below take filesystem paths. The config is the upstream texturing pipeline JSON. The model and VAE directories each contain a `ckpts/` subdirectory. Use an upstream-supported attention backend appropriate for the GPU. One invocation can process multiple prepared objects.

```bash
python tools/asset_authoring/trellis_condition.py \
  --config "$TEXTURING_CONFIG" --model "$TRELLIS_MODEL_DIR" \
  --vae "$VAE_MODEL_DIR" --dino "$DINO_MODEL_DIR" prepared
flint picture-world material-challenge select run prepared comparison
```

The worker runs the frozen model with and without material guidance at seed 42. It encodes only measured PBR samples. Each Euler step corrects the predicted endpoint according to the fraction of visible samples in the corresponding 3D latent cell. The full input and both whole-component validation folds each get a fresh image encoding and a separate generated field. When these blocks remove an entire observed region, preparation adds two more folds, each withholding a contiguous half of every region. Each masked image preserves the known silhouette. All opaque material channels in this command share one measurement mask.

The selector fits the native estimator and palette anew on each fold. Fixed region maps must be authored independently of holdout colors. Matched geometry components are reassociated using each fold's observations. The selector scores color and paired roughness/metallic independently. For a partially visible region it uses within-region validation when available. For a wholly unseen region it pools validation examples that also lacked measurements from the same region. Sparse pools fall back to the two global blocks of the selected validation pair. Each candidate must improve estimated mean risk and keep its worst fold within one level of the native maximum. A winner on both whole-component blocks retains its channel when the deployed field corroborates those losses and the alternative performs materially worse on the harder task. Pooled decisions use object-wide evidence when checking that incumbent. Risk includes a floor from half its mean change on the hidden surface as observations are withdrawn. Direct generators also have a floor from their error on the measured front before exact values are restored. Existing three-input preparations still run. Repeating preparation and generation enables the additional folds. A cloth candidate transfers swatches within rough, low-metal regions and uses spatially supported direct or mirrored measurements for sharp markings. `selected/asset.glb` is the automatic result. `selection.json` records the validation folds, pooling choice, fold errors, risk floors, and selected candidates per region. The individual exports support ablations.

## Register a second photo with Depth Anything 3

The optional DA3-BASE worker estimates two cameras and depth maps from square RGB photographs. The ORB authoring command can use those predictions to bake a masked second view on a scan already registered in the first camera. The paired input hashes bind camera order to the exact files. For experimental silhouette fitting and an independent per-pixel registration audit, see the [cup benchmark and commands](../../docs/DA3_CUP_REGISTRATION.md).

## Blender capture and material review

Install the offline extension from a ZIP using Blender **Preferences → Get Extensions → Install from Disk**. Open the **Flint** tab in the 3D Viewport sidebar. The package was exercised in Blender 5.2.2 with CPU Cycles. Building it needs only Python. Packaging material comparisons uses the existing Flint authoring environment with Pillow, NumPy and SciPy.

```bash
flint picture-world blender-review addon flint-capture-review.zip
```

**Capture.** Select one or more meshes and perspective cameras, enter a new output folder, then choose **Capture selected meshes**. With no camera selected, Flint uses the active scene camera. The output contains RGBA PNGs, binary geometry masks, float32 NumPy depth maps and a camera manifest. Images use the full render dimensions after resolution scaling, including the camera shift and pixel aspect. Each manifest identifies the full-frame crop. Coordinates use integer pixel centers from the top left. Apply the exported world-to-camera matrix to a Blender world point, multiply by the intrinsic matrix, and divide by optical-axis Z. Depth is Z in Blender units with zero for background. RGB uses the evaluated selected meshes, lighting and world. Mask and depth describe opaque triangle intersections. This workflow is intended for perspective capture of opaque assets.

**Review.** Choose **Open comparison** and select a saved `review.json`. Pick a camera and candidate to see the reference, saved render and aggregate score together. Select a mesh with matching UVs, choose its target slot and click **Preview on this slot**. The candidate supplies sRGB color and linear roughness and metallic to one Principled shader. **Keep material** accepts the object-local assignment. **Restore slot** restores the original assignment. Previews and original material references survive a save and reopen when the add-on is enabled. For distribution keep the comparison folder together. A companion blend saved beside its manifest can use the relative path `//review.json`.

**Package saved runs.** The ORB command reads an existing score report, camera tables, observations, light probes and available frame previews. Each view includes a PNG for every selected candidate under the same camera and lighting. The score covers all reserved evaluation views. New ORB score reports also bind the candidate GLBs by SHA-256. The exported bundle contains local copies of its inputs and candidate GLBs, packed color and finish maps, images and file hashes.

```bash
flint picture-world blender-review orb DATASET ANCHOR SCORE_DIR NEW_BUNDLE \
  --observation SECOND_OBSERVATION \
  --candidate 'one/channel-select=one/channel-select/asset.glb' \
  --label 'one/channel-select=Flint, one photo' \
  --candidate 'estimated-two/channel-select=estimated-two/channel-select/asset.glb'
```

For other captures use `flint picture-world blender-review pack spec.json NEW_BUNDLE`. Paths in the spec are relative to that file. An input directory retains its file layout. Supply one opaque, UV-mapped Flint material GLB per candidate and square material atlas size, plus one same-sized PNG per candidate for each reference view. Specify the numerical score and metric used in the source evaluation. An optional candidate `sha256` binds the exported asset to its scorer.

```json
{
  "title": "Plush material comparison",
  "metric": "Withheld texture RGB MAE",
  "inputs": {"capture": "plush-capture", "scores": "scores.json"},
  "candidates": {
    "region": {"asset": "region/asset.glb", "atlas_size": 512, "score": 18.5}
  },
  "views": [{
    "name": "Front",
    "camera": {"capture": "plush-capture/capture.json", "view": 0},
    "reference": "plush-capture/view-000-rgb.png",
    "renders": {"region": "region-front.png"}
  }]
}
```

The [Blender integration smoke](../../tests/blender_review_smoke.py) exercises capture, projection, depth, slot isolation, PBR channel wiring and restore after reopening. Run it with a fresh factory scene and a comparison with at least two candidates.

```bash
blender --background --factory-startup --python-exit-code 1 \
  --python tests/blender_review_smoke.py -- NEW_BUNDLE/review.json
```
