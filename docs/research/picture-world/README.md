# From a picture to a Flint world

## What one image can recover

A single photograph gives an artist a strong starting point for a set. It records appearance from one position. A near small doorway and a far large doorway can project to exactly the same outline. A wall hidden behind the doorway can take infinitely many shapes without changing a pixel. A reconstruction can therefore match the reference camera closely while placing surfaces at the wrong depth. A faithful walk-through requires measurements from other positions. An invented environment can use artist-approved geometry behind the reference.

The working skill takes one opaque perspective image, estimates depth with MoGe-2, projects the original texture onto triangles, and saves the source camera with the mesh. It preserves the original lighting in the texture. It omits invalid depth and triangles that cross large depth steps. The agent reopens the GLB, renders it twice, and records covered pixels, camera parameters, the source hash and any scale anchor. Processing takes place on the local GPU. [MoGe implementation](https://github.com/microsoft/MoGe) · [Tested weights](https://huggingface.co/Ruicheng/moge-2-vitb-normal)

![Original Cinderfall render and two views of the reconstructed mesh](../../../output/picture-world/camera-comparison.jpg)

The Cinderfall Keep demonstration uses a Flint screenshot as its sole input. The native Mojo importer loaded 34,913 vertices, 66,985 triangles, one UV pair per vertex and the embedded 1280 × 720 texture. The mesh covered 57.8% of the original view and 57.3% after a 10 cm camera shift at estimated scale. The checkerboard shows the gaps. This verifies geometry and texture import. The images come from an independent unlit renderer. Restoring the camera, matching shading in Studio and traversing a collider remain separate integration tests.

## What improved accuracy

We tested the 741 × 500 Motorcycle pair from Middlebury. The cameras are 19.30 cm apart. In each single-image run, only the left photo entered inference. We compared depth with measured disparity, rendered the actual right camera from the reopened GLB, and compared its colors with the withheld right photo. The anchored run also received the center point's optical-axis depth of 2.398 m. We excluded that point from its geometry score. [Middlebury dataset](https://vision.middlebury.edu/stereo/data/scenes2014/) · [Image pair and calibration](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.stereo_motorcycle)

| Single-image input | Median depth error | Pixel error, median / 90th | Right coverage | Right RGB error |
|---|---:|---:|---:|---:|
| Photo only | 17.85% | 14.23 / 16.31 | 87.8% | 32.21 |
| Photo + known lens field of view | 33.60% | 16.83 / 24.32 | 90.7% | 33.04 |
| Photo + lens + one depth | 5.15% | 3.25 / 5.68 | 87.4% | 14.04 |

Pixel error measures absolute horizontal disparity error. RGB error is mean absolute channel error on covered pixels, on a 0 to 255 scale. The first run covered 92.9% of the original view with a color error of just 0.029. Its 14.23-pixel depth-placement error became visible from the second camera. The inferred field of view was 59.28 degrees. Supplying the measured 40.85 degrees alone worsened depth in this example. One measured point then corrected global scale. It cannot repair individual objects with the wrong shape.

When both calibrated photos were available, bidirectionally consistent stereo matches covered 64.5% of the image. On the 224,342 pixels with both estimates and measured truth, stereo's median error was 0.21 pixels. The anchored single-photo estimate scored 2.75 pixels on those very same points. The second photograph became an input for this test, so a third photograph would be needed for an independent visual check. This experiment covers one scene and one baseline. [OpenCV stereo matcher](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html)

## Which tools belong in Flint

**Camera and scale first.** Add a Studio tool to lock the original camera, store the oriented dimensions and crop, mark vanishing lines, and attach known depths or world lengths to image pixels. Show the residual at each unused control point. Allow artist-specified perspective for paintings. Phone focal length in millimetres needs sensor and crop information before conversion to field of view. The current skill accepts a centered perspective camera and one depth measurement.

**Register photographs for measured worlds.** Add an offline authoring adapter for camera registration, dense stereo and fusion. An agent should ask for a short sweep with lateral motion and enough overlap for key surfaces to appear in at least three frames. Keep at least one additional viewpoint out of reconstruction. A rotating panorama supplies directions while giving little triangulation baseline. Mirrors, glass, moving people and repetitive textures need masks and explicit review. [COLMAP capture and reconstruction](https://colmap.github.io/tutorial.html)

**Use specialized providers for the right asset.** MoGe produces a depth-based first mesh. Apple's SHARP targets nearby-view appearance with 3D Gaussians. Its model terms limit use to non-commercial scientific research and exclude commercial product development. Flint's surfel renderer would need a tested adapter for an external splat representation. TRELLIS.2 is a candidate for generating individual foreground props after the scene camera is fixed. Keep generated backs editable and label their origin. [SHARP](https://github.com/apple-aiml-research/ml-sharp) · [SHARP model terms](https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE_MODEL) · [TRELLIS.2](https://github.com/microsoft/TRELLIS.2)

**Offer world generation as an artistic operation.** Lyra 2 generates successive views along a camera path. HY-World 2.0 offers generation and reconstruction paths. Route real capture to reconstruction, and use generation for a request such as “design the courtyard behind this gate.” Preserve the source-facing geometry and give the new area a separate revision. Neither world-generation system was benchmarked locally in this study. [NVIDIA Lyra](https://nv-tlabs.github.io/Project-Lyra/) · [Tencent HY-World](https://github.com/Tencent-Hunyuan/HY-World-2.0)

## From a textured surface to a playable set

**First Studio release.** Expose camera alignment, surface reconstruction and a verification panel. Reuse native GLB import for the mesh, UVs and texture. Restore the camera from intrinsics, honor the unlit material, and show left/right comparisons over a checkerboard with an independently measured coverage denominator. Store photos, estimated depth, measured multi-view surfaces and authored additions with distinct origin fields. Give each tool invocation a revision ID that the agent can revert.

**Measured walk-through.** Register additional views and retain their poses, scale and coverage. Convert validated floor, wall and opening measurements to editable ArchKit elements. Bake simplified colliders into a separate layer, then build the navmesh. Test a player-sized capsule on routes through each doorway and against walls. A missing wall in the image is an unknown area, not evidence of a walkable opening. GLB, a camera-and-evidence manifest, existing Flint scenes and asset packs cover the prototype's storage needs. A new binary format would not improve the depth evidence.

**Proposed release test.** Use at least 12 scenes spanning rooms, corridors, outdoor facades, thin foregrounds, reflections and foliage. Reserve three translated camera positions per scene. At 750-pixel image width, target median disparity or reprojection error of at most 2 pixels and a 90th percentile of at most 5, on at least 90% of a predefined target region. Check scale against unused physical lengths with a 5% tolerance. Report failed scenes and coverage. Require every scripted doorway route to pass and every scripted wall impact to stop the capsule. These are proposed acceptance targets. The single-scene pilot does not establish that Flint meets them.

**What the agent should do next.** If a shifted view opens a hole beside a doorway, mark that region unknown, request a view from the opposite side, and rerun the comparison. If the artist asks to invent the adjoining room, create an editable generated layer. Keep both the measured source-facing surfaces and their verification scores available after the edit.

## Reproduce the pilot

The installed skill is `flint-picture-world`. Its provider reference records the GPU container, dependency versions and pinned checkpoint. Use the released scikit-image v0.25.2 files `motorcycle_left.png`, `motorcycle_right.png` and `motorcycle_disp.npz` in one folder. Run the following from that folder after installing the provider. [Fixture files](https://github.com/scikit-image/scikit-image/tree/v0.25.2/skimage/data)

```bash
skill_dir="$HOME/.codex/skills/flint-picture-world/scripts"
python3 "$skill_dir/picture_world.py" motorcycle_left.png single
python3 "$skill_dir/picture_world.py" motorcycle_left.png known-focal --fov-x 40.847644
python3 "$skill_dir/picture_world.py" motorcycle_left.png anchored --fov-x 40.847644 --depth-anchor 0.5 0.5 2.39782297565
```

Set `repo_dir` to the Flint checkout, then score the three exports using the same CPU renderer and matcher. The disparity calculation accounts for a 31.086-pixel principal-point offset. The centered single-photo exporter does not estimate arbitrary off-center lens intrinsics.

```bash
repo_dir="$HOME/flint"
docker run --rm --network none -e PYTHONPATH=/skill:/deps \
  -v "$PWD:/stereo:ro" -v "$skill_dir:/skill:ro" \
  -v "$HOME/flint-models/moge2-vitb/deps:/deps:ro" \
  -v "$repo_dir/docs/research/picture-world:/study:ro" \
  --entrypoint python nvcr.io/nvidia/pytorch:26.10-py3 \
  /study/stereo_check.py /stereo
```

The adjacent `native_check.mojo` exercises Flint's native import. The current scanner's silhouette workflow lives in `examples/art_gallery/scan/reconstruct.mjs`. The engine integration points are `src/flint/assets/glb_native.mojo`, `src/flint/procedural/arch_kit.mojo`, `src/flint/nav/navmesh.mojo` and `src/flint/studio/revision_artifacts.mojo`.
