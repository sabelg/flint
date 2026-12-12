# Depth Anything 3 camera registration on the Stanford-ORB cup

**Use the single-photo material for this cup.** Flint’s native color and finish selector scored 16.80 on the reserved photographs. Adding a second photograph with a DA3 camera raised error to 18.19. The same second photo with the dataset camera scored 17.09. The extra view covered more surface in both cases. Coverage alone would have picked the worse material. [Per-view scores](../build/da3-cup/final/report.json) · [Side-by-side renders](../build/da3-cup/renders.jpg)

## Material comparison

Each row uses the same scan, UV layout, renderer and 20 reserved photographs across two other lighting environments. The metric is mean absolute RGB error over the entire photographed foreground, on an 8-bit scale. Lower is better. Exposure is fitted separately for each export using only the anchor photograph. The Flint runs use the same native multiview fill and per-channel selector. Both two-view modes use the same Marigold estimates for frame 0069 and attempt the same overlap-based material correction. The two SUPRA rows are rescored existing one-view exports.

| Method | Texels marked observed | Reserved foreground MAE |
|---|---:|---:|
| Flint, one photo | 4,514 | 16.80 |
| Flint, two photos, raw DA3 | Second view rejected | — |
| Flint, two photos, DA3 plus silhouette fit | 6,839 | 18.19 |
| Flint, two photos, same fit with known shared lens | 7,082 | 18.32 |
| Flint, two photos, dataset cameras | 8,929 | 17.09 |
| SUPRA, one photo, shared Marigold frontend | — | 16.61 |
| SUPRA, one photo, released Qwen frontend | — | 31.75 |

These results apply to one physical object. The same-frontend SUPRA export beat the one-photo Flint selector by 0.18 using unrounded scores. The separate one-photo material-challenge selector previously scored 16.57 on this cup. The paired experiment here exercises the native selector that accepts registered observations. [Earlier selector benchmark](MATERIAL_SELECTOR_RERUN.md#photographed-object)

Even the calibrated second photo raised error by 0.30. Camera accuracy and consistency of the inferred material across source photos both matter here.

## Where the second view landed

DA3-BASE received only the two RGB images, 0062 and 0069. The first frame’s registered scan and camera established metric scale after inference. Registration read a restricted dataset directory with both source images and masks and **only frame 0062** in its camera file. The audit opened the reserved frame 0069 camera after baking. The material scorer evaluated the novel-light frames separately. [Anchor-only camera file](../build/da3-cup/blind-data/blender_LDR/cup_scene007/transforms_test.json) · [Paired predictions](../build/da3-cup/prediction.npz)

| Target camera | Silhouette IoU | Rotation error | Additional atlas texels after filtering | Verified new texels |
|---|---:|---:|---:|---:|
| Raw DA3 | 0.258 | 44.1° | 0 | 0 |
| DA3 plus silhouette fit | 0.975 | 36.1° | 2,325 | 0 |
| Fit with known shared lens | 0.977 | 32.9° | 2,568 | 0 |
| Dataset camera | 0.986 | Reference | 4,415 | 4,415 |

The audit compares the estimated and calibrated first mesh intersections at each second-image pixel. A sample passes within 2% of scan extent. A new texel passes when a strict majority of its assigned samples pass. For the calibrated row the same camera defines both intersections. For the refined DA3 row, the depth and confidence filters reduced usable atlas samples from 22,058 to 14,424. They retained 109 of 1,052 samples in the three-pixel silhouette boundary band. None of the retained samples passed the 3D tolerance. The median 3D error among retained samples with a calibrated intersection was 22.0% of scan extent. The filters removed many boundary samples but could not detect the coherent camera error across the cup. [Camera overlays](../build/da3-cup/verified/registration.jpg) · [Registration audit](../build/da3-cup/verified/audit.json) · [Shared-lens audit](../build/da3-cup/verified-shared/audit.json)

Flint rejects the raw estimate at the existing 0.8 silhouette threshold. The optional refinement fits the second input mask at fixed intrinsics and aligns the predicted depth with one median offset. Samples must pass scan visibility, source mask, relative depth agreement, confidence and UV coverage. The outline fit is an experimental measurement path. This cup needs an independent pose constraint before its second-view texels can be trusted, such as tracked features across intermediate frames with more overlap.

## Reproduce

The network worker uses the upstream DA3 implementation at commit `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`. The run used the DA3-BASE checkpoint at revision `f4a6c9b3c95e41c82048423d3493a81ec3fa810e`, with a model.safetensors SHA-256 of `e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5`. Install the upstream environment for the optional inference worker. The downstream commands use Flint’s authoring environment with NumPy, SciPy, Pillow and OpenEXR. Use fresh output directories. [Upstream code](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) · [Checkpoint](https://huggingface.co/depth-anything/DA3-BASE/tree/f4a6c9b3c95e41c82048423d3493a81ec3fa810e) · [Stanford-ORB](https://github.com/StanfordORB/Stanford-ORB)

Run the predictor with the checkpoint directory containing config.json and model.safetensors, followed by the original two square RGB files in anchor, target order. For the cup, the downstream commands expect the prepared first-view scan and the second-view screen-space albedo and metal-rough estimates. Set DA3_WEIGHTS to the checkpoint directory and OUT to a fresh working directory.

```bash
export PYTHONPATH=tools
v=build/material-validated
scene=cup_scene007
images="$v/orb/blender_LDR/$scene/test"
mkdir -p "$OUT"
python tools/asset_authoring/da3_predict.py "$DA3_WEIGHTS" \
  "$images/0062.png" "$images/0069.png" "$OUT/prediction.npz"
python -m asset_authoring.orb_review prepare "$v/orb" "$OUT/second" \
  --scene "$scene" --frame 0069 --size 256 --registered "$v/cup-input" \
  --maps "$v/photofront2/predictions/cup" --match-registered \
  --da3 "$OUT/prediction.npz" --refine-da3
python tools/flint_cli.py picture-world complete-material --size 256 \
  --source "$v/cup-input/mesh.glb" --observation "$v/cup-input/observation.json" \
  --observation "$OUT/second/observation.json" --native-fill multiview \
  --channel-select --out "$OUT/estimated-two"
python -m asset_authoring.da3_audit "$v/orb" "$v/cup-input" "$OUT/second" \
  "$OUT/prediction.npz" "$OUT/audit"
python -m asset_authoring.orb_review score "$v/orb" "$OUT/score" \
  --prepared "$v/cup-input" --asset "$OUT/estimated-two/channel-select/asset.glb"
```

For raw camera evaluation omit `--refine-da3`. For an independently known identical camera lens and crop, add `--shared-lens`. For the calibrated control omit both DA3 options. For the single-photo control supply only the first observation to complete-material. The model and dataset stay outside the engine runtime.
