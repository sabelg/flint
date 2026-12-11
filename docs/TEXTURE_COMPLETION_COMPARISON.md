# Flint material completion compared with SUPRA-Tex

This December 2026 run evaluates three opt-in changes on the same existing meshes. Flint now validates color and finish independently, injects measured front materials into the TRELLIS.2 sampler, and offers a cloth-and-markings candidate. The automatic result is the export selected using visible observations alone. All reported hidden scores were computed after export. [Authoring commands](../tools/asset_authoring/README.md#validate-a-measured-material-generator) · [Machine-readable results](../build/texture-challenge/scorecard.json) · [Back views](../build/texture-challenge/rear-comparison.jpg)

**Outcome.** Automatic Flint won hidden color on five of seven meshes. Supplying measured materials during denoising improved raw generator color on all seven. The nursery plush still favored SUPRA, and both automatic Flint and SUPRA missed the unseen rear markings on the two new procedural toys. The two helmet cases show why the feature remains opt-in.

The selector has since been revised and rerun on the original and additional objects. [Updated selector comparison](MATERIAL_SELECTOR_RERUN.md)

## Hidden base color

Values are mean absolute RGB error in 8-bit levels across all hidden UV texels, including gaps. Lower is better. Existing Flint is the previously exported channel selector on the five established controls and the native selector on the two new ones. The cloth column is the standalone cloth candidate. No per-object manual choice enters the automatic column.

| Asset | Existing Flint | Frozen TRELLIS.2 | Conditioned TRELLIS.2 | Conditioned palette | Cloth | Flint automatic | SUPRA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Damaged Helmet | 51.20 | 11.52 | 11.17 | 22.78 | 55.35 | 11.52 | 30.52 |
| SciFiHelmet | 40.44 | 23.57 | 20.75 | 20.29 | 40.44 | 40.44 | 36.93 |
| Nursery plush | 18.25 | 37.91 | 35.26 | 30.33 | 24.81 | 18.25 | 15.58 |
| Bottle | 3.49 | 47.16 | 45.08 | 27.67 | 3.67 | 3.49 | 26.48 |
| Duck | 10.71 | 49.76 | 37.25 | 10.82 | 13.92 | 11.08 | 16.67 |
| Lop plush control | 2.24 | 153.23 | 128.34 | 9.22 | 6.62 | 1.78 | 1.99 |
| Panda plush control | 2.83 | 95.45 | 89.28 | 4.97 | 6.51 | 2.83 | 8.23 |

The two new controls use independently specified lop and panda geometries with procedural fleece, face markings, bands and rear patches. They test material behavior in a controlled setting. Both use front-derived observations and freshly generated SUPRA outputs. The five earlier controls reuse the pinned SUPRA outputs and rescore the exported maps. Their unconditioned TRELLIS.2 fields reproduced the previous run byte for byte. All methods preserved directly observed base color and finish. Public pretrained model exposure to the original meshes is unknown. [Input and fold hashes](../build/texture-challenge/inputs.json) · [Control generator](../build/texture-challenge/plush_controls.py)

## Finish and markings

| Asset | Automatic roughness / metallic | SUPRA roughness / metallic | Automatic raking / high light | SUPRA raking / high light |
|---|---:|---:|---:|---:|
| Damaged Helmet | 90.71 / 106.24 | 26.60 / 32.58 | 18.53 / 21.19 | 3.92 / 8.09 |
| SciFiHelmet | 32.70 / 28.73 | 39.22 / 48.34 | 3.46 / 4.20 | 4.56 / 4.80 |
| Nursery plush | 0.00 / 0.00 | 0.66 / 0.00 | 0.00 / 0.00 | 0.01 / 0.01 |
| Bottle | 10.01 / 6.35 | 24.39 / 46.68 | 3.84 / 2.52 | 4.92 / 4.12 |
| Duck | 0.00 / 0.00 | 0.46 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Lop plush control | 0.00 / 0.00 | 1.18 / 0.00 | 0.00 / 0.00 | 0.01 / 0.01 |
| Panda plush control | 0.00 / 0.00 | 1.47 / 0.00 | 0.00 / 0.00 | 0.03 / 0.03 |

The lighting checks use common reference albedo and mesh normals to isolate finish. On Damaged Helmet the automatic choice took raw TRELLIS.2 color and finish. Its color won, while roughness and metallic both regressed. On SciFiHelmet the selector chose native color and the conditioned palette for finish. The conditioned palette itself scored 20.29 hidden color versus the selected 40.44. This identifies a failure in transferring validation rankings from the visible front to the back. [Damaged Helmet decisions](../build/texture-challenge/helmet/selected-run/selection.json) · [SciFiHelmet decisions](../build/texture-challenge/fresh/selected-run/selection.json)

For the new plush controls, the labels identify eyes, noses and a rear patch. We use a dark-color threshold on the head and torso and score only hidden texels. The rear patch has no corresponding front observation. Precision is undefined when a method predicts no marking. The JSON also contains seam error and adjacent-texel strong-edge precision and recall for all objects.

| Control and method | Unmarked color MAE | Marked color MAE | Marking precision | Marking recall |
|---|---:|---:|---:|---:|
| Lop plush control · native | 2.04 | 122.51 | — | 0.0% |
| Lop plush control · cloth | 6.44 | 115.10 | 0.0% | 0.0% |
| Lop plush control · selected | 1.58 | 120.45 | — | 0.0% |
| Lop plush control · supra | 1.80 | 120.18 | — | 0.0% |
| Panda plush control · native | 2.55 | 175.18 | — | 0.0% |
| Panda plush control · cloth | 6.30 | 134.46 | 0.0% | 0.0% |
| Panda plush control · selected | 2.55 | 175.18 | — | 0.0% |
| Panda plush control · supra | 8.02 | 136.84 | 0.0% | 0.0% |

## Held-out photographs

On one Stanford-ORB cup, mean entire rendered-foreground error across 20 reserved views and two reserved light environments was 16.57 for automatic Flint, 16.32 for the conditioned palette, 24.03 for the conditioned generator, 26.74 for its unconditioned control, 16.61 for SUPRA with the shared Marigold frontend, and 31.75 for the Qwen-plus-SUPRA comparison. This run rendered the registered source photograph in the canonical camera for all new generator folds. The previous raw TRELLIS.2 photo run used the original crop. The two numbers within this run form the matched generator comparison. The same registered scan, source-only exposure fit and reserved photographs were used for scoring. [Per-camera results](../build/texture-challenge/real/report.json) · [Photographs and renders](../build/texture-challenge/cup-comparison.jpg)

## Implementation and checks

1. The host splits the directly observed front into two disjoint spatial blocks. Each fold regenerates its image, measured-material input, native fit, region associations and independent generator outputs. Both raw and conditioned models use seed 42 and 12 steps at 512 voxel resolution. Selection compares fold errors separately for RGB and paired roughness/metallic. For a challenger to replace the incumbent, mean gain must exceed one level or 5% of native error, whichever is larger, and neither fold may worsen by more than one level. Regions without enough validation observations use the global choice. The nursery plush retains its original height bands. [Selector implementation](../tools/asset_authoring/material_challenge.py)

2. The frozen texture encoder receives measured RGB, metallic, roughness and opaque alpha at measured surface voxels. At each Euler step the fraction of measured samples in the latent cell controls how far its predicted endpoint moves toward the encoded front material. Hard anchoring restores the exact observed maps at export. The method uses the pretrained encoder and fixed guidance strength, with no newly trained model weights. [GPU worker](../tools/asset_authoring/trellis_condition.py)

   As a sensitivity check we inverted only the measured roughness and metallic on Damaged Helmet, holding geometry, front image, RGB and seed fixed. The two unconditioned predictions matched byte for byte. The conditioned hidden finish changed by 65.43 levels on average. This tests whether the generator responds to the supplied finish. [Sensitivity results](../build/texture-challenge/finish-sensitivity.json)

3. For rough, low-metal regions the cloth candidate estimates local background color and retrieves measured swatches using generated appearance, height and lateral position. It limits how much high-frequency fabric variation can transfer. Sharp markings require spatial support from a direct or mirrored observation. The automatic selector can retain native material in any region. The original nursery plush still favors SUPRA on hidden color, and one physical cup plus two procedural toys limits generalization. [Original plush fold decisions](../build/texture-challenge/plush/matched-run/selection.json)

The generator integration runs as an offline GPU authoring command. All 34 targeted material and asset-authoring tests passed. They cover holdout leakage, independent channel choices, preservation of observed bytes and use of the public CLI on an asset whose hidden reference was removed. [Test log](../build/texture-challenge/tests-final.log)
