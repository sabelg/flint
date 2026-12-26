# Flint material selector rerun

Same generated materials, revised automatic choices. The selector receives the mesh, registered front material, and generator fields. Only the scorer opens the hidden reference. All three exports for every authored asset were checked for identical geometry, UVs and measured front maps. [Per-object metrics and GLB hashes](../build/selector-revision/final-scorecard.json) · [Helmet rear views and material maps](../build/selector-revision/helmet-comparison.jpg)

Across the seven original meshes the revised selector won hidden color on six and average finish on six. On the two additional meshes the previous and revised selectors tied. All 60 candidate GLBs across the nine meshes and one photographic scan matched the previous candidates byte for byte. This isolates the effect of selection. The 38 targeted material and asset-authoring tests passed. [Candidate hashes and fold-pair verification](../build/selector-revision/verification.json)

## Before and after

Mean absolute error in 8-bit levels, lower is better. Finish is the mean of roughness and metallic error with equal weights. Every hidden texel counts, including unresolved samples. The first seven rows use the existing 512² controls and the same pinned SUPRA exports. The last two use existing 128² Flint fixtures, newly generated upstream SUPRA materials, and a fresh run of the previous selector. Lantern and Chronograph Watch were designated as checks before scoring the revised selector. They appeared in earlier Flint experiments on other methods.

| Asset | Previous color | Revised color | SUPRA color | Previous finish | Revised finish | SUPRA finish |
|---|---:|---:|---:|---:|---:|---:|
| Damaged Helmet | 11.52 | 11.31 | 30.52 | 98.48 | 31.74 | 29.59 |
| SciFiHelmet | 40.44 | 19.76 | 36.93 | 30.71 | 30.71 | 43.78 |
| Nursery plush | 18.25 | 18.25 | 15.58 | 0.00 | 0.00 | 0.33 |
| Bottle | 3.49 | 3.49 | 26.48 | 8.18 | 8.18 | 35.53 |
| Duck | 11.08 | 11.08 | 16.67 | 0.00 | 0.00 | 0.23 |
| Lop plush | 1.78 | 1.78 | 1.99 | 0.00 | 0.00 | 0.59 |
| Panda plush | 2.83 | 2.70 | 8.23 | 0.00 | 0.00 | 0.74 |
| Lantern | 13.76 | 13.76 | 8.63 | 14.88 | 14.88 | 20.38 |
| Chronograph Watch | 38.94 | 38.94 | 41.58 | 46.22 | 46.22 | 35.06 |
| **Seven original objects, equal-object mean** | 12.77 | 9.77 | 19.48 | 19.62 | 10.09 | 15.83 |
| **Two additional objects, equal-object mean** | 26.35 | 26.35 | 25.11 | 30.55 | 30.55 | 27.72 |

## What changed

1. **Match the validation geometry.** The earlier folds dropped entire components. On the two helmets, none of their held-out texels had measurements from the same component left for fitting. In the final hidden area, 81% and 86% respectively did. Preparation now adds two spatial half-region folds where whole-region removal occurs. The selector uses these folds for partially observed regions and whole-component folds for regions with no observed material. It pools comparable regions when a local fold has fewer than 32 samples. These extra folds cost four additional generator passes per affected mesh, two each for the raw and conditioned pipelines. Existing prepared inputs remain usable. [Authoring commands](../tools/asset_authoring/README.md#validate-a-measured-material-generator)

2. **Check the actual deployed fields.** On Damaged Helmet the raw generator’s front metallic and roughness errors were about 75 and 57 levels before exact observations were copied back. Its old split-validation mean finish error was only 11.6. Revised ranking uses the largest of mean held-out error, half the mean change on hidden texels across the two fits, and (for direct generator candidates) the pre-copy front error. This is a ranking heuristic. It uses no hidden target material.

3. **Consider every eligible candidate.** A candidate needs a mean risk improvement of more than one level or 5% over native, whichever is larger. Its worst fold must be within one level of the worst native fold. A rejected candidate no longer prevents the selector from choosing an eligible runner-up. When whole-component validation has a consistent winner and the deployed field supports its error range, a challenger must also remain competitive on that harder task. Sparse regions use the same object-wide evidence scale as the pooled validation losses. RGB and paired finish are ranked separately. Per-region losses and risk floors are saved in each selection report. [Implementation](../tools/asset_authoring/material_challenge.py) · [Damaged Helmet choices](../build/selector-revision/helmet/final/selection.json) · [SciFiHelmet choices](../build/selector-revision/fresh/final/selection.json)

## Finish under two lights

To isolate finish, both lighting probes use common reference albedo and normals. The per-object JSON also includes edge precision and recall, seam error and unresolved coverage.

| Helmet | Method | Roughness | Metallic | Raking light | High light |
|---|---|---:|---:|---:|---:|
| Damaged Helmet | before | 90.71 | 106.24 | 18.53 | 21.19 |
| Damaged Helmet | revised | 28.83 | 34.66 | 6.48 | 11.14 |
| Damaged Helmet | supra | 26.60 | 32.58 | 3.92 | 8.09 |
| SciFiHelmet | before | 32.70 | 28.73 | 3.46 | 4.20 |
| SciFiHelmet | revised | 32.70 | 28.73 | 3.46 | 4.20 |
| SciFiHelmet | supra | 39.22 | 48.34 | 4.56 | 4.80 |

## Photographed object

On the Stanford-ORB cup, mean rendered-foreground error across the same 20 reserved camera views in two lights was 16.57 before, 16.57 after, and 16.61 for SUPRA with the shared Marigold frontend. The Qwen-plus-SUPRA export scored 31.75. The cup contributes one independent physical object. [Per-camera results](../build/selector-revision/final-real/report.json)

The two helmets informed development. The additional objects and the cup are small checks, and earlier public model exposure is unknown. An object count on this suite cannot establish performance across product families. [Tests](../build/selector-revision/verified-tests.log)
