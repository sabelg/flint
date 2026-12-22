# Material estimation for Flint’s reconstructed props

**Decision.** Keep the existing Flint texture and the known material class as the default for a single nursery photograph. A learned decomposition is useful as a second opinion on local finish. For an object that can be photographed again, fit a small number of material parameters from registered captures under measured lights. Reserve a different light for evaluation. Use generative completion for assets that need a plausible unseen surface.

The follow-up compares two independent generators and a measured material palette on five authored assets and the photographed cup. [Completion research and implementation priorities](TEXTURE_COMPLETION_RESEARCH.md)

## What we tested

We ran ETH Zurich’s Marigold IID Appearance v1.1 on the plush, the potted plant, and one synthetic control. We used release `e7280a0a0fc5a0df0b36050882b3d8b77da22fd9`, the FP16 checkpoint loaded as FP32 for CPU inference, four DDIM steps, three ensemble members, seed 1729 and 512-pixel processing. Each 384-pixel foreground crop was composited onto neutral gray. We read albedo as sRGB and roughness and metalness as linear scalars. The upstream model was trained on InteriorVerse. The weights carry CreativeML Open RAIL++-M terms and are optional for this experiment. [Model card](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1)

The control is a sphere with two uniform dielectric regions, green at roughness 0.82 and rose at 0.32. We rendered three different neutral light directions with a five-sample area emitter, ambient light, 8-bit sRGB quantization and one level of Gaussian noise. The fitter uses a point light, region labels, known intensity, and normals tilted by three degrees. We scored a third illumination excluded from all fits, on foreground pixels with view-normal cosine above 0.2. We use common ground-truth normals and zero metalness when rendering each method’s predicted maps for evaluation. This isolates base-color and roughness errors. Each cell is a foreground mean absolute error. Lower values indicate closer agreement.

| Method | Base color, 0–255 | Roughness, 0–1 | Held-out render, 0–255 |
| --- | ---: | ---: | ---: |
| First lit photo as color, authored roughness | 26.07 | 0.113 | 19.68 |
| Marigold raw single-image prediction | 71.20 | 0.300 | 55.16 |
| Marigold with best global exposure from ground truth, diagnostic only | 14.62 | 0.300 | 12.51 |
| Photo with bounded Marigold brightness correction, authored roughness | 25.31 | 0.113 | 19.08 |
| Perfect base color, authored roughness, diagnostic only | 0.00 | 0.113 | 1.47 |
| Two calibrated lights, actual exported 8-bit maps | 0.33 | 0.015 | 0.92 |

The first row represents the cost of baking source lighting into color. The current Flint tool starts with an existing SAM texture of unknown accuracy. Neither the first row nor the perfect-color row is a measurement of the nursery GLBs. The single-photo correction holds the input hue and median exposure fixed and applies half the estimated log-luminance change, bounded to half a stop after blending. Its small gain on this target falls well short of the calibrated result.

The fitted roughness values were 0.81 and 0.34. The smooth model matched the generator family and received much more information than Marigold. With eight degrees of normal bias, the fitted held-out error rose to 1.55 in floating point. One calibrated light at three degrees gave 1.06. Many roughness values scored within one mean RGB level of the best training fit. Those ranges spanned 0.62–0.98 for the matte region and 0.12–0.55 for the glossy region. Low render error alone cannot certify a unique physical roughness. On this target even the true floating-point material maps have about 0.90 held-out error against the noisy image.

## What happened on the nursery photograph

For the real objects we sampled interior pixels of the plush torso, pot body and foliage. Their median predicted roughness values were **0.740, 0.658 and 0.184**, respectively. The pot’s 10th–90th percentile predicted metalness spanned **0.579–0.594**. That disagrees with our authored assumption of a ceramic pot. Uniform predictions across a region do not establish physical correctness.

We exported separate GLB candidates using the regional roughness values, retaining the established dielectrics, the full-asset material boundaries and the approved base-color textures. This applies a region-wide estimate to unseen parts of that same region. The current and proposed finishes were rendered under the same two lights and cameras. The foliage highlight changed more visibly than the plush. Without a measured finish or an independent photograph under known lighting, neither result establishes the original object’s roughness. The demonstrated candidates cover the detailed meshes. The default room assets retain the previous materials.

[Side-light comparison](../build/material-research/nursery-comparison.jpg) · [Synthetic held-out light](../build/material-research/heldout-comparison.jpg) · [Scores and region ranges](../build/material-research/scores.json)

## How the options fit Flint

| Approach | Best use in Flint | Evidence and trade-off |
| --- | --- | --- |
| Flint’s bounded detail transfer | Finish an already textured prop from one approximate camera | Preserves markings and UVs. Existing texture supplies hidden areas. Large local registration errors can still put details in the wrong place. |
| Marigold IID Appearance | Propose front-view albedo and material values for inspection | Can run offline. Filter by known material class and validate color exposure before baking. A consistent prediction can still be wrong. [Model and channels](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) |
| SuperMat | Alternative learned baseline for objects already carrying RGB textures | Its multiview model processes six orthogonal renders, followed by UV refinement. Those renders describe the current asset, including prior mistakes. Benchmark it under Flint lighting before ranking it. The upstream repository documents the base-model availability issue. [Paper and method](https://hyj542682306.github.io/SuperMat/) · [Official implementation](https://github.com/hyj542682306/SuperMat) |
| Calibrated regional fitting | Opaque, reasonably uniform regions of a physical object that can be recaptured | Makes a testable prediction in a new light with no learned weights. Needs aligned normals, measured illumination and consistent exposure. Fur sheen, thin leaves, subsurface light and cast shadows violate the prototype’s simple model. A flash/no-flash RGB-D system is a published example of making acquisition practical. [KAIST capture study](https://www.vclab.kaist.ac.kr/iccp2022/index.html) |
| Confidence-weighted multiview fusion | Improve consistency when real additional views are available | Published work combines per-view material proposals, agreement across views and inverse rendering. For Flint, prioritize real observations over extrapolating one color around a UV island. [Intrinsic Image Fusion](https://arxiv.org/abs/2512.13157) |
| SUPRA-Tex completion | Generate a plausible unseen surface from one photo | The authors condition completion on visible material observations. Their paper separately evaluates given geometry, image-only generation and the image-space material frontend. The frontend reports roughness MAE of 0.254 on DTC-Tex and 0.203 on Complex-Tex. Those scores use different datasets from our control. The supplied Qwen material adapter is restricted to non-commercial research and evaluation. [Paper, Appendix D](https://arxiv.org/html/2610.22352v1) · [Component licenses](https://github.com/Supra-3D/SUPRA-Tex#license) |

## Decision test before making a new default

Use real objects with independent lighting observations. Include matte cloth, a glossy painted object, a metal object and foliage. Run Flint’s current finish, a learned single-view estimate, and a calibrated fit. Give SUPRA-Tex the same mesh, matched camera and source view for a separate single-image comparison. Score reference-visible and previously unseen regions separately under the same held-out cameras and environment maps. Report foreground RGB or perceptual error, markings crossing part boundaries, UV seams, and review failures. Report novel-light error separately from silhouette overlap.

Stanford-ORB supplies real scanned objects, captures in different environments and measured environment maps. Its light-box material reconstructions are reference estimates. Its held-out photographs provide the more direct test of relighting. Include a material-specific light response for the plush because cloth can exhibit sheen at grazing angles. [Stanford-ORB](https://stanfordorb.github.io/) · [Khronos cloth sheen](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_sheen/README.md)

The [calibrated capture prototype](../tools/asset_authoring/fit_capture.py) exports reference maps for the existing Flint material command. The synthetic export successfully projected onto a 6,240-triangle GLB with 99.34% silhouette overlap. The control covers one object, a fixed camera and simple direct lighting. No physical measurements or held-out photographs of the nursery objects were available. This earlier capture experiment covered Marigold and the calibrated fit. The separate SUPRA-Tex chair run appears below.

## Hidden-surface completion on the nursery props

The hidden-back test treats each existing Flint texture as a reference. A 1024-pixel front render supplies the observed samples for a 512² atlas. A second condition adds a registered side render. These are simulated views of the same mesh. Accuracy against the physical backs of the nursery objects requires independent photographs.

Flint’s existing vertex diffusion provides the baseline. The new material fill restricts propagation to labeled regions and fades distant samples toward each region’s observed median. Both methods receive identical visible texture samples. Missing surface texels start at gray with a dielectric finish. The chair uses a single wicker region with roughness 0.82 and zero metallic. The plant’s pot boundary at 58.5% of mesh height was estimated from the front-view red/green transition. The plush uses coarse height bands at 31% and 62%. These bands approximate its parts. The visible and withheld counts refer to UV texels.

| Prop | Front-observed / withheld | Hidden color MAE, baseline → region | Seam error, baseline → region | Hidden roughness MAE, baseline → region |
| --- | ---: | ---: | ---: | ---: |
| Chair | 38,557 / 111,284 | 33.98 → 28.18 | 29.85 → 6.97 | 6.34 → 0.00 |
| Plant and pot | 22,555 / 147,145 | 46.47 → 51.96 | 35.82 → 16.29 | 27.69 → 11.83 |
| Plush | 64,190 / 102,787 | 22.65 → 25.04 | 37.94 → 11.04 | 13.07 → 0.00 |

Errors use 8-bit channel units. The seam metric compares the signed RGB difference across matched UV-split mesh edges to the difference in the reference. Both methods reproduced every observed sample exactly. The native region fill covered every withheld texel on these props. The baseline left 41,476 chair texels, 66,110 plant texels and 25,341 plush texels at the neutral fallback. The chair and plush have uniform reference roughness, which simplifies that part of the comparison. Native completion reduced seam errors on all three assets. It softened the plush fabric and lost some of the shorts’ color at the back. The plant’s measured hidden-color error also increased.

Adding the side view reduced error even when evaluated only on texels still hidden from **both** cameras. On this common subset, single-view → two-view region-fill RGB MAE was **30.60 → 25.54** for the chair, **56.03 → 50.96** for the plant, and **26.08 → 23.21** for the plush. Each LOD1 shared over 99.99% of its covered UVs with the hero. The 95th percentile positional mismatch at corresponding UV texels was under 0.25% of the hero extent. Review scores on the LOD refer to the shared UVs and use the hero texture as the reference. Six rendered views per mesh show how each material survives the change in geometry.

[Chair views](../build/hidden-back/final/chair/views.jpg) · [Plant and pot views](../build/hidden-back/final/plant/views.jpg) · [Plush views](../build/hidden-back/final/plush/views.jpg) · [Plush with the second observation](../build/hidden-back/final-dual/plush/views.jpg) · [CLI and map formats](../tools/asset_authoring/README.md#complete-hidden-materials)

### Given-geometry SUPRA-Tex result on the chair

The official existing-mesh pipeline ran locally on the GB10 with seed 42, SDPA, a 1024² PNG provider atlas and a 50,000-face export target. We used SUPRA-Tex source `af4a0d0ea4f1ab647928b8f5aeefe72081a7c40a`, completion weights `1bc02eb969a8ed0f1418c2bbe1e409a8481f834c` and the four TRELLIS.2 VAEs. The input was the same front view used by the native benchmark. In this route Flint supplied the geometry, calibrated image and reference material maps. The frontend material and geometry networks were unnecessary. Building the three sparse/mesh extensions for ARM64 and selecting the system CUDA 13 assembler via `TRITON_PTXAS_PATH` enabled the run. [Official texturing workflow](https://github.com/Supra-3D/SUPRA-Tex/blob/af4a0d0ea4f1ab647928b8f5aeefe72081a7c40a/docs/texturing.md)

SUPRA reported silhouette IoU **0.952** and accepted **306,949** of **308,176** trusted image pixels. Its export had 49,092 triangles. Every hidden Flint surface texel found a donor within the transfer radius. At the 95th percentile the donor was 0.00217 units away in the normalized object frame. Reapplying the observed samples gave exact observed RGB and metallic/roughness bytes on Flint’s original 34,066-triangle chair and its 24,500-triangle LOD1.

| Chair, one observation | Withheld color MAE | Seam error | Daylight back render MAE | Side-light back render MAE |
| --- | ---: | ---: | ---: | ---: |
| Flint vertex diffusion | 33.98 | 29.85 | 6.26 | 6.53 |
| Flint region fill | 28.18 | 6.97 | 3.31 | 3.53 |
| SUPRA-Tex rebaked and observed texels restored | 20.00 | 7.73 | 2.18 | 2.36 |

The learned result recovered more of the wicker back’s darker color and vertical variation. The region fill had the lowest seam error and reproduced the fixture’s constant roughness. On LOD1, the learned result’s daylight back render scored 2.18 again. The evidence supports learned completion as an optional authoring step for this chair. A ranking across objects would require more learned runs and independent references.

[Four-way chair comparison](../build/hidden-back/learned/chair/views.jpg) · [LOD1 comparison](../build/hidden-back/learned/chair/lod1/views.jpg) · [Measurements](../build/hidden-back/learned/chair/report.json) · [Rebaked chair GLB](../build/hidden-back/learned/chair/supra/asset.glb)

### Local color corrections on the plush and planter

Both trials used one simulated front observation, a 512² source UV atlas and an external 1024² SUPRA-Tex donor. The native mask changes inferred RGB only. The plush mask was developed on this object; the planter is a separate test of the same command.

| Region scored | SUPRA-Tex | With local Flint color |
| --- | ---: | ---: |
| Plush, all hidden texels | 15.58 | 15.12 |
| Plush, central shorts | 25.63 | 19.46 |
| Plush, outer head and ears | 12.19 | 12.19 |
| Plush, lower outer feet | 12.21 | 12.21 |
| Planter, all hidden texels | 42.95 | 48.66 |

Values are mean absolute sRGB channel differences against the existing textured mesh. The plush’s anatomical samples are approximate bands defined by mesh position. A feathered mask softened the transition at the shorts hem. It improved the seam error from 12.79 to 12.57 over 2,132 UV seam pairs. On the planter the correction flattened the ribbing. Prefer the provider-only output for that asset. Each plush mesh retained its original vertex attributes and indices. Both LODs share the same material maps, including the 64,190 observed texels. The rear silhouette still needs an independent photograph.

[Plush views](../build/material-combination/plush-soft/combined-views.jpg) · [Feet and shorts in both lights](../build/material-combination/plush-soft/closeups.jpg) · [Planter comparison](../build/material-combination/plant/views.jpg) · [Example commands](../examples/sketches/sam3d_kidsroom/README.md#selective-hidden-color-correction)

## Standalone surface completion benchmark

The opt-in `--native-fill surface` estimates RGB from the observed material and the mesh. It fits a whole-region response to position, normals and geometric exposure, fits height bands with the whole region as a prior, and transfers bounded local texture variation from observed material patches. Projected detail is inferred. Metallic and roughness still use the region estimator. The pure-Mojo path runs on CPU. A warm 512² plush RGB pass took 0.20 seconds median over five runs on the local GB10 host, including buffer I/O and excluding UV projection, GLB export and rendering. [CLI and reproduction instructions](../tools/asset_authoring/README.md#native-surface-color-completion)

### Matched mesh comparisons

Scores below are mean absolute sRGB channel differences over hidden surface texels. Each row uses one 1024-pixel front observation, the same mesh, and a 512² scoring atlas. SUPRA-Tex ran with seed 42 and a 1024² output before transfer. The plush and planter supply material regions to Flint. The other objects use a single region. The same nursery meshes and source observations were used as in the earlier comparison. The helmet and corset were first scored after the native estimator was fixed. Every method reproduced observed color bytes. The vertex diffusion score includes any unresolved texels at its neutral fallback.

| Asset | Vertex diffusion | Region fill | Surface fill | SUPRA-Tex |
| --- | ---: | ---: | ---: | ---: |
| chair | 33.98 | 28.18 | 20.65 | 20.00 |
| plush | 22.65 | 24.78 | 16.88 | 15.58 |
| plant | 46.47 | 51.96 | 36.91 | 42.95 |
| table | 20.98 | 48.82 | 22.13 | 16.37 |
| Avocado | 38.65 | 60.63 | 63.30 | 24.55 |
| BarramundiFish | 30.60 | 27.54 | 25.08 | 20.22 |
| WaterBottle | 38.40 | 59.29 | 71.20 | 26.46 |
| DamagedHelmet | 46.12 | 60.25 | 67.10 | 30.53 |
| Corset | 29.26 | 41.20 | 46.68 | 34.29 |

The Khronos inputs use their published geometry and texture coordinates, with the node rotation baked into the vertices. The helmet’s repeating UVs were translated by one integer tile. Only the evaluated base color enters the RGB score. Runtime normal maps, emissive effects, and metallic appearance can change the corresponding relit images. [Source model collection](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models) · [Per-object results and source hashes](../build/native-detail/comparison.json) · [Rendered backs](../build/native-detail/back-views.jpg)

### Captured photographs

Middlebury’s DinoSparseRing and TempleSparseRing each supply 16 calibrated photographs. The eight odd-numbered silhouettes form a shared visual hull. Only the first photograph supplies material color. The even-numbered photographs are excluded from hull construction and color fitting. Removing all eight from each input directory and repeating preparation produced identical geometry and input material arrays. The comparison scores newly revealed foreground pixels for which the geometry projects successfully and all methods have a corresponding sample. The provider and Flint share face colors from the same canonical projection. Both use photographed RGB as an appearance observation. Viewpoint-dependent illumination and errors in the visual hull contribute to these scores. Development runs were inspected during implementation, so these two objects are an exploratory evaluation. [Middlebury data and calibration](https://vision.middlebury.edu/mview/data/)

| Object | Scored pixels across eight views | Region RGB error | Surface RGB error | SUPRA RGB error | Region / surface / SUPRA local contrast |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dino | 449,437 | 68.20 | 51.83 | 77.96 | 14% / 72% / 81% |
| Temple | 399,003 | 57.75 | 70.81 | 76.33 | 6% / 35% / 55% |

Local contrast is the magnitude of three-pixel color differences relative to the photograph. It measures the amount of variation. The JSON also records signed-difference error to check whether variation landed in the right place. The new method recovers more contrast than region fill on both physical objects. SUPRA-Tex retains more contrast on both. Region fill has the lowest RGB error on the temple. Bigger errors on manufactured finishes and the avocado limit the case for a general default. [Dinosaur review](../build/hidden-back/real-dino/held-out.jpg) · [Temple review](../build/hidden-back/real-temple/held-out.jpg)

### Adaptive color, material boundaries and detail placement

Flint can select the color limits and projected detail scale independently per material using two held-out sets of visible patches. It refits on the full observation before filling hidden surfaces. All figures below are mean absolute RGB channel differences on a 0–255 scale. For the same regions on the nine earlier meshes, the equal-weight average moved from 41.10 (surface) to 35.76 (adaptive). SUPRA-Tex scored 25.66. Eight of nine improved against surface fill. The table regressed from 22.13 to 23.65. [Method and CLI](../tools/asset_authoring/README.md#select-color-limits-and-detail-from-visible-material) · [Scores and settings for each region](../build/material-adaptive/scores.json)

| Region input | Bottle surface | Bottle adaptive | Helmet surface | Helmet adaptive |
| --- | ---: | ---: | ---: | ---: |
| One shared region | 71.20 | 62.42 | 67.10 | 66.81 |
| Individual mesh components | 17.63 | 10.21 | 58.43 | 54.91 |
| Hand-grouped materials | 17.63 | 10.21 | 52.83 | 52.78 |

The matched SUPRA-Tex errors were 26.46 on the bottle and 30.53 on the helmet. The bottle’s three components correspond to its cap, body and sleeve. Applying the existing region fill with these automatic labels gave the lowest bottle error, 3.61. This places most of the gain in separating finishes. The helmet annotation groups similar shell pieces, fixtures and other hardware from the front and geometry, with unidentified inner hardware assigned the dark finish. It covers all hidden texels. Separate component IDs leave 26,044 of 136,108 hidden helmet texels unresolved. The component scores include their neutral fallback. These labels were developed on the two benchmark assets. The exported rear views also show the bottle’s hidden logo detail and helmet markings that Flint missed. [Bottle region map](../build/material-adaptive/WaterBottle-manual.png) · [Helmet region map](../build/material-adaptive/DamagedHelmet-manual.png) · [Rear-view comparison](../build/material-adaptive/rear-comparison.jpg)

The plant improved from 36.91 to 36.26 on hidden color. On its rear pot, the absolute error in signed three-pixel differences fell from 6.09 to 3.86 and the contrast ratio moved from 2.22 to 1.15 (reference 1.0). Alignment rose from 0.051 to 0.108 (perfect alignment 1.0). The texture has closer contrast and still misses the location of many ribs. A controlled parallel-surface stripe test verifies that the 256-wide projection can select the correct one-coordinate phase when the texture repeats exactly. [Rear detail at three spacings](../build/material-adaptive/rear-detail.json)

Two Khronos meshes were reserved until the estimator was fixed. On Duck, hidden error increased from 30.44 to 47.43 and the rear eye nearly disappeared. On BoomBox, it decreased from 65.63 to 65.36. Both methods reproduced observed bytes. These results support offering adaptive fill as an explicit authoring choice. [Mesh scorecards](../build/material-adaptive/scores.json)

### New Middlebury camera positions

The estimator was fixed before scoring these views. For each full Ring archive we excluded camera azimuths within two degrees of any earlier SparseRing camera and checked for duplicate decoded RGB images. We selected 16 cameras per object. Eight silhouettes determined a new visual hull, the first camera supplied color, and the other eight photographs supplied newly revealed target pixels. The objects are the same physical dinosaur and temple used in the earlier evaluation. SUPRA-Tex used the new hull and the same color observation at seed 42, with a 1024² output. Its surface transfer covered all hidden faces on both objects. [Dinosaur split](../build/material-adaptive/dinoFresh16/selection.json) · [Temple split](../build/material-adaptive/templeFresh16/selection.json) · [Input archives and hashes](../build/material-adaptive/sources.json)

| Capture | Scored pixels | Region | Surface | Adaptive | SUPRA-Tex |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dino | 480,218 | 62.51 | 46.49 | **46.21** | 87.80 |
| Temple | 329,999 | **64.03** | 78.64 | 79.21 | 82.17 |

Adaptive fill produced 36% of the photographed three-pixel contrast on Dino and 17% on Temple. SUPRA-Tex produced 72% and 40%. Signed alignment at that spacing was weak for both methods, with adaptive at 0.064 and 0.033 and SUPRA-Tex near zero on both. These comparisons measure appearance on an approximate visual hull under the capture lighting. The lower native color error leaves a substantial fine-detail gap. [Dinosaur scores](../build/material-adaptive/dino-evaluation/evaluation.json) · [Temple scores](../build/material-adaptive/temple-evaluation/evaluation.json) · [Dinosaur view](../build/material-adaptive/dino-evaluation/held-out.jpg) · [Temple view](../build/material-adaptive/temple-evaluation/held-out.jpg)

On the local GB10 CPU, three warm runs of the 512² plush RGB kernel had medians of 0.13 seconds for surface and 0.97 seconds for adaptive. These timings include file I/O and exclude projection, region-map preparation, material channels and export. [Timings](../build/material-adaptive/timings.json)

### Selective fill and the value of a second photograph

The opt-in selective mode chooses a color estimator and a material-channel estimator on opposite halves of visible material. It can transfer well-supported nearby or reflected observations, detect repeating phase, match components and rank a next camera angle. On the nine earlier meshes with their original labels, its average hidden RGB error was **34.71**, compared with **35.76** for adaptive and **25.66** for SUPRA-Tex. The avocado regressed from 29.90 to 58.84. On the previously evaluated Temple photographs selective scored 64.17, close to region fill at 64.03. On Dino it scored 46.44, close to adaptive at 46.21. [Mesh scorecard](../build/material-selective/comparison.json) · [Dino](../build/material-selective/dino-photos/evaluation.json) · [Temple](../build/material-selective/temple-photos/evaluation.json)

| Development check | Result |
| --- | --- |
| Duck eye | At the rear camera, 515 initially hidden pixels in the upper half have mean reference RGB below 60. Selective reproduced 91.5% of them at 98.1% precision. Surface reached 69.9% recall and adaptive reached 0%. Whole-asset error fell from 47.43 with adaptive to 12.00. Nearby observed samples supplied the detail. The symmetry check declined reflection on this asset. |
| Bottle | All three finishes chose region propagation. Selective scored 3.50 after local transfers, against 3.61 for propagation alone and 10.21 for adaptive. |
| Helmet | Automatic matching reduced unresolved hidden texels from 26,044 to 26,025. At a suggested 120° azimuth, 70,349 more texels became observable. Error on the original hidden set fell from 57.92 to 16.85. Even on the fixed set still unseen after that view, error fell from 56.23 to 34.87. |
| Ribs and weave | Independent parallel-surface regression fixtures recover an 11-unit rib period and an additional orthogonal seven-unit weave period. Each test requires signed intensity correlation above 0.97 on the hidden face. |

[Duck eye comparison](../build/material-selective/duck-eye.jpg) · [Eye precision and recall](../build/material-selective/eye.json) · [Bottle trial](../build/material-selective/WaterBottle-trial/report.json) · [Helmet trial](../build/material-selective/helmet-verified/report.json)

Three held-out Khronos fixtures used 256² scoring atlases after estimator development. The fabric fixture uses SheenChair’s first mesh, with the source base-color transform baked onto its second UV set. The sphere fixture uses the transformed first mesh from MetalRoughSpheres. The NormalTangentTest fixture uses its single mesh. These tests cover base color and the metallic/roughness material channels. The fabric’s optional sheen lobe is outside this comparison. [Fixture identities and hashes](../build/material-selective/fresh-sources.json)

| Fresh fixture | Initially hidden texels | Adaptive | Selective | Suggested azimuth | Selective after simulated observation, same texels |
| --- | ---: | ---: | ---: | ---: | ---: |
| SheenChair fabric | 12,606 | 4.28 | 4.78 | 150° | 1.68 |
| NormalTangentTest | 2,068 | 8.61 | 11.84 | 180° | 0.00 |
| MetalRoughSpheres first mesh | 223 | 2.075 | 2.072 | 210° | 0.07 |

The selector lost two of the three fresh single-view comparisons. The suggested observation covered the entire NormalTangentTest score mask. On the chair’s still-hidden subset the error rose from 5.86 to 6.30. Across all six camera trials the originally hidden score improved five times. Duck moved from 12.00 to 12.01. Camera rankings measure potential observation coverage, and the benchmarks use synthetic captures from existing textures. [Chair trial](../build/material-selective/SheenChair-trial/report.json) · [NormalTangentTest trial](../build/material-selective/NormalTangentTest-trial/report.json) · [Sphere trial](../build/material-selective/MetalRoughSpheres-trial/report.json) · [Duck trial](../build/material-selective/Duck-trial/report.json)

Under a reserved raking light, combined roughness/metallic response error on authored finish controls was 2.13 for both region and selective on chipped painted metal, 0.161 versus 0.095 on molded plastic, and 0.071 versus 0.078 on woven fabric. The controls share geometry, reference albedo and normals. A second high light and the separate roughness and metallic errors appear in the measurements. This evaluates an authored GGX material response. Physical fabric sheen and measured reflectance require independent captures. [Finish controls](../build/material-selective/finish-controls.json) · [CLI](../tools/asset_authoring/README.md#select-a-material-fill-inspect-matches-and-plan-another-photograph)

### View-validated selection and learned completion of uncertain surfaces

The opt-in `multiview` authoring mode chooses among five native RGB fills by withholding observations from simulated camera directions. The three fresh assets below were reserved before scoring. Each uses a single opaque body primitive from the pinned Khronos release, its world transform baked, a 256² scoring atlas and a single simulated front observation. Scores are mean absolute sRGB error on hidden texels, where lower is better. [Asset identities and hashes](../build/material-multiview/sources.json) · [Method and CLI](../tools/asset_authoring/README.md#validate-fills-across-views-and-target-a-learned-donor)

| Fresh body primitive | Vertex diffusion baseline | Adaptive | Selective | Multiview |
| --- | ---: | ---: | ---: | ---: |
| AntiqueCamera | 60.01 | 84.70 | 64.08 | 64.08 |
| ToyCar | 42.22 | 59.53 | 57.41 | 47.49 |
| CesiumMilkTruck | 53.45 | 57.65 | 65.21 | 52.47 |
| Equal-weight mean | **51.89** | 67.29 | 62.24 | **54.68** |

Multiview improved on adaptive on all three, selected diffusion on ToyCar, and tied selective on AntiqueCamera. Raw diffusion had the lowest mean across these three fixtures. On the earlier nine meshes with their original labels and 512² atlases, the mean was 32.78 for multiview, 34.71 for selective, 35.76 for adaptive and 25.66 for SUPRA-Tex. The avocado improved from 29.90 with adaptive to 28.03. The largest regression against adaptive was the plant, from 36.26 to 49.14. The bottle scored 3.49 with component matching. The Duck eye retained 94.95% of the 515 dark reference pixels at 96.64% precision. [Scorecard](../build/material-multiview/comparison.json) · [Duck detail](../build/material-multiview/duck-eye.jpg)

The confidence map ranked the high- and low-confidence quarters correctly on each fresh asset. Actual error in the high versus low quarters was 49.04 versus 67.28 for AntiqueCamera, 29.87 versus 46.92 for ToyCar, and 25.09 versus 64.30 for CesiumMilkTruck. These quarters include ties in the exported 8-bit error map. Absolute calibration remains uneven. On CesiumMilkTruck the highest-risk quarter had predicted error 96.75 and measured error 64.30. [Confidence bands and support types](../build/material-multiview/comparison.json)

On DamagedHelmet the 512² comparison reused the registered SUPRA donor from the same front observation. The targeted result filled 26,007 of 26,025 native-unresolved texels. All 41,644 observed texels, 12,974 local transfers and 990 reflected transfers kept native color. The unlit comparison displays the reference and candidate colors. The weight image shows where the donor contributed. [Helmet comparison](../build/material-multiview/helmet-comparison.jpg) · [Scores by source](../build/material-multiview/helmet-sources.json)

| Helmet metric | Multiview native | SUPRA-Tex | Targeted donor |
| --- | ---: | ---: | ---: |
| Hidden RGB error | 51.20 | 30.53 | 32.28 |
| Strong-edge recall | 3.6% | 23.8% | 22.3% |
| Strong-edge precision | 17.6% | 32.7% | 29.1% |
| Raking-light material response error | 19.22 | 3.93 | 14.91 |
| High-light material response error | 26.07 | 8.06 | 23.00 |

Strong edges use a threshold of 24 mean absolute RGB levels between physically adjacent, hidden UV texels. Material response uses common albedo and normals to isolate the roughness/metallic channels. The donor’s finish improved on the combined result under both lights. The combined path only replaces finish on previously unresolved material. [Full helmet measurements](../build/material-multiview/helmet-512/report.json)

For next-view selection, Flint refit each of six assets from the original front observation plus one simulated camera at each of twelve azimuths. All 72 trials used 128² atlases. The recommended camera ranked first on WaterBottle, MetalRoughSpheres and NormalTangentTest, second on Duck and DamagedHelmet, and third on SheenChair. Across the six assets the largest excess error over the best measured angle was 0.117 RGB levels on Duck. On the helmet the recommended 120° view reduced error on the originally hidden surface from 59.40 to 12.54, within 0.002 of the best 240° view. Error on the portion that remained hidden fell from 56.04 to 33.48. Still-hidden error rose on the chair and bottle even though the original-hidden score improved on both. [All camera trials, masks and ranks](../build/material-multiview/camera-trials.json)

## Research on closing the material gap

### Where to spend the next implementation effort

Under the nine-asset benchmark’s original region labels, DamagedHelmet and WaterBottle account for **85.85% of the net gap** in hidden-color error between Flint multiview and SUPRA-Tex. This is the sum of their paired error differences divided by the sum over all nine equally weighted assets. Region labels matter. Separating bottle components already moves Flint from 47.14 to 3.49, ahead of the donor’s 26.46. On the component-matched helmet Flint still scores 51.20 against 30.53. Benchmark label policies separately and declare which inputs an artist must supply. [Original scores](../build/material-multiview/comparison.json) · [Bottle with component matching](../build/material-multiview/WaterBottle/report.json)

**The published SUPRA comparison answers a different question from the local completion experiment.** Its given-geometry test receives a mesh, a forward-lit reference image and the camera where supported. Its authors render the input view and 15 new views. Flint’s local mesh benchmark projects known visible material channels from textured assets. For product parity, add a second track that starts both pipelines from the same RGB photograph, withholds observed roughness and metallic ground truth, and measures novel-light performance. Keep measured-map completion as a diagnostic for isolating back-surface inference. The upstream repository distinguishes the completion weights and the separately licensed material adapter. A released Flint frontend needs a separately verified model and weight path. [SUPRA-Tex paper, evaluation and appendix](https://arxiv.org/html/2610.22352v1) · [Upstream component terms](https://github.com/Supra-3D/SUPRA-Tex#license)

For the SAM 3D path, run the same material estimate on both a reference mesh and the reconstructed mesh. Record silhouette overlap, depth rejection, and the fraction of accepted material samples near depth jumps. Perturb the camera on purpose to check whether a foot outline or ear edge leaks into the background. Flint already reports silhouette overlap and accepts aligned depth. SUPRA’s projection stage additionally filters silhouette and depth discontinuities before conditioning on the retained samples. This comparison would distinguish a texture error from a mesh or camera error on the plush. [Flint observation projection](../tools/asset_authoring/material.py) · [SUPRA projection method](https://arxiv.org/html/2610.22352v1#S3.SS3)

### Channel selection experiment

I replayed the exported 512² maps on two meshes with the same front observations and registered donor. The experimental rule copies the donor only onto inferred or unresolved texels with accepted donor coverage. It can copy color and finish independently. All observed bytes were checked, and local and reflected transfers retained their native bytes. RGB is mean absolute sRGB error over the original hidden set. The two light scores isolate roughness and metallic using the same reference albedo and normals for every candidate. The table reports simulations under direct GGX lighting. [Replay results](../build/material-gap-research/replay.json) · [Reproduction script](../build/material-gap-research/replay.py)

| Asset and choice | Hidden RGB | Raking light | High light |
| --- | ---: | ---: | ---: |
| Helmet, current targeted donor | 32.28 | 14.91 | 23.00 |
| Helmet, experimental donor color and finish | 30.58 | 4.25 | 8.12 |
| Helmet, SUPRA donor | 30.53 | 3.93 | 8.06 |
| Bottle, current native | 3.49 | 3.84 | 2.52 |
| Bottle, experimental donor finish only | 3.49 | 4.90 | 4.10 |
| Bottle, experimental donor color and finish | 26.19 | 4.90 | 4.10 |
| Bottle, SUPRA donor | 26.46 | 4.90 | 4.10 |

On the helmet the experimental rule recovered 23.6% of strong reference edges at 31.4% precision, close to the donor’s 23.8% and 32.7%. Native recall was 3.6%. On the bottle, transferring color increased edge recall but drove precision down to 3.0%. A procedure that selects donors after inspecting hidden targets would overstate real-world gains. A deployable selector must choose from the input observation and geometry alone. The experimental helmet GLB was read back and checked against the evaluated surface maps. [Helmet research asset](../build/material-gap-research/helmet-research.glb)

The side and rear renders expose a limitation that the donor comparison misses. The reference helmet’s rear shell is pale gray. Both SUPRA and the research hybrid make it yellow. They agree closely with each other while missing a large, visible feature of this particular object. A registered second photograph of the shell would resolve that ambiguity. [Matched Flint renders](../build/material-gap-research/helmet-relighting.jpg)

### Can a simple native diffusion rule replace model selection?

The fixed rule uses raw vertex-diffused color wherever that kernel has coverage on an inferred or unresolved texel. It retains multiview everywhere else. On the three previously scored 256² objects, the mean fell from 54.68 to 51.36. Raw diffusion scored 51.89 on its own. The new combination preserved observed colors and the Duck’s 11.08 overall score. On the bottle it raised error from 3.49 to 3.55. [Five-object replay](../build/material-gap-research/replay.json)

I then tested the same rule on the largest opaque textured primitive of two new assets, without changing it after viewing either score. The one-front-view protocol used the native UV layout, a 256² atlas and the default material of the shoe. On Lantern it raised hidden RGB error from 13.47 to 14.16. On MaterialsVariantsShoe it tied multiview at 33.86. These two assets supply no new win for an unconditional override. They add an independent check on the apparent improvement from the earlier three. [New object scores](../build/material-gap-research/new-cases.json) · [Pinned source hashes](../build/material-gap-research/sources.json) · [Khronos models](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models)

Across the original nine meshes with their original region labels the same rule took the mean from 32.78 to 31.80. Three assets improved, four regressed, and two tied. The helmet gained 12.22 RGB levels while the chair lost 5.10 and the plush lost 4.98. Improving the mean would hide precisely the plush regression this work is intended to avoid. Treat covered diffusion as a candidate, with protected patches and independent validation. [Nine-object replay](../build/material-gap-research/original-nine.json) · [Reproduction script](../build/material-gap-research/legacy.py)

### What the external research suggests building

| Flint gap | Relevant research | Proposed Flint experiment |
| --- | --- | --- |
| Repeated texture and misplaced details | MeshMatch uses multiscale surface patches and shape/color descriptors for correspondence. Its results concern transfer between meshes. [Chen et al.](https://gfx.cs.princeton.edu/gfx/pubs/Chen_2012_NTT/meshmatch.pdf) | For periodic or repeated finishes, compare observed donor patches along connected surfaces, respecting material boundaries and tangent orientation. Score stripe phase, signed gradient agreement, eye and logo precision, and UV seam error. Route unique, unobserved markings to a second photograph when exact placement matters. |
| Hidden finish and baked illumination | The NVIDIA texture-space method conditions a material generator on projected observations, positions and normals, and generates multiple PBR channels jointly. The authors report training on 120,000 rendered objects. [Texture Space Material Diffusion](https://nvlabs.github.io/texdiffusion/) | First build an offline Flint selector per material patch with separate RGB and finish losses. Compare native, registered donor and abstention using distance to a same-finish sample, normal agreement, donor alignment and candidate disagreement. If native expert selection saturates, train a small Flint-owned residual predictor against licensed paired maps, with a masked atlas, normals and positions as inputs. Compare it directly to the best deterministic baseline before scaling training. |
| Overconfident predictions on new objects | Risk-controlling prediction sets calibrate explicit losses on independent examples under distributional assumptions. Texels on one asset share geometry, material, and observations. [Bates et al.](https://arxiv.org/abs/2101.02703) | Calibrate the decision to accept a fill on independent objects. Estimate expected RGB and finish error separately. Plot error versus retained surface area and stratify by material and support type. Report the object count and intervals. Visible held-out patches on one object supply features and weak labels, while a disjoint calibration pool tests transfer to unseen backs. |
| Real photography and relighting | Stanford-ORB supplies scanned objects, registered photographs and aligned HDR environments. ABO supplies textured product meshes, posed renders, depth and normals. [Stanford-ORB](https://stanfordorb.github.io/) · [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html) | Use product-family-disjoint ABO samples for synthetic scoring, then test real ORB photos in an environment reserved for evaluation. Fit camera/exposure only on permitted inputs. Separate silhouette error, observed color, novel-view appearance, and novel-light error. These public controls can be run without a private capture set. |

### Confidence and camera checks

Pooling the nine original assets’ measured error by predicted-error band reduced leave-one-object-out calibration error from 18.81 to 17.38. Applying that calibration to the three previously scored Khronos assets made **all three worse**, taking their mean from 15.99 to 21.08. Here calibration error is the texel-count-weighted absolute difference between predicted and actual mean error in each original band, averaged equally over objects. The substitute prediction is the equal-object mean among training objects represented in that band. This tests transfer of absolute error magnitudes. A larger independent calibration set and a material-aware fallback are needed before using those numbers to authorize automatic donor replacement. [Calibration replay](../build/material-gap-research/calibration.json) · [Calculation](../build/material-gap-research/calibration.py)

For camera choice, the existing confidence-weighted planner averaged **0.033** RGB levels above the measured best angle across six assets. Selecting the largest newly visible area cost **1.854**, and always photographing the back at 180° cost **2.029**. This uses the same 72 refits and the original hidden-surface metric. The largest coverage-only error came from Duck. Keep the current policy as the baseline and spend the next camera experiment on real poses, modest registration errors, and visibility of named details. [Camera baseline comparison](../build/material-gap-research/cameras.json) · [Original trials](../build/material-multiview/camera-trials.json)

### A single evaluation for the next implementation

1. **Freeze the data first.** Keep the helmet, bottle, Duck, planter, historical pack and all objects inspected in this report as development or regression fixtures. Split additional objects by product family across training, calibration, and blind evaluation. Include repeated patterns, isolated logos, matte cloth, painted metal, mixed finishes, and thin leaves. Record mesh, input, view, lighting, atlas resolution and source hashes. Test a single RGB input first, then run a separate second-photo condition. Restrict the initial cohort to static opaque UV-mapped parts supported by the current authoring path and report excluded asset types.
2. **Make per-material decisions measurable.** Compare region alone, raw vertex diffusion, multiview, a surface-patch candidate, the learned donor alone and a gated combination. Fit the RGB and joint roughness/metallic decisions independently. Train or validate using whole withheld islands, repeated pieces and reverse-facing regions. For donor validation, regenerate the donor from each reduced input, including its conditioning image. Scoring a withheld patch against a donor that already saw it would leak the target. Recheck observed-byte identity, seam continuity, marking precision/recall and the protected Duck eye after each stage. Keep provider inference in offline authoring and implement deployable deterministic kernels in Mojo.
3. **Make a promotion decision on blind objects.** Set acceptable differences before opening the test split. An example parity criterion is a 95% upper bound below +2 hidden RGB levels for the paired difference against SUPRA, with one vote per object. Agree on separate margins for each light and marking score on the calibration split. Publish object-level differences, worst material-family regressions, coverage and unresolved area, plus authoring time and peak memory. Compare the single-image path with identical geometry and inputs, and score the two-photo path against a two-photo baseline. Middlebury and ORB evaluate different lighting conditions and should have separate results.
4. **Escalate model complexity where the ablations justify it.** If native errors persist on unseen markings despite correct finish and alignment, train the residual predictor on procedurally paired surfaces and appropriately licensed assets. Keep a native-only scorecard. A hybrid that accepts SUPRA output measures the value of Flint’s integration and still depends on the upstream model. For a plush that needs to match a particular real foot, ear or rear marking, use the chosen second photo to anchor that feature and reserve another view for judging it.

## Per-material selection and real-photo evaluation

The opt-in `--channel-select` path chooses color and finish separately on withheld mesh regions. The controlled comparison uses three independent SUPRA inferences per object when both folds are usable. Each fold receives a fresh conditioning image, albedo and material map with withheld samples removed. The final inference uses the full observation. Flint rebakes each donor onto the original geometry, locks observed texels and scores proposals even where they fail to cover the target. The incumbent multiview fit, full registered donor and selected result use the same first view. The helmet, bottle, plush and Duck are development controls and have appeared in earlier experiments. [CLI and reproduction instructions](../tools/asset_authoring/README.md#choose-color-and-finish-independently)

The bottle showed why material identity matters when validating a donor. Removing all samples of a finish can make the donor preferable for that fold even when a few real samples make native propagation more accurate at deployment. The implemented selector compares seeded parts with seeded folds. For a completely unseen part it can test the aggregate evidence from other withheld materials. A missing or conflicting comparison retains the native choice. The first bottle prototype increased the two controlled lighting errors from 3.84/2.52 to 4.97/4.11. The corrected selector preserves the native bottle's maps at the scored precision. On the plush, it keeps the authored finish and misses an improvement in color that the full donor achieves.

### Object-disjoint acceptance

Six objects supplied native calibration data at 128² (camera, lantern, shoe, avocado, corset and plush). Five other objects supplied evaluation data. Every family is assigned to one side. Each threshold needs three contributing calibration objects and uses the empirical 90th percentile of per-object conditional error. A support-specific threshold is used when that support type had enough calibrators. An unseen asset can receive a GLB and separate acceptance masks for color and finish. The budgets for this run were 35 and 25 levels on an 8-bit scale. [Manifest](../build/material-validated/release-cal/manifest.json) · [Thresholds, object-level uncertainty and risk/coverage curves](../build/material-validated/release-cal/calibrated/profile.json)

| Evaluation object | Hidden color accepted | Accepted color MAE | Hidden finish accepted | Accepted finish MAE |
|---|---:|---:|---:|---:|
| Toy car | 1.6% | 9.76 | 0% | — |
| Milk truck | 0.1% | 1.27 | 100% | 0.00 |
| Chess set, selected primitive | 78.6% | 18.28 | 100% | 15.27 |
| Mosquito, selected primitive | 37.6% | 21.65 | 98.6% | 0.00 |
| Chronograph watch, selected primitive | 6.0% | 22.90 | 0% | — |

Giving each evaluation object equal weight, color acceptance averaged 24.8% and finish acceptance averaged 59.7%. The corresponding descriptive 95% object-bootstrap intervals were 1.9–54.7% and 19.7–99.7%. Conditional errors averaged 14.77 color levels across five objects and 5.09 finish levels across the three with accepted finish. These values describe this small opaque, single-primitive sample. We excluded a chair without supported textured inputs and a sofa with repeating UVs on its textured parts. Separate donor-enabled calibration is required because the available candidates change the loss distribution. [Fixture source hashes](../build/material-validated/sources.json) · [Watch source and primitive](../build/material-validated/ChronographWatch-source.json)

### Stanford-ORB cup protocol

A real RGB image and foreground mask from frame 0062 in cup_scene007 condition each one-photo method. Marigold IID Appearance runs at 512 pixels, four steps and three ensemble members with seed 1729. The optional SUPRA completion runs at 1024 pixels with seed 42. Projected maps share a 256² UV atlas and a 20,776-triangle scan. Source silhouette IoU was 98.4%. We use one scan and one camera setup for all methods, with exact geometry and UV equality checked before rendering. Each method fits one scalar exposure on the source photograph. Scores compare 160² LDR predictions with real foreground RGB under measured HDR probes using direct GGX quadrature. The intersection metric excludes mask or UV misses. The conservative full-foreground metric counts those missed pixels against black. The rendered-foreground metric shades all mesh hits using the exported texture, including its four-texel padding, and counts silhouette misses against black. These are Flint evaluator scores. [Scan and observation receipt](../build/material-validated/cup-input/source.json) · [Stanford-ORB dataset and coordinate conventions](https://github.com/StanfordORB/Stanford-ORB#dataset-structure)

The next-camera experiment ranks actual camera poses using only known texels, geometry and estimated error. It chose frame 0069 from nine candidates before reading their target colors. Marigold estimated material channels for that second photo independently. Both photos together supplied 8,929 observed atlas texels, up from 4,514. The novel-light evaluation reserves all cameras from cup_scene003 and cup_scene006, including for the two-photo run. [Camera rankings](../build/material-validated/cup-next/report.json) · [Second registration](../build/material-validated/cup-second/source.json)

On the 108 co-observed texels, the two independent estimates differed by 28.9, 36.7 and 41.5 levels in R/G/B, 68.1 in roughness and 69.6 in metallic. The raw photos' mean absolute RGB differences there were 22.6, 18.0 and 11.1. An exploratory correction fits the second view's per-channel offsets using only the overlap, and checks transfer between two spatial halves. It reduced the two-photo novel-light intersection MAE from 18.68 to 16.79. The single-photo selector scored 16.47. This correction was developed after seeing the unadjusted result on this cup. A fresh object is required to assess transfer. [Overlap measurements](../build/material-validated/cup-overlap.json) · [Fitted offsets and validation gains](../build/material-validated/cup-matched/source.json) · [Corrected two-photo evaluation](../build/material-validated/real-matched/report.json)

For the two-photo comparison, the same unadjusted observations also went through the incumbent multiview estimator. It tied the selected two-photo result at 18.68 intersection MAE. With a single photograph, the incumbent was slightly better than the new native selector, 16.26 versus 16.47. The corrected two-photo result improved over the unadjusted material in both reserved lighting environments combined, while an additional image still supplied no advantage over the one-photo incumbent on this cup. [Paired native baselines](../build/material-validated/real-native/report.json)

### What the selector withholds for review

On the helmet the automatic selection retained the native estimate at 51.20 hidden RGB MAE. The full donor reached 30.52. The automatic result left 26,025 hidden texels unresolved. Flint's separate review GLB proposes donor color and finish for 26,005 of them, reducing hidden RGB MAE to 39.62. Its raking/high-light material errors fell from 19.22/26.07 to 14.91/23.00. We checked the exported color and finish values against the donor within the proposal masks and against the selected GLB everywhere else on the surface. The artist can inspect the proposal while the automatic acceptance decision still records the missing evidence. [Helmet results](../build/material-validated/review-helmet/report.json) · [Reviewable helmet GLB](../build/material-validated/review-helmet/donor-review/asset.glb) · [Plush front and side comparison](../build/material-validated/release-plush/front-side.jpg)

The upstream comparison ran the Qwen-Image-2.1 material frontend with its released PBR adapter on the masked RGB input, followed by SUPRA-Tex completion. The frontend produced the native 1024² map pair at checkpoint step 100,000 and seed 42. Its timed inference took 91.6 seconds with 4.34 GiB peak allocated GPU memory under sequential offload on an NVIDIA GB10. This timing excludes weight downloads, model setup outside the timed section and the subsequent completion job. Page-locked transfers were used for host/device staging. Both SUPRA completion comparisons use Flint's canonical raster of the registered observations and retain those observations when rebaked onto the scan. Upstream reported 0.813 canonical silhouette overlap for that raster, and accepted 147,612 of 147,929 trusted pixels. This difference from the 0.984 scan-to-photo overlap matters when comparing these scores with end-to-end product demos. [Frontend receipt](../build/material-validated/cup-qwen/qwen_receipt.json) · [Native inference statistics](../build/material-validated/cup-qwen/native/REPORT.json) · [Upstream implementation](https://github.com/Supra-3D/SUPRA-Tex/tree/af4a0d0ea4f1ab647928b8f5aeefe72081a7c40a)

A separate donor-enabled profile used the helmet, bottle and plush as its three calibrators. On the separate Duck geometry it accepted 90.3% of hidden color at 4.74 RGB MAE and abstained across hidden finish. These four previously inspected controls give limited evidence about new product families. The average selected-minus-donor RGB difference was −1.40 levels, with a descriptive object-bootstrap interval of −16.57 to +14.02. The helmet alone favored the donor by 20.68 levels. A general parity claim would need a larger blind paired evaluation. [Donor profile](../build/material-validated/donor-profile.json) · [Paired control differences](../build/material-validated/paired-controls.json)

### Final comparison

The two reserved environments contribute ten camera views each. Each number below is an equal-camera mean of absolute RGB error in 8-bit levels. Previously unseen pixels are defined relative to frame 0062 for every method. The photographed cup is one independent object.

| Material pipeline | Matched foreground | Foreground with UV misses black | Rendered foreground | Previously unseen |
|---|---:|---:|---:|---:|
| Flint multiview, one photo | 16.26 | 27.47 | 16.57 | 15.17 |
| Flint channel selection, one photo | 16.47 | 27.65 | 16.80 | 15.46 |
| Flint selection with SUPRA candidate, one photo | 16.47 | 27.65 | 16.80 | 15.46 |
| SUPRA completion with Marigold, one photo | 16.29 | 27.49 | 16.61 | 15.27 |
| SUPRA Qwen frontend and SUPRA completion, one photo | 31.43 | 40.23 | 31.75 | 29.15 |
| Flint multiview, two photos | 18.68 | 29.51 | 19.00 | 18.51 |
| Flint channel selection, two photos | 18.68 | 29.51 | 19.00 | 18.51 |
| Flint channel selection, two photos with overlap correction | 16.79 | 27.91 | 17.09 | 15.96 |

[Per-camera results](../build/material-validated/real-final/report.json) · [Two reserved-light photographs and matched renders](../build/material-validated/real-final/cup-comparison.jpg) · [Source revisions and exported asset hashes](../build/material-validated/evidence-manifest.json)

The known-material controls below use front maps from the authored asset. Their target is the original hidden texture. SUPRA uses Flint’s registered full-donor result in this comparison.

| Hidden RGB MAE | Flint multiview | Flint selection with donor candidate | Full SUPRA donor |
|---|---:|---:|---:|
| Helmet | 51.20 | 51.20 | 30.52 |
| Bottle | 3.49 | 3.49 | 26.48 |
| Plush | 18.25 | 18.25 | 15.58 |
| Duck | 11.08 | 10.71 | 16.67 |

The selected Duck eye had 91.8% recall and 98.1% precision on the established rear-view mask. The incumbent scored 95.0% and 96.6%. We verified that all three methods retain the observed maps on all four control meshes. [Control measurements](../build/material-validated/controls.json) · [Paired differences by object](../build/material-validated/paired-controls.json) · [Donor-mode calibration and Duck evaluation](../build/material-validated/donor-profile.json)

On this cup the existing Flint multiview fit had the lowest entire rendered-foreground error, 16.57. SUPRA using the same Marigold frontend scored 16.61. Changing SUPRA's visible-material estimator to its released Qwen frontend raised error to 31.75 on this capture. The new selector stays opt-in. The matched-frontend comparison, the helmet donor advantage, and the wide four-object interval make broader object coverage important before promoting either method to the default.
