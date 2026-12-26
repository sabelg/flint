# Flint surface and volume tools

Run `flint acvd --help` from a checkout with the Flint launcher installed. The equivalent checkout command is `python3 tools/flint_cli.py acvd`. The native workflows compile with the repository's Mojo toolchain. They work independently of the optional upstream programs.

## Native asset preparation

| Command | Inputs and result |
| --- | --- |
| `remesh` | Redistribute a vertex budget over a triangular surface with connected Voronoi cells. Area and curvature guide sampling. Lloyd relaxation selects existing vertices so retained samples keep their attributes. |
| `qem` | Generate a standalone geometry-only comparison mesh with Flint's existing quadric decimator and a triangle budget. |
| `align` | Refine a roughly oriented scan using rigid closest-surface alignment. It writes transformed geometry in target-local coordinates and a cyan-to-red vertex error map. The result reports rotation, translation and residuals in model units. |
| `distance` | Measure both area-weighted mean distances and a **sampled** symmetric Hausdorff distance. The maximum includes the referenced vertices and subdivided triangle samples. Raise `--divisions` to sample finer detail. |
| `labels` | Extract the exposed voxel faces of each nonzero label from an x-fastest unsigned-byte volume. Each part becomes a named, independently selectable GLB node with its original numeric label. |

```sh
flint acvd remesh market.glb --mesh 0 --vertices 84 --pin 0 --out market-mobile.glb
flint acvd qem market.glb --mesh 0 --faces 164 --out slab-qem.glb
flint acvd distance market.glb market-mobile.glb --mesh 0 --target-mesh 0 --divisions 6
flint acvd align arch-scan.off arch-reference.off --center --error-scale 0.01 --out arch-error.glb
flint acvd labels parts.raw --size 64 32 16 --spacing .01 .01 .02 --names labels.json --out parts.glb
```

Remeshing a GLB replaces one uncompressed triangle primitive and retains its scene, other primitives, instances, animations, morph attributes, and skin attributes. Editing a shared primitive affects each instance. Use `--mesh` with an index or unique name for multi-mesh GLBs and `--primitive` when the desired primitive is not the first. `--pin` takes a zero-based vertex index and can be repeated. `--lock-boundary` pins open edges. Budgets are upper bounds. If a requested constraint makes a budget infeasible, the command reports failure and preserves any previous output.

Triangular ASCII OFF and OBJ inputs supply geometry only. Alignment and distance measure mesh-local coordinates. Use `--center` when an initial centroid translation is appropriate. Use the same `--error-scale` for comparable heatmaps. A label name map has the form `{"1":"Masonry","2":"Frame","3":"Glass"}`. For smooth shared interfaces, add `--smooth`. The reference suite also provides `VolumeAnalysis`.

## Upstream reference suite

```sh
flint acvd setup
flint acvd doctor
flint acvd list
flint acvd run --workdir ./job ACVDQ source.off 3000 1.5 -fv pins.txt -d 0 -of simplified.ply
flint acvd run --workdir ./job VolumeAnalysis labels.mhd -n 1000 -f ply
flint acvd run --workdir ./job VolumeOOCSlice labels.mhd 12
flint acvd run --workdir ./job viewer simplified.ply
flint acvd batch ./input-meshes --out ./converted --format ply --clean
flint acvd resources ./acvd-desk-resources
```

Setup builds the pinned C++/VTK tools in a local Docker image. Runtime jobs have network access disabled and mount the chosen work directory with the caller's UID and GID. Put inputs and their sidecars in that directory. Upstream commands often write fixed filenames there. Interactive viewers use the local X11 display. For other interactive options, pass `--display` before the program name. On machines with an existing upstream installation, `FLINT_ACVD_BIN` selects its executable directory for `run` and `doctor`.

`list` inventories all 41 binaries by function. The image also contains the upstream `flipToRAS` Python utility. `resources` exports its source, the JavaScript/JSON desk action definitions, browser helpers, notice, and license. The original JavaScript helpers need their desk host. Flint's `distance`, `align`, and `batch` commands cover common measurement, error coloring, cleanup, and conversion jobs directly.

The reference image carries two Flint fixes. Detached uncompressed MetaImage slices resolve their raw data file before seeking. Remeshing with fixed seeds exits the initial allocation pass when it exhausts the unassigned samples. See [upstream credit and modification notice](NOTICE) and [CeCILL-B license](LICENSE-ACVD.txt).

## Production LOD and scan review

Keep a working GLB scene, its animation, materials and vertex attributes when simplifying an individual part. In scene mode QEM chooses an original endpoint for each collapse. Normal and UV differences influence collapse cost, split vertices at the same position stay fixed, and each retained endpoint keeps its original attribute and morph rows. The default QEM command still exports standalone geometry. Use an original mesh and node index to edit only one instance of a shared primitive.

```sh
flint acvd qem building.glb --mesh 2 --node 931 --scene --faces 8 --pin 0 --lock-boundary --out door-lod.glb
flint acvd qem building.glb --mesh 0 --scene --faces 130 --tolerance .1 --out market-lod.glb
flint acvd envelope building.glb market-lod.glb --mesh 0 --target-mesh 0 --tolerance .1 --depth 10
flint acvd visual frames-original frames-lod --region glass=318,90,366,133 --out visual-report
flint acvd labels parts.raw --size 64 32 16 --names labels.json --smooth --out smooth-parts.glb
flint acvd align facade-scan.off facade.off --coarse --inlier-distance .05 --out registration.glb
```

* **Protected geometry.** Constraints can keep the actual triangle count above the requested budget. Read `triangles` and `budget_reached`. Use `--tolerance` on scene QEM or Voronoi remeshing to check the result before replacing any output file. A separate `envelope` command returns exit status 2 for either a measured violation or unresolved coverage. Distances use mesh-local units before node scaling.
* **Continuous surface checks.** The native checker works in both directions. It bounds the distance across a whole triangle using convexity against a reference triangle or a nearest-distance bound plus the patch radius, then subdivides ambiguous patches. It uses floating-point margins and has finite depth and work limits. Its three results are `inside`, `outside` and `unresolved`. The exact polyhedral-predicate implementation by Wang et al. serves as a separate offline reference. [Fast Envelope](https://github.com/wangbolun300/fast-envelope)
* **Appearance checks.** Render source and candidate PNGs at the same camera, pose, exposure and dimensions. Each input directory must have the same frame names. The native LDR-FLIP metric produces a heatmap per frame and named rectangle, plus the highest regional mean in `report.json`. Pixel rectangles use an exclusive right and bottom edge. Set `--ppd` for a different viewing geometry. The Oxford trial uses the actual gallery WebGL renderer. [FLIP reference](https://github.com/NVlabs/flip)
* **Smooth segmented parts.** `--smooth` computes one shared dual vertex from the label-changing edges of each surface cell. Displacement is limited to 0.24 voxel on each axis. Neighboring parts reuse identical interface triangles with opposite winding. Each GLB node retains its label ID and its own indexed vertices.
* **Coarse registration.** Flint tests ordered triplets from sampled source and target faces, scores hypotheses using truncated closest-surface residuals, then refines only inliers. This works best with overlapping geometry and some comparable triangles. For differently triangulated scans or repetitive structures, pass `--landmarks pairs.json` with 3–32 index pairs such as `[[1,9],[5,6],[8,3]]`. The solver reports source and target vertex overlap fractions, inlier RMS and all-vertex RMS. Keep the input units consistent. This is Flint's deterministic triplet-consensus implementation. [TEASER++ research reference](https://github.com/MIT-SPARK/TEASER-plusplus)

Run the repeatable Oxford trial from the checkout with Pillow and Chrome available. It extracts the source from the portable gallery, compares a full-detail repack with three budgets on the market floor and the panels picked by the walkthrough, compares closed, half-open and open frames, measures an isolated floor view, then reopens the smallest passing gzip payload. Results include a self-contained walkthrough, frame heatmaps and a JSON report.

```sh
python3 tests/e2e_creative_3d/common/oxford_lod_trial.py --out build/acvd/oxford-review
python3 tests/test_acvd_tools.py
```

After the Oxford LOD trial, compare lossless delivery layouts across its passing candidates. This check verifies every recovered resource, compares rendered frames, exercises the offline download links and touch walkthrough, and measures cold starts against a loopback HTTP server with mobile network emulation.

```sh
python3 tests/e2e_creative_3d/common/oxford_pack_trial.py build/acvd/oxford-review --out build/acvd/oxford-packed
```

## Automatic LOD selection and part review

`auto-lod` chooses a triangle budget independently for each selected GLB node and primitive. The output directory contains the assembled `scene.glb`, a `report.json`, and the worst-view heatmap for each renderable candidate.

```sh
flint acvd auto-lod building.glb --out building-review
flint acvd auto-lod building.glb --part 1:0 --ratios .45 .65 .85 --tolerance .1 --out floor-review
flint acvd auto-lod building.glb --retry building-review --part 1:0 --pin 7 --max-flip .001 --out floor-retry
```

The default sweep tests 25%, 50% and 75% of each part's original triangles. For each candidate, Flint checks continuous surface coverage in both directions and renders six orthographic 160 × 160 views with the source framing. The default surface tolerance is 0.5% of the largest local extent. The default limit on the worst view's mean LDR-FLIP is 0.02. Selection uses the **actual** triangle count after pinned vertices and seam constraints. An unresolved envelope fails the candidate. A part keeps its source geometry when no smaller candidate passes.

The part views use opaque studio lighting, base color, vertex color, authored normals and the base-color texture in the rest pose. Animation, transparency, and surrounding objects can affect the assembled appearance. The Oxford test below measures that separately with the gallery renderer. The report counts triangles drawn across reviewed instances. File size also depends on textures and mesh sharing.

Use `--plan plan.json` for different settings on each part. Keys contain the original node and primitive indices. For example:

```json
{
  "1:0": {"ratios": [0.45, 0.65, 0.85], "tolerance": 0.1},
  "931:0": {"tolerance": 0.002, "lock_boundary": true, "pin": [4, 5]}
}
```

A retry reads the original source and the previous review. Selected parts inherit their previous settings with CLI overrides, then per-part plan overrides. Other parts reuse their previous selections and heatmaps. Equivalent instances share review work and reduced geometry. Local image files under the input directory and data-URI images are embedded in the portable output. The source fingerprint includes those images.

## Editable planar cages

```sh
flint acvd panel-cage building.glb --mesh 0 --primitive 0 --angle 1 --out floor-cage.obj
python3 tests/e2e_creative_3d/common/oxford_lod_trial.py --auto-lod --out build/acvd/oxford-auto
```

`panel-cage` accepts one GLB triangle primitive or a triangular OFF. The native `panel_cage` function returns a Flint `SubdCage`. It pairs convex neighbors within the angle tolerance, favoring square corners, and retains unpaired triangles. Split wedges keep their distinct vertices and UVs. The OBJ carries editable polygon faces, source TEXCOORD_0 when present, and OpenSubdiv crease tags on boundaries and sharp edges. Crease-tag support depends on the OBJ importer.

The Oxford trial applies independent budgets to the floor, door and window. It measures the assembled closed, half-open and open poses plus an isolated floor view. A failed assembled check records its worst frame and region and measures each reduced part separately for attribution.
