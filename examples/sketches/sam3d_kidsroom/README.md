# SAM 3D kidsroom

Walk around four textured objects reconstructed from a single nursery photo. The wicker chair supports the plush, and the flower-shaped side table supports the potted plant. The room runs locally in Flint with the included GLBs. SAM 3D and its checkpoints are needed only to regenerate the props.

![Playable room rendered by Flint](review/room.jpg)

## Play

From the repository root, with the Flint Pixi environment installed, run

```bash
bash examples/sketches/sam3d_kidsroom/play.sh
```

Use **WASD** to walk and the **arrow keys** to look. Press **1** for the room, **2** for the chair and plush, or **3** for the table and plant. Close the window to exit.

Run the movement, collision, and LOD checks and render all three camera views with

```bash
bash examples/sketches/sam3d_kidsroom/play.sh --verify build/kidsroom-review
```

## How the photo became a scene

The input is the `shutterstock_stylish_kidsroom_1640806567` image and its numbered alpha masks from the [SAM 3D Objects notebook examples](https://github.com/facebookresearch/sam-3d-objects/tree/main/notebook/images/shutterstock_stylish_kidsroom_1640806567). Each prop has its own mesh and embedded texture. Both plush detail levels use the ear and foot outlines fitted to the nursery photo, with SUPRA-Tex fleece and a Flint color correction on the blue shorts. The chair, table, and plant came from separate local runs of Flint’s `picture-world generate --provider sam3d`.

A monocular depth estimate guided the relative layout. A **32 cm seated plush** established the approximate metre scale. The parent mesh surface under each child’s pivot set its resting height. Flint uses a simple collision box per prop and bounds around the floor. The wall art uses a section of the source image. The shell, floor and rug are authored. Hidden surfaces are inferred from one photograph.

| Prop | Mask | Height | Near triangles | Far triangles | LOD distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wicker chair | 13 | 72 cm | 34,066 | 24,500 | 2.6 m |
| Seated plush | 14 | 32 cm | 39,588 | 18,210 | 1.7 m |
| Side table | 20 | 46 cm | 10,736 | 4,938 | 2.4 m |
| Potted plant | 12 | 29 cm | 46,294 | 34,500 | 1.6 m |

Each GLB uses a base-centred pivot and Y-up coordinates. Placement, proxy dimensions, filenames and LOD distances are in [the scene manifest](assets/scene.json). Each switch has 12 cm of hysteresis on either side of its distance. Flint’s ACVD QEM tool retained more triangles on the chair and plant to preserve their texture coordinates.

## Review

[Chair and plush](review/chair.jpg) · [Table and plant](review/table.jpg) · [Plush front](review/plush-front.png) · [Plush side](review/plush-side.png) · [Verification data](review/verification.json)

The verification data records near/far triangle counts, two-view render differences, sampled surface distances in metres, and the vertical gap between each asset base and its support at the pivot. The render and distance comparisons measure simplification against the detailed mesh. The photo provides one observed viewpoint.

## Material authoring example

The `materials/plush` and `materials/plant` folders contain masked crops of the source photo and estimated orthographic cameras for the packaged meshes. These are photo-color references and can retain shadows. The plant’s example metallic–roughness texture uses two authored finishes for the pink pot and green foliage. Run the examples from the repository root to export variants and compare the original and revised props under two lights.

```bash
scene=examples/sketches/sam3d_kidsroom
python3 tools/flint_cli.py picture-world material --source "$scene/assets/plush.glb" \
    --transfer detail --reference "$scene/materials/plush/reference.json" --metallic 0 --roughness .96 \
    --review --out build/plush-material-review
python3 tools/flint_cli.py picture-world material --source "$scene/assets/plant.glb" \
    --transfer detail --reference "$scene/materials/plant/reference.json" --mr-atlas "$scene/materials/plant/mr.png" \
    --metallic 0 --roughness 1 --review --out build/plant-material-review
```

### Selective hidden-color correction

With the prepared material GLBs above and matching SUPRA-Tex exports, run these examples in the material authoring Python environment. Both commands generate front, side and back comparisons under two lights and export the detailed and LOD1 models. See the [provider input and mask workflow](../../../tools/asset_authoring/README.md#correct-the-color-of-a-selected-fabric-or-finish) to generate a donor for your own mesh.

```bash
scene=examples/sketches/sam3d_kidsroom
flint picture-world hidden-back --source build/plush-material-review/asset.glb \
    --regions "$scene/materials/plush/regions.png" --color-mask "$scene/materials/plush/shorts-mask.png" \
    --supra-glb build/hidden-back/supra-plush.glb --lod "$scene/assets/plush-lod1.glb" \
    --review --out build/plush-fabric-review

flint picture-world hidden-back --source build/plant-material-review/asset.glb \
    --height-split .585 --color-mask "$scene/materials/plant/pot-mask.png" \
    --supra-glb build/hidden-back/supra-plant.glb --lod "$scene/assets/plant-lod1.glb" \
    --review --out build/pot-finish-review
```

The plush region IDs group colors from the visible front by their location on the mesh. Its feathered shorts mask excludes the outer feet. The plant uses a height split between pot and foliage and a soft mask along the pot rim. Both examples use 512 × 512 UV maps.
