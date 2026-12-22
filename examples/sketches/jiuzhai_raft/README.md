# Jiuzhai · Bamboo raft

[Original footage by LanFeng](https://x.com/YFeng2022/status/2129555894660899090) · [Post shared by Kairoth](https://x.com/BilalGreyrat/status/2129837768691892279)

Open `output/jiuzhai-raft/lake.html` directly in a WebGL 2 browser. It contains the meshes, textures and camera tracks and works offline. Select a view, drag for parallax and scroll or pinch to zoom. **Match camera** restores the recorded framing. **Orbit raft** opens the separately modeled boat, with a turntable and retractable rain cover. **Save this GLB** exports the selected asset with its named parts.

## What the footage establishes

Four independent, camera-local reconstructions cover the approach at 0 seconds, the bamboo deck at 20 seconds, the rain shelter at 79 seconds and the cormorant at 98 seconds. The camera plate for each is the 2556 × 1074 center crop of the 2556 × 1218 recording, excluding its top and bottom controls. Reference lighting is baked into the visible surfaces. Camera intrinsics and depth are monocular estimates. No physical scale measurement was available.

The untouched picture-world exports in `output/jiuzhai-raft/{reach,raft,cormorant,rain}/` include their source camera, predicted depth, coverage manifest and a shifted-camera render. In the editable scene GLBs, foreground and landscape triangles have separate names. Sky and gaps at depth steps have their own inferred backing geometry. Dragging reveals areas the camera never observed. These four scene fragments have independent coordinate systems.

The separate orbit model is a 5.62 m reconstruction in estimated proportions, authored in Mojo. Its sixteen mesh groups include the bamboo floats, transverse spars, lashings, open creel, cape tiers, cut fringe, hat, cormorant, lantern and shelter. The figure's face, underside and other hidden surfaces are artistic estimates. The lashings have a twisted three-ply profile, and the horizontal basket reeds alternate over and under thirty uprights. The two fit checks measure the perch and creel against the finished raft.

**Drift** in the cormorant and rain views follows a short camera track estimated from footage by matching image features to the reconstructed surface. The approach and side deck use a subtle synthetic drift because the reference camera moves out of those surfaces too quickly. In Drift mode, the shallow water refracts the lakebed and casts moving bands of light. The rain view adds expanding surface ripples. The viewer opens paused at each recorded camera.

## Verification

Desktop WebGL framebuffer comparison against the cropped references, bilinearly resized to the displayed canvas. Values are mean absolute differences per RGB channel in 8-bit levels. The last column comes from the raw surface renderer before filling depth edges.

| View | Browser RGB error out of 255 | Raw source-view coverage |
| --- | ---: | ---: |
| Lake approach | 0.99 | 93.1% |
| Bamboo raft | 0.62 | 94.7% |
| Cormorant | 0.68 | 95.7% |
| Rain shelter | 0.44 | 85.8% |

Two intermediate camera poses at 98.5625 s and 79.5625 s were withheld from tracking. Their projected framebuffer errors were 9.47 and 4.92 respectively, including water, rain and recorded overlay changes. The source-camera measurements test appearance. The intermediate views also expose errors in depth and motion.

## Run in native Flint

From the repository root:

```bash
bash tools/flint.sh sketch examples/sketches/jiuzhai_raft/main.mojo --release
FLINT_RAFT_VIEW=craft bash tools/flint.sh sketch examples/sketches/jiuzhai_raft/main.mojo --release
```

Use `FLINT_RAFT_VIEW=reach|raft|cormorant|rain|craft`. Set `FLINT_RAFT_SHELTER=1` to deploy the mat in the native craft view. The native entry point adapts glTF coordinates to Vulkan and uses an unlit material for the captured appearance. Native and browser display transforms differ.

## Rebuild the assets

The four camera plates come from the timestamps above. Use the Flint picture-world skill on each cropped PNG with `--stride 2` and its default uncalibrated mode. Supply the resulting folders to `prepare.py`. The capture pipeline uses NumPy and Pillow. Camera tracking also uses OpenCV.

```bash
sketch=examples/sketches/jiuzhai_raft
python3 "$sketch/prepare.py" output/jiuzhai-raft "$sketch"
python3 "$sketch/track.py" original-2556x1218.mp4 output/jiuzhai-raft "$sketch/tracks.json"
python3 "$sketch/craft_atlas.py"
.pixi/envs/default/bin/mojo build "$sketch/craft.mojo" -I src -I tests -O3 --fp-mode contract=off --Werror -o build/jiuzhai-craft
build/jiuzhai-craft
python3 "$sketch/bundle.py" output/jiuzhai-raft/lake.html
```
