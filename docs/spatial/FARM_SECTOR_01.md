# Farm Sector 01: first real reconstruction (capture of 27 December 2026)

Status on 28 December 2026. Everything below was produced from the 90 original MARK II photographs; nothing is synthetic. Originals were only read.

## Where things are

| What | Path |
|---|---|
| Originals (read-only) | `/home/user/FlintCaptures/farm-sector-01/capture-2026-12-28/originals/mark-ii/` |
| Capture root for generated data | `/home/user/FlintProjects/farm-sector-01/capture-2026-12-28/` (`$R` below) |
| Manifest, SHA-256 list, contact sheets, previews | `$R/inventory/` |
| Registration attempts (all kept) | `$R/global` (ODX baseline), `$R/colmap` to `$R/colmap-05` |
| Global model used | `$R/global-colmap/` (`sparse-enu`, `dense/fused.ply`) |
| Rasters and detections | `$R/rasters/` |
| Scene database and viewer assets | `$R/scene/scene.db`, `$R/scene/assets/` |
| Products | `$R/scene/products/` (inventory CSV/JSON, quality report, contours, drainage, one PLY per entity) |
| Viewer screenshots | `$R/scene/screenshots/` |
| Code | `tools/spatial/` on `feature/spatial-twin-20261225` |

## Pipeline

1. `inventory.py`, `contact_sheets.py`: validate, hash, read metadata, previews.
2. COLMAP (existing CUDA build): features, exhaustive matching, mapping. `gps_merge.py`, `bridge_models.py`, `merge_models.py` are the tools written while investigating the split camera network.
3. `$R/global-colmap/run.sh`: GPS similarity alignment, undistortion, PatchMatch stereo, fusion. Resumable by stage markers.
4. `rasters.py`: surface model, terrain model with provenance, orthophoto.
5. `detect.py`: plants and vegetation from the orthophoto, rows from observed positions.
6. `build_scene.py`: entity database, observations, per-entity points, terrain products, viewer assets.
7. `studio/server.py`: Flint Spatial Studio on loopback port 8795.

## Results

- 90 photographs received, 90 decode fully, none truncated. Two MP4 files ignored and untouched. No source-side checksums exist, so equality with the memory card is not established.
- The set is a freehand flight, not a mapping mission: 13 ground photographs before take-off (people present), 8 during the climb, 4 of distant scenery, 18 nadir at about 57 to 90 m, 39 low obliques, 8 nadir at about 165 to 240 m. The 21 full-resolution files carry gimbal and height-above-ground tags; the 69 files at 5472x3076 carry GPS only.
- 72 photographs were given to registration. 40 register in one tie-point-connected model (0.99 px mean reprojection error, 54,253 points). 24 low obliques register in a second model that shares no triangulated points with the first; it is placed by GPS only. 8 are unregistered (7 climb photographs, MAX_0075).
- Self-calibrated focal length for the 5472-pixel files is 6,250 px. The pixel pitch in the full-resolution EXIF (15,875 px per inch, 10.6 mm lens) gives 6,625 px for a 1:1 crop, so the two agree to 6%. The ODX baseline solved 4,456 px and merged five partial models by GPS; it is kept but not used.
- Dense cloud: 5,532,377 points. Mapped area about 1.05 ha; 65% of the ground is directly observed, 32% interpolated, 3% inferred. Relief 18.2 m.
- 209 entities: 68 probable lemon trees in 10 provisional rows (observed spacing 5.43 m), 120 unclassified small plants, 5 trees, 3 shrubs, 1 ground-vegetation patch, and 12 operator-annotated objects (water tank, IBC tote, two hose lines, two tracks, erosion gully, vehicle, debris). No fence, post, wall, rock or building was identified inside the mapped area.
- 172 entities own dense points (49,448 points in total) and can be hidden, removed and restored visually. 139 are flagged as needing additional capture.

## Limits

- Scale and position come from drone GPS (1.5 m mean fit). No RTK, no ground control, no tape measurement. Lengths may be off by a few percent; heights by decimetres.
- No tree is confirmed as lemon. Lattice position is the evidence; species needs closer photographs or a person on site.
- Per-tree geometry is the tree's share of the global dense cloud (typically 50 to 400 points for a sapling 0.3 to 1 m across). No object has been reconstructed independently or refined.
- Gaussian splatting was not attempted in this pass.
- The low-oblique model is not fused with the main model.
- Segmentation is colour-based on the orthophoto. No learned detector is installed in a usable environment on this machine, and none was downloaded.

## Run and test

```
systemctl --user status flint-spatial-studio          # running service
systemd-run --user --unit=flint-spatial-studio --property=Restart=on-failure \
  --working-directory=/home/user/flint-spatial \
  /home/user/.local/share/flint-platform-env/bin/python -B tools/spatial/studio/server.py \
  /home/user/FlintProjects/farm-sector-01/capture-2026-12-28/scene --port 8795 \
  --three /home/user/FlintProjects/vendor/three

python -m unittest tools/spatial/test_model.py tools/spatial/test_scene.py
FLINT_PLAYWRIGHT=<playwright-core> node tools/spatial/studio/test_studio.mjs
```

From the MacBook: `ssh -N -L 127.0.0.1:8795:127.0.0.1:8795 user@100.73.237.104`, then http://127.0.0.1:8795/.

## Next field mission

1. Fly a planned double-grid nadir mission over the whole sector at one height (40 to 50 m), 80% forward and 70% side overlap, then one oblique orbit at about 45 degrees. Use the full-resolution photo mode so every file carries gimbal and height tags.
2. Shutter 1/500 s or faster; avoid the fixed 1/60 s used for the first 21 photographs.
3. Lay out at least five ground targets and tape-measure three distances between them (two along rows, one across), plus the water tank diameter. This turns relative measurements into checked ones.
4. For three or four chosen trees (for example LEMON-R05-T006), walk a full circle with the iPhone at two heights, 20 to 30 photographs each, with a scale bar on the ground.
5. Walk the boundary with the drone low and oblique so fences and posts become visible.
