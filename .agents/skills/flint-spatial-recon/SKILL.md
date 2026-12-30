---
name: flint-spatial-recon
description: Pure-Mojo real-time 3D spatial streaming, metric monocular video depth, point-cloud/TSDF geometry reconstruction, and dual-distance multi-material SDF cutaway metrology (`flint uspace`, `flint depthpro`, `flint open3d`, `flint sections`; Studio MCP v2 `ml.uspace_stream`, `ml.depth_pro2`, `mesh.open3d_geom`, `cad.sections_sdf`).
---

# Flint Spatial Reconstruction, Metric Depth & Cutaway Metrology (`flint-spatial-recon`)

Use this skill for real-time 3D video-to-voxel/Gaussian streaming, metric monocular video depth estimation, point-cloud registration & TSDF meshing, or precision multi-material SDF cutaway metrology.

## Engine Subsystems, CLI & Studio MCP v2

| Capability | CLI Command | Studio MCP v2 Tool | Pure-Mojo Module |
|---|---|---|---|
| **Causal Dual-Stream Spatial Fusion & StreamLink** (`Uspace` parity) | `flint uspace <stream\|fusion\|qa\|all> [--dir DIR]` | `ml.uspace_stream` | [uspace_stream.mojo](file:///home/user/flint-unified/src/flint/ml/uspace_stream.mojo) |
| **Metric Monocular Video Depth, Median FOV Lock, Buffered/Causal-KV Stream & 16-bit/PLY Export** (`Depth Pro 2` parity) | `flint depthpro <fov\|streaming\|quant16\|all> [--dir DIR]` | `ml.depth_pro2` | [depth_stream_pro.mojo](file:///home/user/flint-unified/src/flint/ml/depth_stream_pro.mojo) |
| **33-D FPFH, Huber/Tukey Symmetric-ICP, Multi-Way PoseGraph, 8-View TSDF Surface-Nets, OBB/SOR/RANSAC/DBSCAN/Taubin** (`Open3D` parity) | `flint open3d <icp\|posegraph\|tsdf\|filters\|all> [--dir DIR]` | `mesh.open3d_geom` | [open3d_geom.mojo](file:///home/user/flint-unified/src/flint/procedural/open3d_geom.mojo) |
| **Dual-Distance Multi-Material SDF Cutaways, 8192-Sample 1D/Polar Metrology, Slice `.ppm` & NRRD0005** (`Sections` parity) | `flint sections <bearing\|filter\|baseball\|all> [--dir DIR]` | `cad.sections_sdf` | [sections_sdf.mojo](file:///home/user/flint-unified/src/flint/procedural/sections_sdf.mojo) |

## Verification Gate
- Verify `0` overlap across multi-material SDF solids (`sections`), SE(3) registration convergence (`open3d`), temporal FOV lock & zero sky-clip artifacts (`depthpro`), and streaming causal invariants (`uspace`).
