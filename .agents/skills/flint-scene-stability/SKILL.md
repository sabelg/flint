---
name: flint-scene-stability
description: Reconstruct 3D humans (MHR skeleton + LBS) and 3D objects (MoGe + FlexiCubes) from single images and stabilize multi-object 3D scenes under physical gravity using Scene-Tree CEM optimization on MAX 26.8 GPU. Use for single-image 3D scenes, URDF generation, collision/floating repair, or simulation-ready layouts.
---

# Flint Scene Stability & Single-Image 3D (`flint-scene-stability`)

Turn casual single images into physically stable, simulation-ready 3D scenes and articulated 3D assets with zero Python/PyTorch/Isaac Gym dependencies.

## Workflow
1. **Single-Image 3D Assets (`src/flint/ml/sam3d_gpu.mojo` & `examples/flint_sam3d/`):**
   - GGUF v3 binary header inspection (`parse_gguf_header`).
   - SAM 3D Body: GPU DINOv3 patch+RoPE encoder + 22-joint **Momentum Human Rig (MHR)** blendshape & 4-bone LBS (`max_CPU_GPU_err = 0.0 m`).
   - SAM 3D Objects: Mask-conditioned MoGe depth + FlexiCubes iso-surface extraction (`silhouette_IoU = 1.0`).
   - Verify: `pixi run mojo -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_v5_sam3d_gpu.mojo`.
2. **Physical Scene Stabilization (`src/flint/physics/rest3d_gpu.mojo` & `examples/flint_rest3d/`):**
   - Build hierarchical Scene-Tree support edges (`floor`, `wall`, `on_top_of`, `mounted_on`).
   - Run parallel GPU CEM optimization (`optimize_scene_cem_gpu`, `5,120` candidates on GB10) to drive pairwise penetrations and support gaps to `0.0 m`.
   - Verify with rigid-body gravity drop (`-9.81 m/s²`) and export clean URDF (`export_scene_urdf`) + Binary GLB 2.0.
   - Verify: `pixi run mojo -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_v5_rest3d_gpu.mojo`.

## Quality Gate
- Post-stabilization penetration `< 0.5 cm`, support gap `< 0.5 cm`, post-drop gravity drift `0.0 cm`, `100%` objects stable.
