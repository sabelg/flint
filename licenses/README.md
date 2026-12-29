# Third-party notices

- `src/flint/ml/motionbricks.mojo` is a Mojo port of parts of NVIDIA MotionBricks
  (https://github.com/NVlabs/motionbricks): the SOMA pose contract, input encoding, output
  decoding and endpoint correction. Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES,
  source code licensed under Apache-2.0 — see `motionbricks-LICENSE.txt`.
- Flint does not include the MotionBricks models or motion clips. The ONNX models are under the
  NVIDIA Open Model Agreement; the sample motions under the NVIDIA Sample Data Evaluation
  License, which allows internal evaluation only, with no redistribution.

## Kimodo

The native SOMA feature decoding and diffusion sampler follow NVIDIA Kimodo, copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. See `kimodo-LICENSE.txt` for its Apache-2.0 source license. The separate model installer downloads the [SOMA model conversion](https://huggingface.co/KitsuMate/Kimodo-SOMA-RP-v1.1-ONNX) and the [LLM2Vec conversion built with Meta Llama 3](https://huggingface.co/KitsuMate/Llama-3-LLM2Vec-MNTP-Supervised-ONNX). The model cards link their respective terms and source revisions.

## Body capture

The offline RTMPose converter rewrites a user-supplied ONNX graph. The MotionBERT converter imports DSTformer from a user-supplied upstream checkout and reads the H36M fine-tuned checkpoint. Prepared weights live in the user's cache. Review the upstream terms for each checkpoint and dataset before distributing a model. [RTMPose project](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) · [MotionBERT project and license](https://github.com/Walter0807/MotionBERT)

## HY-Motion Lite

The preparation tools import the upstream Hunyuan model definitions and read locally obtained Lite, Qwen3-8B and CLIP-L weights. The generated inference graphs, packed text weights and prompt cache live outside the repository. Review each project's terms for the intended use. [Tencent HY-Motion source and license](https://github.com/Tencent-Hunyuan/HY-Motion-1.0) · [HY-Motion weights](https://huggingface.co/tencent/HY-Motion-1.0) · [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) · [CLIP-L](https://huggingface.co/openai/clip-vit-large-patch14)

## TRELLIS.2

Flint's structure decoder and flow sampler implement the published Microsoft TRELLIS.2 algorithms. The Microsoft MIT notice is in [trellis2-LICENSE.txt](trellis2-LICENSE.txt). The decoder reads the original, separately distributed [TRELLIS-image-large structure checkpoint](https://huggingface.co/microsoft/TRELLIS-image-large). Tests include a latent and an occupancy mask for a synthetic hollow cube. The native DINOv3 encoder loads a separately supplied [Meta ViT-L/16 checkpoint under the DINOv3 license](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). The repository ships no TRELLIS or DINOv3 model weights.

## GEM-X & SOMA-X

- `src/flint/ml/gemx.mojo` ports the inference path of NVIDIA GEM-X
  (https://github.com/NVlabs/GEM-X, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES,
  Apache-2.0, see `gemx-LICENSE.txt`): the native77 crops and heatmap decoding, box smoothing,
  the Motion conditions and attention window, the SOMA output decoding, camera translation and
  world rollout. Its 6-D rotation decoding follows PyTorch3D (BSD-3-Clause, as credited in the
  GEM-X `ATTRIBUTIONS.md`). The crops reproduce the arithmetic of OpenCV's
  `getAffineTransform` / `warpAffine` (Apache-2.0); no OpenCV code is included.
  `tools/gemx/export.py` and `tools/gemx/reference.py` import a local GEM-X checkout.
- The SOMA joint names, hierarchy and T-pose joint orientations in `gemx.mojo` come from
  SOMA-X (`SOMA_neutral.npz`, https://huggingface.co/nvidia/soma-x, Apache-2.0, see
  `soma-x-LICENSE.txt`).
- Flint does not include the GEM-X weights or the converted graphs. The checkpoints
  (https://huggingface.co/nvidia/GEM-X) are under the NVIDIA Open Model License, which allows
  commercial use. Both image encoders inside `gemx_vitpose.onnx` and `gemx_pose.onnx` are Meta
  DINOv3 ViT-H/16+ backbones under the DINOv3 License (commercial use allowed; redistribution
  must carry that licence, and its trade-control and prohibited-use terms apply).
- GEM-X's YOLOX person detector is not ported and must not be added: its weights are trained on
  the Human-Art dataset, which is licensed for non-commercial use only. Person boxes come from
  the caller's detector or from `Gemx.track` (keypoint tracking from a first-frame box).

## Hi3D v1.0

Flint ports the 512³ inference pipeline from [Hi3D v1.0, revision 13657ad](https://github.com/hi3d-official/Hi3Dv1.0/tree/13657ad09afaa92e350b461a1cd66399e44a59c4) to Mojo. The sparse operators, vision encoders, flow solver, decoder and mesh extraction were adapted for Flint’s CPU runtime. The original [license](hi3d/LICENSE), [notice](hi3d/NOTICE), [author credits](hi3d/AUTHORS), [third-party notices](hi3d/THIRD_PARTY_LICENSES.md) and [FlexiCubes license](hi3d/FlexiCubes-LICENSE.txt) accompany the port. Users supply model weights separately.

## UltraTex

The FLUX.2 multi-view inference port follows UltraTex revision a726678f3f3631fe2c5e3d1fb4597114784c7a8b. The port adapts the SLA team's block-sparse attention and Black Forest Labs' FLUX.2 architecture. [UltraTex source and MIT notice](ultratex/LICENSE) · [SLA Apache-2.0 license](ultratex/SLA-LICENSE.txt) · [FLUX.2 source license](ultratex/FLUX2-LICENSE.md)

Model weights are obtained separately. The Klein Base 9B checkpoint is subject to Black Forest Labs' FLUX non-commercial license. The regression fixtures contain synthetic test weights. [Klein Base 9B model card and license](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) · [UltraTex adapters and decoder](https://www.modelscope.ai/models/Yibo-Zhang/UltraTex) · [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)

## Direct3D-V3

`src/flint/ml/direct3d_v3.mojo`, `src/flint/ml/direct3d_v3_dit.mojo`, and `src/flint/ml/direct3d_v3_sparse.mojo` are pure-Mojo ports of the Direct3D-V3 latent-free sparse voxel diffusion pipeline (`SparseDiT`, `PixelAttentionDecoder`, shifted-window sparse attention, and x0-prediction sampler; [wushuang98/Direct3D-V3](https://github.com/wushuang98/Direct3D-V3)), licensed under the **MIT License**. Flint does not bundle Direct3D-V3 model weights; users obtain external `.safetensors` checkpoints separately and tests use deterministic synthetic weights.

## VecShape

`src/flint/ml/vecshape.mojo` is a pure-Mojo port of the VecShape single-image coarse 3D mesh generator (`VecSetDiT`, Euler velocity-prediction sampler, Fourier embedder, and `GeoDecoder`; [DreamTechAI/VecShape](https://github.com/DreamTechAI/VecShape)), licensed under the **MIT License**. Flint ships no VecShape pretrained weights; users supply `.safetensors` checkpoints externally and tests initialize synthetic weights.

## MIKU

`src/flint/ml/miku.mojo` is a pure-Mojo port of MIKU's surface UV and PBR texturing algorithms (`MaxRects` UV chart `AutoPack`, multi-view depth/grazing-angle `ViewSamplingPlan` baking, and 3D seam-aware UV inpainting; [DreamTechAI/MIKU](https://github.com/DreamTechAI/MIKU)), licensed under the **Apache-2.0 License**. No C++/CUDA/OpenCV/pybind11 wrappers or external weights are bundled.

## BLIP-3D

`src/flint/ml/blip3d_cond.mojo` implements a clean-room pure-Mojo unified text, single-image, and unposed multi-view conditioning connector following the BLIP-3D architecture (`arXiv:2612.04855`). **Important licensing notice**: external BLIP-3D pretrained checkpoints are licensed under **CC-BY-NC-4.0 (non-commercial use only)** (`BLIP3D_CHECKPOINT_LICENSE = "CC-BY-NC-4.0"`, `BLIP3D_COMMERCIAL_SAFE = False`). No external BLIP-3D weights are bundled with Flint; verify compliance with CC-BY-NC-4.0 before loading external checkpoints.

## webgpu-virtual-mesh

`src/flint/assets/virtual_mesh_dag.mojo`, `src/flint/assets/virtual_mesh_pack.mojo`, and `src/flint/render/virtual_mesh_stream.mojo` are 100% pure-Mojo clean-room adaptations of the Nanite-style virtual-mesh pipeline from [ericflo/webgpu-virtual-mesh](https://github.com/ericflo/webgpu-virtual-mesh) (Apache-2.0 License): alternating-boundary cluster-group DAG construction with 3-point degree-2 FEM $L^2$ normal projection, Skilling 3D-Hilbert cluster packing into 4 KB-aligned `.flvm` byte-range containers with 14-bit quantized positions and octahedral `snorm8x2` normals, and bounded 4 KB LRU streaming with 2-bit ghost-bypass 1-pixel cut evaluation. No JavaScript/WebGPU/Rust/C++ dependencies are bundled.

## open-3d-skills

`src/flint/studio/render_reel.mojo`, `src/flint/studio/exploded_view.mojo`, `src/flint/studio/motion_prep.mojo`, and `.agents/skills/flint-3d-reel/SKILL.md` are 100% pure-Mojo clean-room adaptations of workflows and techniques from [Moh4696/open-3d-skills](https://github.com/Moh4696/open-3d-skills) (MIT License): 4-pass 3D product render reels and reference beat-sheet analysis, staged exploded-view mechanical explainers with x-ray shells, section cuts and non-overlapping side-margin leader-line callouts, edge-unmixing chroma-plate alpha keying with Safari-compatible stacked-alpha packing, and pairwise loop-point seam detection. No Node/Three.js/OpenCV/Playwright/FFmpeg dependencies are bundled.

## clever-wasm

`src/flint/wasm_jit/` (`types.mojo`, `exec_mem.mojo`, `arm64.mojo`, `x86_64.mojo`) and the native W^X JIT integration in `src/flint/app/mod_sandbox.mojo` are 100% pure-Mojo clean-room implementations whose single-pass WebAssembly 2.0 JIT architecture is inspired by [cleverlang/clever-wasm](https://github.com/cleverlang/clever-wasm), licensed under the **Apache License, Version 2.0 with LLVM Exceptions**. No upstream code, C/C++ wrapper libraries, or external JIT runtimes are bundled.

## SmartImposter

`src/flint/render/octa_impostor.mojo`, `src/flint/procedural/fluvial_erosion.mojo`, and `src/flint/procedural/forest_succession.mojo` are 100% pure-Mojo clean-room adaptations of algorithms from [SamG-Coder/SmartImposter](https://github.com/SamG-Coder/SmartImposter) (MIT License): hemi-octahedral parallax impostor baking (albedo+AO, normal+spread, depth+coverage) with finite-shell ray-marching and coherent stochastic LOD dissolve, Braun & Willett (2013) / Cordonnier et al. (2016) priority-flood tectonic uplift & implicit stream-power fluvial erosion with Chaikin river extraction, and 8-biome seed-dispersal forest succession. No Rust, C++, or NVIDIA NGX/DLSS SDK dependencies are bundled.

## MapAnything

`src/flint/ml/map_anything_geom.mojo`, `src/flint/ml/map_anything_gpu.mojo`, and `src/flint/ml/map_anything_net.mojo` are 100% pure-Mojo 1.3 + MAX 26.8 GPU clean-room implementations of **MapAnything** (universal feed-forward multi-view metric 3D reconstruction: DINOv2 encoder, optional geometric modality encoders, Multi-View Alternating-Attention Transformer with 2D RoPE/QK-Norm & global metric scale token, factored DPT/Pose/Scale heads, closed-form pinhole intrinsics recovery, edge/multi-view consistency masking, and COLMAP/`sfm_io`/PLY export) inspired by [facebookresearch/map-anything](https://github.com/facebookresearch/map-anything), licensed under the **Apache License, Version 2.0** (commercial-safe pretrained weights: `facebook/map-anything-apache`, Apache-2.0; note that `facebook/map-anything` is CC-BY-NC-4.0). Flint bundles no external checkpoints; users supply `.safetensors` weights externally and tests use deterministic seeded weights.

## Google GNM (Generative aNthropometric Model)

`src/flint/ml/gnm_math.mojo`, `src/flint/ml/gnm_gpu.mojo`, `src/flint/ml/gnm_shape.mojo`, `src/flint/ml/gnm_openxr.mojo`, and `src/flint/ml/gnm_predict.mojo` are 100% pure-Mojo 1.3 + MAX 26.8 GPU clean-room implementations of the **GNM Ecosystem** (`GNM Head` v3.0/v4.0, `DeformationRig` helper twist joints, UDIM tiles 1001–1007, CVAE semantic samplers, `OpenXR-68` conversion + `EyeLookConverter`, and `GNM Prediction` GLR/GMR/PnP/First-Order Fitter) inspired by [google/GNM](https://github.com/google/GNM), licensed under the **Apache License, Version 2.0** (commercial use permitted). Flint bundles no external GNM checkpoints; users supply `.npz` / `.onnx` model files externally and tests use synthetic anatomical head meshes.

## Pascal Editor (Scan-to-BIM & Local-First BIM MCP)

`src/flint/bim/graph.mojo`, `src/flint/bim/scan_to_bim.mojo`, `src/flint/bim/mcp_server.mojo`, and `.agents/skills/flint-scan-to-bim/SKILL.md` are 100% pure-Mojo 1.3 clean-room implementations of a living semantic building graph (43 AECO/MEP/Scan node types), honest provenance tiers (`measured`/`inferred`/`unknown`/`proposed`), attributable reversible scene authority, Scan-to-BIM extraction over MapAnything point clouds, IBC/MEP clash validation, IFC4X3/OBJ export, and a local-first MCP JSON-RPC 2.0 server, inspired by [pascalorg/editor](https://github.com/pascalorg/editor) (MIT License). No TypeScript, React, Three.js, or Node dependencies are bundled.

## Prisma

`src/flint/prisma/`, `examples/prisma/` and the dielectric Fresnel in `src/flint/render/aaa_pathtrace.mojo` are Mojo adaptations of [Mdx2025/prisma-render](https://github.com/Mdx2025/prisma-render), Copyright 2026 MDX, under Apache-2.0. See `prisma-LICENSE.txt` and `prisma-NOTICE.txt`. Flint changed the language, the kernels, the viewer and the file handling. `examples/prisma/studio.hdr` is [Brown Photostudio 02](https://polyhaven.com/a/brown_photostudio_02) by Sergej Majboroda, CC0.
