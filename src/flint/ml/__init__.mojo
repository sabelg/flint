"""Flint machine-learning runtime (`flint.ml`): a pure-Mojo ONNX loader and CPU/GPU interpreter.

  - `tensor`: dense float32 / integer tensors, zero-copy views of mmapped weights
  - `protobuf`: the protobuf wire-format reader the loader uses
  - `ops`: operator kernels (SIMD + JobPool matrix products, 1-D convolution, reductions)
  - `fast`: parallel SIMD element-wise / gather / layer-norm kernels and fused attention
  - `gpu`: MAX GPU matrix products (split-K and 128x128 tiled SGEMM), sparse-conv gather-GEMM
    and fused attention (including wide head dims up to 512)
  - `onnx`: `OnnxModel.load(path)` (initializers inline or in external-data side files),
    `set_input`, `run`, `output`; plans attention and gather-GEMM fusions at load
  - `ops_ext`, `ops_more`, `ops_conv2d`, `ops_image`: extended ONNX ops (op codes 60..94)
  - `opt`: OPT decoder with a beam-aware KV cache
  - `safetensors`, `npz`, `torch_pt`: memory-mapped `.safetensors`, `.npz`, and `.pt` readers
  - `kimodo`, `kimodo_text`, `kimodo_bvh`: text-conditioned SOMA motion generation and export
  - `trellis2_image`, `trellis2_dino`, `trellis2_flow`, `trellis2`, `trellis_clip`, `trellis_text`, `text_3d_pipeline`: TRELLIS.2 reference image & text-to-3D generation
  - `hi3d`, `hi3d_image`, `hi3d_gpu`: image- and mesh-conditioned Hi3D 512³ geometry refinement
  - `vecshape`: VecShape single-image VecSetDiT + velocity sampler + GeoDecoder coarse mesh generator (stage-1 feeder for `direct3d_v3`)
  - `direct3d_v3`: commercial-safe Direct3D-V3 latent-free native-voxel SparseDiT refinement, sparse marching cubes & hole filling
  - `triposg`, `triposg_gpu`, `triposg_dino`: TripoSG single-image 3D mesh generation
  - `miku`: Apache-2.0 MIKU MaxRects UV AutoPack, reusable multi-view PBR SamplingPlan & 3D vertex-graph UV inpainting
  - `ultratex`, `ultratex_gpu`, `ultratex_vae`, `ultratex_mesh`, `ultratex_pipeline`: six-view FLUX.2 material generation and projection onto Hi3D meshes
  - `motionbricks`: the MotionBricks motion-inbetweening runtime on top of `OnnxModel`
  - `gemx`: GEM-X monocular video to whole-body SOMA motion (keypoints, pose tokens, Motion transformer, BVH / `NativeAnimation` clips)
  - `rgbmocap`: commercial-safe, backend-agnostic RGBMocap pipeline (multi-person IoU tracking, GEM-X bridge, demo SOMA-77 take generator, BVH & `NativeAnimation` export)
  - `unirig`, `unirig_skin`, `unirig_rig`, `magicarticulate`, `magicarticulate_mesh`, `make_it_animatable`, `gen_character`: automatic character rigging, articulation, skinning, and end-to-end character generation
  - `moonshine`, `moonshine_gpu`, `moonshine_audio`, `moonshine_tokenizer`: Moonshine v2 streaming speech-to-text
  - `llm`: small-LLM runtime for NPC dialogue and behaviour choice (Qwen3, SmolLM3 from safetensors; int8 / int4 weights; grammar-constrained BehaviorTree actions)
  - `phonemize`, `kokoro`: English G2P and Kokoro-82M TTS (`KokoroTTS.load(dir).say(text, voice)`)
  - `diffusion`, `marigold`, `migan`, `realesrgan`: latent diffusion, StableMaterials / MatFuse PBR synthesis, Marigold-Normals v1.1, MI-GAN inpainting, and Real-ESRGAN x4 super-resolution
  - `audio2face`: NVIDIA Audio2Face-3D v2.3 speech -> ARKit-52 blend shapes
  - `magenta_rt`, `musiccoca`, `audio_codec`, `audio_codec_gpu`, `jax_random`: Magenta RealTime 2 streaming music
  - `metatron`: NVIDIA Metatron-v1 G1 humanoid controller on `flint.physics.mjcf`
  - `siglip`: SigLIP 2 image / text embeddings and `AssetIndex` semantic search
  - `depth`: monocular depth / geometry (Depth Anything V2 / 3, MoGe-2)
"""

from flint.ml.rgbmocap import (
    MOCAP_BACKEND_GEMX,
    MOCAP_BACKEND_RTMPOSE_MBERT,
    MocapBackendInfo,
    MocapBBox,
    MocapTrack,
    MocapCameraPose,
    MocapFrame,
    MocapTake,
    bbox_iou,
    probe_mocap_backends,
    track_person_boxes,
    run_gemx_image_sequence,
    mocap_take_to_mb_clip,
    export_mocap_take_bvh,
    mocap_take_to_native_animation,
    generate_demo_mocap_take,
)
