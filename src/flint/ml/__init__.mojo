"""Flint machine-learning runtime (`flint.ml`): a pure-Mojo ONNX loader and CPU interpreter.

  - `tensor`: dense float32 / integer tensors, zero-copy views of mmapped weights
  - `protobuf`: the protobuf wire-format reader the loader uses
  - `ops`: operator kernels (SIMD + JobPool matrix products, 1-D convolution, reductions)
  - `onnx`: `OnnxModel.load(path)`, `set_input`, `run`, `output`
  - `kimodo`, `kimodo_text`, `kimodo_bvh`: text-conditioned SOMA motion generation and export
  - `trellis2_image`, `trellis2_dino`, `trellis2_flow`, `trellis2`: TRELLIS.2 reference image preparation and encoding, structure sampling and occupancy decoding
  - `hi3d`: image- and mesh-conditioned Hi3D 512³ geometry refinement on the CPU
  - `vecshape`: VecShape single-image VecSetDiT + velocity sampler + GeoDecoder coarse mesh generator (stage-1 feeder for `direct3d_v3`)
  - `direct3d_v3`: commercial-safe Direct3D-V3 latent-free native-voxel SparseDiT refinement, sparse marching cubes & hole filling
  - `miku`: Apache-2.0 MIKU MaxRects UV AutoPack, reusable multi-view PBR SamplingPlan & 3D vertex-graph UV inpainting
  - `ultratex`: six-view FLUX.2 material generation and projection onto Hi3D meshes
  - `motionbricks`: the MotionBricks motion-inbetweening runtime on top of `OnnxModel`
  - `gemx`: GEM-X monocular video to whole-body SOMA motion (keypoints, pose tokens, Motion transformer, BVH / `NativeAnimation` clips)
  - `rgbmocap`: commercial-safe, backend-agnostic RGBMocap pipeline (multi-person IoU tracking, GEM-X bridge, demo SOMA-77 take generator, BVH & `NativeAnimation` export)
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
