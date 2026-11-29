# Third-party notices

- `src/flint/ml/motionbricks.mojo` is a Mojo port of parts of NVIDIA MotionBricks
  (https://github.com/NVlabs/motionbricks): the SOMA pose contract, input encoding, output
  decoding and endpoint correction. Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES,
  source code licensed under Apache-2.0 — see `motionbricks-LICENSE.txt`.
- Flint does not include the MotionBricks models or motion clips. The ONNX models are under the
  NVIDIA Open Model Agreement; the sample motions under the NVIDIA Sample Data Evaluation
  License, which allows internal evaluation only, with no redistribution.
- `src/flint/ml/unirig.mojo`, `unirig_skin.mojo`, `unirig_rig.mojo` and `opt.mojo` port UniRig
  (https://github.com/VAST-AI-Research/UniRig, Copyright (c) 2025 VAST-AI-Research, MIT; see
  `unirig-LICENSE.txt`): the skeleton tokenizer and generation loop, the voxel-skin prior,
  mesh sampling, Point Transformer V3 serialisation (Pointcept, MIT, `pointcept-LICENSE.txt`) and the reskin step.
  `tools/unirig/export.py` converts the MIT-licensed checkpoints by importing a local UniRig
  checkout. The shape encoders inside those checkpoints come from Michelangelo (GPL-3.0), so the
  exported `unirig_skel_encoder.onnx` and `unirig_skin_global.onnx` are GPL-derived: Flint does
  not include them, and builds that redistribute Flint must not bundle them.
- `src/flint/ml/moonshine.mojo`, `moonshine_gpu.mojo`, `moonshine_audio.mojo` and
  `moonshine_tokenizer.mojo` implement Moonshine v2 streaming speech-to-text
  (https://github.com/moonshine-ai/moonshine, Copyright (c) 2025 Useful Sensors, Inc. dba
  Moonshine AI, MIT; see `moonshine-LICENSE.txt`). The code and every streaming model are MIT;
  only the repository's legacy non-English *non-streaming* models are under the non-commercial
  Moonshine Community License, and Flint does not target them. Flint does not include the
  weights: `Moonshine.load` reads a downloaded `moonshine-ai/moonshine-streaming-*` folder. The
  Mojo code is written from the model's math and checked against Hugging Face `transformers`
  (Apache-2.0) with `tools/moonshine/reference.py`, which imports it at verification time; no
  `transformers` code is copied.
- `src/flint/ml/llm/` (`flint.ml.llm`) is an original pure-Mojo implementation of the Qwen3 and
  SmolLM3 decoder architectures, written from the published model configs and checked against
  Hugging Face Transformers outputs (`tools/llm/reference.py`); it contains no code from either
  project. The byte-level BPE alphabet and split regex it reproduces come from GPT-2 / tiktoken
  and the models' `tokenizer.json`. Flint does not include any weights or tokenizer files: users
  download them from Hugging Face. Qwen3-0.6B and Qwen3-1.7B are Apache-2.0 (Copyright 2024
  Alibaba Cloud, `qwen3-LICENSE.txt`); SmolLM3-3B is Apache-2.0 (Hugging Face,
  `smollm3-LICENSE.txt`). Both allow commercial use and redistribution with the notice.
- `src/flint/ml/llm/embed.mojo` runs Qwen3-Embedding-0.6B (https://huggingface.co/Qwen/Qwen3-Embedding-0.6B,
  Apache-2.0 per its model card, Copyright 2025 Alibaba Cloud; the repository ships no LICENSE
  file, the terms are those of `qwen3-LICENSE.txt`) on Flint's own Qwen3 decoder; last-token
  pooling, the instruction format and MRL truncation follow the model card. Flint includes no
  weights. `tools/llm/embed_reference.py` imports sentence-transformers (Apache-2.0) and
  Transformers at verification time only; no code is copied.
- `src/flint/ml/llm/speculative.mojo` is an original implementation of speculative decoding as
  published by Leviathan et al. (2023) and Chen et al. (2023); the larger targets it was measured
  with, Qwen3-4B and Qwen3-8B, are Apache-2.0 (Alibaba Cloud) like Qwen3-0.6B / 1.7B. No EAGLE-3
  heads are used: the AngelSlim Qwen3 heads are Tencent releases (skipped under Flint's
  Tencent rule) and RedHatAI's Apache-2.0 `Qwen3-8B-speculator.eagle3` is trained partly on
  ShareGPT conversations of unclear provenance, so neither is supported or downloaded.
- `src/flint/ml/kokoro.mojo` runs Kokoro-82M (https://huggingface.co/hexgrad/Kokoro-82M,
  StyleTTS2 + iSTFTNet, Copyright (c) hexgrad, Apache-2.0 code, weights and voicepacks; see
  `kokoro-LICENSE.txt`) from the onnx-community ONNX export, also Apache-2.0. Flint includes only
  the token vocabulary; `tools/kokoro/fetch.sh` downloads the model and voices outside the repo.
- `src/flint/ml/phonemize.mojo` ports the English G2P logic of misaki
  (https://github.com/hexgrad/misaki, Copyright (c) hexgrad, Apache-2.0; see `misaki-LICENSE.txt`)
  and reads its Apache-2.0 gold/silver lexicons, which `fetch.sh` also downloads. Flint does not
  use espeak-ng (GPL-3.0): the fallback for unknown words is Flint's own letter-to-sound rule set.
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
- `src/flint/ml/make_it_animatable.mojo` ports the inference pipeline of Make-It-Animatable v1
  (https://github.com/jasongzy/Make-It-Animatable, Copyright (c) 2025 Zhiyang Guo, MIT; its point
  encoder follows 3DShape2VecSet, MIT; see `make-it-animatable-LICENSE.txt`): surface and hand
  re-sampling, the Hips frame, skin-weight clean-up and the rest-pose transforms.
  `tools/make_it_animatable/export.py` and `reference.py` import a local checkout. Flint does not
  include the weights or the converted graphs; the v1 checkpoints (Hugging Face
  `jasongzy/Make-It-Animatable`, `output/best/new/`) are Apache-2.0 per their model card, which
  allows commercial use. Provenance note: upstream trained them on characters rigged by Adobe
  Mixamo, samples of the 3DBiCar dataset, and started from a 3DShape2VecSet autoencoder
  pre-trained on ShapeNet; those datasets' own terms are not a licence on the weights, but
  check them if your use depends on training-data provenance. v2 is not ported: it needs the
  Hunyuan3D 2.1 ShapeVAE (Tencent Hunyuan Community License, territory-restricted).
- `src/flint/ml/triposg.mojo`, `triposg_gpu.mojo` and `triposg_mesh.mojo` run TripoSG
  (https://github.com/VAST-AI-Research/TripoSG, Copyright (c) 2025 VAST-AI-Research and
  contributors, MIT; see `triposg-LICENSE.txt`). The code and the VAST-AI/TripoSG weights are MIT.
  Its image encoder is Meta's DINOv2-L (Apache-2.0, `dinov2-LICENSE.txt`). Flint does not include
  any weights: `TripoSG.load` reads a downloaded Hugging Face folder. The Mojo code is written from
  the model's math and checked against the upstream PyTorch modules with
  `tools/triposg/reference.py`, which imports a local TripoSG checkout and Hugging Face
  diffusers / transformers (Apache-2.0) at verification time only.
- TripoSG's NOTICE says parts of its Python code derive from HunyuanDiT and FlashVDM, which are
  under Tencent Hunyuan community licences that exclude the EU, UK and South Korea. Flint copies
  none of that code: the DiT is implemented from the architecture, the coarse-to-fine SDF
  extraction is Flint's own (a MISE-style refinement of cells near the surface), FlashVDM's top-k
  attention is not used, and the marching cubes builds its polygons by walking cube faces
  rather than from a lookup table.
- TripoSG's default background remover, BRIA RMBG-1.4, is non-commercial ("bria-rmbg-1.4"
  licence) and is not used or downloaded. Flint uses the image's alpha channel when it has one,
  otherwise it keys out a plain background. A permissive learned matting model (BiRefNet: MIT
  weights) could replace this later.
- `src/flint/ml/diffusion/` (`flint.ml.diffusion`) is an original pure-Mojo latent-diffusion
  stack: UNet, KL / VQ autoencoders, CLIP text and vision towers, CLIP BPE tokenizer, a
  `torch.Generator`-compatible RNG and DDIM / Euler / LCM schedulers. It is written from the model
  maths and checked against Hugging Face diffusers / transformers / PyTorch outputs
  (`tools/diffusion/reference.py`, Apache-2.0 / BSD libraries imported at verification time; no
  code is copied). Flint includes no weights: `tools/diffusion/fetch.py` downloads them outside
  the repository.
- StableMaterials (https://huggingface.co/gvecchio/StableMaterials) is published under an
  OpenRAIL licence, with no licence file in the repository. It allows commercial use, but its
  use-based restrictions must be passed on to anyone who runs it; see
  `stablematerials-LICENSE.txt`. Its CLIP ViT-L/14 text and vision encoders are OpenAI CLIP
  weights (MIT, `openai-clip-LICENSE.txt`).
- MatFuse (https://huggingface.co/gvecchio/MatFuse, Copyright (c) 2024 Giuseppe Vecchio, MIT; see
  `matfuse-LICENSE.txt`): UNet, VQ decoder and condition encoder. Its CLIP ViT-B/16 encoders are
  read from `sentence-transformers/clip-ViT-B-16`, a repackaging of OpenAI's CLIP ViT-B/16
  weights. That repository declares no licence of its own; the weights are OpenAI's
  (MIT via github.com/openai/CLIP, `openai-clip-LICENSE.txt`), the same ones MatFuse loads with
  `clip.load("ViT-B/16")`.
- `src/flint/ml/magicarticulate.mojo` and `magicarticulate_mesh.mojo` port the skeleton-generation
  inference of MagicArticulate (https://github.com/Seed3D/MagicArticulate) and Puppeteer
  (https://github.com/Seed3D/Puppeteer), Copyright (c) 2025 Bytedance Ltd. and/or its affiliates,
  Apache-2.0 (`magicarticulate-LICENSE.txt`, `puppeteer-LICENSE.txt`): the token layout and extra
  decoder embeddings, greedy decoding, detokenisation, joint merging / connectivity repair and
  root choice, and MeshAnything's watertight point-cloud preprocessing. The unsigned distance
  grid follows mesh2sdf (MIT), which uses Christopher Batty's SDFGen (MIT,
  `sdfgen-LICENSE.txt`); the shell is extracted with Flint's own marching tetrahedra.
  `tools/magicarticulate/export.py` imports local checkouts at conversion / verification time.
  Flint does not include the weights or the converted graphs. The checkpoints (Hugging Face
  `Seed3D/MagicArticulate`, `Seed3D/Puppeteer`) are Apache-2.0 per their model cards. Their shape
  encoder is Michelangelo (code GPL-3.0, weights LGPL-3.0), so the exported
  `magicarticulate_encoder.onnx` / `puppeteer_encoder.onnx` are GPL-derived: Flint does not
  include them, and builds that redistribute Flint must not bundle them.
- Puppeteer's skinning network is not ported and must not be added: it is built on NVIDIA
  PartField (code and `partfield-ckpt` weights under the NVIDIA License, non-commercial use only).
  Neither does MagicArticulate release a skinning model; `MagicArticulate.rig` uses the MIT UniRig
  skin network instead. Puppeteer's animation stage (a per-video optimisation using Video Depth
  Anything, CoTracker and PyTorch3D) is not ported either.
- `src/flint/ml/audio2face.mojo` ports the post-processing of the Audio2Face-3D SDK
  (https://github.com/NVIDIA/Audio2Face-3D-SDK, Copyright (c) 2025 NVIDIA CORPORATION, MIT; see
  `audio2face-LICENSE.txt`): audio windows, skin / tongue / teeth / eye animators and the BVLS
  blend-shape solver are written in Mojo from the SDK sources. `flint.ml.npz` and the new ONNX
  kernels in `flint.ml.ops_more` are Flint's own. The Audio2Face-3D v2.3 / v2.3.1 models are under
  the NVIDIA Open Model License (commercial use allowed) and are not included: `Audio2Face.load`
  reads a downloaded Hugging Face folder. Audio2Emotion is not used, since its licence limits it
  to the Audio2Face project and excludes emotion recognition; emotions are caller inputs.
  `tools/audio2face/reference.py` (numpy + onnxruntime) is only used for verification.
- `src/flint/ml/magenta_rt.mojo`, `musiccoca.mojo`, `audio_codec.mojo`, `audio_codec_gpu.mojo`
  and `jax_random.mojo` run Magenta RealTime 2 (https://github.com/magenta/magenta-realtime,
  Google DeepMind, Copyright 2026 Google LLC; code Apache-2.0, weights CC BY 4.0, see
  `magenta-rt-LICENSE.txt`): the Depthformer LM, the SpectroStream decoder, the MusicCoCa text
  encoder / mapper / style quantiser and JAX's threefry sampling stream, written in Mojo from
  the reference and checked against it with `tools/magenta_rt/reference*.py`, which import a
  local magenta-realtime checkout; no Python code is copied. Flint does not include the weights:
  `tools/magenta_rt/fetch.sh` downloads them and converts MusicCoCa outside the repo. Builds
  that ship the weights or converted files must carry the CC BY 4.0 attribution in that file and
  the model card's usage terms (do not generate content that infringes others' rights; Google
  claims no rights in generated outputs).
- `src/flint/ml/metatron.mojo` runs NVIDIA Metatron-v1 (https://huggingface.co/nvidia/Metatron-v1,
  NVIDIA Open Model License, commercial use allowed). Flint does not include the model:
  `tools/metatron/fetch.sh` downloads `demo/model.onnx` + `weights.bin` outside the repository.
  The policy host (observation history, idle / steering goals, rest pose) ports ProtoMotions'
  native Metatron runtime (https://github.com/NVlabs/ProtoMotions, Apache-2.0); see
  `metatron-LICENSE.txt`. `tools/metatron/reference.py` imports MuJoCo (Apache-2.0) and
  onnxruntime (MIT) at verification time only.
- `src/flint/physics/mjcf.mojo` is an original MJCF reader. The Unitree G1 description it is
  used with (`g1_holo_compat.xml`, BSD-3-Clause, Unitree Robotics) is downloaded by
  `tools/metatron/fetch.sh` and not included; see `unitree-g1-LICENSE.txt`. ProtoMotions'
  demo motion clips are not used (their licence does not allow standalone redistribution).
- `src/flint/ml/siglip/` (`flint.ml.siglip`) runs Google's SigLIP 2 image-text encoders
  (https://huggingface.co/google/siglip2-base-patch16-224 and `siglip2-so400m-patch14-224`;
  big_vision, https://github.com/google-research/big_vision), Apache-2.0 per the model cards and
  the big_vision repository, see `siglip2-LICENSE.txt`. Flint does not include the weights or the
  Gemma tokenizer files shipped in those repositories: `tools/siglip/fetch.py` downloads them
  outside the repo. The towers, the PIL-exact resampling and `flint.ml.sentencepiece` (Unigram /
  BPE SentencePiece from `.model` or `tokenizer.json`) are original Mojo checked against
  Transformers, `sentencepiece` and `tokenizers` (all Apache-2.0) by `tools/siglip/reference.py`
  and `tools/siglip/tokenizer_parity.py` at verification time only; no code is copied.

## Marigold-Normals and MI-GAN (2-D art tools)

- `src/flint/ml/marigold.mojo` runs Marigold-Normals v1.1 (https://huggingface.co/prs-eth/marigold-normals-v1-1,
  PRS ETH Zürich) on `flint.ml.diffusion`. The preprocessing, sampling loop, normals decoding and
  ensembling follow the Marigold pipeline (https://github.com/prs-eth/Marigold, Apache-2.0, see
  `marigold-LICENSE.txt`) and its diffusers port (`MarigoldNormalsPipeline`, Apache-2.0); they are
  written in Mojo and checked against diffusers with `tools/marigold/reference.py`, which imports
  diffusers at verification time; no Python code is copied. The weights are not included:
  `tools/marigold/fetch.sh` downloads them outside the repository. Their licence is OpenRAIL++-M:
  the model card names the CreativeML Open RAIL++-M licence of Stable Diffusion 2 (the base model);
  the Marigold repository ships it as `LICENSE-MODEL.txt` (copied here as
  `marigold-LICENSE-MODEL.txt`; its Attachment A is left as a template there, so the SD2 licence's
  Attachment A use restrictions are the ones to follow). Commercial use, redistribution and hosting
  are allowed; the use restrictions (no unlawful use, harm to minors, disinformation, harassment,
  discrimination, fully automated decisions affecting legal rights, medical advice, law-enforcement
  prediction, ...) must be passed on to anyone the model or its derivatives are distributed to.
- `src/flint/ml/migan.mojo` runs MI-GAN (https://github.com/Picsart-AI-Research/MI-GAN, Copyright (c)
  2024 Picsart AI Research, MIT; see `migan-LICENSE.txt`). Its `LICENSE-WEIGHTS` is the same MIT text,
  so the weights allow commercial use. Flint does not include them: `tools/migan/fetch.sh`
  downloads the authors' `migan.onnx` (Hugging Face `andraniksargsyan/migan`, MIT) outside the
  repository; the graph runs on Flint's ONNX interpreter (`ops_conv2d` / `ops_image` are Flint's
  own kernels). Not used: the MI-GAN repository's `torch_utils/` and `dnnlib/` folders, which are
  NVIDIA StyleGAN2-ADA code under NVIDIA's proprietary source licence. Provenance note: the
  released model was trained on Places365 (a dataset licensed for non-commercial research and
  education) with a Co-Mod-GAN teacher (BSD-2-Clause code built on StyleGAN2, NVIDIA Source Code
  License-NC); neither is a licence on MI-GAN's weights, but check them if your use depends on
  training-data provenance.
- `src/flint/ml/realesrgan.mojo` runs Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN, code
  BSD-3-Clause, Copyright (c) 2021 Xintao Wang; see `realesrgan-LICENSE.txt`). The networks
  (RRDBNet from BasicSR, Apache-2.0, and SRVGGNetCompact), the tile/pad geometry, the alpha and
  grey handling and the denoise blend (DNI) are written in Mojo from the papers and the
  reference code; no Python code is copied. The licence of the released weights
  (`RealESRGAN_x4plus`, `RealESRGAN_x4plus_anime_6B`, `realesr-general-x4v3`,
  `realesr-general-wdn-x4v3`, `realesr-animevideov3`) is not stated anywhere upstream: the
  release notes and model files carry none, and the issues asking about it (#677, #1016, #1018)
  are unanswered. The claim in #1004 that the OpenMMLab licence applies gives no source. The
  training data is DIV2K, Flickr2K and OST, which have their own terms. Flint therefore treats
  the weights as a user-supplied download: `tools/upscale/fetch.sh` downloads them outside the
  repository (sha256-checked), and `tools/upscale/convert.py` converts them to safetensors. Flint
  ships no weights, conversions or ONNX exports. `tools/upscale/reference.py` (torch) is used
  only for verification. The tiny test nets in `tests/fixtures/upscale/` have random weights.
- `src/flint/render/pixel_scale.mojo` and `pixel_scale_vk.mojo` implement pixel-art
  magnifiers. MMPX follows the MIT-licensed JCGT 10(2) 2021 supplement shader (Copyright 2020
  Morgan McGuire & Mara Gagiu). Super-xBR follows the weights of Hyllian's MIT-licensed 3-pass
  shaders (Copyright (c) 2015 Hyllian). Both notices are in `mmpx-LICENSE.txt`. Scale2x / EPX
  and Scale3x / Scale4x are written from their published rules. The GPL xBRZ code and the LGPL
  xBR / HQX implementations were not used. The JCGT test images (some CC BY-SA, one
  no-redistribution) are not included: the golden images in `tests/fixtures/upscale/` come from
  a synthetic sprite sheet.
- `src/flint/anim/mm_springs.mojo`, `mm_database.mojo`, `lmm.mojo`, `mm_controller.mojo` and
  `tools/learned_mm/train.py` port Daniel Holden's Motion Matching / Learned Motion Matching
  reference (https://github.com/orangeduck/Motion-Matching, Copyright (c) 2021 Daniel Holden,
  MIT; see `motion-matching-LICENSE.txt`), after Holden, Kanoun, Perepichka and Popa, "Learned
  Motion Matching", ACM TOG 39(4), 2020. The reference repository's `.bin` data is derived from
  Ubisoft LAFAN1 (CC BY-NC-ND 4.0) and is not used; neither is the Bandai Namco motion dataset
  (CC BY-NC 4.0).
- The motion data used to build and train is 100STYLE (Mason, Starke and Komura, "Real-Time
  Style Modelling of Human Locomotion via Feature-Wise Transformations and Local Motion Phases",
  Proc. ACM CGIT 5(1), 2022, doi:10.1145/3522618; https://zenodo.org/records/8127870), licensed
  CC BY 4.0. Flint does not include the clips, the built `database.bin` or trained networks:
  `tools/learned_mm/fetch_100style.py` downloads them outside the repository and writes an
  `ATTRIBUTION.txt`. Builds that ship a database or networks made from 100STYLE must credit it
  as above and state that it was retargeted and resampled.
- `src/flint/ml/depth/` (`flint.ml.depth`) and `src/flint/ml/torch_pt.mojo` are original pure-Mojo
  implementations of Depth Anything V2 (https://github.com/DepthAnything/Depth-Anything-V2,
  Apache-2.0), Depth Anything 3 (https://github.com/ByteDance-Seed/Depth-Anything-3, Copyright
  2025 The Depth Anything 3 Team, Apache-2.0; see `depth-anything-LICENSE.txt`) and MoGe-2
  (https://github.com/microsoft/MoGe, Copyright (c) Microsoft Corporation, MIT; see
  `moge-LICENSE.txt`), written from the models' math and checked against the original PyTorch
  code with `tools/depth/reference.py`, which imports local checkouts at verification time only.
  Flint does not include any weights. Supported checkpoints, each licence read from its model
  card: `depth-anything/Depth-Anything-V2-Small-hf`, `DA3-SMALL`, `DA3-BASE`, `DA3MONO-LARGE`,
  `DA3METRIC-LARGE` (Apache-2.0) and `Ruicheng/moge-2-vit{s,b,l}-normal` (MIT). The DA3 Large,
  Giant and Nested checkpoints are CC-BY-NC-4.0 (non-commercial) and are not supported;
  Depth Anything V2 Base / Large are CC-BY-NC-4.0 as well and are not used. The DINOv2 trunk
  these models share is Meta's (Apache-2.0, `dinov2-LICENSE.txt`).

## Kimodo

The native SOMA feature decoding and diffusion sampler follow NVIDIA Kimodo, copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. See `kimodo-LICENSE.txt` for its Apache-2.0 source license. The separate model installer downloads the [SOMA model conversion](https://huggingface.co/KitsuMate/Kimodo-SOMA-RP-v1.1-ONNX) and the [LLM2Vec conversion built with Meta Llama 3](https://huggingface.co/KitsuMate/Llama-3-LLM2Vec-MNTP-Supervised-ONNX). The model cards link their respective terms and source revisions.

## TRELLIS.2

Flint's structure decoder and flow sampler implement the published Microsoft TRELLIS.2 algorithms. The Microsoft MIT notice is in [trellis2-LICENSE.txt](trellis2-LICENSE.txt). The decoder reads the original, separately distributed [TRELLIS-image-large structure checkpoint](https://huggingface.co/microsoft/TRELLIS-image-large). Tests include a latent and an occupancy mask for a synthetic hollow cube. The native DINOv3 encoder loads a separately supplied [Meta ViT-L/16 checkpoint under the DINOv3 license](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). The repository ships no TRELLIS or DINOv3 model weights.

## TRELLIS Text XL

Flint's text-to-3D pipeline (`src/flint/ml/trellis_text*.mojo`, `trellis_flow`, `trellis_gpu`, `trellis_decoder`, `trellis_mesh`) is a Mojo port of [Microsoft TRELLIS](https://github.com/microsoft/TRELLIS): the CLIP text conditioning, both rectified-flow transformers and their guidance-interval Euler sampler, the swin mesh decoder and the FlexiCubes extraction with vertex colours. The Microsoft MIT notice is in [trellis-LICENSE.txt](trellis-LICENSE.txt); the FlexiCubes tables come from NVIDIA under Apache-2.0, see [hi3d/FlexiCubes-LICENSE.txt](hi3d/FlexiCubes-LICENSE.txt). Model weights are obtained separately: the [TRELLIS-text-xlarge](https://huggingface.co/microsoft/TRELLIS-text-xlarge) flows (MIT), the [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) structure and mesh decoders (MIT) and [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) (MIT). The repository ships no weights.

## Hi3D v1.0

Flint ports the 512³ inference pipeline from [Hi3D v1.0, revision 13657ad](https://github.com/hi3d-official/Hi3Dv1.0/tree/13657ad09afaa92e350b461a1cd66399e44a59c4) to Mojo. The sparse operators, vision encoders, flow solver, decoder and mesh extraction were adapted for Flint’s CPU runtime. The original [license](hi3d/LICENSE), [notice](hi3d/NOTICE), [author credits](hi3d/AUTHORS), [third-party notices](hi3d/THIRD_PARTY_LICENSES.md) and [FlexiCubes license](hi3d/FlexiCubes-LICENSE.txt) accompany the port. Users supply model weights separately.

## UltraTex

The FLUX.2 multi-view inference port follows UltraTex revision a726678f3f3631fe2c5e3d1fb4597114784c7a8b. The port adapts the SLA team's block-sparse attention and Black Forest Labs' FLUX.2 architecture. [UltraTex source and MIT notice](ultratex/LICENSE) · [SLA Apache-2.0 license](ultratex/SLA-LICENSE.txt) · [FLUX.2 source license](ultratex/FLUX2-LICENSE.md)

Model weights are obtained separately. The Klein Base 9B checkpoint is subject to Black Forest Labs' FLUX non-commercial license. The regression fixtures contain synthetic test weights. [Klein Base 9B model card and license](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) · [UltraTex adapters and decoder](https://www.modelscope.ai/models/Yibo-Zhang/UltraTex) · [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
