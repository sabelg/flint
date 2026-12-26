# Flint Creative Studio

In the Assets panel, choose **Create → Creative Studio**. Wide panels show **Creative Studio** beside the spawn cards. You can also launch the composer for a project directory. The left panel runs workflows and opens saved results alongside the editable viewport. Use **Review saved run** to inspect an earlier result, **Reuse saved settings** to make a variation, or **Use result in scene** to place a mesh, apply a material to the selection, or add audio. A production run exposes its individual steps.

```bash
bash tools/flint.sh studio --panel creative --project "$PWD/examples/creative_studio"
```

## What you can make

| Task | Workflow keys | Output or scene change |
| --- | --- | --- |
| Generate a concept and a mesh | `text-image`, `image-mesh`, `mesh` | FLUX.2 concept PNG, TripoSG GLB from a reference image, or a Flint procedural mesh |
| Capture the current scene | `image`, `multiview`, `turntable` | Viewport PNG, camera contact sheet, orbit GIF |
| Make and compare materials | `material`, `trained-material`, `review`, `surface`, `assign` | PBR maps and a Flint material, registered A/B previews, or a live scene material edit |
| Stage a world | `text-layout`, `blockout`, `environment`, `sky`, `import` | Qwen scene brief to a named greybox GLB, seeded world layout, HDR panorama, scene lighting or imported asset |
| Work with sound | `speech`, `music`, `audio`, `pattern` | Kokoro narration, Magenta music, beat WAV or a live Cycles pattern |
| Generate motion from a prompt | `text-video` | LTX-Video H.264 clip and first-frame PNG |
| Make an edit | `film`, `video`, `scene-film`, `upscale` | Multi-shot still-image edit with pan, zoom and WAV soundtrack, motion graphics, an authored camera sequence, or Scale2x PNG |
| Chain work | `production`, `model` | Ordered multi-step recipe or an output from a configured local model service |

## Run the example

```bash
bash tools/flint.sh studio --build-image-worker
bash tools/flint.sh studio --creative list
bash tools/flint.sh studio --creative production --creative-options '{"recipe":"production.json"}' --project "$PWD/examples/creative_studio"
```

The included recipe generates a ceramic cup concept, reconstructs a mesh from the concept, generates glaze maps and narration, then makes a camera move over the concept with the narration. Flint unwraps a reconstructed mesh when its texture coordinates have zero area. The cup recipe opens the handle with a model-space through-cut. The mesh and material are independent assets available for use in the viewport. A model-free run such as `--creative material` works with the Studio executable alone.

To distribute a model with its chosen material, export a self-contained GLB. Pass the project directory followed by the project-relative model, material and output paths. The exporter embeds the base-color, tangent-space normal and packed ORM maps. It also renders a material preview next to the GLB.

```bash
bash tools/flint.sh studio --material-export "$PWD/my-project" \
  creative/runs/cup-production/model/model.glb \
  creative/runs/cup-production/finish/material.flmat cup.glb
```

Every run saves its options in `creative/runs/<id>/request.json`. The adjacent `run.json` records the state, title, result and any error. A production recipe stores a copy of the recipe and its resolved inputs and receipts per step. A string such as `@concept` references an earlier step's main output. Worker-based workflows can be combined in recipes. Scene operations run in the current Studio session. Headless commands start a new session for each invocation. Use one MCP session for a sequence of edits to the same live scene.

## Native model setup

Set `FLINT_CREATIVE_MODELS` to your model directory. It defaults to `~/flint-models`. The Studio executable and the FLUX image worker compile from this checkout. The optional installers and model files stay outside the engine build.

| Worker | Files below the model directory |
| --- | --- |
| FLUX.2 Klein base 9B | `Qwen3-8B-hf/` including tokenizer and model shards, `flux-2-klein-base-9b.safetensors`, `ae.safetensors` |
| LTX-Video 2B distilled | `ltx-video/{text.safetensors,video.safetensors,spiece.model}` and `flint-creative-video` alongside Studio. Guided shots also use `ltx-video/encoder.safetensors`. |
| StableMaterials / MatFuse | `_build/images/materials` and the corresponding model bundle under `diffusion/` |
| TripoSG | `_build/rigging3d/triposg` and `triposg/model/` containing its DINOv2 image encoder, transformer and VAE |
| Kokoro | `_build/audio/ex_kokoro`, `kokoro/model.onnx`, `kokoro/voices/` and `kokoro/lexicon/` |
| Magenta RT | `_build/audio/ex_magenta_rt`, `magenta_rt/checkpoints/mrt2_small.safetensors`, `magenta_rt/resources/musiccoca/{spm.model,musiccoca_text.safetensors}` |
| Qwen scene layout | `_build/llm/creative_layout` and `Qwen3-8B-hf/` |
| Scale2x | `_build/images/upscale` |

Build the optional executables with `bash tools/build_creative_workers.sh`. This uses the Flint model-source revision pinned in the script. For a shallow checkout set `FLINT_MODEL_SOURCE_REPO` to a local Flint clone containing that revision. The script installs executables into the model directory. The model-source revision also includes the checkpoint preparation tools in `tools/diffusion`, `tools/kokoro` and `tools/magenta_rt`. Check the terms for each model before distributing weights or outputs.

The model cards list weights and model terms. [FLUX.2 Klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [TripoSG](https://huggingface.co/VAST-AI/TripoSG), [StableMaterials](https://huggingface.co/gvecchio/StableMaterials), [MatFuse](https://huggingface.co/gvecchio/MatFuse), [Kokoro ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX), [Magenta RT](https://huggingface.co/google/magenta-realtime-2).

For a persistent Magenta installation, choose storage with space for the checkpoint, tokenizer and conversion files. Set the same destination when launching Studio.

```bash
export FLINT_MAGENTA_RT_DIR=/path/on/your/disk/magenta-rt
bash tools/build_creative_workers.sh --install-music "$FLINT_MAGENTA_RT_DIR"
```

Set `FLINT_KOKORO_DIR` or `FLINT_MAGENTA_RT_DIR` to use another prepared weights directory. By default Studio finds `flint-creative-image` alongside its executable. Set `FLINT_CREATIVE_IMAGE_WORKER` to its absolute path for a custom build layout.

## Optional ComfyUI workflows

The `model` workflow can submit an API-format graph to an installed ComfyUI service on localhost. This supports additional model families, including learned video when a compatible model, graph and output node are installed. The native `film` workflow renders authored shots. The two workflows have different input and model requirements.

Set `FLINT_CREATIVE_PROVIDER` to the absolute path of `tools/flint_comfy_provider.py` and `FLINT_COMFY_CONFIG` to a configuration file. Put the API-format graph beside that file. For example, this configuration binds a prompt, seed and optional PNG to graph nodes and selects one saved image. Use the node IDs and socket names from your graph.

```json
{
  "port": 8188,
  "workflows": {
    "image": {
      "graph": "graph-api.json",
      "bindings": {"prompt": ["6", "text"], "seed": ["3", "seed"], "image": ["1", "image"]},
      "output": ["9", "images"]
    }
  }
}
```

For a socket timeout or service-side error, open `provider.log` in the run directory. The adapter saves the submitted graph, provider job ID and output digest. Another provider can implement the same executable interface. Studio passes the request filename and run directory as two arguments and sets the project as the working directory. The provider writes one media file and `output.json` containing its filename in the `artifact` field.

## Automation and verification

The Studio MCP server exposes `creative.workflows`, `creative.run`, `creative.history` and `creative.place`. Both the CLI and MCP return the saved result after completion. The interactive panel runs model workers in the background. Run `python3 tests/creative_studio_smoke.py build/flint-studio` to exercise the CLI, rendering, recipes, failure reporting, MCP and the optional adapter against a local HTTP fixture.

### Verified example

The blue cup example exercises local FLUX.2, TripoSG, StableMaterials and Kokoro, followed by a four-second H.264 pan and zoom over the narrated concept image. Load `cup.flscn` to inspect the placed asset, open `cup.glb` for the embedded material, or view `cup-viewport.png` for the saved scene rendered by Vulkan.

A dark cup in the original scene came from a closed reconstruction with inward-facing triangles. With the original camera and lights, flipping only the vertex normals left the cup black. Correcting the face order, normals and tangent handedness raised the median body color from RGB (3, 3, 3) to (147, 161, 185) in the same 46 × 50 pixel region. The signed volume changed from −0.62083 to +0.62083 with all 642,336 triangles retained. All eight exterior corners sampled from the three-step run had positive decoder values (5.23 to 8.55). Flint’s pinned marching-cubes worker assumed positive values were inside. The worker now selects the negative-inside convention before computing normals and previews. With identical saved model latents, the 64-cell extraction retained all 78,480 triangles and 84 boundary edges and reversed its oriented volume from −1.06869 to +1.06869. That number diagnoses orientation on this clipped surface and does not measure an enclosed volume. Studio also checks directed edge closure across UV seams when repairing closed output from older workers. Regenerate open legacy outputs with the rebuilt worker. [glTF mesh winding and tangent conventions](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#meshes) · [TripoSG reference extraction](https://github.com/VAST-AI-Research/TripoSG/blob/main/triposg/inference_utils.py#L427-L438)

The cup recipe also applies an elliptical through-cut to open the filled handle. The optional `opening_z` field takes `center_x,center_y,radius_x,radius_y` in TripoSG model coordinates. The cup uses `0.605,0.115,0.193,0.242`. The regenerated mesh has 651,908 triangles and zero boundary edges. The saved Vulkan viewport shows the opening at the original camera angle.

### Native text-to-video

Choose **Text to video (LTX)** in the Studio video group. The local Mojo worker runs the T5-XXL text encoder, 28-block LTX transformer, eight stochastic sampling steps and time-conditioned video decoder, then writes `movie.mp4` and `preview.png` to the project run directory. Start with a short 320 × 192 clip. The worker accepts dimensions from 64 to 768 in multiples of 32, and frame counts from 9 to 121 in increments of eight. The latent token budget is 6144, calculated as (width / 32) × (height / 32) × (1 + (frames − 1) / 8). Set `fps` from 1 to 60 to control both temporal conditioning and playback. The default is 12. The distilled checkpoint defaults to `guidance_scale` 1. Values above 1 and up to 8 enable classifier-free guidance and an optional `negative_prompt`. Prompt enhancement is disabled.

Build the executable and convert the weights once. `T5_DIR` must contain the pinned repository’s `text_encoder/` and `tokenizer/` directories. Conversion uses PyTorch and SafeTensors and creates about 14 GiB of persistent model files. Inference uses the prepared files and Flint’s native GPU worker. For an alternate executable location set `FLINT_CREATIVE_VIDEO_WORKER`. [Pinned LTX checkpoint](https://huggingface.co/Lightricks/LTX-Video/blob/8984fa25007f376c1a299016d0957a37a2f797bb/ltxv-2b-0.9.6-distilled-04-25.safetensors) · [Pinned T5 model and tokenizer](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS/tree/b89adadeccd9ead2adcb9fa2825d3fabec48d404)

```bash
bash tools/flint.sh studio --build-video-worker
python3 tools/ltx_video/prepare.py "$CHECKPOINT" "$T5_DIR" "${FLINT_CREATIVE_MODELS:-$HOME/flint-models}/ltx-video"
bash tools/flint.sh studio --project "$PWD/examples/creative_studio" --creative text-video \
  --creative-options '{"prompt":"A blue ceramic mug rolling across a wooden tabletop in daylight","width":320,"height":192,"frames":33,"seed":42}'
```

The larger sampling budget in the non-distilled LTX-Video 2B model is also available for prompt-only runs. Convert its transformer and decoder alongside the installed T5, then set `"model_variant":"dev"` in the Studio options. This path uses 40 linear-quadratic Euler steps, defaults to text guidance 3, and keeps spatiotemporal guidance (STG) off. For an upstream run with matching settings, pass the dev checkpoint and `--dev`. `--reference-device cuda` runs the upstream BF16 reference on a CUDA GPU. [Pinned dev checkpoint](https://huggingface.co/Lightricks/LTX-Video/blob/8984fa25007f376c1a299016d0957a37a2f797bb/ltxv-2b-0.9.6-dev-04-25.safetensors)

```bash
python3 tools/ltx_video/prepare.py "$DEV_CHECKPOINT" "${FLINT_CREATIVE_MODELS:-$HOME/flint-models}/ltx-video" --dev
```

For reference verification, install the upstream LTX Python package from the pinned revision with its dependencies, plus PyAV. By default the comparison runs the official CPU BF16 pipeline and gives the native worker its initial noise, sampling noise and decoder noise. It compares every decoded H.264 frame to the upstream pre-encode RGB output and saves the measurements in `comparison.json`. Use `--native-seed` to generate the normal seeded Flint clip first and give its random draws to upstream. Both paths run their own text encoder, transformer and decoder. Pass the matching `--fps`, `--cfg` and `--negative` for clips using those options. The defaults use the checkpoint sampler with guidance scale 1 and decode noise scale 0.025. [Upstream inference and configuration](https://github.com/Lightricks/LTX-Video/blob/50f0aef1297574a4b29acbdb874e3a363a6d5f2e/configs/ltxv-2b-0.9.6-distilled.yaml)

```bash
python3 tools/ltx_video/compare.py --checkpoint "$CHECKPOINT" --t5 "$T5_DIR" \
  --models "${FLINT_CREATIVE_MODELS:-$HOME/flint-models}/ltx-video" --worker build/flint-creative-video \
  --output build/ltx-reference --min-psnr 18 \
  --prompt 'A stationary camera films a small blue ceramic mug rolling across a wooden tabletop in daylight.'
```

The 17-frame, 192 × 128 cup comparisons at seed 42 measured 19.60 dB PSNR for the rolling prompt and 18.67 dB for the orbit prompt. With identical stage inputs, active T5 embeddings had cosine similarity 0.99986 and the decoded RGB frames had RMSE 0.00471 on a 0–1 scale. The small reference clips show visible shape differences. These measurements cover two prompts.

For a prompt-only bounce, run the production recipe in `examples/creative_studio/prompt_bounce.json`. It uses seed 7 and requests an 81-frame clip at 640 × 384 and 24 fps. The motion check tracks the red ball across the decoded frames, pairs each impact with the preceding descent and following rise, and flags a second ball-sized red region.

```bash
bash tools/flint.sh studio --project "$PWD/examples/creative_studio" --creative production \
  --creative-options '{"recipe":"prompt_bounce.json"}'
python3 tools/ltx_video/measure_motion.py ball path/to/ball/movie.mp4
```

For a plain blue mug with a visible loop handle, run `measure_motion.py rolling path/to/movie.mp4` to measure handle rotation and lateral travel from the output. The check can miss a handle when it is occluded or edge-on. Inspect the clip for changes in shape and camera movement alongside the measurements.

#### Guide the motion of a subject

For a specified trajectory, pass a project-relative PNG storyboard as `motion_guide`. Flint encodes the RGB frames with the checkpoint's causal video encoder and starts from the normalized posterior mean mixed with noise. The transformer runs the last `guide_steps` timesteps of the distilled schedule. One step retains the trajectory most closely. Two is the default, and values from one through seven are supported.

Each tile has the requested output width and height. Put frames in reading order with `ceil(sqrt(frames))` columns and enough rows to hold the clip. Flint ignores any unused tiles in the last row. The Studio options, CLI, MCP and production recipes accept the same fields.

The sample recipe rolls a mug on its side and bounces a red ball inside the camera frame. The guide renderer uses NumPy and Pillow. The encoder add-on requires about 1.3 GiB alongside the prepared LTX weights.

```bash
python3 tools/ltx_video/prepare.py "$CHECKPOINT" "${FLINT_CREATIVE_MODELS:-$HOME/flint-models}/ltx-video" --encoder-only
python3 examples/creative_studio/motion_guides.py examples/creative_studio/motion-guides
bash tools/flint.sh studio --project "$PWD/examples/creative_studio" --creative production \
  --creative-options '{"recipe":"motion.json"}'
```

For a paired comparison, give `tools/ltx_video/compare.py` the same prompt, dimensions, frame count, seed, `--guide` and `--guide-steps`. Upstream and Flint independently encode the same RGB guide and share the random draws. Pixel PSNR measures agreement between implementations. The example motion checks measure travel and rotation or descent and rebound across all decoded frames. They require SciPy.

```bash
python3 tools/ltx_video/measure_motion.py rolling build/ltx-roll/movie.mp4 \
  --guide examples/creative_studio/motion-guides/rolling-guide.png
python3 tools/ltx_video/measure_motion.py ball build/ltx-bounce/movie.mp4
```
