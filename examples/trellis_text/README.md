# TRELLIS Text XL: text to a textured mesh, in Mojo

`generate.mojo` runs Microsoft TRELLIS Text XL end to end in pure Mojo on the GPU:
CLIP ViT-L/14 text states, the sparse-structure flow, the structure decoder, the
structured-latent flow, the swin mesh decoder with FlexiCubes for the shape, and the swin
Gaussian decoder for the colour. It writes a Y-up GLB, simplified to a face budget.

```bash
mojo build -I src -O3 examples/trellis_text/generate.mojo -o build/trellis_text
build/trellis_text ~/flint-models/TRELLIS-text-xlarge "A wooden barrel with iron bands" barrel.glb 42 25 200000
```

Arguments: model directory, prompt, output, then optional seed (42), sampling steps
(25) and face budget (200000; 0 keeps the full FlexiCubes mesh). `--colors` picks where
the colour comes from:

| `--colors` | Colour |
| --- | --- |
| `texture` (default) | The Gaussian decoder's colour baked into a `--texture` sized atlas (4096): every triangle pair gets a square cell, every texel is read off the Gaussian field at its point on the triangle. About 5 s. |
| `vertex` | The same Gaussian colour as vertex colours. |
| `mesh` | The mesh decoder's own colour head: coarser and desaturated. |

The model directory holds `ckpts/` (the two text flows), `shared/ckpts/` (the
TRELLIS-image-large structure, mesh and Gaussian decoders) and `clip/`
(openai/clip-vit-large-patch14 `model.safetensors` and `tokenizer.json`). See
`licenses/README.md`.

Against the PyTorch reference at seed 42, the flow velocities agree to 0.05% (structure)
and 0.06% (latent), a full latent sample to 0.1%, the mesh decoder features to 0.34%, and
FlexiCubes on the same features gives the same 721,971 vertices and 1,439,166 faces. The
Gaussian decoder's 941,792 Gaussians agree to a mean of 1e-5 in position, 4e-4 in colour
and 5e-4 in opacity (fp16 attention leaves a few outliers, as in the mesh decoder).

## Sharper geometry with Hi3D

`hi3d.mojo` renders the coloured TRELLIS mesh from the front, refines the geometry with
Hi3D 512 (CPU, about 90 minutes at 25 steps) conditioned on that render, maps the result
back into the TRELLIS frame and colours it from the Gaussian field. Small floating pieces
are dropped before the render and after the refinement, where Hi3D would otherwise grow
them into spikes.

```bash
build/hi3d ~/flint-models/TRELLIS-text-xlarge ~/flint-models/hi3d "a hooded ranger" ranger 7 25 25
build/hi3d ~/flint-models/TRELLIS-text-xlarge ~/flint-models/hi3d --coarse coarse.glb ranger 7 - 25
```

With `--coarse`, colour comes from the nearest coarse vertex facing the same way, so the
inner side of thin parts (cloaks, capes) never bleeds through. Hi3D refines what TRELLIS
made; it does not add parts missing from the coarse mesh.

## PBR materials with UltraTex

`ultratex.mojo` textures the TRELLIS mesh with UltraTex's FLUX.2 Klein 9B adapters: six
normal views plus a front render of the Gaussian-coloured mesh as the reference, giving
new UVs, a base-colour and a metallic-roughness texture. `MODELS_ROOT` is laid out as in
`examples/ultratex/README.md`. `--model IN.glb REFERENCE.png` textures an existing mesh
(for example a Hi3D refinement and its reference render) instead.

Baking keeps the generator's white background off the model. Views count for little
within a few pixels of a silhouette or depth step, where the background bleeds in, and
the Gaussian colours take over there; Gaussian colours far lighter than the surface
around them (stray light splats) are darkened first, and dark views are kept unless they
are close to pure black. Every atlas texel outside the charts is grown from
its chart's edge colours, so bilinear and mipmapped sampling never reach a gutter. The
metallic-roughness map is guided by the base colour and view confidence: each texel is
held to the median of trusted neighbours with a similar base colour, and texels no view
sees reliably take that median, or non-metal mid roughness where nothing is trusted.

```bash
build/ultratex ~/flint-models/TRELLIS-text-xlarge ~/flint-models "a hooded ranger" ranger 7 25 1024 25
build/ultratex - ~/flint-models --model ranger.glb ranger_reference.png ranger_pbr 7 - 1024 25
```

## Text to image to textured GLB: FLUX.2 klein + Pixal3D

`text_to_3d.mojo` runs a second text-to-3D route, entirely in Mojo:

```
prompt -> Qwen3 tokenizer + chat template -> Qwen3-8B states (layers 9/18/27, 512 tokens)
       -> FLUX.2 klein base 9B (CFG against the empty prompt, Euler flow matching)
       -> FLUX.2 VAE decoder -> white-background cutout (RGBA) -> Pixal3D -> PBR GLB
```

```bash
mojo build -I src -I tests -O3 --fp-mode contract=off --Werror \
  examples/trellis_text/text_to_3d.mojo -o build/trellis_text/text_to_3d
build/trellis_text/text_to_3d ~/flint-models "hooded ranger with a longbow" \
  build/trellis_text/ranger 42 50 1024
```

Arguments: model directory, prompt, output prefix, then optional seed (42), FLUX.2 steps
(50) and image size (1024, a multiple of 16). `--image-only` stops after the cutout. The
tool writes `PREFIX.png` (the generated image), `PREFIX_cutout.png` (RGBA) and `PREFIX.glb`.
The prompt is wrapped as a single, centred, full-body subject on a plain white background
(`flint.ml.flux2_t2i.flux2_subject_prompt`) so the cutout is clean. The cutout
(`flint.ml.image_cutout.white_background_cutout`) flood-fills near-white pixels from the
border, grows through soft neutral ground shadows, removes large pure-white pockets enclosed
by the subject (for example between a bowstring and the body), feathers the edge and
removes the white fringe from semi-transparent pixels. If the 3D stage is missing a
checkpoint, the tool stops before generating the image; run `examples/pixal3d/generate.mojo`
on a saved cutout instead.

On the shared GB10 the 1024-pixel, 50-step image took about 33 minutes end to end while
other jobs used the GPU (about 30 to 60 seconds per guided step); 256 pixels with 4 steps
takes about 95 seconds.

The model directory holds `Qwen3-8B-hf/` (the standard five shards, their index and
`tokenizer.json`), `flux-2-klein-base-9b.safetensors` (the original BF16 base checkpoint),
`ultratex/public-vae.safetensors` (the public FLUX.2 VAE in diffusers layout; BFL's
`ae.safetensors` also works), `pixal3d/ckpts/` and `pixal3d/naf.safetensors` (see
`examples/pixal3d/README.md`) and the DINOv3 ViT-L/16 `model.safetensors`.

Engine callers use `flint.ml.text_image_3d_pipeline.generate_text_image_3d` (cutout and
`NativeModel`) or `flint.ml.flux2_t2i.flux2_text_to_image` for the image alone. The sampler
follows diffusers' `Flux2KleinPipeline` for the non-distilled base model: guidance 4, the
empirical `mu` time shift and BF16 latents. The denoiser is the UltraTex FLUX.2 port run
without LoRA adapters and with dense attention. The initial noise matches
`torch.randn(1, 128, H/16, W/16)` on a CPU generator. Stages run in sequence and release
their weights (Qwen3-8B about 16 GB, the denoiser about 18 GB). The Qwen tokenizer
(`flint.ml.qwen_tokenizer`) is checked against transformers on ASCII, accented, CJK and
emoji prompts by `tests/test_flint_v5_qwen_tokenizer.mojo` when `FLINT_QWEN_TOKENIZER`
points at `tokenizer.json`; its Unicode letter and number classes cover the major scripts
by code-point range rather than the full Unicode tables.
