---
name: flint-webgpu-deploy
description: Compile Pure-Mojo 1.3 freestanding WASM32 SIMD128 modules, author strict zero-framework WebGPU 4x MSAA frontends, package static bundles, deploy to dedicated Netlify sites, and verify live in a browser. Use whenever shipping a Flint engine feature or interactive 3D studio to the web.
---

# Flint Pure-Mojo WASM + WebGPU Shipping Workflow (`flint-webgpu-deploy`)

Ship sub-100 KiB interactive 3D WebGPU + Pure-Mojo WASM web apps with zero Three.js/React/Vue bloat and zero runtime errors.

## 1. Pure-Mojo 1.3 Freestanding WASM Build
- Author a zero-heap `@export("...") def ... abi("C")` module (`examples/<app>/flint_<app>_wasm.mojo`).
- Compile via `tools/sketch_wasm.py` (`simd128=True`, `--Werror`, `--gc-sections`, `--export-memory`, `--export=__heap_base`).
- Inspect section-2 WASM imports and wire every imported math symbol (`sinf`, `cosf`, `fminf`, `fmaxf`, `fmaf`, `sqrtf`, etc.) in JS `env`.
- Always grow `wasm.memory` dynamically on load:
  ```js
  const stateBytes = wasm.<prefix>_state_size();
  const heapBase = wasm.__heap_base ? wasm.__heap_base.value : 65536;
  const statePtr = (heapBase + 15) & ~15;
  const needed = statePtr + stateBytes + 65536;
  if (needed > wasm.memory.buffer.byteLength) {
    wasm.memory.grow(Math.ceil((needed - wasm.memory.buffer.byteLength) / 65536));
  }
  ```

## 2. Strict WGSL & WebGPU Hygiene
- Never use `vec ± scalar` in WGSL (always `vec3<f32>(1.0) - v`).
- Never use WGSL reserved identifiers as struct fields (notably `meta`, `ref`, `filter`, `target`, `mod`, `self`).
- Configure `alphaMode: "opaque"` on WebGPU contexts; validate every shader module via `await mod.getCompilationInfo()` and listen to `device.addEventListener("uncapturederror", ...)`.
- Keep bottom-right HUD & footer text clear of hosting badges (`padding-right: 205px` on footer, `max-width: calc(100% - 210px)` on bottom-left HUD).

## 3. Package, Deploy & Live Browser Gate
```bash
node --check examples/<app>/*.js
python3 examples/<app>/package_web.py --out examples/<app>/dist
# Deploy non-interactively to a dedicated site (never overwrite unrelated sites!)
CI=1 netlify deploy --dir=examples/<app>/dist --site=<SITE_ID> --prod --no-build
```
- Verify live URL in headless browser: **0 console errors**, **0 page errors**, **0 failed HTTP requests**, single-line header, zero unintended horizontal scrollbars, and visually inspect the host-verified screenshot.
- Run `python3 tools/flint_cli.py --check-orphans` before committing (never commit `dist/` or `build/`).
