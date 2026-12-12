# Flint Forge — Zero-Backend WebGPU `#remix=` & `#ghost=` Gallery

Flint Forge is a 100% static, zero-npm, zero-COOP/COEP browser playground and showcase for **Flint Engine v5** (`Bet K`).

## Architecture
- **Freestanding Procedural World WASM (`pcg_runtime.wasm`, `<120 KiB`)**: Built from `src/flint/wasm/pcg_runtime.mojo` via:
  ```bash
  python3 tools/sketch_wasm.py --mode pcg-runtime "$(pixi run which mojo)" \
    src/flint/wasm/pcg_runtime.mojo tools/flint_forge/pcg_runtime.wasm
  ```
  Generates eroded terrain heightfields, spline rivers/roads, SDF rocks & arches, and biome scatter instance slabs directly in WASM linear memory from a compact 64-byte (`<256 B`) `#remix=` parameter struct.
- **Spatial AudioWorklet v2 (`wasm_worklet.wasm`, `<55 KiB`)**: Built from `src/flint/audio/wasm_worklet.mojo` via:
  ```bash
  python3 tools/sketch_wasm.py --mode audio-worklet "$(pixi run which mojo)" \
    src/flint/audio/wasm_worklet.mojo tools/flint_forge/wasm_worklet.wasm
  ```
  Adds 4-channel ACN/SN3D FOA spatial rotation & stereo decode plus zero-WAV procedural wind/rain biome and harmonic vehicle channels alongside `Cycles`, QOA, and modal foley.
- **WebGPU Compute Engine (`tools/sketch_webgpu_compute.js`)**: Pure WGSL compute pipelines for indirect-culled instanced foliage wind/trample, 64K audio-reactive particles, linear-blend & dual-quaternion GPU skinning, and zero-copy `pcg_runtime.wasm` GPU buffer streaming on slider drag.
- **Zero-Backend Sharing**:
  - `#remix=<base64url>`: deterministic procedural recipe + `.flook` preset + audio seed URL hash.
  - `#ghost=r.<base64url>`: `.flrp` V1/V4 multi-track ghost race & killcam URLs.
  - **30s 3D DVR & Fork Here**: scrub the rolling 3D timeline and fork any tick into a fresh playable `#remix=` timeline.
  - **`<flint-stage>` Embeds**: zero-npm web component links back to `examples/art_gallery/`.

## Local Preview
```bash
python3 -m http.server 8080
# Open http://localhost:8080/tools/flint_forge/
```
