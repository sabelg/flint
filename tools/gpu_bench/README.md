# Flint Engine v5 — Zero-Cheat 3-Track GPU Fair-Fight Benchmark Suite (`tools/gpu_bench/`)

Reproducible, hardware-timestamped GPU benchmarks comparing **Flint Engine v5** (WebGPU & Native Vulkan 1.3) head-to-head against **unmodified Stock Three.js r187 `WebGPURenderer`** on real NVIDIA GB10 hardware.

## Zero-Cheat Rules Enforced in Code

1. **No Software Fallback:** `run_fair_fight.mjs` hard-fails if Chrome falls back to SwiftShader (`adapter.vendor === "google"` or `isFallbackAdapter === true`) unless `--allow-swiftshader` is explicitly set.
2. **No Strawmanning Three.js:** Stock Three.js r187 gets best-practice setup:
   - `THREE.WebGPURenderer` with `AgXToneMapping`, `1024x1024` `PCFShadowMap`, `PostProcessing` + `BloomNode`.
   - Shared `BufferGeometry` per unique mesh, `matrixAutoUpdate = false` on static objects, and `THREE.InstancedMesh` wherever geometry + material are identical.
   - Standard `THREE.Mesh` + `MeshStandardMaterial` / `MeshPhysicalMaterial` where materials differ.
3. **Strict Work Parity:**
   - Identical geometry buffers (`Float32Array` positions/normals/uvs, `Uint32Array` indices), column-major TRS transforms, camera basis/projection, `1280x720` viewport, directional sun + dynamic point/spot lights, shadow map resolution, and bloom settings.
   - `shadowCache: false` on Flint by default + subtle dynamic camera/sun movement so neither engine skips shadow rendering on measured frames.
   - Transparent limit auditing: if Flint caps punctual lights (`maxLights < requestedLights`), the runner explicitly records and marks the cap (`*`) in JSON and Markdown output.
4. **Hardware `timestamp-query` + Repeat Noise Floor Control:**
   - Every tier runs interleaved, counter-balanced A/B/C rounds (`flint`, `three-stock`, `flint-control`) with 60 warmup frames and 180 measured frames per trial.
   - Reports median, p90, IQR, per-pass breakdown, and the exact **GB10 repeat noise floor** (`|flint - flint_control| / flint`).
5. **Visual Verification Gate:**
   - Captures PNG frames from both `flint` and `three-stock`, decodes them in pure JS, verifies neither frame is blank/black, and reports mean luminance ratio, RMSE, and PSNR (dB).

## Benchmark Tiers (Track B)

| Tier | Description | Meshes | Triangles | Dynamic Lights |
|---|---|---:|---:|---:|
| `tier1` | Gallery Hero + Multi-Mesh PBR + shadow + bloom | 256 unique | ~150k | 6 |
| `tier2` | Heavy Geometry & Overdraw Crusher (4x-6x depth bays) | 960 unique + 8x80 instanced (1,600) | ~1.18M | 4 |
| `tier3_32` | Dynamic Lighting Stress (32 animated point/spot lights) | 240 unique | ~255k | 32 |
| `tier3_64` | Dynamic Lighting Stress (64 animated point/spot lights) | 240 unique | ~255k | 64 |
| `tier3_128` | Dynamic Lighting Stress (128 animated point/spot lights) | 240 unique | ~255k | 128 |

## Quick Start

### Track B: Flint WebGPU vs Stock Three.js r187 (Live NVIDIA GB10)

```bash
node tools/gpu_bench/run_fair_fight.mjs \
  --out /tmp/track_b.json

# Compare a specific Flint checkout/worktree (e.g. baseline e96002e vs v36):
node tools/gpu_bench/run_fair_fight.mjs \
  --flint-root /path/to/flint-v36 \
  --three-dir /path/to/three-r187 \
  --out /tmp/v36_track_b.json
```

`--three-dir` defaults to `$FLINT_THREE_DIR` or the local persistent Three.js r187 checkout so large vendor bundles are never committed to git.

### Track C: Flint Native Vulkan 1.3 vs Browser Stock Three.js r187 (Sponza / Bistro / Forest)

```bash
python3 tools/gpu_bench/native_vulkan_vs_three.py \
  --scene sponza \
  --out /tmp/track_c_sponza.json
```

### Generate Markdown Scoreboard

```bash
python3 tools/gpu_bench/report_gpu_fight.py \
  --track-b /tmp/track_b.json \
  --baseline-b /tmp/v36_baseline_track_b.json \
  --track-c /tmp/track_c_sponza.json \
  --out /tmp/gpu_scoreboard.md
```
