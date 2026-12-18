# Flint Nature Villa 13

An interactive **3-story contemporary architectural walkthrough** powered by **100% Pure Mojo 1.2 → `43 KiB` WASM32+SIMD (`nature_villa.wasm`)** and **Flint Engine v5 (`v37`) WebGPU** — zero Three.js, zero external JPEG/glTF downloads (`552 KiB` total deployed site vs `>66.7 MB` for Three.js Nature Villa 13).

## Live Public URL
- **Play online:** https://flint-nature-villa-13.netlify.app
  - Deep links: `?dusk=1` (28 real-time clustered warm soffit/interior lights), `?room=3&dusk=1` (Ground Floor Living Room), `?style=1` (*Honey Oak*).

## Verified GB10 WebGPU-vs-WebGPU Benchmark (`1280×720`)
Run `node examples/nature_villa/bench_archviz_vs_three.mjs` (both engines render the exact same 13 Nature Villa meshes + 18 procedural PBR textures):
- **28 Dusk Lights:** Flint `v37` WebGPU **`0.300 ms` GPU** vs Stock Three.js r187 `WebGPURenderer` `0.614 ms` (**`2.05×` GPU / `3.33×` CPU faster**)
- **64 Dusk Lights:** Flint `v37` WebGPU **`0.373 ms` GPU** vs Stock Three.js r187 `WebGPURenderer` `1.103 ms` (**`2.96×` GPU / `3.33×` CPU faster**)

## Rebuild & Package
```bash
python3 examples/nature_villa/build_wasm.py --simd128
python3 examples/nature_villa/package_web.py --out /tmp/flint-villa-dist
```
