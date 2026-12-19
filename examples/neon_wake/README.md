# Flint Neon Wake

A real-time **12-pilot TRON fighter-jet light-ribbon dogfight** where **100% of the 3D procedural geometry, 6-DoF flight simulation, AI aces, collision detection, dynamic 3D banked light-wake ribbons, camera math, and clustered light packing execute in Pure Mojo 1.2** — compiled to a **39 KiB `wasm32+simd128` binary (`neon_wake.wasm`)** for WebGPU in the browser, alongside a native **Vulkan 1.3** Pure-Mojo companion.

## Architecture
- **`neon_wake_wasm.mojo` -> `neon_wake.wasm` (39 KiB, `-O3 --Werror`)**: Freestanding zero-allocation Pure-Mojo 1.2 engine core generating all 12 static 3D meshes (90+ vertical-pinstripe obsidian megastructures, curved sky-viaducts, overhead orbital arch, gull-wing TRON interceptor) and streaming all 12 dynamic banked light-wake ribbons & twin parallel engine wakes zero-copy from WASM linear memory straight into Flint's `tools/sketch_webgpu.js` (`rg11b10ufloat` HDR + 1-Pass Compute SPD Bloom + 20 clustered dynamic lights + custom animated WGSL TRON energy-grid & twin-wake plasma shaders).
- **`server.py` + `Dockerfile` + `fly.toml`**: Zero-dependency Python 3 `asyncio` HTTP + RFC 6455 WebSocket server (`30 Hz` snapshots for up to 12 live browser pilots + automatic AI backfill) ready for single-container public multiplayer hosting.
- **`package_web.py`**: Packages the entire self-contained static WebGPU + 39 KiB Mojo WASM bundle (`~568 KiB` total) for Netlify / Vercel / Cloudflare Pages (supports `?ws=wss://your-multiplayer-host/ws`).
- **`neon_wake_native.mojo`**: 100% Pure Mojo 1.2 native Vulkan 1.3 companion (`FlintAaaVulkanRenderer`).

## Live Public URL
- **Play online:** `https://flint-neon-wake.netlify.app` (add `?demo=1` for instant AI Ace cinematic mode, or `?ws=wss://<your-server>/ws` for live 12-player multiplayer)

## Rebuild Pure-Mojo WASM & Launch
```bash
# 1. Recompile Pure-Mojo 1.2 -> neon_wake.wasm (39 KiB, -O3 --Werror)
python3 examples/neon_wake/build_wasm.py --simd128

# 2. Launch 12-player WebGPU + WebSocket server
python3 examples/neon_wake/server.py --port 8765
# Open http://127.0.0.1:8765/examples/neon_wake/ (or ?demo=1 for instant AI Ace mode)
```

## Native Pure-Mojo Vulkan 1.3 Companion
```bash
pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror \
  examples/neon_wake/neon_wake_native.mojo -o /tmp/neon_wake_native
/tmp/neon_wake_native --self-test --out /tmp/neon_wake_native.png
```
