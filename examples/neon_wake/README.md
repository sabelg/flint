# Flint Neon Wake

A real-time **12-pilot TRON fighter-jet light-ribbon dogfight** built natively on **Flint Engine v5 (`v37`)** — zero Three.js, zero external JS/Python dependencies, and a 100% Pure Mojo 1.2 native Vulkan 1.3 companion.

## Highlights
- **Flint WebGPU `v37` Renderer (`tools/sketch_webgpu.js`)**: `rg11b10ufloat` HDR + 1-Pass Compute SPD Bloom + `shader-f16` + 128-bit clustered dynamic lights (12 jet engine lights + 8 city beacons) + Group-0 storage PBR + zero-GC mutable GPU vertex streaming for all 12 banked 3D translucent light-wake ribbons.
- **12-Player Real-Time Multiplayer + AI Aces (`server.py`)**: Zero-dependency Python 3 `asyncio` HTTP + RFC 6455 WebSocket server (`30 Hz` snapshots) with seamless AI backfill when fewer than 12 humans are connected, plus full offline solo play.
- **Pure Mojo 1.2 Native Vulkan 1.3 Companion (`neon_wake_native.mojo`)**: Deterministic 12-pilot flight & wake-collision simulation + `FlintAaaVulkanRenderer` headless neon cityscape & 3D ribbon frame renderer (`--Werror` clean).

## Quick Launch (Browser WebGPU + Multiplayer)
```bash
python3 examples/neon_wake/server.py --port 8765
# Open http://127.0.0.1:8765/examples/neon_wake/ in Chrome/Edge (WebGPU enabled)
# Add ?demo=1 to launch immediately in AI Ace cinematic mode
```

### Controls
- **WASD / Arrow Keys / Mouse** (click canvas to lock pointer, or click-drag): Steer & pitch
- **Shift / Space**: Afterburner Boost
- **E / Right-Click**: Phase Shield (1.35 s invulnerability to slice across enemy light ribbons)
- **C**: Cycle camera mode (Dynamic Chase / Tight Combat / Wide Cinematic)
- **P**: Toggle AI Ace Autopilot
- **R**: Instant redeploy &nbsp;|&nbsp; **M**: Mute WebAudio synth

## Native Pure-Mojo Vulkan 1.3 Companion
```bash
pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror \
  examples/neon_wake/neon_wake_native.mojo -o /tmp/neon_wake_native
/tmp/neon_wake_native --self-test --out /tmp/neon_wake_native.png
```
