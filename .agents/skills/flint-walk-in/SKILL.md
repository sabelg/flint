---
name: flint-walk-in
description: Build scroll-driven, real-time 3D "Walk-In Websites" powered by Pure-Mojo 1.3 WASM + WebGPU (<100 KiB total, zero 30 MB MP4 video bloat, zero Three.js). Supports all 6 walk-in archetypes (Barbershop Walk-In, Bakery Tour, Gym Flythrough, Ghost Gallery, Chaverse Tea House, Alpine Tower Ride) with single-time-value Catmull-Rom spline camera scrubbing, live 3D light/door/oven switches, floorplan minimap, and stop-by-stop CTAs.
---

# Flint Walk-In Skill (Pure-Mojo 1.3 WASM + WebGPU)

Build websites visitors **walk into** by scrolling, dragging, or tapping stops — rendered in real-time 3D at 60 FPS with zero multi-megabyte MP4 decoding lag and zero external JS 3D frameworks.

## 1. Pick the Matching Walk Archetype
Choose by **camera movement**, not industry:

| Archetype | Camera Spline & Interaction | Best For |
|---|---|---|
| **Barbershop Walk-In** | Street -> swinging brass glass doors -> checkered aisle -> hero chair + booking CTA | Local shops, salons, studios, clinics, cafes (default) |
| **Bakery Tour** | Counter -> ovens -> live 3D light & oven switches + top-down floorplan minimap + box builder | Bakeries, showrooms, interactive architectural tours |
| **Alpine Tower Ride** | Vertical glass elevator rising past floors (Lobby -> Atrium -> Sky Lounge -> Rooftop Pool) with floor counter | Real estate, hotels, residential towers, multi-floor venues |
| **Gym Flythrough** | Sweeping fly-through down hall -> pause for membership cards -> rise to overhead overview | Gyms, venues, co-working spaces, large halls |
| **Ghost Gallery** | Curved candle-lit 3D gallery -> click framed works to inspect & add to bag | Galleries, print shops, portfolios, boutique catalogs |
| **Tea House** | Short automatic arrival glide -> settles on interactive signature product switcher | Cafes, restaurants, flagship product launches |

## 2. Core Architectural Rules (What Makes or Breaks a Walk-In)
1. **One Continuous Time Value (`t ∈ [0, 1]`):**
   - Scroll / wheel / scrub bar sets `targetT ∈ [0, 1]`.
   - Every animation frame eases `t += (targetT - t) * k` (skip easing when `prefers-reduced-motion: reduce`).
   - Camera position, look-at target, animated doors/elevators, minimap dot, and editorial stop cards ALL read that exact same `t` — so scrolling up walks smoothly backwards with zero cuts.
2. **Pure-Mojo 1.3 WASM Geometry + Spline Authority (`examples/flint_walkin/flint_walkin_wasm.mojo`):**
   - Evaluate smooth piecewise Catmull-Rom / Hermite camera splines (`wi_eval_camera(ptr, t, parallax_x, parallax_y)`).
   - Rebuild animated architectural parts (swinging doors, rising elevator cabin, dynamic point light intensities when user flips switches) directly in zero-heap WASM memory.
   - Export flat indexed GPU vertex buffers (`px, py, pz, nx, ny, nz, r, g, b, mat_id`) + 4 dynamic studio point lights (`x, y, z, intensity, r, g, b, radius`) + minimap coordinates.
3. **Strict 4× MSAA WebGPU Renderer:**
   - Double-sided studio PBR fragment shader with procedural architectural surface detail (checkered marble, warm terracotta tile, rain-glossed street reflections, oak wood grain, frosted glass, glowing brass & emissive lamps) + 4 real-time dynamic point lights + atmospheric distance fog + ACES filmic tonemapping.
   - Always configure `alphaMode: "opaque"`, validate every WGSL module via `getCompilationInfo()`, and attach `device.addEventListener("uncapturederror", ...)`.
4. **End on an Action:**
   - Every walk has 4 clear stops (`t ≈ 0.0, 0.33, 0.66, 1.0`). The final stop always surfaces the concrete CTA (Book Appointment, Build Croissant Box, Reserve Residence Tour).

## 3. Build, Package & Browser Verification Checklist
```bash
python3 examples/flint_walkin/build_wasm.py
node --check examples/flint_walkin/walkin_webgpu.js && node --check examples/flint_walkin/app.js
python3 examples/flint_walkin/package_web.py --out examples/flint_walkin/dist
```
Before handover, verify live in a browser:
- `0` console/page/WebGPU errors and `0` failed HTTP requests.
- Scroll/scrub smoothly from `0% → 100% → 0%` across every venue: verify doors swing open, elevator rises through all floors, stop cards fade in/out on cue, and live 3D light/oven switches visibly change scene illumination.
- Confirm single-line top bar and clean clearance from any bottom-right hosting badge.
