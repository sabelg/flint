"""Cinderfall Keep — Canonical Open-Source 3D Vertical Slice (`examples/cinderfall/main.mojo`).

Unites every live Flint Engine v5 subsystem in 100% Pure Mojo 1.2 (zero C/C++ wrappers):
  - `WorldRecipeGraph` eroded basalt fjord + spline river/road/bridge + `WfcGrid3D` keep
  - `SdfGraph` Dual-Contouring cliff arch + curvature/cavity/moss weathering
  - 500K-budget GPU indirect grass (`FoliageFieldSystem`) respecting terrain exclusion masks
  - `.flook` Stylized Lookdev 2.0 (`FlookLookdevProfile`) + Vulkan RT VisBuffer renderer
  - `GameplayPlugin` melee combat, dialogue/quests, 2D grid inventory, binary save slots
  - `ParkourSolver` parapet vaulting + `DestructibleComponent` Voronoi keep wall breach
  - `StreamingNavTileCache` `<2`-frame breach rebuild + dynamic enemy breach assault pathing
  - `TearableCloth` battle banners & `TearableGrappleRope` live XPBD tearing
  - Zero-WAV FOA `BiomeWeatherState` + `AcousticPortal` diffraction + `ModalFoleyBank`
  - F6 `TweakPanel` live tuning + `--shots` deterministic GPU PNG capture + `--headless-smoke`

Usage:
  pixi run mojo build examples/cinderfall/main.mojo -o build/flint-cinderfall \\
      -I src -I examples/cinderfall -O3 --fp-mode contract=off --Werror
  FLINT_REQUIRE_GPU=1 ./build/flint-cinderfall --shots --out build/shots/cinderfall_keep.png
  ./build/flint-cinderfall --headless-smoke
"""
from std.collections import List
from std.math import cos, sin
from std.sys import argv
from flint.app.engine_app import AppConfig, EngineApp
from flint.app.game_runtime import GameRuntimeConfig, add_game_plugins
from flint.assets.image import write_png
from flint.core.math import Quat, Vec3
from flint.devtools.tweaks import TweakPanel
from flint.platform.os import env_flag, make_dirs, parent_directory
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    ScalableRenderer,
)
from gameplay import (
    CinderfallGameplayState,
    run_cinderfall_vertical_slice_choreography,
    setup_cinderfall_gameplay,
    sync_tearable_meshes_to_renderer,
    sync_tweak_panel_live,
)
from world import CinderfallWorldState, populate_cinderfall_world


def _pixel_stats(pixels: List[UInt32]) -> Tuple[Int, Int]:
    """Returns `(non_black_pixels, distinct_luma_buckets)` to verify real non-black rendering."""
    var non_black = 0
    var buckets = List[Bool](length=32, fill=False)
    for i in range(len(pixels)):
        var px = pixels[i]
        var r = Int((px >> 16) & 0xFF)
        var g = Int((px >> 8) & 0xFF)
        var b = Int(px & 0xFF)
        if r > 4 or g > 4 or b > 4:
            non_black += 1
        var luma = (r * 77 + g * 150 + b * 29) >> 8
        buckets[luma >> 3] = True
    var distinct = 0
    for b in range(32):
        if buckets[b]:
            distinct += 1
    return (non_black, distinct)


def main() raises:
    var args = argv()
    var shots_mode = False
    var smoke_mode = False
    var verify_mode = False
    var out_path = String("build/shots/cinderfall_keep.png")
    var width = 1280
    var height = 720

    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--shots":
            shots_mode = True
        elif a == "--headless-smoke":
            smoke_mode = True
        elif a == "--verify":
            verify_mode = True
        elif a == "--out" and i + 1 < len(args):
            out_path = String(args[i + 1])
            i += 1
        elif a == "--width" and i + 1 < len(args):
            width = Int(String(args[i + 1]))
            i += 1
        elif a == "--height" and i + 1 < len(args):
            height = Int(String(args[i + 1]))
            i += 1
        i += 1

    var require_gpu = env_flag("FLINT_REQUIRE_GPU")
    var headless = shots_mode or smoke_mode or verify_mode or env_flag("FLINT_HEADLESS")
    var render_tier = (
        RENDER_TIER_0_HEADLESS_SIMD
        if (smoke_mode and not require_gpu and not shots_mode)
        else RENDER_TIER_2_AAA_VISBUFFER_RT
    )

    var app = EngineApp(
        AppConfig(
            title="Cinderfall Keep — Flint Engine v5 Vertical Slice",
            headless=headless,
            worker_threads=4,
            fixed_hz=Float32(60.0),
            max_fixed_steps_per_frame=4,
        )
    )
    var rcfg = GameRuntimeConfig(
        title="Cinderfall Keep — Flint Engine v5",
        width=width,
        height=height,
        headless=headless,
        gravity=Float32(9.81),
        render_tier=render_tier,
        asset_root="assets",
        hot_reload_assets=False,
        vsync=True,
    )
    add_game_plugins(app, rcfg)

    var rend_opt = app.resources.get_ptr[ScalableRenderer]()
    var using_vulkan = rend_opt.value()[unsafe_offset=0].uses_vulkan() if rend_opt else False
    if require_gpu and not using_vulkan:
        raise Error("FLINT_REQUIRE_GPU=1 set, but ScalableRenderer did not initialize Vulkan GPU backend!")

    # Populate procedural fjord world, keep, SDF arch, 500K grass, destructible wall, banners & streaming navmesh
    var world_state = populate_cinderfall_world(app)
    app.insert_resource[CinderfallWorldState](world_state^)

    # Wire Action-RPG gameplay kit, dialogue/quests, parkour, save slots & F6 TweakPanel
    var gp_state = setup_cinderfall_gameplay(app)
    app.insert_resource[CinderfallGameplayState](gp_state^)
    app.startup()

    if shots_mode or smoke_mode or verify_mode:
        # Execute full vertical-slice choreography (dialogue -> parkour -> Voronoi breach -> <2f NavMesh -> combat -> tear -> save)
        run_cinderfall_vertical_slice_choreography(app)
        sync_tweak_panel_live(app)

        # Render 4 stabilized frames for TSR / lighting convergence
        for _ in range(4):
            app.step_one_frame(Float32(1.0 / 60.0))

        var ws_r = app.resources.get_ptr[CinderfallWorldState]()
        var gp_r = app.resources.get_ptr[CinderfallGameplayState]()
        var rd_r = app.resources.get_ptr[ScalableRenderer]()
        if not ws_r or not gp_r or not rd_r:
            raise Error("Cinderfall Keep: missing core resources after run")

        ref ws = ws_r.value()[unsafe_offset=0]
        ref gp = gp_r.value()[unsafe_offset=0]
        ref rd = rd_r.value()[unsafe_offset=0]

        var px = rd.readback_pixels()
        var stats = _pixel_stats(px)
        var non_black = stats[0]
        var distinct_luma = stats[1]

        if shots_mode:
            var dir_p = parent_directory(out_path)
            if dir_p.byte_length() > 0:
                _ = make_dirs(dir_p)
            if not write_png(out_path, px, rd.width, rd.height):
                raise Error("Cinderfall Keep: failed to write PNG to " + out_path)

        print(
            "[Cinderfall Keep] backend="
            + ("VulkanGPU" if rd.uses_vulkan() else "SimdCPU")
            + " size="
            + String(rd.width)
            + "x"
            + String(rd.height)
            + " non_black="
            + String(non_black)
            + "/"
            + String(len(px))
            + " luma_buckets="
            + String(distinct_luma)
        )
        print(
            "[Cinderfall Keep] world: terrain_verts="
            + String(ws.world_out.terrain_mesh.vertex_count())
            + " bridges="
            + String(ws.world_out.bridge_count)
            + " grass_uploaded="
            + String(ws.grass_blades_uploaded)
            + " excluded_cells="
            + String(ws.grass_excluded_count)
            + " flook_bytes="
            + String(ws.flook_json_bytes)
        )
        print(
            "[Cinderfall Keep] gameplay: dialogue="
            + ("OK" if gp.dialogue_completed else "NO")
            + " quest_done="
            + ("OK" if gp.quest_completed else "NO")
            + " parkour_vault="
            + ("OK" if gp.parkour_probe.detected else "NO")
            + " hits="
            + String(gp.combat_hits_landed)
            + " shards="
            + String(gp.breach_shards_detached)
            + " nav_breach_frames="
            + String(gp.breach_nav_rebuild_frames)
            + " breach_path="
            + ("OK(" + String(gp.enemy_breach_waypoints) + ")" if gp.enemy_breach_path_valid else "NO")
            + " torn_edges="
            + String(gp.banner_edges_torn)
            + " split_verts="
            + String(gp.banner_split_verts)
            + " save_ok="
            + ("OK" if gp.save_roundtrip_ok else "NO")
        )
        if shots_mode:
            print("[Cinderfall Keep] Shot written: " + out_path)

        if non_black <= 0 or distinct_luma < 3:
            raise Error("Cinderfall Keep rendered a blank/black frame!")
        if ws.banner_cloth.has_any_nan() or ws.grapple_rope.has_any_nan():
            raise Error("Cinderfall Keep detected NaN in tearable XPBD cloth/rope!")
        if not gp.wall_breached or not gp.enemy_breach_path_valid:
            raise Error("Cinderfall Keep failed breach / streaming navmesh assault verification!")
        if not gp.save_roundtrip_ok:
            app.shutdown()
            raise Error("Cinderfall Keep failed binary save-slot round-trip!")
        app.shutdown()
        return

    # Interactive playable loop (capped safely if no display is present)
    print("[Cinderfall Keep] Interactive mode started (F6 TweakPanel, B breach wall, G slice banner).")
    var frame = 0
    while frame < 1800:
        sync_tweak_panel_live(app)
        var ws_opt = app.resources.get_ptr_mut[CinderfallWorldState]()
        if ws_opt:
            var gust = Vec3(
                ws_opt.value()[unsafe_offset=0].weather.wind_speed_mps * Float32(0.18),
                Float32(0.08),
                Float32(1.6) + sin(Float32(frame) * Float32(0.08)) * Float32(0.6),
            )
            _ = ws_opt.value()[unsafe_offset=0].banner_cloth.step(Float32(1.0 / 60.0), 4, 3, gust)
            _ = ws_opt.value()[unsafe_offset=0].grapple_rope.step(Float32(1.0 / 60.0), 4, 3, gust * Float32(0.4))
        app.step_one_frame(Float32(1.0 / 60.0))
        frame += 1
    app.shutdown()
