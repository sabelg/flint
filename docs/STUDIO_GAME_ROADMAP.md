# Flint Studio Roadmap: Making a Whole Game in Studio

**Goal:** a person can make a complete game in Flint Studio and ship it, without leaving Studio and without writing scene-setup code. That means importing art, placing a level, writing and hot-reloading gameplay, playtesting in the editor, and packaging a build.

**Source:** an expert review of Studio originally written on `main` (`7f64fbb`, 2026-11-21); checkboxes reconciled against actual code in `studio_app.mojo`, `mcp_v2.mojo`, `scene.mojo`, `tools/flint.sh`, and `tests/e2e_studio/` (`ed26a85`). Five reviewers took part: an editor UX lead, a gameplay programmer, a technical artist and animator, a level designer who also covered UI and audio, and a build/release engineer. Code references are approximate (`~`) because the files change often.

---

## 1. Where we are

**Status:** Milestones **M0, M1, M2 (gameplay/runtime), and M3 (shipping)** are implemented in `studio_app.mojo`, `tools/flint.sh`, `mcp_v2.mojo`, and verified by `tests/e2e_studio/` and `examples/test_harness_game/`. The remaining open tracks are **M2 (IDE)** deep TurboMojo integration (beyond PTY launch and async `code_build_jobs` diagnostics) and **M4 (Depth)** authoring tools.

**What works today:**
- **Editor core:** undo/redo that merges rapid edits and keeps up to 512 steps or 64 MB; GPU picking without stalling the frame; move/rotate/scale gizmos with multi-selection, grid/angle snap, and local/world toggle; drag-and-drop hierarchy reparenting; unsaved-changes quit guard and dock layout persistence.
- **Content & scenes (M1/M3):** `AssetRef` serialization in versioned `.flscn` / `.flscnb` scenes with `SceneMigrationRegistry` and opaque unknown-component preservation; real `.glb` import and `.flmat` shared material assets; `AssetServer` resolution and hot reload; skins, morphs, and clips preserved in cooked meshes; project-rooted `<project>/scenes/` and `flint.sh new` loading `assets/main.flscn` with `add_game_plugins` (`RENDER_TIER_2_AAA_VISBUFFER_RT`) and crash handler enabled.
- **Play-in-Editor & gameplay (M0/M2):** PIE runs `STAGE_UPDATE` with `AnimPlugin`, `AudioPlugin`, `AiPlugin`, `NavPlugin`, and `PhysicsPlugin`; `flint.sh gameplay-so` builds and `HotReloadHost` hot-swaps gameplay `.so` plugins; `StudioPlay` input context isolates editor hotkeys; `Shift+F1` toggles game-camera possession; generic `ComponentRegistry` inspector with Add/Remove Component; `InputMap` rebind panel; `GameFlow`, `SaveSlotStore`, and `Tween`.
- **Automation & shipping:** MCP v2 server (`devtools/mcp_v2.mojo`, 39 tools including `scene.save`, `scene.load`, `project.package`, `code.build_hot_reload`, `code.diagnostics`), Studio Build → Package menu + profile picker, incremental SHA-256 cooker, and `examples/test_harness_game/` headless golden-image & replay verification.
- **Hygiene:** Engine zero-leak gate passes with zero external game names (`Maroon`, `deepsong` defaults, `sharddepth`) in `src/flint/`.

### Remaining breaks (M2-IDE & M4)

1. **TurboMojo IDE tight loop (`M2-IDE`):** Studio embeds `tmide` in a PTY (`studio/ide_pty.mojo`, `source_editor.mojo`) and has an async `code_build_jobs` gameplay `.so` builder + Problems diagnostics parser (`studio_app.mojo`), but TurboMojo's own Build/Run actions do not yet drive Studio's `.so` hot-reload/PIE directly, `cmd_new` does not emit `.turbomojo.toml`, and `ide.open` is not yet an MCP tool.
2. **M4 depth authoring tools:** Prefab override apply/revert UI, visual animation graph node editor, UI document/HUD editor, terrain sculpt/paint tools, world streaming sub-levels, and camera rail sequencer remain in M4.

---

## 2. Ranked gaps

| # | Gap | Effort |
|---|---|---|
| 1 | **Asset references in scenes plus real GLB import.** Add an `AssetRef` (path or uuid) on mesh and material components, upload through the model uploader, resolve references when a scene loads, and keep skins and animations in the cooked format. Everything else depends on this. | L |
| 2 | **Gameplay in PIE.** Run `STAGE_UPDATE`. Load a project gameplay `.so` through `HotReloadHost`, with a `flint.sh` target that builds it. Add a play-mode input context and game-camera possession, and install the animation and audio plugins. | L |
| 3 | **Studio → game.** Make Studio project-rooted (`<project>/scenes/`) and have the scaffold load `assets/main.flscn`. Add a Build/Package menu and MCP tools `scene.save`, `scene.load` and `project.package`. | M |
| 4 | **Generic inspector.** Drive it from `ComponentRegistry` codecs and field reflection (`scene/scene.mojo:~147-243`) instead of today's hard-coded `StudioEntityView`. Add Add/Remove Component, and let project components register with Studio. | M |
| 5 | **Version every format and migrate old files.** Make `read_bin` honour its version argument, keep unknown components as opaque blobs, and add migration hooks. | M |
| 6 | **World panels.** Make lights entities, replacing the two hard-coded per-frame point lights (`studio_app.mojo:~3279`). Add sun, sky and exposure controls, an audio emitter and bus mixer, a NavMesh bake with an overlay, and trigger-volume editing. | S each |
| 7 | **Prefabs in Studio.** Add a prefab file format, links from instances to their prefab, and apply/revert of overrides. The engine already supports nesting and overrides (`scene.mojo:~245-465`). | M |
| 8 | **Animation graph editor.** Edit states, transitions, conditions, blend spaces and layers, with a JSON writer and clip and socket pickers. Add hitbox/hurtbox authoring with animation event tracks inside Flint, not through game `flint.toml` entries. | L |
| 9 | **Game flow and level scripting.** Add `entity_from_body`, OnEnter/OnExit helpers, BehaviorTree save plus a component, a game-state machine, scene transitions, save slots, and timers and tweens. | M each |
| 10 | **Larger authoring tools.** Terrain sculpt and paint (rendering lives only in `examples/open_world`), scatter and drop-to-surface, UI documents with a HUD editor, world streaming and sub-levels, and a camera sequencer. | L |
| 11 | **TurboMojo IDE integration.** The in-Studio IDE is the external `tmide` running in a pseudo-terminal (`studio/ide_pty.mojo`, `source_editor.mojo`, `tools/flint.sh` `FLINT_TURBOMOJO`). Its Build/Run buttons only send F-key presses, so edited code never reaches Studio. Connect it to the gameplay `.so` hot reload, compiler errors and code navigation (see M2 below). | M |

---

## 3. Milestones

Each milestone ends with an acceptance test played on a **test-harness game**: a small, original 3D action level built only in Studio. Fixes found while building it go into Flint, not into the game.

### M0: Studio as a safe daily tool (1–2 weeks)

**Editor safety**
- [x] Esc no longer quits Studio. Add an unsaved-changes guard on quit and a "*" marker for unsaved changes.
  Done: `request_quit` opens the unsaved-changes modal ([`studio_app.mojo`](../src/flint/studio/studio_app.mojo)) and `mark_dirty` adds the " *" title marker; covered by `test_m3b_f11_input_context_hotkeys_dirty_modal_and_layout` ([`tests/test_studio_core_bugs.mojo`](../tests/test_studio_core_bugs.mojo)).
- [x] Turn off editor hotkeys during PIE (use a play-mode input context).
  Done: the `StudioPlay` input context blocks the editor's bindings, and Esc in PIE only releases the pointer (`pie_release_cursor`, [`studio_app.mojo`](../src/flint/studio/studio_app.mojo)); covered in [`tests/test_studio_core_bugs.mojo`](../tests/test_studio_core_bugs.mojo).
- [x] Save and restore the dock layout with the existing `DockSpace.save_json` / `load_json`.
  Done: `_load_studio_dockspace` / `_save_studio_dockspace` ([`studio_app.mojo`](../src/flint/studio/studio_app.mojo)); JSON validation covered by `test_m3a_dockspace_json_validation_and_env_spotlight_tier0`.
- [x] Add F to frame the selection, Ctrl+Shift+Z for redo, Ctrl+C/V built on duplicate, and a local/world gizmo toggle.
  Done: implemented in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo) (`frame_selected`, `Ctrl+Shift+Z`/`Ctrl+Y` redo, `copy_selection`/`paste_selection`, `gizmo_local` toggle `X`); covered by `tests/e2e_studio/tier1/t1_m0_studio_core.mojo`.

**Inspector**
- [x] Rename entities with the existing `text_input` widget.
  Done: entity rename `text_input` wired in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo) & [`studio_panels.mojo`](../src/flint/studio/studio_panels.mojo).
- [x] Show the collider kind and size, `is_trigger`, friction and restitution.
  Done: Inspector physics card exposes collider shape/extents, `is_trigger`, friction, and restitution ([`studio_app.mojo`](../src/flint/studio/studio_app.mojo)).
- [x] Show the material fields that already exist: emissive, clearcoat, sheen, subsurface and opacity.
  Done: Inspector surface card exposes emissive, clearcoat, sheen, subsurface, and opacity ([`studio_app.mojo`](../src/flint/studio/studio_app.mojo)).

**Spawning, plugins and PIE**
- [x] Add spawn cards: Empty, Cube, Point Light, Camera and Audio Emitter. Light entities replace the hard-coded lights.
  Done: `spawn_card_entity` ([`studio_app.mojo`](../src/flint/studio/studio_app.mojo)) and entity-driven lights; covered by `test_m3b_f13_recursive_asset_browser_and_spawn_cards`.
- [x] Install the animation and audio plugins and register their codecs.
  Done: `AnimPlugin`, `AudioPlugin`, `AiPlugin`, and codecs wired into Studio ([`studio_app.mojo`](../src/flint/studio/studio_app.mojo)); covered by `test_m3b_f14_f15_plugins_navbake_overlays_spotlight_and_scenes_root`.
- [x] Run `STAGE_UPDATE` in PIE.
  Done: PIE ticks `STAGE_UPDATE` in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo).
- [x] Add a "Bake NavMesh" menu item with a debug overlay.
  Done: `bake_navmesh` and `nav_debug` overlay in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo).
- [x] Add sun direction, sun radiance and exposure sliders.
  Done: `sun_azimuth`, `sun_elevation`, sun radiance, and exposure controls in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo).

**Asset browser**
- [x] Point the asset browser at the project directory and remove the 10-entry limit.
  Done: recursive project asset browser without the 10-entry cap; covered by `test_m3b_f13_28_assets_spawn_cards_layout_and_clicks`.

**Engine hygiene**
- [x] Remove "Maroon", the "deepsong" default and "sharddepth" from the engine. Use the project name for crash and log paths.
  Done: zero external game names remain in `src/flint/`; verified by `tools/sync_from_deepsong.sh --verify` and `tests/test_hygiene_and_cooker.mojo`.
- [x] Turn on the crash handler in the `new` template.
  Done: `cmd_new` in [`tools/flint.sh`](../tools/flint.sh) sets `AppConfig(..., enable_crash_handler=True)`.

**Acceptance:** the gate passes; a scene with lights, a trigger and a baked NavMesh saves and reloads unchanged; Esc and Delete in PIE don't touch the editor.

### M1: Content comes in (3–4 weeks)
- [x] Add an `AssetRef` component field, with paths relative to the project, serialized in `.flscn` and `.flscnb`.
  Done: `flint.assets.asset_ref.AssetRef` wired across mesh, material, rig, graph, audio, and prefab components in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo) and [`scene.mojo`](../src/flint/scene/scene.mojo); covered by `tests/e2e_studio/tier1/t1_m1_assets_scene.mojo`.
- [x] Clicking or dropping a `.glb` loads the model, uploads it and spawns real mesh and material entities. Apply the same fix to MCP `procedural.generate_asset`.
  Done: `.glb` import uploads meshes/materials/rigs in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo) and MCP `procedural.generate_asset`; covered by `tests/e2e_studio/tier1/t1_m1_mcp_assets.sh`.
- [x] When a scene loads, resolve its asset references through `AssetServer`, including hot reload.
  Done: scene asset resolution and hot reload via `AssetServer` in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo) & `flint.app.game_runtime`.
- [x] Keep skins, morphs and animations in the cooked mesh format.
  Done: skins, morph targets, and clips preserved in [`assets/server.mojo`](../src/flint/assets/server.mojo); covered by `tests/e2e_studio/tier1/t1_m1_rig_mat_prefab.mojo`.
- [x] Skinned characters animate in the viewport and in PIE, with clip and graph pickers and a bone/socket inspector.
  Done: `SkeletonInstance`, clip/graph pickers, and bone/socket inspector wired in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo).
- [x] Add shared material assets with texture slots.
  Done: `.flmat` shared material assets (`flint.assets.flmat`) with texture slots and Inspector editing in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo).

**Acceptance:** drop a rigged character and props into a scene; the character plays an idle; save, restart Studio and reload, and it comes back identical.

### M2: Behaviour runs (3–4 weeks)
- [x] Add `flint.sh gameplay-so`, which builds the project's gameplay `.so`. PIE loads and hot-swaps it through `HotReloadHost`.
  Done: `cmd_gameplay_so` in [`tools/flint.sh`](../tools/flint.sh) and `HotReloadHost` + `code_build_jobs` integration in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo); covered by `tests/e2e_studio/tier1/t1_m2_hot_reload_gameplay.sh`.
- [x] Project components register with Studio, and the inspector becomes generic with Add/Remove Component.
  Done: `ComponentRegistry` codecs and Add/Remove Component in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo).
- [x] Add a game camera: the player can possess it in PIE and leave with Shift+F1.
  Done: `pie_toggle_camera` (`Shift+F1`) in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo).
- [x] Add trigger helpers (`entity_from_body`, OnEnter/OnExit), BehaviorTree save plus a component, and an InputMap editor panel.
  Done: `entity_from_body` ([`physics/plugin.mojo`](../src/flint/physics/plugin.mojo)), `BehaviorTreeComponent` ([`ai/`](../src/flint/ai)), and `PANEL_INPUT_MAP` rebind panel ([`studio_workspace.mojo`](../src/flint/studio/studio_workspace.mojo) / [`studio_app.mojo`](../src/flint/studio/studio_app.mojo)); covered by `tests/e2e_studio/tier1/t1_m2_plugins_ai_flow.mojo`.
- [x] Add a game-state machine, scene transitions, save slots, and timers and tweens.
  Done: `GameFlow`, `SaveSlotStore`, and `Tween` in [`app/flow.mojo`](../src/flint/app/flow.mojo).

**Acceptance:** a playable loop in PIE: move, fight one enemy that uses a BehaviorTree, pick something up, reach a goal trigger. Editing gameplay code reloads it without restarting Studio.

#### M2 (IDE): TurboMojo integration
Gameplay code is written in TurboMojo (`tmide`, opened in Studio with F8). This track makes the edit → build → play loop work without leaving Studio.

- [ ] **Build calls the real build.** TurboMojo's Build in a Flint project runs `flint.sh gameplay-so`. Studio hot-swaps the resulting `.so` into PIE, or into the next PIE session if it isn't running. Use the project's `.turbomojo.toml` `[run]` entries, not F-key presses sent from `source_editor.mojo`. (Note: Studio's own `code_build_jobs.start_gameplay_so_build` and MCP `code.build_hot_reload` are implemented, but `source_editor.mojo` still launches `tmide` via PTY without wiring `tmide`'s Build button.)
- [ ] **Run plays in the editor.** TurboMojo's Run starts or restarts PIE in the open Studio instead of launching a separate program.
- [x] **Compiler errors.** Build output is parsed into file:line:col diagnostics (`flint.devtools.diagnostics` / `code.diagnostics`), shown in Studio's Problems list and as a toast, and a failed build keeps the last good `.so` loaded. (Jump-to-line into TurboMojo remains tied to `ide.open` below.)
- [ ] **Code navigation from the editor.** In the inspector, "Open source" on a project component or system jumps to its definition in TurboMojo. Add an MCP tool `ide.open` (path, line) so agents can do the same.
- [ ] **Reliable launch.** Resolve `tmide` and `tmide-gui` from the project, then `FLINT_TURBOMOJO`, then the pixi env, then `PATH`. If it is missing, Studio shows a message with the install command instead of failing, and Studio stays usable.
- [ ] **Keyboard ownership.** While the IDE panel has focus, every key goes to TurboMojo and no Studio hotkey fires, using the same capture rules as `UiContext.wants_keyboard()`.
- [ ] **New projects come IDE-ready.** `flint.sh new` writes a `.turbomojo.toml` with `gameplay` (build `.so`), `game` (run) and `test` targets and the Flint include paths.
- [ ] **Tests.** A headless test uses a fake `tmide` on `PATH` (extending `tests/test_studio_ide.sh`). It covers launch, Build → `.so` reload, error parsing and jump-to-line.

**Acceptance:** with PIE running, change a value in a gameplay system in TurboMojo and press Build. The running game picks it up within a few seconds, with world state kept. Introduce a type error: Studio lists it, clicking it opens the line, and the game keeps running the last good build.

### M3: It ships (about 2 weeks)
- [x] Studio runs from the project directory; scenes live in `<project>/scenes/`.
  Done: `FLINT_STUDIO_PROJECT` + `<project>/scenes/` in [`tools/flint.sh`](../tools/flint.sh) & [`studio_app.mojo`](../src/flint/studio/studio_app.mojo).
- [x] The `new` scaffold loads `assets/main.flscn` and pins the engine commit; `flint_version` is enforced.
  Done: `cmd_new` in [`tools/flint.sh`](../tools/flint.sh) loads `entry_scene` via `GameFlow.transition_to_scene` and enforces `flint_version` in `flint.sh`, `tools/run.sh`, and `check_flint_version_pin`.
- [x] MCP tools `scene.save`, `scene.load` and `project.package` ([`mcp_v2.mojo`](../src/flint/devtools/mcp_v2.mojo)); covered by [`tests/test_flint_v5_assets_studio_mcp.mojo`](../tests/test_flint_v5_assets_studio_mcp.mojo) and [`tests/e2e_studio/tier1/t1_m3_shipping_vfs.sh`](../tests/e2e_studio/tier1/t1_m3_shipping_vfs.sh) (case 4).
- [x] Add a Build → Package menu item using the profile picker.
  Done: `package_project` & `package_project_with_profiles` in [`studio_app.mojo`](../src/flint/studio/studio_app.mojo).
- [x] `package` uses the incremental cooker with a cache directory.
  Done: incremental cooker cache wired in `cmd_package` ([`tools/flint.sh`](../tools/flint.sh)) and verified by `tests/test_hygiene_and_cooker.mojo` & `tests/e2e_studio/tier1/t1_r1_hygiene_cooker.sh`.
- [x] Every schema has a version and migration hooks; unknown components load as opaque blobs.
  Done: `SCENE_SCHEMA_VERSION`, `SceneMigrationRegistry`, and opaque unknown-component retention in [`scene.mojo`](../src/flint/scene/scene.mojo).
- [x] Add a game-content test harness: headless golden-image and input-replay checks run from `run.sh`.
  Done: implemented in [`examples/test_harness_game/`](../examples/test_harness_game/) (`golden/`, `tools/run.sh`, `--golden-check` / `--replay-check` / `--record-golden` / `--record-replay`).

**Acceptance:** a level made in Studio, packaged from inside Studio, plays from the bundle's `run.sh` on a clean machine.

### M4: Depth (ongoing)
- **Scene and animation authoring:** prefab assets with apply/revert of overrides; an animation graph node editor; hitbox and animation event tracks; folding the motion and take tools into Studio panels.
- **Interface:** UI documents with a HUD and menu editor (progress bars, images, world markers, state bindings).
- **World building:** terrain sculpt and paint with heightmap import; scatter and drop-to-surface.
- **Large worlds and cinematics:** world streaming and sub-levels (additive load, cells); a camera sequencer on `CameraRig` rails and `curve_editor`.
- **Platforms and AI tooling:** windowing beyond Wayland; MCP resources and prompts so an agent can build a whole game.

---

## 4. Principles
- **Wire before building.** Most gaps are about connecting existing engine systems to Studio, so prefer that over new runtimes.
- **Studio output is the game's input.** Anything authored in Studio must round-trip through files the shipped game loads.
- **Standalone.** No game names in `src/flint/`, `bash tools/flint.sh gate` passes with zero warnings, and the work stays 100% pure Mojo, as `AGENTS.md` requires.
- **Every Studio feature gets an MCP tool**, so agents can build and test games headlessly.
