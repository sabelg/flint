# Flint gallery improvements, December 2026

Use the [public gallery](https://flint-pocket-gallery.damphare33.chatgpt.site) on a phone or desktop. Gallery version 38 includes the multi-prop collision fix. The hardware measurements below used public gallery version 37. The table records what a visitor or developer can try and which results still need field testing.

| # | Improvement | What works and how it was checked |
|---|---|---|
| 1 | Pixel black-screen diagnosis | The phone test orbits the Hilux, walks the Glade, observes an app switch, and records near-black samples, empty buffers, frame intervals and context loss. Chrome correctly detected an intentionally black buffer and recovered its saved report after reload. A rapid Hilux orbit on the NVIDIA workstation measured 151 ms p95 between draws, with no near-black or empty samples. The cause on a physical Pixel 10 Pro remains unconfirmed. |
| 2 | Share a quest across devices | A share link carries the key for an encrypted scene bundle with its GLBs. A clean Chrome profile opened the sender’s scene with the selected bell and all three test props. Links expire after 30 days and accept bundles up to 16 MiB. |
| 3 | Multiple imported props | One editable prop and up to eight retained props share the Glade. Re-select a retained prop to edit it. Tested a rollable, a stackable and a breakable prop together with a designated counterweight. A regression test checks that a two-metre-wide, five-centimetre-thick collider stays above the ground and within reach after overlapping the hero. |
| 4 | Maroon’s hands and feet | Two-bone poses fit three carry widths and the importer reads an authored grip. Uphill, downhill and cross-slope clips target the mill overlook’s 16% grade. The Blender build checks wrist and stance error. Turning with one foot pinned to a particular plank and continuous contact on free-form terrain remain open. |
| 5 | Five first-time players | The playtest link times movement, first lift, plate discovery, bridge lowering, crossing and ringing the bell. Participants can add a note and copy their report. Five independent first-time playthroughs are still needed. |
| 6 | Adaptive phone resolution | Coarse-pointer devices reduce render scale under load. In a 60-second SwiftShader Glade walk the scale reached 0.625 and p95 was 163 ms. On an NVIDIA GB10 workstation, a separate 60-second Glade walk at 412 × 740 reached 20 ms p95 at full scale across 3,594 rendered frames. All 194 canvas samples contained visible pixels. Physical-phone performance remains open. |
| 7 | Progressive model display | The gallery can draw a coarse GLB before the detailed mesh and textures arrive. The belfry progressed from 608 to 3,226 triangles while preserving its handle and collider. |
| 8 | Resource recovery | Thirty animated, textured model import/removal cycles returned measured resource counters to baseline. The browser regression also exercised context restoration. |
| 9 | Distance detail for scenery | Distance-based simplification of the Blender scenery reduces the aspen from 599 to 428 triangles, the fir from 498 to 258 and the belfry from 3,226 to 608. |
| 10 | Comparable Three.js benchmark | Both players orbit the same GLB for 90 frames with matched camera, light, viewport and pixel ratio. Three cold-profile workstation runs per player gave 16.8 ms p95 for both. Test the full game separately. |
| 11 | Repair missing scan coverage | The scanner displays a surface coverage map. Tap a weak area to replace its view while keeping the other views. Browser tests checked repair and restoration. |
| 12 | Capture overlooked surfaces | Add four views tilted above or below the subject. The reconstruction fixtures cover tilted silhouettes. A silhouette visual hull cannot recover interior detail that never changes the outline. |
| 13 | Set real scale | Tap the endpoints of a known length on the reconstructed surface and enter their separation. A synthetic scanner cube measured 0.400 m per side in the Glade, the farm preview and Blender. The Glade retains saved size overrides. |
| 14 | Author pivot and grip | Pick a surface point for the rotation origin and another for the hand grip. Export moves the mesh into the chosen local frame and writes the grip as glTF metadata. The Glade consumes the transformed grip. |
| 15 | Retake part of an acting clip | Replace a two-second segment and blend its boundaries while retaining the rest of the take. Exercised with synthetic recorded motion. |
| 16 | Apply the same take to two characters | Export for a scanned human or the Maroon rig with target height and floor lock. Chrome exported the animated GLB and Blender reopened Maroon’s armature. The recorded wave and walk still need a filmed-subject review for wrist reach, foot contact and torso clearance. |
| 17 | Visible bridge mechanism | The pressure plate travels and the drum and cable respond as the deck lowers. The browser crossing test verifies the bridge becomes traversable. |
| 18 | Mill puzzle | Release the ball on the ramp to depress a second plate and raise the sluice. Native simulation and the browser crossing test exercise the mechanism. |
| 19 | Optional exploration path | The signed side route leads to the mill overlook. It has a walkable timber slope with directional foot placement. |
| 20 | Surface-specific sound | Footsteps and impacts can use wood, gravel, stone and water recordings. Credits identify the four CC0 sources. Perceptual checks still require a listener. |
| 21 | Floating and sinking props | Creek immersion applies buoyancy and drag, with ripples at the surface. Native tests cover a floating crate and sinking stone. |
| 22 | Save a playthrough | Save or continue Maroon’s progress independently of the authored layout. The checkpoint includes mechanisms, the hero, imported models and prop state. A browser test removed a prop and restored it from the saved adventure. |
| 23 | Place props on touchscreens | Drag along the ground, rotate with two fingers or a 15-degree step, and undo a placement edit. A physical-phone usability pass is still outstanding. |
| 24 | Reusable mechanisms | The engine supplies carryable and breakable bodies, plates, hinges, bell triggers and buoyancy. Select two anchors in Studio and export a playable plate-and-gate sketch. Its native and web players import the same mechanism. The export uses the authored world positions and supplies example geometry. |
| 25 | Blender export preflight | The preflight checks an asset before export, including missing images and a misplaced hinge. A deliberately faulty Blender fixture exercised both diagnostics. |
| 26 | Compressed browser meshes | The browser decodes required EXT_meshopt_compression geometry. The belfry shrank from 236,300 to 140,204 bytes with matching rendered pixels. Native import of this required extension is still open. |
| 27 | Reusable spatial audio | The web emitter positions sources relative to the listener. The Glade bell, Hilux engine and farm tank pump use it. |
| 28 | Publish a first prop | The downloadable first-prop project includes a Blender winch, light, orbit view, opacity control and publish script. The script built a standalone HTML file and accepts an SSH destination. |
| 29 | Compare farm layouts | Edit layouts A and B with gate and tank positions, proposed fence and walking routes. The planner reports approximate horizontal lengths. Chrome checked switching plans and restoring them after reload. |
| 30 | Trace a Hilux fault | In the simulated 2KD P0118 case, inspect W1 at the sensor, the THW loom and E8 at the ECU. Compare observations across fault causes and substitutions. Chrome checked part selection, substitution and reset. This branch follows Toyota’s Argentina wiring documentation. Workshop validation remains open. |

## Release checks

All 50 v5 suite executables completed successfully with the standalone warning-as-error build. Four optional checks skipped because the external GEM-X references, DINOv3 checkpoint, decoder checkpoint and MotionBricks files were unavailable. Studio also rendered its headless smoke frame. The selection test exported a pair of anchors twice to separate directories. In Chrome the generated sketch dropped its counterweight two metres and opened its gate.

On public version 38, new browser profiles completed the mill and bridge, shared a multi-prop layout, restored a playthrough, stacked crates, recovered a broken prop and restored a lost graphics context. The scanner, farm calibration, phone diagnostic harness and six-trial renderer comparison were exercised on version 37. Their public code and inputs were carried forward into version 38.

## Repeat the checks

- The [matched belfry report](matched-belfry/README.md) describes the scene, sample size, software renderer and commands for repeating the comparison.
- The [gallery browser tests](../../tests/e2e_creative_3d/common) include the phone report, quest sharing, saved adventures, mill puzzle, scanner editing, animation contacts, spatial audio and Hilux diagnostics.
- The [Blender contact builder](../../examples/sketches/maroon_glade/crossing/build_contacts.py) measures the hand and foot poses. The [mill test](../../examples/sketches/maroon_glade/test_mill.mojo) exercises the deterministic mechanisms.
- The [Studio plate-and-gate walkthrough](../../examples/sketches/learn/plate_gate/README.md) explains how to select the two anchors and run the output.
- The [creator kit](../../examples/sketches/learn/first_prop/README.md) explains how to replace the model and publish it.
- The [Toyota DR201E diagnostic procedure](https://toyotamanuals.gitlab.io/hiluxoct2010/rm/dr201e/m_05_0114.pdf) is the reference for the repair-shop example.
