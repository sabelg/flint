# The Bellkeeper’s Coast development roadmap

Build the first bay around a place the player passes twice. On the way out, the young ferry pilot walks over the village dock carrying bread for the lighthouse keeper. On the way home, they know how to lower the tide, and that same dock has a door underneath it. The first playable chapter succeeds when someone remembers the dock and rows back to investigate on their own.

Design the coast from the ground up in Flint. Create its characters, buildings and boats in Blender, and give the islands their own music, bell tones and environmental sounds. Choose or build each gameplay system around what the player needs to do here.

## The first five minutes

A child on the quay dares the pilot to strike a harbor bell with a skipping stone. A deeper bell answers from beneath the boat. A ripple crosses the bay, birds lift from a patch of open water, and the lighthouse keeper is still waiting for breakfast. Let the player follow either thread. The keeper can tell them when they last heard that bell. A player who sets out immediately should be able to discover the same place by following the ripples.

## Milestones

| Milestone | What becomes playable | How we decide it is ready |
| --- | --- | --- |
| 1. Walk and row | Make a plain harbor, a skiff, two landing places and a lighthouse silhouette. Walking to the boat, boarding it, rowing across the bay and stepping ashore form one continuous trip. Aim for about a minute on the water. | A new player can make the round trip on a keyboard and on a phone. Bumping a pier, grounding the hull or leaving the skiff behind has a clear recovery. |
| 2. Ring the first bell | Give one stone basin a high and a low waterline. Ringing the bell drains the basin while the note lasts. The fading sound, wet mark on the wall and returning ripples tell the player when the water will rise. | The same tide height drives the visible water, the skiff’s resting height and access to the ledge. The player can predict the return with the sound muted and recover if they miss the ledge. |
| 3. Build the flooded foundry | Make three connected rooms. First expose a stair. Then let water lift a loose float. Finally bring the skiff inside, beach it below a broken staircase and ride it up to the bell loft. | A first-time player can solve the last room using what the first two taught. Every room can be retried locally. Test leaving the boat on either side of each sill. |
| 4. Connect the harbor story | Add the bread delivery, the child’s dare, the answering bell and the view from the loft. From that window, frame the starting dock and show a glint behind its pilings. Put an old ferry chart behind the hidden door. | Players can deliver the bread before or after exploring. Returning to the dock reveals a place worth entering. Reloading preserves the delivery, foundry progress and discovered chart. |
| 5. Finish and share the first bay | Replace the rough geometry with original Blender assets, animate the pilot boarding and rowing, record distinct bell voices, and publish a 15–25 minute chapter in the Flint Art Gallery. | Five new players try the chapter. Aim for four to finish the foundry and three to investigate the dock without a prompt. Watch where the others look before changing a clue. Check startup, sustained frame time, touch controls and resume on a physical Pixel 10 Pro in Chrome. |
| 6. Open the archipelago | Use the ferry chart to open two destinations in either order. In the drowned orchard, a rising tide carries fallen fruit to a stranded boatwright. At the glass abbey, reflected window colors reveal submerged bell chambers. Both discoveries help the village relight its old ferry route. | Each island teaches a new use of the tide and changes something visible back home. Players can visit in either order, pause midway and sail the restored route from beginning to end. |

## Blender art quality standard

Set the visual standard with one finished harbor scene as soon as walking and rowing work. Frame the pilot pulling alongside the quay, with the bronze bell overhead and the lighthouse visible between the pilings. Give each surface a history the player can see: grain following the curve of the hull, a polished patch where hands grip the oar, and a dark band where the tide wets the timber.

| Asset | What it needs to communicate |
| --- | --- |
| Pilot, oar and skiff | The oar entering the water marks the stroke. The flat bow gives the player a place to stand in the foundry puzzle. Set the hull origin and boarding points before animating. |
| Bronze harbor bell | Give the crack in the bronze a recognizable silhouette. Let the clapper swing and the vibration disturb the water so the action reads from the far side of the quay. |
| Village dock and lighthouse | Test the skyline from boat height. Leave a narrow gap between the pilings where the hidden doorway can catch the evening light. |
| Foundry kit | Reuse stone arches, timber platforms, sluice gates and barnacled steps. A pale salt line shows where the water will return. Keep collision surfaces simple and test their height against the finished art. |

Keep editable Blender files and export game meshes as GLB. Compare a Blender reference render with the same view in Flint, then play the approach on the Pixel 10 Pro. From across the bay, the bell and lighthouse should be recognizable by outline. Alongside the dock, wet wood and worn bronze should catch the light differently, and the pilot’s hands should stay on the oar through the stroke. Use this scene as the art reference for the remaining harbor assets.

## Flint implementation and early risks

- **Walking, rowing and looking around.** Prototype an original controller on keyboard and touch. Let the skiff glide after an oar stroke so the player can look toward an answering bell while the boat keeps moving. Set the camera low enough to see under the pier and test boarding while the player is still turning the view. Use Flint’s browser export to playtest that sequence on the phone.
- **Prove one tide puzzle in the browser.** Start with an authored basin, a moving water surface and one shared water-height query. Keep wave detail visual so a crest cannot change whether a puzzle is solvable. Flint’s native buoyancy code is a reference for the skiff. Verify browser behavior independently. [Water physics](../src/flint/physics/water.mojo)
- **Make return trips dependable.** Save the last safe landing, skiff berth and completed discoveries. On reload during a timed tide, restore a reachable landing and a known water level. Test a missed lift, an abandoned boat and a tab closed mid-puzzle.
- **Set the art budget on the device.** Use the blockout for a baseline, then measure the same boat trip with the finished water, bell and skiff. Start with a target of 30 frames per second on the Pixel. If the bell response or steering stutters, simplify water reflections and distant scenery first.

## First build session

Place two piers across a basin and a bell beside a broken stair. Give the skiff a flat deck, one boarding point and a safe place to recover it. Wire up the bell and make one complete trip from the quay to the stair on a phone. Watch whether the player smiles when they realize their own boat is the missing step. That discovery is the reason to build the rest of the bay.
