# Flint art workflow pilot

Use Alder Pass and Fern Exchange to measure how much hands-on work a reusable art tool saves while preserving the intended image. This is a protocol. Human timings, blind approvals, first-time use and physical-phone results are pending.

## Prepare the comparison

Recruit six working artists. Record each artist’s familiarity with Flint, environment art, materials and command-line tools. Give everyone the same short orientation and one practice asset outside the study. Freeze the Flint revision, source assets, camera, renderer, resolution, reference frames, and allowed documentation. Prebuild both workflows and warm the same starting assets. Record cold setup time separately.

Use **manual** for the existing Flint source-edit, build, render and inspection workflow. Give artists the recipe files, scripts and saved baseline frames they would ordinarily have. Use **desk** for Studio Shot Review, its named controls, solo views and saved review settings. Both workflows may use the same renderer and source assets. Keep agent assistance consistent across conditions and record it. Start each attempt in an independent copy.

| Scene | Brief for both workflows | Evidence for the reviewer |
| --- | --- | --- |
| Alder Pass | Match the supplied target for the wooded ridge, spruce silhouette and pooled mist. Keep the trail visible, the village legible and the camera fixed. | Beauty at frames 0, 106 and 215, the corresponding ridge, canopy and mist masks, and a reopenable take. |
| Fern Exchange | Match the target oxidation on the conservatory ironwork. Preserve the read of the underlying metal, the walnut and the plants under the same opening camera and light. | Fixed-light beauty, oxidation mask and a reopenable material variant with its seed. |

Prepare two visually distinct, comparable reference targets per scene. Artists 1, 2, 5 and 6 use target 1 for their first visit to a scene and target 2 for the second. Artists 3 and 4 use the reverse order. Within each pair the workflow order swaps, so each target is used under each workflow three times per scene. Keep the targets private until each attempt starts.

## Run 24 attempts

Use four attempts per artist. AM and AD below mean Alder manual and desk. FM and FD mean Fern manual and desk. Give the two artists in a row the indicated orders.

| Artists | First artist | Second artist |
| --- | --- | --- |
| 1 and 2 | AM, FD, AD, FM | AD, FM, AM, FD |
| 3 and 4 | FM, AD, FD, AM | FD, AM, FM, AD |
| 5 and 6 | AD, FM, AM, FD | AM, FD, AD, FM |

Start the clock when the artist opens the brief. Stop when they submit the requested evidence. Pause active time only when the artist can do no task work because the machine is busy or a session is interrupted. Count thinking, reading, review and retries as active work. Record elapsed and idle seconds, each render attempt, each request for help and completion. Use the same agreed time limit for both workflows. Record failures at the limit and retain their artifacts.

Capture one row per attempt using the following CSV header. Give the blind reviewers an independent random take code. Store the artist and workflow lookup separately.

```csv
artist,scene,target,workflow,order,take_code,elapsed_s,wait_s,interrupted_s,active_s,attempts,help_count,complete,artifact_path,blind_votes,reopen_pass,notes
```

Ask three reviewers to score the randomized outputs independently against the target. Show identical framing and playback controls with filenames and tool labels hidden. Each reviewer records approve or revise, plus the visible reason. Two approvals accept a take. Reopen each submission in a fresh process. Check the saved values, seed, camera, frame numbers and resolution. Render the same frame and compare decoded RGB pixels on the frozen build and backend. Report any mismatch and the maximum channel error. For Fern, also compare the baked maps.

For each artist compute the median active time over their two scenes separately for manual and desk. Compute the percentage reduction as `100 × (manual − desk) / manual`. Report the median of the six reductions, the six individual values, per-scene results, completion counts, approval totals and reopen totals. A pilot success requires **at least 30% lower median active time**, desk completion and blind approval counts at least as high as manual, and **all submitted desk takes reopening faithfully**. Show incomplete pairs explicitly and report the timing calculation both for completed pairs and with timed-out attempts charged the full limit. A six-artist result describes this pilot.

## Check first use, part revisions and phones separately

Start five additional first-time users at Studio’s Welcome screen. Give all five the prompt “Repaint the miniature car and show me the result.” Start timing when the prompt is visible. Stop when the user shows a rendered car with their selected body color. Record discovery of **Repaint a miniature car**, time to visible result, help requests and the first point of confusion. The target is **at least four of five people unassisted within five minutes**. After recording that outcome, optionally ask them to find an Alder terrain control and switch its preview from mask to beauty.

Run a separate revision check with a fresh copy of `examples/model/orrery.flmodel`. Read and save the source revision. Preview changing the `screw` radial pattern on the rim from 24 instances to 12. Apply once, undo to 24, redo to 12, then save and reopen in a fresh process. Verify the reopened ring has 12 instances, its central bore still passes the mesh probe, and the original `slotted_screw` part retains its dimensions and slot. Submit a different count edit using the original, stale revision and verify rejection with the reopened count still at 12. Capture the baseline, edited and reopened proofs, revision IDs, bore result and source-part comparison. Keep this diagnostic outside the 24 timed attempts.

Run the review and contact viewer on a physical phone. Record device, OS, browser, orientation, viewport, scene, observation and screenshot. Check that a finger can reach the layer selector, scrub control and contact points, the pressed state is visible, and panels leave the subject visible. Record desktop viewport emulation in its own row. Report each device actually tested. Automated native mask checks, browser emulation and cached render timings establish technical behavior. Artist speed, artistic approval and physical touch usability require the corresponding human and device trials.
