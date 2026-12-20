# Park capture field card

## Before departure

- Keep each camera's clock synchronized to UTC. Enable flight logs, GNSS and per-clip SRT subtitles. Record which altitude is relative to takeoff, ellipsoidal or orthometric. Preserve the source card, filenames and folder order. Record the camera model, video crop, actual equivalent focal length and any stabilization or zoom changes.
- Record a short representative take including one automatic file split. Confirm the original codec decodes on the workstation and GPS follows the correct clip. MP4 and MOV are containers. The integration fixture used MPEG-4 video at 1080p. Real 4K/6K and HEVC need a preflight check.
- Plan separate passes for mapping and appearance. Keep a consistent distance from terrain and avoid changing lenses, digital zoom or resolution mid-pass. Higher altitude covers more area at lower ground detail. Pick altitude from the smallest visible feature you need, the camera footprint and site constraints.

## Fly for connected imagery

1. Fly parallel nadir strips with the camera straight down (−90° gimbal pitch), extending beyond the intended boundary. Add crossing strips over changes in relief. Target at least 80% forward and 75% lateral overlap between **retained images**. Aim for 85% in both directions over dense foliage. See [PIX4D overlap guidance](https://support.pix4d.com/hc/how-to-verify-that-there-is-enough-overlap-between-images-pix4dcloud).
2. Repeat from different headings at roughly −60° to −45° pitch. Use slow arcs around structures and overlapping approaches. Include common stationary features across passes and turns. Avoid isolated pans from one location. Record full-resolution stills as well as original 4K or 6K video at 30 fps, or 60 fps if light and bitrate permit.
3. Start around 2–4 m/s for a detailed pass, then check the imagery. For footprint length L, speed v and retained-frame gap t, approximate forward overlap is 1 − vt/L. For L = 40 m, t = 2 s and 80% overlap, keep v at or below 4 m/s. Lost frames or nearby treetops reduce overlap. The selector examines roughly three candidates per second and can skip longer intervals.
4. Lock white balance and keep exposure and focus consistent. Aim for a fast shutter such as 1/800 to 1/1600 s in adequate light. At 4 m/s and 1 cm/pixel, 1/800 s gives about half a pixel of translational smear. Check fine grass, corners and shadows at full size. Favor calm, evenly lit conditions. Moving leaves, water, glare and deep shadows can break matches.
5. For eye-level realism, add overlapping ground walks and oblique stills of paths, trunks, entrances and areas under canopy. Include features already visible from above. Surfaces hidden in every view remain unknown. A DTM suppresses vegetation and buildings.

## Measure separately

For metric work, distribute surveyed ground control across perimeter, interior and height changes. Record the horizontal CRS, units, vertical datum and uncertainties. Mark the same centers in multiple images. Reserve separate, spatially distributed checkpoints that never enter the solve. Save ODM observations as `gcp_list.txt` with **exact** image names. Prefer original stills for control because automatic frame names depend on selection.

Compute horizontal RMSE as the square root of the mean of ΔE² + ΔN² and vertical RMSE as the square root of the mean of ΔH² using independent points in the same reference frame. Report point count, signed height bias, outliers and datum. GNSS tags, registration count, resolution and contour spacing cannot establish survey accuracy. This workflow does not certify the ground or compute checkpoint errors automatically.

## In Studio

1. Open **New flight** in Reality capture. Each flight gets its own source folder and publishes to the current Studio project's Assets. Select originals together or in batches. Match `DJI_9.mp4` to `DJI_9.srt` or a UTC-aligned `DJI_9.gpx`. SRT takes precedence. Keep filenames unique. Where known, add `camera.json` mapping exact video names to integer 35 mm-equivalent focal lengths, for example `{"DJI_9.mp4":20}`. This is a focal prior, not a calibrated distortion model.
2. If disconnected, reopen that flight and reselect the same files. Verified chunks are reused. Choose **Build terrain**. Review the stage and log. Use **Cancel job** or **Resume processing** for an interrupted run. A corrected input set needs a new flight.
3. Inspect frame selection, timing warnings, registered cameras and missing terrain before using exports. Check GPS against known landmarks. A relative timeline cannot prove continuity. Open **Explore terrain and contours** for surface layers. Shift-click to estimate distances and plan area. Drag to orbit, right-drag to pan and scroll to zoom. Aim at valid ground, choose **Ground follow**, select **Explore**, use WASD and the mouse, and press Escape to leave. Gaps and steep steps can stop the camera.
4. Download the GLB, maps, contours, cloud, logs and camera data where available. Keep the captured GLB as a source. Save edits in a separate scene or copy. The native Assets panel may need a refresh or a fresh session.
