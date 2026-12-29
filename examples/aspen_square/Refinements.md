# Aspen Square • Flint v37

## Interior lighting and furnishings

Four additional camera positions make the finishes easy to examine from the directory. The bedroom, kitchen and reading nook are in Studio 215. Hearthside looks back toward the lobby seating.

* Each floor has a map of balcony openings. When the camera enters a suite, the shader estimates how much sky each surface sees through its window and samples the occupied volume along that direction. Window highlights on enamel, glass and polished metals change with the viewing angle. Narrow objects can escape the occlusion estimate.
* Shams have a pinched seam and a closed surface. The duvet, throw and curtains have modeled folds. The close views also show stitching, cloth weave and changes in sheen. The room designs use a selection of headboards, lighting and [original prints](Prints.md).
* The kitchen has a recessed sink, a curved tap, open shelving, a hood, a hob and an oven. Crockery, a kettle and a coffee station give the counters a sense of scale. The checker verifies the fit between the cabinets, counter and hob.
* The seated views show new upholstery, cut flowers, glazed vessels, books and hearth tools. Bathroom vanities have modeled bowls and toiletries.
* Distant furnishings use a coarser triangle grid while preserving the silhouette near the viewer. The touch profile halves both dimensions of the room-sign texture. The two profiles share the full model and collision data.

The summer comparison reproduces the same four camera positions in the preceding build and this one. It shows the change in appearance, without measuring fidelity to hotel photographs.

## Photographic lighting and materials

The earlier lighting update introduced a summer setting with the same walking controller and collision bounds as winter.

* The Mojo build traces 3,072 rays per lamp into the occupied volume. A second set of 40 directions gathers first-bounce color and sky exposure at 822,528 half-meter probes. This is an approximate static irradiance field. Moving doors and seasonal plants do not rebake indirect illumination.
* During exploration, local depth maps add shadows from two or four nearby overhead lamps. GGX highlights, material roughness and normal maps govern direct specular light. Planar reflections share one target that follows the floor, pool or nearest bathroom vanity. Other windows use an environment approximation.
* The barrel chairs use swept upholstery, curved returns and rounded seat cushions. A new coverlet follows the roll of the mattress. Vases use turned profiles, and the room textiles include an Oushak rug with a bound edge.
* The renderer uses subpixel sampling when the camera stops. It resets the image history on movement. The thin-lens approximation samples the depth buffer at the center of the image. The lens controls also apply to photo export.
* The July and winter settings change foliage, landscaping, sky, ground cover and pool atmosphere. The upper Durant return has new supports and a framed end wall.

## The previous 30 passes

Each pass was built and captured in the browser. This history describes the foundation of the current version.

## Architecture

1. Recessed the Cooper entrance under timber ribs, a bronze fascia and a lit sign. Added brick piers and sconces.
2. Layered balcony steelwork, cap flashing, snowy rails, brick piers, terraces and roof trim.
3. Rebuilt the lounge with an oak fireplace wall, a long firebox, a ceiling reveal, ring chandelier and curved seating.
4. Added room-number plaques, lever and lock hardware, illuminated sconces and brushed lift trim.
5. Layered the drapes and tracks, added balcony latches and coordinated the two sliding entrance panels.

## Surface detail

6. Packed the scanned surface pairs into a mipmapped texture array and applied the brick relief.
7. Aligned oak boards and walnut grain to the surfaces. Added recessed slat grooves.
8. Added stacked masonry, damp paving, marble counters, ceramic grout and roughness variation.
9. Applied fabric weave, leather highlights, woven rug checks and grazing-angle cloth sheen.
10. Added plaster relief, patina and directional brushing to metal hardware.

## Light and reflection

11. Expanded each lighting cell to eight ranked emitters with cheaper secondary contributions.
12. Added light falloff from the windows and warm indirect fill. Balanced the corridor's ceiling, carpet and doors.
13. Filtered directional shadows, limited light passing between floors and varied hearth light over time.
14. Reconstructed normals from depth across surface edges and increased desktop contact-shadow sampling.
15. Added angle-dependent floor and glass reflectance, damp roughness, metal highlights and spa reflection height.

## Winter and the courtyard

16. Modeled new tapered side sprays for the spruce whorls with fine needle gaps and uneven snow.
17. Added snow drifts, bronze lantern collars and planters with branching stems, leaves and berries.
18. Added scanned snow, broken curb banks, wind-driven flakes and height-dependent haze.
19. Reworked the water with submerged tile lines, ripple highlights, foam, waterfall streaks, coping and rail fasteners.
20. Added drifting steam, folded towels, parasol hardware and framed gallery railings facing the courtyard.

## Furnishings

21. Reshaped soft seating with edge creases, tufting, piping, pillow seams and feet.
22. Built a curved, folded coverlet mesh, layered throws, pillows and detailed bedside furnishings.
23. Added espresso machines, cups, a draining rack, cooking controls and hanging towels.
24. Reworked fire movement, ember beds, grate irons, books, candles and small botanical arrangements.
25. Varied framed art, leaf veins, table settings, flowers, bathroom fittings and textiles.

## Camera, performance and verification

26. Tuned highlight compression, shadow color, saturation, vignetting and film grain.
27. Added an on-demand planar reflection for vanity mirrors, and balanced the glow around lamps.
28. Reused visibility lists over small camera movements and simplified distant meshes.
29. Added a depth prepass for opaque geometry, a touch-oriented graphics profile, a live detail selector and touch-sensitive camera controls.
30. Fit the corridor lens and camera, corrected door and carpet lighting and finished the meeting-room details, vanity glaze and rug borders. Rebuilt and tested all 16 saved views.

## The 100-suite collection

Each suite number has a stable combination of finish palette and design details. Palette choices extend from upholstery to cabinetry, tile, metal and hearth stone. Wall panels, ceiling beams, picture groupings, pendants, rugs, headboards and seating arrangements vary among rooms. Some studios reverse the positions of the sitting and sleeping areas. The underlying plans still share architectural features.

The streets have recessed shop displays, lintels, awnings, windowsills, trees, grates, benches and planters. The new display images sit behind modeled frames. The fronts represent street scenery. Seasonal planting, timber trellises, hanging baskets and improved surface reflections extend the garden through the courtyard. See the [art notes](Collection-art.md) for both new texture sheets.

The gallery uses actual daytime renders with the controls hidden. The collection check compares all 4,950 pairs of room images at reduced resolution to flag identical frames and identify visually similar pairs for review. Differences in camera position can also change a score. The check cannot establish photographic accuracy. The 24 saved views and 100 room arrivals are exercised on desktop and emulated touch in summer and winter.

## Light transport and the second interior pass

The current v6 scene stream includes 100 individual design briefs in Mojo, 129 destinations for bedroom inspection and 28 hotel viewpoints. The bedroom camera search runs after collision placement. It tests clearance and the segment toward the headboard, with side views in narrower alcoves. The numbered guest register still follows the published unit schedule. Shapes, joinery, lights, decorative objects and bedding have original variations. The new NativeMesh catalog includes a draped arm throw and a piped bolster. The two café counters, reception, meeting room, storefront displays and garden terraces now have additional geometry at seated and eye level.

The lighting bake scatters lamp energy and samples window apertures and solar visibility on the voxel grid. It gathers a second diffuse bounce in separate buffers, then stores a pair of RGB fields for each of 822,528 positions. Ambient visibility shares the alpha channel. The two fields are sampled separately for dusk and daylight. This is an approximation based on coarse voxelized surfaces. It does not resolve all glossy light paths, transparent occluders or fine penumbrae. Reflections use a single planar capture with the bathroom mirror taking priority. The two seasons share static indirect illumination. Normal maps and roughness are rebuilt from the same original source library at two resolutions.

The host groups small pieces by suite or spatial cell. It streams visible instance ranges to WebGL, keeps their geometry resident, and uses conservative vertex rejection in each camera and its reflection. A compact R8 label atlas and a half-resolution occupancy texture on touch reduce GPU memory. The hosted build uses WebP for delivery. The material arrays decode into conventional GPU textures. It loads one compressed geometry bundle for the full hotel so the user can jump between suites instantly after loading.

Run `visibility_check.cjs` to compare all suite arrivals and saved views with spatial rejection enabled and disabled. It reads every seventh RGB pixel and reports image differences and submitted triangles. The motion check covers all suites and saved views with 24 moving frames per case. Its elapsed times include a synchronous completion read after each sequence. They are throughput measurements on the test GPU. Touch emulation does not model a phone's processor, heat, browser limits or memory pressure.

## Scope

The room schedule is based on public references. Repeated furnishings, schematic back-of-house spaces, surrounding buildings and some private layouts remain interpretations. Weather and lighting are simulated. The hotel is an interactive architectural model, with scenery and water acting as boundaries. The preview was recorded from its actual renderer. Only the three native Vulkan inspection frames use a simplified material set.

## Individual residences and the valley

The new layout register separates the service core, hearth and sleeping zone from the design and material register. Bed rotations transform the nightstands, headboard, bedside lights, camera direction and matching collision shapes together. The camera solver checks a cone toward each headboard to keep tall partitions out of the frame. Upholstery, folded linens, hollow crockery, bathroom hardware and kitchen accessories are shared native meshes. Additional bedrooms within one residence draw on separate furniture and fabric combinations.

The surrounding town includes fourteen scenic lodges, twenty-six shop façades and twelve sculpted sections of foothill. The neighboring windows vary in depth, shutters, curtains, open blinds, plants and interior lighting. These buildings form the backdrop to the streets. Their interiors are outside the walking area.

## Mountain terrain and millwork

The elevation grid reaches 14.5 km from Aspen Square. Flint constructs indexed mountain geometry from the local USGS samples. The main camera and planar reflections depth-test the slopes independently. A six-face reflection probe captures those slopes for polished materials. Clouds, rocks, tree cover, shadows and snow use the same coordinates in both seasons. The walkthrough contains no panoramic mountain textures. See the README for provenance and regeneration.

The bedroom and common-room pass adds fitted headboards, bedside units, cabinetry, stepped cornices, detailed masonry hearths, raised door panels, wall lanterns, vanity mirrors and balcony returns. A shared pocket-door pivot moves the entire leaf, both handles and the inlay together. The corridor side uses wood veneers. On the inside, the finish follows each suite’s design. The daylight pass integrates light over the window opening, with separate attenuation from walls and the balcony, and refines cloth, enamel, stone and tile. Close polished surfaces have a short screen-space reflection trace. The touch profile uses fewer steps.

`terrain_check.cjs` compares summer and winter views in four directions after translating an elevated camera 84 m without turning it. `portal_check.cjs` checks the assembled pivots and captures each entry before and during the approach. Both tests cover desktop and touch emulation. The model remains a visual interpretation. The image comparisons and geometry checks cannot establish photographic equivalence or verify physical phone performance.
