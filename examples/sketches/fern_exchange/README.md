# The Fern Exchange

Start in the Fern Exchange and walk through its clock gate. The street continues through Copper Bazaar, Condensate Works, the Spillway, Wheel Garden and Lantern Arcade to Violet Junction. The location names and passages interpret the cuts between shots in the reference video.

Walk with WASD, arrow keys, or a tap on the path. The destination buttons walk the surveyor to the next or previous room. Manual movement or Stop walking interrupts the trip. Approach the wheeled nursery keeper and press E or select Inspect keeper. Tapping the keeper also walks up for a closer look. Escape or Back to the aisle returns to the walk.

In each district, select **Watch robot**, press **E**, or tap its workstation for a close-up. **Back to walk** or **Esc** returns to the same spot. With reduced motion enabled, the machines wait until you select a close-up.

| District | What to watch |
| --- | --- |
| Copper Bazaar | The porter pays out cable over a turning sheave. The scale bed compresses under the winding and its needle settles. |
| Condensate Works | A rail-mounted sampler fills a vial in the clarifier and delivers the sample to the assay jaws. |
| Spillway | A bracing arm grips the saddle before the powered socket turns the bypass wheel. The pressure reading follows the valve. |
| Wheel Garden | A piston drives the spray. The optical head leads each sweep, and water beads fan out and land in the planted border. |
| Lantern Arcade | Film winds through a tension roller while the projectionist checks the screen and refocuses the twelve-frame swan film. |
| Violet Junction | The counterweighted lift indexes between three ceramic terminals. The sprung probe seats against each contact, and the meter overshoots and settles. |

Build from the Flint repository root with `bash tools/flint.sh sketch examples/sketches/fern_exchange/main.mojo --release --web --out build/art-gallery/fern-exchange.html`.

Flint builds the iron ribs, clock gate, shop counters, keeper and articulated surveyor from editable Mojo geometry. The source archive includes the finished textures. For the progressive gallery build use `FLINT_PLANAR_TEXTURES=1 FLINT_MOBILE_TEXTURE_CAP=1024` and replace `--web` with `--web-hosted`.

### Check the probe contact

Open the exported page with `?flint-contact=1&flint-contact-preset=junction-probe`. Choose a socket, scrub the ten-second cycle, and use **Jump to worst frame** to see the largest distance between the marked attachment points. The middle socket is seated twice per cycle. Set **Move test bus along Z (mm)** to 5 and select **Check contact** to see the shifted rack fail a 1 mm tolerance. Set the offset to zero to restore the rack. **Save review** writes the measurements, tolerance, points and offset to JSON. **Open saved review** restores the settings and measures them again against the matching export.

For another baked sketch, open its export with `?flint-contact=1`, pick the two surface points, and enter inclusive, zero-based seated frame ranges. Measurements use rigid part transforms and local coordinates in meters. For a procedural live sketch, return a `contactReview` object from the presentation's `mount` with the frame count (`frames`), sampling rate (`fps`), and a `pose(seconds)` callback that sets the animation to an absolute time. This sketch's [presentation](main.web.html) supplies three optional named presets and uses the same [job animation](garden_jobs.mojo) as the walk-through.

The court uses photographed stone, incised enamel and an HDR lighting probe from a real greenhouse. Sources and rebuild instructions are in [Surface photography](SURFACES.md). The storefront uses an original AI-generated architectural plate mapped onto its 3D wall. The playable figures, plants, stalls and ironwork have modeled depth.

The leaf atlas uses CC0 photographs from Poly Haven. Rebuild it with `botanical_atlas.py` and Pillow. The labeled gauge, service plate and serial markings can be rebuilt with `instruments.py`. [Fern 02](https://polyhaven.com/a/fern_02) · [Periwinkle Plant](https://polyhaven.com/a/periwinkle_plant)

The surveyor’s face and cap derive from Microsoft Rocketbox. The source archive includes the original license and the portrait rebuild instructions in [Portrait credits](PORTRAIT.md). The counter grain uses Flint’s Crown of Salt adaptation of Poly Haven’s CC0 Weathered Planks.

The six districts use editable Mojo meshes. The material generators `bazaar_finishes.py`, `hydraulic_surfaces.py` and `wheel_junction_maps.py` reproduce their fabric, paving, industrial and water textures with NumPy and Pillow. The bazaar and hydraulic paving reuse the credited court stone for mineral grain. The garden canopy uses the herbarium photography. The brass-factor cabinets and theatre box office use original generated shop-interior plates behind the modeled counters and bronze frames. `passage_signs.py` generates the destination plates. The Spillway cascades and Garden millwheel animate when motion is enabled.

The reversible line-inspection trolley waits at the Copper Bazaar and follows the surveyor. Its drive accelerates and brakes, its chassis leans on the wheelsets, and its optical head pauses briefly on each reading. Each district has its own camera, exposure, sun strength and haze settings in `main.web.html`. They blend across the bridges in either direction.

The glass arcades, elevated camera and inspectable machine take inspiration from [@anshuc’s robot city shared by Cheer AI Agents](https://x.com/learnwithcheer/status/2125221144827416964).
