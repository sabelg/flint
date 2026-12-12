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

### Editable seed stall

Open [Seed Merchant](https://sabelg.github.io/flint/fern-stall/) to arrange a potted fern, seed canister and lantern. Drag a prop onto a support or choose **Place on**. **Duplicate**, **Undo**, and **Redo** work across the counter, upper shelf, and floor. **Save layout** stores the placements on the current browser origin. **Reopen saved** restores them. **Download JSON** and **Open JSON** carry a layout between devices. Walking uses the separate counter collider. Front and aisle reference cameras offer an opacity overlay and accept an aligned local photo. Amber markers identify sampled architecture hidden from both authored views. The front clean plate shows the counter without the three props.

The editable [project manifest](../../art_gallery/fern-stall/project.json) records asset IDs, source evidence, mesh files, per-instance transforms, the reference camera, collider, units and both backdrop resolutions. The seed merchant storefront uses the existing Fern Exchange art. The three-dimensional counter and small canopy are artist-authored. Hidden surfaces are modeled. The source and clean plate are rendered from that geometry.

From the repository root, the agent workflow is:

```bash
python3 tools/flint_cli.py picture-world build
python3 tools/flint_cli.py picture-world build --asset canister --rebuild
python3 tools/flint_cli.py picture-world build --asset reference
python3 -m http.server --directory examples/art_gallery 8000
```

Open `http://localhost:8000/fern-stall/`. Jobs verify the source and output hashes on subsequent runs. The builder stores per-project receipts in `build/picture-world/` and publishes each output by atomic rename. A failed rerun keeps the previous usable file. Building the reference resolves its mesh and desktop-plate dependencies. The camera capture uses Chrome and Pillow. To build another local project, supply `--project path/to/project.json`. Build recipes identify trusted local Mojo source paths relative to the repository. Mesh paths, plate pages, and SPZ variants are relative to the manifest.

The desktop canopy has 1,200 Gaussians and the mobile canopy has 300. Both core SPZ v4 files were encoded from an original arrangement with Niantic's [reference encoder](https://github.com/nianticlabs/spz/tree/d5abdee9b37c426a0b66b961c3d43b5857a24f4f). The engine reads gzip SPZ v1–3 and Zstandard core v4 through `stage.load_splats(path)`. It uses the file's default right/up/back axes, retains SH through degree 3 and rejects extension-bearing files. Use a compatible SPZ for each variant when authoring another backdrop. The web export embeds the decoded cloud, so the gallery works without a generation service.

Run the interactive regression with `python3 tests/e2e_creative_3d/common/fern_stall_browser.py`. It exercises desktop mouse and emulated touch input, all three instances, saved and imported layouts, and the counter collider.


The [two-lantern layout](https://sabelg.github.io/flint/fern-stall/?example=shelf) starts with a duplicate on the upper shelf. **Copy layout link** carries a snapshot to another browser. **Save layout** on the receiving device keeps future edits. Version 1 files reopen with their original three placements on the counter.

**Arrange with an instruction** previews a proposed layout. Switch between the two views before applying all changes as one undoable edit. The local command vocabulary supports duplication, placement and moving one prop beside another. External agents can use the same validated operations from the browser:

```js
await flintStall.preview([{action:"duplicate", id:"lamp-01", surface:"shelf"}])
```

Press **Apply** or **Cancel** in the editor. For exact placements use `{action:"move", id:"lamp-01", surface:"shelf", x:0.8, z:-1.16}`. `flintStall.layout()` returns committed placements while a preview is open. Run `python3 tests/e2e_creative_3d/common/fern_shelf_browser.py` to exercise shelf placement, history, desktop file download and mobile browser import.

### Whole-market editor

[Open Fern Exchange Market](https://sabelg.github.io/flint/fern-stall/market.html) to edit twelve merchant bays in Exchange Hall and Copper Bazaar. **Visit stall** frames a counter. **Market inventory** selects a particular prop, including stock at another counter. Choose a destination and press **Move prop** to carry it to the same kind of support there. You can also drag props between visible supports. Collision checks, rotating, duplicating, instruction previews, lights, references and undo/redo use the same editor as Seed Merchant. For example, enter “Move the lantern to the Brass Factors upper shelf” and review the proposed move.

**Save market** keeps all stalls in this browser. **Copy market link** makes a snapshot you can open on another device and save there. **Download JSON** and **Open JSON** transfer the same inventory. On the first visit, an existing Seed Merchant save in this browser supplies the seed stall's stock. The market keeps a separate save from then on.

The market plate is modeled in `market_plate.mojo`. Run `python3 examples/sketches/fern_exchange/build_market.py` to rebuild its browser export and reference images. Run `python3 tests/e2e_creative_3d/common/fern_market_browser.py` to test a desktop-to-mobile handoff.
