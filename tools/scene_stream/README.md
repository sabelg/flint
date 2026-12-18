# Streaming rigid Stage3D snapshots

The optional gallery previews support opaque objects, moving cameras and baked rigid transforms. The first take is extracted before hosted geometry and texture downsampling. A compatible animation can have at most 240 frames and 16,000 transforms. Clips with changing draw topology use a still preview. The ordinary Stage3D player remains available for live callbacks, custom shaders, transparency, material effects and animation. Native host WebAssembly JIT execution is independent of both browser players.

## Export a frame

In a same-origin application, get a snapshot from a newly baked viewer after the first frame. A snapshot copies referenced mesh and albedo arrays, including editable maps, and expands instance transforms. The API is deliberately absent from the cross-origin message bridge.

```js
import {publishSnapshot} from './pack.mjs';

const snapshot = await window.flintViewer.getRenderSnapshot({complete:true});
if (!snapshot?.draws.length) throw Error('Wait for a populated frame');
const files = await publishSnapshot(snapshot, {textureSize: 256, grid: 24});
```

Without options the viewer returns a synchronous snapshot of the currently displayed assets. With `complete:true`, it waits for refinement at the selected device tier and rejects if loading failed. Call it after the viewer has displayed a frame.

The result is a Map from relative filename to Blob. Store the files together. Serve the SHA-256 named pages as ordinary binary files without an HTTP Content-Encoding header. They already contain a DEFLATE stream. The scene.json manifest is the entry point. For browser publication use a secure context with CompressionStream and Web Crypto. For offline pipelines, call encodeScene(snapshot, save, options) and let save(filteredBytes, kind) write a zlib-wrapped DEFLATE stream and return its relative URL. See `pack_files.mjs` for a Node example.

Version 2 groups small base and albedo pages separately into 1 MiB bundles and limits detail bundles to 256 KiB. Large pages stay independent. Both versions use a fixed column order. The decoder also accepts a compressed `.json.deflate` manifest. Serve the compressed bytes without automatic content decoding.

The packer accepts indexed or consecutive triangles, xyz positions and normals, RGBA byte colors, optional UV sets, column-major affine transforms and an albedo per draw. Mesh-local position quantization is 16-bit. The normals use signed bytes and UV coordinates use signed 16-bit values. LOD construction clusters nearby vertices, retains a representative and measures displacement. The default threshold is 128 source triangles. Use grid=0 to suppress coarse representations. The texture array uses the selected square size for every albedo. Check thin geometry, color discontinuities and UV seams when selecting settings. The snapshot format omits custom shaders, dynamic deformation, alpha blending, shadows and post-processing.

## Play a scene

Use a dedicated WebGL2 canvas with CSS width and height. mountScene tracks the display size and redraws on camera updates, page completion and context restoration. Provide a complete orthonormal basis when rotating the camera. The default orientation and projection come from the capture.

```js
import {mountScene} from './viewer.mjs';

const player = await mountScene(canvas, './world/scene.json', {
  pixelError: 2, pixelRatio: 1, onError: console.warn
});
const [x, y, z] = player.view.eye;
player.setView({eye: [x + 0.5, y, z]});
player.setTime(0.25); // seconds within a looping rigid clip
// On teardown
player.dispose();
```

## Rendering inside an application

Load the initial scene with `loadScene` from `scene.mjs`. Pass it to `createRenderer(gl, scene, options)` from `renderer.mjs` and call `render(eye, view)` after camera changes. It returns a reusable frame record. The first `visible` elements of `order` are draw indices, while `levels` is always indexed by the original draw index. Copy arrays if you need a snapshot. When streaming, some visible pages may still be loading.

- **State caching** is enabled on the dedicated canvas in `mountScene`. For an application with exclusive control of a WebGL2 context, pass `owned: true` to `createRenderer` to retain bindings, viewport, depth state and projection uniforms. The lower-level default binds state on every render so multiple renderers can share a context. If another pass changes GL state, restore the intended framebuffer and call `invalidateState()` before the next render. The mounted viewer schedules a redraw for you. The renderer detects drawing-buffer resizes. Recreate a lower-level renderer after context loss. The mounted viewer does this automatically.
- **Draw ID storage** depends on available vertex uniforms. Two through 16 records use scalar integer uniforms. The renderer packs 17 through 1,024 IDs into integer vectors when the next power-of-two capacity and eight reserved vectors fit. Larger tables or limited adapters use an integer texture. A single draw needs no indirection. Set `packedIds: false` to keep only the small uniform path or `compactIds: false` to force the texture table. Without `WEBGL_multi_draw`, the renderer can still instance repeated geometry through core WebGL2. Otherwise it uses individual draws. Pass `multiDraw: false` to force individual draws.
- **Instancing** combines four or more records referencing one mesh with a single level of detail. The shader indexes the ordered visible IDs with `gl_InstanceID`. Hidden draws leave no gaps in the submitted instances. Mixed meshes and meshes with selectable detail retain independent draw ranges. Pass `instanceRepeats: false` to disable this policy.
- **Vertex reuse** redirects duplicate indices to the first vertex with identical quantized position, normal, color, alpha and UV values. This preserves material seams, triangle order and all page addresses. A weak cache keeps the remapped index buffer while its immutable page is reachable. Preparation uses up to 4 MiB of temporary hash storage per page. Only changed pages need an additional index copy. Pass `weldVertices: false` to use the original indices.
- **Emission** uses a simpler shader when every draw has zero emission. It drops the unused record fetch, interpolator and fragment addition. Pass `specializeEmission: false` to force the general shader. Draw materials are immutable for a renderer’s lifetime. Recreate the renderer for a changed material set.
- **Command reuse** compares the ordered draw and page IDs after applying the GPU memory budget. Camera-only updates can reuse offsets, counts and IDs while still uploading the new projection. Page loads, layer loads, releases, compaction and changes in draw order or detail invalidate the commands. Use `setTransforms(matrices)` for rigid motion. Set `reuseCommands: false` to disable reuse across camera changes.
- **Opaque ordering** moves a visible draw up to eight places toward the front, crossing only objects with disjoint padded depth intervals. It preserves source order at overlapping depths, including coplanar geometry. It is disabled without a depth buffer of at least 16 bits. The default keeps source order. Set `frontToBack: true` to try the pass on scenes with substantial overdraw. Profile moving views because the ordering work can cost more than it saves. The snapshot shader is opaque and writes depth. Do not apply this policy to blended content.

`stats.mode` reports `single`, `compact`, `multi` or `fallback`. `stats.instanced` reports whether the renderer uses instancing and `stats.glow` whether it includes emission. `stats.weldedPages` counts geometry uploads using remapped indices, including any reloads. `stats.packedIds` gives the packed capacity, zero otherwise. `stats.stateBinds`, `stats.commandBuilds` and `stats.commandReuses` count binding passes, regenerated lists and changed plans that retained a list. An unchanged cached camera plan skips the comparison. Call `dispose()` to release the renderer's GL resources.

Detail is selected by estimated projected displacement and fetched in priority order with at most two pending requests per player. Failed pages leave base geometry visible. Call retry() after connectivity returns. Use pixelError=0 to request all visible detail, or await scene.preload() for all pages. The viewer loads the initial visible base pages and their albedos first. It reserves GPU space for the base levels, tables and atlas, then fits detail into the remaining space by projected error and recency. The default `gpuBudgetBytes` is 48 MiB on coarse pointers and 192 MiB otherwise. If the base scene exceeds that limit, the gallery keeps its thumbnail. Lower-level renderers must specify their own budget. Set `ownPages:true` only when the renderer can drop decoded detail pages. `cacheBytes` limits the separate inflated packet cache.

`stats.totalGpuBytes` counts buffer and texture allocations, excluding driver overhead and the framebuffer. `stats.gpuBytes` counts reserved geometry and `stats.uploaded` counts cumulative geometry transfers. Draw count is limited by MAX_TEXTURE_SIZE and albedo count by MAX_ARRAY_TEXTURE_LAYERS minus one.

## Optional gallery previews

Set `FLINT_GALLERY_PREVIEW_DIR` to a writable directory before exporting hosted sketches. The exporter saves each eligible take there as `<page>.html.scene`. To publish the previews alongside an existing gallery, run these commands from the repository root with Node 22. Set `OUT` to the directory holding the gallery HTML.

```bash
mkdir -p "$OUT/stream"
cp tools/scene_stream/{format,scene,renderer,residency,viewer,gallery}.mjs "$OUT/stream/"
node tools/scene_stream/pack_files.mjs "$FLINT_GALLERY_PREVIEW_DIR" "$OUT/stream"
```

Load `stream/gallery.mjs` as a module on the gallery index. Each supported card needs an `article` with a link whose relative `href` matches a filename in `stream/index.json` and a `figure` inside the link. The player's camera follows hover or focus. On coarse pointers it follows the nearest fully visible card after scrolling. Reduced motion, data saving, `?stream=off` and unsupported devices retain the static artwork. The original links open the complete Stage3D pages. Gallery builds and publishing remain opt-in.
