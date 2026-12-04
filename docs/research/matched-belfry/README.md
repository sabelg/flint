# Matched Blender belfry benchmark

Both players use the same Bell Crossing GLB, a white sun at 45° elevation, zero environment intensity, a 45° perspective camera, antialiasing, and the same 90-frame orbit. The Three.js player mirrors its canvas horizontally to match Flint’s camera convention. The two shading implementations and export formats are independent. The triangle count for this asset is 3,226.

On a phone, open the gallery’s renderer comparison and tap **Run comparison**. The six alternating runs use a common iframe size and one backing-buffer pixel per CSS pixel. The JSON includes visible buffer dimensions, cache observations, ready times, triangle counts and p95 intervals. Changing orientation or hiding the page interrupts a moving trial. The final two images show the same end pose.

## Repeat the browser tests

Install the comparison libraries into a disposable directory. Flint scenes use the normal standalone web exporter.

```bash
npm install --prefix /tmp/flint-render-tools --ignore-scripts --no-audit --no-fund three@0.187.0 meshoptimizer@0.23.0
python3 docs/research/matched-belfry/prepare.py --three /tmp/flint-render-tools/node_modules/three
python3 docs/research/matched-belfry/run.py --three /tmp/flint-render-tools/node_modules/three --out build/matched-belfry --frames 90
node docs/research/matched-belfry/pack.mjs /tmp/flint-render-tools/node_modules/meshoptimizer build/matched-belfry/belfry.meshopt.glb
python3 tests/e2e_creative_3d/common/web_model_lifetime_check.py build/matched-belfry/flint.html --compressed build/matched-belfry/belfry.meshopt.glb
```

The command-line comparison starts a fresh Chrome profile with the network cache disabled per trial. It writes every trial, browser version, asset hash, and both final screenshots under the output directory. The interactive phone page uses the browser’s ordinary cache, so use its recorded cache status when comparing loads.

## Workstation result

Three runs per renderer under Chrome 157.0.8103.78 / SwiftShader, 412 × 740, DPR 1. Both returned a median of 16.7 ms between moving frames and 16.8 ms at p95. Median first ready time was 1,028 ms for Flint and 1,148 ms for Three.js. The local server delivered 214,208 encoded bytes for the self-contained Flint export and 2,542,433 for the Three.js example using its unbundled development modules. Packaging and shader startup both affect these numbers. The checked asset SHA-256 was `c99dd1347582925d1e97070cef5fe53c92fd25f6c15301f3deb5e032c692621d`. Physical Pixel and iPhone times remain open.

A separate 60-second Glade walk in emulated touch Chrome used the complete game and the software renderer. It reached 0.625× adaptive resolution, measured 163 ms at p95, and recorded zero near-black or empty canvas samples. That run missed the proposed 33 ms target; its app-switch step was skipped. It should be repeated with the gallery phone test on physical hardware.

Encoding only the GLB buffer views with `EXT_meshopt_compression` reduced the belfry from 236,300 to 140,204 bytes (40.7%). The gallery importer produced identical pixels for both versions. Five warm imports per version measured 2.1 ms median geometry parse and upload for the original and 3.6 ms for the compressed asset on this workstation. The browser importer uses the MIT-licensed meshoptimizer 0.23 reference JavaScript decoder. It accepts the EXT bitstreams and their defined filters. The native Mojo importer separately reports unsupported required extensions. [Extension specification](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Vendor/EXT_meshopt_compression) · [Reference decoder](https://github.com/zeux/meshoptimizer/blob/v0.23/js/meshopt_decoder_reference.js)
