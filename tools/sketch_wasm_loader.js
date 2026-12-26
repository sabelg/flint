// In hosted exports the immutable URL is shared by all viewers using that binary.
globalThis.loadFlintWasmAssets = async function () {
  const tags = document.querySelectorAll('script[type="application/octet-stream"][data-url]');
  const simd = new URLSearchParams(location.search).get("flintWasm") !== "scalar" &&
               globalThis.flintDetectWasmSimd128?.();
  await Promise.all(Array.from(tags, async tag => {
    const url = (simd && tag.dataset.simd) || tag.dataset.url;
    const response = await fetch(url);
    if (!response.ok) throw Error("Failed to load " + url + " (HTTP " + response.status + ")");
    tag.flintModule = response.headers.get("Content-Type")?.split(";")[0].trim() === "application/wasm"
      ? await WebAssembly.compileStreaming(response) : await WebAssembly.compile(await response.arrayBuffer());
    tag.dataset.selected = url;
  }));
  const manifest = globalThis.FLINT_WASM_MANIFEST;
  if (simd && manifest?.simdFeatures) {
    for (const [name,features] of Object.entries(manifest.simdFeatures)) manifest.abi[name].features = features;
    manifest.features = [...new Set(Object.values(manifest.abi).flatMap(r=>r.features))].sort();
    manifest.simd128 = manifest.features.includes("+simd128");
  }
};
