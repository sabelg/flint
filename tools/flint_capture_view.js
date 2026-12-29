/* Load one registered appearance and its optional mesh picking proxy.
 * Coordinates, FOV and handedness must match the capture manifest. */
(() => {
  async function load(viewer, canvas, {glb, splat, name, splatOptions = {}, signal}) {
    if (!glb && !splat) throw new Error("A capture requires a GLB or splat URL.");
    const previousOpacity = canvas.style.opacity;
    let model, overlay, disposed = false;
    function dispose() {
      if (disposed) return;
      disposed = true;
      signal?.removeEventListener("abort", dispose);
      overlay?.dispose();
      model?.remove();
      if (overlay) canvas.style.opacity = previousOpacity;
    }
    try {
      if (glb) {
        const response = await fetch(glb, {signal});
        if (!response.ok) throw new Error("GLB HTTP " + response.status);
        model = await viewer.loadModel(await response.arrayBuffer(), {name});
        await model.detailReady;
        if (!model.handles.length) throw new Error("The capture GLB contains no renderable mesh.");
      }
      signal?.throwIfAborted();
      if (splat) {
        if (!globalThis.FlintSplats) throw new Error("Load Flint's splat renderer before a splat capture.");
        overlay = await globalThis.FlintSplats.attach({...splatOptions, canvas, viewer, url: splat, signal});
        canvas.style.opacity = "0";
      }
      signal?.throwIfAborted();
      signal?.addEventListener("abort", dispose, {once:true});
      return {model, overlay, dispose, pickAt(u,v) {
        return !disposed && model ? viewer.pickAt(u,v) : null;
      }};
    } catch (error) {
      dispose();
      throw error;
    }
  }
  globalThis.FlintCaptureView = Object.freeze({load});
})();
