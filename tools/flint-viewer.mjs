// Flint browser viewer API v1. Each mount owns one independent same-origin sketch.
export function mountFlint(container, source, {title = "Flint sketch"} = {}) {
  const url = new URL(source, document.baseURI);
  if (url.origin !== location.origin) throw Error("The interactive viewer needs a same-origin sketch");
  const frame = document.createElement("iframe");
  frame.title = title;
  frame.style.cssText = "display:block;border:0;width:100%;height:100%";
  let disposed = false, readyApi, rejectReady;
  const cleanups = new Set();
  const ready = new Promise((resolve, reject) => {
    rejectReady = reject;
    frame.addEventListener("load", () => {
      if (disposed) return;
      try {
        const child = frame.contentWindow;
        const connect = () => {
          if (disposed) return;
          if (child.flintViewer?.version !== 1) {
            reject(Error("Unsupported Flint viewer version"));
            return;
          }
          readyApi = child.flintViewer;
          resolve();
        };
        if (child.flintViewer) return connect();
        const error = child.document.querySelector("#error");
        if (child.document.querySelector('meta[name="flint-viewer-api"]')?.content !== "1" || error?.textContent.trim()) {
          reject(Error(error?.textContent.trim() || "Re-export the sketch with Flint viewer API v1"));
          return;
        }
        child.addEventListener("flint-error", event => reject(Error(event.detail)), {once:true});
        child.addEventListener("flint-ready", connect, {once:true});
      } catch (error) { reject(error); }
    }, {once:true});
  });
  // A mount may be disposed synchronously during a host component remount.
  ready.catch(() => {});
  function api() {
    if (!readyApi || disposed) throw Error(disposed ? "Viewer disposed" : "Await viewer.ready before use");
    return readyApi;
  }
  frame.src = url.href;
  container.append(frame);
  return {
    ready,
    resize(width, height) {
      if (disposed || ![width,height].every(n => Number.isFinite(n) && n > 0)) throw Error("Invalid viewer size or state");
      frame.style.width = width + "px";
      frame.style.height = height + "px";
    },
    resources: () => api().resources(),
    loadModel: (...args) => api().loadModel(...args),
    setView: (...args) => api().setView(...args),
    find: (...args) => api().find(...args),
    setVisible: (...args) => api().setVisible(...args),
    setOpacity: (...args) => api().setOpacity(...args),
    pickAt: (...args) => api().pickAt(...args),
    raycastMeshBatch: (...args) => api().raycastMeshBatch(...args),
    onPick(callback) {
      const unsubscribe = api().onPick(callback);
      cleanups.add(unsubscribe);
      return () => { if (cleanups.delete(unsubscribe)) unsubscribe(); };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      rejectReady(new DOMException("Viewer disposed", "AbortError"));
      cleanups.forEach(unsubscribe => unsubscribe());
      cleanups.clear();
      readyApi = null;
      frame.remove();
    }
  };
}
