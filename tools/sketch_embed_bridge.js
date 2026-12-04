// Public API of a loaded sketch. The iframe owns its canvas and input listeners.
function attachFlintViewer({canvas, scene, pickAt, query, setView, loadModel, resources}) {
  const listeners = new Set();
  let down;
  function start(event) {
    if (event.target === canvas && event.isPrimary && event.button === 0)
      down = {id: event.pointerId, x: event.clientX, y: event.clientY};
    else down = null;
  }
  function finish(event) {
    const tap = down;
    down = null;
    if (!tap || event.pointerId !== tap.id || Math.hypot(event.clientX-tap.x, event.clientY-tap.y) > 5) return;
    const box = canvas.getBoundingClientRect();
    const hit = pickAt((event.clientX-box.left)/box.width, (event.clientY-box.top)/box.height);
    if (hit) for (const callback of listeners) callback(hit);
  }
  function cancel() { down = null; }
  window.flintViewer = Object.freeze({
    version: 1,
    find: (name, index) => scene.find(name, index),
    setVisible(name, visible) { scene.group(name).visible = visible; },
    setOpacity(name, opacity) { scene.group(name).opacity = opacity; },
    setView, loadModel, resources, pickAt, raycastMeshBatch: query,
    onPick(callback) {
      if (typeof callback !== "function") throw TypeError("Expected a pick callback");
      if (!listeners.size) {
        document.addEventListener("pointerdown", start, true);
        document.addEventListener("pointerup", finish, true);
        document.addEventListener("pointercancel", cancel, true);
      }
      listeners.add(callback);
      return () => {
        listeners.delete(callback);
        if (!listeners.size) {
          document.removeEventListener("pointerdown", start, true);
          document.removeEventListener("pointerup", finish, true);
          document.removeEventListener("pointercancel", cancel, true);
          cancel();
        }
      };
    }
  });
  window.dispatchEvent(new Event("flint-ready"));
}
