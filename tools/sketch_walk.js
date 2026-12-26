// One captured pointer per control lets either thumb touch first.
function createFlintWalkControls({surface, pad, onLook, onTap, onStick, onReset, enabled = () => true}) {
  const owners = new Map();
  const suppress = event => {
    if (!enabled()) return;
    event.stopImmediatePropagation();
    if (event.cancelable) event.preventDefault();
  };
  function release(element) {
    const pointer = owners.get(element);
    if (!pointer) return;
    owners.delete(element);
    if (element.hasPointerCapture(pointer.id)) element.releasePointerCapture(pointer.id);
    if (element === pad) onStick(0, 0);
  }
  function reset() {
    release(surface);
    release(pad);
    onReset?.();
  }
  function stick(e) {
    const r = pad.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const x = 2*(e.clientX-r.left)/r.width-1, y = 1-2*(e.clientY-r.top)/r.height;
    const length = Math.max(1, Math.hypot(x,y));
    onStick(x/length, y/length);
  }
  const options = {capture:true, passive:false};
  for (const element of [pad, surface]) {
    element.addEventListener("pointerdown", e => {
      if (!enabled()) return;
      suppress(e);
      if (owners.has(element) || (e.pointerType === "mouse" && e.button !== 0)) return;
      if (element === surface) surface.focus({preventScroll:true});
      element.setPointerCapture(e.pointerId);
      owners.set(element, {id:e.pointerId, x:e.clientX, y:e.clientY, travel:0});
      if (element === pad) stick(e);
    }, options);
    element.addEventListener("pointermove", e => {
      if (!enabled()) return;
      suppress(e);
      const p = owners.get(element);
      if (p?.id !== e.pointerId) return;
      if (element === pad) return stick(e);
      const dx = e.clientX-p.x, dy = e.clientY-p.y;
      p.travel += Math.abs(dx)+Math.abs(dy);
      p.x = e.clientX; p.y = e.clientY;
      onLook(dx,dy);
    }, options);
    for (const type of ["pointerup","pointercancel","lostpointercapture"]) {
      element.addEventListener(type, e => {
        if (!enabled()) return;
      suppress(e);
        const p = owners.get(element);
        if (p?.id !== e.pointerId) return;
        const tapped = element === surface && type === "pointerup" &&
          p.travel + Math.abs(e.clientX-p.x) + Math.abs(e.clientY-p.y) < 6;
        release(element);
        if (tapped) onTap(e.clientX,e.clientY);
      }, options);
    }
    for (const type of ["touchstart","touchmove","touchend","touchcancel"])
      element.addEventListener(type, suppress, options);
  }
  surface.addEventListener("wheel", suppress, options);
  surface.addEventListener("webglcontextlost", reset);
  window.addEventListener("blur", reset);
  window.addEventListener("pagehide", reset);
  window.screen.orientation?.addEventListener("change", reset);
  document.addEventListener("visibilitychange", () => { if (document.hidden) reset(); });
  return {reset};
}
