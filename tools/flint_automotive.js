/* Flint Automotive: manifest-driven pose blending for articulated GLB scenes. */
(() => {
  function createRig(model,manifest,{onChange=()=>{},requestFrame=requestAnimationFrame}={}) {
    if(!model||typeof model.partForHandle!=='function')throw Error('The model does not expose the required articulation API');
    const parts=manifest?.articulation,nodes=manifest?.interactiveNodes;
    if(!parts||!nodes||!Object.keys(parts).length)throw Error('The manifest contains no articulated parts');
    const state={},target={};
    for(const [key,part] of Object.entries(parts)){
      const clip=part?.clip&&typeof model.setClipProgress==='function'&&model.clips?.includes(part.clip)&&Number.isFinite(part.start)&&Number.isFinite(part.end)&&part.start<=part.end;
      const pivot=part?.node&&typeof model.setNodeAxisAngle==='function'&&Array.isArray(part.axis)&&part.axis.length===3&&part.axis.every(Number.isFinite)&&Math.hypot(...part.axis)>.00001&&Number.isFinite(part.closed)&&Number.isFinite(part.open)&&Math.abs(part.closed)<=Math.PI*2&&Math.abs(part.open)<=Math.PI*2;
      if(!nodes[key]||!(clip||pivot)||Boolean(clip)===Boolean(pivot))throw Error('Invalid articulation: '+key);
      state[key]=0;target[key]=0;
    }
    let moving=false,previous=0,disposed=false;
    function tick(now){
      if(disposed){moving=false;return}const dt=previous?Math.min(Math.max((now-previous)/1000,0),.06):0;previous=now;let pending=false;
      for(const key of Object.keys(state)){const old=state[key],delta=target[key]-old;state[key]=Math.abs(delta)<.006?target[key]:old+delta*Math.min(1,dt*7);if(state[key]!==old){const part=parts[key];if(part.clip)model.setClipProgress(part.clip,state[key],part);else model.setNodeAxisAngle(part.node,part.axis,part.closed+(part.open-part.closed)*state[key])}if(state[key]!==target[key])pending=true}
      onChange(state,target);if(pending)requestFrame(tick);else{moving=false;previous=0}
    }
    function setOpen(key,open){if(disposed||!(key in state))throw Error('Unavailable component: '+key);target[key]=open?1:0;if(!moving){moving=true;previous=0;requestFrame(tick)}onChange(state,target)}
    function actionForHandle(handle){const names=model.partForHandle(handle)?.names||[];for(const [key,node] of Object.entries(nodes))if(key in state&&names.includes(node))return key;return null}
    return Object.freeze({state,target,setOpen,toggle(key){setOpen(key,!target[key])},actionForHandle,dispose(){disposed=true}});
  }
  // Camera stations use the same GLB frame as the articulated nodes.
  function showStation(viewer, station, {interior = false, distanceScale = 1, limits, exposure} = {}) {
    if (exposure !== undefined) viewer.setExposure(exposure);
    if (interior) {
      viewer.setLookFrom(station.eye, station.target, {zoom: station.zoom ?? 1});
    } else {
      const eye = station.eye.map((value, axis) =>
        station.target[axis] + (value - station.target[axis]) * distanceScale);
      viewer.setView(eye, station.target, limits);
    }
  }

  // The caller resolves the ray against its currently ready model. Returning
  // null keeps background clicks and unavailable representations inert.
  function bindPicking(canvas, {pickAt, onSelect, onHover, threshold = 6}) {
    let gesture = null;
    let lastHover = -Infinity;
    function hit(event) {
      const box = canvas.getBoundingClientRect();
      if (!box.width || !box.height) return null;
      return pickAt((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
    }
    function down(event) {
      gesture = event.isPrimary && event.button === 0 ? event : null;
    }
    function moved(event) {
      return Math.hypot(event.clientX - gesture.clientX, event.clientY - gesture.clientY) > threshold;
    }
    function move(event) {
      if (gesture?.pointerId === event.pointerId && moved(event)) gesture = null;
      if (onHover && event.pointerType === 'mouse' && !event.buttons && event.timeStamp - lastHover > 120) {
        lastHover = event.timeStamp;
        onHover(hit(event));
      }
    }
    function up(event) {
      if (gesture?.pointerId !== event.pointerId) return;
      const select = !moved(event);
      gesture = null;
      if (select) {
        const result = hit(event);
        if (result != null) onSelect(result);
      }
    }
    function cancel() { gesture = null; }
    const events = {pointerdown: down, pointermove: move, pointerup: up, pointercancel: cancel};
    for (const [name, handler] of Object.entries(events)) canvas.addEventListener(name, handler);
    return () => {
      cancel();
      for (const [name, handler] of Object.entries(events)) canvas.removeEventListener(name, handler);
    };
  }

  globalThis.FlintAutomotive=Object.freeze({createRig, showStation, bindPicking});
})();
