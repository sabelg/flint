// Rigid attachment points on the export's actual draw matrices. Frames are zero-based.
function mountFlintContactReview({parts, frames, fps, presets = [], offset, pose, matrix, project, canvas, viewer, unsupported}) {
  const host = document.createElement("aside");
  host.setAttribute("aria-label", "Animated contact");
  host.id = "flint-contact-review";
  host.style.cssText = "position:fixed;z-index:999;top:12px;left:12px;width:min(310px,calc(100vw - 24px));max-height:72dvh;overflow:auto;box-sizing:border-box;background:#15201ff5;color:#f0f3e9;border:1px solid #798d82;border-radius:6px;padding:12px;font:14px/1.4 system-ui;text-align:left";
  host.innerHTML = `<style>
    #flint-contact-review *{box-sizing:border-box}
    #flint-contact-review :is(input,select,button){font:inherit;color:inherit;background:#273732;border:1px solid #768980;border-radius:3px;min-width:0;padding:3px}
    #flint-contact-review :is(input,select){width:100%}
    #flint-contact-review label{display:block;margin:5px 0}
    #flint-contact-review fieldset{margin:6px 0;padding:4px 8px;border:1px solid #61756c}
    #flint-contact-review .contact-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:5px}
    #flint-contact-review output{display:block;margin:6px 0}
    #flint-contact-review header{display:flex;align-items:center;justify-content:space-between;gap:8px;position:static}
    #flint-contact-review[data-compact] > :not(header,style){display:none}
    @media(max-width:650px){#flint-contact-review{top:auto!important;bottom:8px;left:8px!important;width:calc(100vw - 16px)!important;max-height:46dvh!important}}
  </style><header><strong>Check animated contact</strong><button type="button" name="collapse" aria-expanded="true">Hide</button></header>`;
  document.body.append(host);
  const collapse = host.querySelector('[name="collapse"]');
  function compact(value) {
    host.toggleAttribute("data-compact",value);
    collapse.textContent = value ? "Show" : "Hide";
    collapse.setAttribute("aria-expanded",String(!value));
  }
  collapse.onclick = () => { cancelPick?.(); compact(!host.hasAttribute("data-compact")); };
  let cancelPick;
  if (unsupported) {
    const note = document.createElement("p");
    note.textContent = "This interactive sketch needs an absolute-time pose to review contacts. Baked frame sequences can be reviewed directly.";
    host.append(note);
    return;
  }
  host.insertAdjacentHTML("beforeend", `<label data-preset>Socket <select name="preset"></select></label>
    <details><summary>Attachment points</summary><div data-points></div></details>
    <label>Seated frames (inclusive) <input name="intervals" placeholder="16-32, 76-92"></label>
    <label>Tolerance (mm) <input name="tolerance" type="number" min="0" step="any" value="1"></label>
    <label data-offset hidden><span></span><input name="offset" type="number" step="any" value="0"></label>
    <button type="button" name="check">Check contact</button>
    <output role="status" data-result></output>
    <button type="button" name="jump" disabled>Jump to worst frame</button>
    <button type="button" name="save" disabled>Save review</button>
    <details data-load><summary>Open saved review</summary><label>Review JSON <input name="load" type="file" accept=".json,application/json"></label></details>
    <label>Frame <span data-frame></span> <input name="frame" type="range" min="0" step="1" value="0"></label>`);
  const el = name => host.querySelector('[name="'+name+'"]');
  const result = host.querySelector("[data-result]");
  const frameText = host.querySelector("[data-frame]");
  const controls = {};
  const markers = ["A","B"].map((key,i) => {
    const mark = document.createElement("span");
    mark.setAttribute("aria-hidden","true");
    mark.textContent = key;
    mark.style.cssText = "position:fixed;pointer-events:none;z-index:998;font:bold 12px/1 system-ui;border:1px solid currentColor;border-radius:50%;padding:3px;background:#13201c;color:" + (i ? "#ffc468" : "#b4f1dd");
    mark.style.transform = i ? "translate(0,-100%)" : "translate(-100%,-100%)";
    document.body.append(mark); return mark;
  });
  let frame = 0, worst = null, evidence = null, identity;
  el("frame").max = frames - 1;
  const invalidate = () => { worst = null; evidence = null; el("save").disabled = true; el("jump").disabled = true; result.textContent = ""; };
  function seek(i) {
    pose(i); frame = i; el("frame").value = i;
    frameText.textContent = i + " / " + (frames-1) + " (" + (i/fps).toFixed(2) + " s)";
  }
  for (const key of ["a","b"]) {
    const label = key.toUpperCase();
    const field = document.createElement("fieldset");
    field.innerHTML = `<legend>Attachment ${label}</legend><label>Part <select></select></label>
      <button type="button">Pick surface point ${label}</button><div class="contact-grid"></div>`;
    const select = field.querySelector("select");
    for (const part of parts) select.add(new Option(part.label, part.handle));
    const inputs = ["X","Y","Z"].map(axis => {
      const row = document.createElement("label"); row.textContent = axis + " (m)";
      const input = document.createElement("input"); input.type = "number"; input.step = "any"; input.value = "0";
      row.append(input); field.querySelector(".contact-grid").append(row); return input;
    });
    field.querySelector("button").onclick = () => {
      invalidate(); cancelPick?.(); compact(true);
      host.querySelector("strong").textContent = "Pick attachment " + label + " in the viewport";
      const unsubscribe = viewer.onPick(hit => {
        cancelPick(); compact(false);
        acceptPick(key,hit);
      });
      cancelPick = () => {
        unsubscribe(); cancelPick = null;
        host.querySelector("strong").textContent = "Check animated contact";
      };
    };
    controls[key] = {select,inputs};
    host.querySelector("[data-points]").append(field);
  }
  function assign(key, handle, point) {
    controls[key].select.value = String(handle);
    controls[key].inputs.forEach((input, i) => input.value = point[i]);
  }
  function acceptPick(key,hit) {
    try {
      if (!parts.some(p => p.handle === hit.handle)) throw Error("Choose a captured part.");
      const world = matrix(frame,hit.handle);
      if (!world) throw Error("Choose a visible part at this frame.");
      const inverse = new DOMMatrix(Array.from(world)).inverse();
      const p = inverse.transformPoint(new DOMPoint(...hit.point));
      if (![p.x,p.y,p.z].every(Number.isFinite)) throw Error("This part has a singular transform.");
      assign(key,hit.handle,[p.x,p.y,p.z]); invalidate();
    } catch (e) { result.textContent = e.message; }
  }
  function read(key) {
    const {select, inputs} = controls[key];
    const coords = inputs.map(i => i.valueAsNumber);
    if (select.selectedIndex < 0 || !coords.every(Number.isFinite)) throw Error("Choose both parts and enter finite local coordinates.");
    return {handle:Number(select.value), coords};
  }
  function check() {
    invalidate(); cancelPick?.();
    const original = frame;
    try {
      const a = read("a"), b = read("b"), tolerance = el("tolerance").valueAsNumber;
      if (!Number.isFinite(tolerance) || tolerance < 0) throw Error("Enter a nonnegative tolerance in mm.");
      if (offset && !Number.isFinite(el("offset").valueAsNumber)) throw Error("Enter a finite position offset in mm.");
      const marked = flintContactFrames(el("intervals").value, frames);
      const samples = [];
      let greatest = -1, worstFrame = -1;
      for (const i of marked) {
        pose(i);
        const left = flintContactPosition(matrix(i,a.handle),a.coords);
        const right = flintContactPosition(matrix(i,b.handle),b.coords);
        const gap = 1000*Math.hypot(...left.map((x,j) => x - right[j]));
        if (!Number.isFinite(gap)) throw Error("Invalid transform at frame " + i);
        samples.push({frame:i,gap_mm:gap,a_world_m:left,b_world_m:right});
        if (gap > greatest) { greatest = gap; worstFrame = i; }
      }
      evidence = {format:"flint-sketch-contact-v1",fps,frames,
        preset:el("preset").value,a,b,intervals:el("intervals").value,tolerance_mm:tolerance,
        offset_mm:offset ? el("offset").valueAsNumber : 0, samples,
        sample_count:samples.length,worst_frame:worstFrame,worst_mm:greatest,passed:greatest<=tolerance};
      worst = worstFrame; el("jump").disabled = false; el("save").disabled = false;
      result.textContent = (greatest <= tolerance ? "Pass" : "Fail") + " · Worst gap " + greatest.toFixed(3) + " mm at frame " + worst + " · " + marked.length + " seated frames";
    } catch (e) { result.textContent = e.message; }
    finally { seek(original); }
  }
  function preset() {
    const p = presets[el("preset").selectedIndex];
    if (!p) return;
    for (const key of ["a","b"]) {
      const part = parts.find(x => x.names.includes(p[key].name));
      assign(key,part?.handle ?? -1,p[key].point);
    }
    el("intervals").value = p.intervals;
    seek(flintContactFrames(p.intervals, frames)[0]);
    check();
  }
  for (const p of presets) el("preset").add(new Option(p.label,p.id));
  host.querySelector("[data-preset]").hidden = !presets.length;
  if (offset) {
    host.querySelector("[data-offset]").hidden = false;
    host.querySelector("[data-offset] span").textContent = offset.label;
    el("offset").oninput = () => { if (Number.isFinite(el("offset").valueAsNumber)) offset.apply(el("offset").valueAsNumber); };
  }
  host.addEventListener("input", e => { if (!["frame","preset"].includes(e.target.name)) { invalidate(); seek(frame); } });
  el("frame").oninput = () => seek(el("frame").valueAsNumber);
  el("check").onclick = check;
  el("jump").onclick = () => { if (worst !== null) seek(worst); };
  el("preset").onchange = preset;
  // Includes the scene bytes, program, presets, capture hierarchy and runtime that produced this review.
  async function exportIdentity() {
    if (!identity) {
      const scripts = Array.from(document.scripts, s=>s.textContent || "");
      const bytes = new TextEncoder().encode(JSON.stringify(scripts));
      identity = crypto.subtle.digest("SHA-256", bytes).then(buffer =>
        Array.from(new Uint8Array(buffer), b=>b.toString(16).padStart(2,"0")).join(""));
    }
    return identity;
  }
  el("save").onclick = async () => {
    try {
      const record = {...evidence,frame,export_sha256:await exportIdentity()};
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:"application/json"}));
      link.download = (record.preset || "sketch") + "-contact.json";
      link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),1000);
    } catch(e) { result.textContent = "Could not save the review. " + e.message; }
  };
  el("load").onchange = async () => {
    try {
      const file = el("load").files[0];
      if (!file) return;
      const record = JSON.parse(await file.text());
      if (record.format!=="flint-sketch-contact-v1" || record.export_sha256!==await exportIdentity())
        throw Error("Choose a review saved from this sketch export.");
      for (const point of [record.a,record.b])
        if (!parts.some(p=>p.handle===point?.handle) || !Array.isArray(point?.coords) ||
            point.coords.length!==3 || !point.coords.every(Number.isFinite)) throw Error("Invalid saved attachment.");
      flintContactFrames(record.intervals,frames);
      if (!Number.isFinite(record.tolerance_mm) || record.tolerance_mm<0 || !Number.isFinite(record.offset_mm) ||
          !Number.isInteger(record.frame) || record.frame<0 || record.frame>=frames) throw Error("Invalid saved settings.");
      el("preset").value = record.preset;
      for (const key of ["a","b"]) assign(key,record[key].handle,record[key].coords);
      el("intervals").value = record.intervals; el("tolerance").value = record.tolerance_mm;
      if (offset) { el("offset").value = record.offset_mm; offset.apply(record.offset_mm); }
      seek(record.frame); check();
    } catch(e) { invalidate(); result.textContent = e.message; }
    finally { el("load").value = ""; }
  };
  if (presets.length) {
    const id = new URLSearchParams(location.search).get("flint-contact-preset");
    el("preset").value = presets.some(p=>p.id===id) ? id : presets[0].id;
    preset();
  } else {
    el("intervals").value = "0-" + (frames-1);
    host.querySelector("details").open = true;
    seek(0);
  }
  return function updateMarkers() {
    const bounds = canvas.getBoundingClientRect();
    ["a","b"].forEach((key,i) => {
      let pos;
      try {
        const p = read(key);
        pos = project(...flintContactPosition(matrix(frame,p.handle),p.coords));
      } catch { pos = null; }
      const visible = pos && pos.every(v=>v>=0 && v<=1);
      markers[i].hidden = !visible;
      if (visible) {
        markers[i].style.left = (bounds.left + bounds.width*pos[0]) + "px";
        markers[i].style.top = (bounds.top + bounds.height*pos[1]) + "px";
      }
    });
  };
}
function flintContactPosition(m, p) {
  if (!m || m.length !== 16) throw Error("Attachment part is missing or hidden at this frame.");
  return [0,1,2].map(i => m[12+i]+m[i]*p[0]+m[4+i]*p[1]+m[8+i]*p[2]);
}
function flintContactFrames(text, total) {
  const marked = new Set();
  for (const piece of text.split(",")) {
    const match = /^\s*(\d+)\s*(?:-\s*(\d+))?\s*$/.exec(piece);
    if (!match) throw Error("Use frame numbers or ranges, such as 16-32, 76-92.");
    const start = Number(match[1]), end = Number(match[2] ?? match[1]);
    if (start > end || end >= total) throw Error("Seated ranges must be ordered within frames 0–" + (total-1) + ".");
    for (let i=start; i<=end; i++) marked.add(i);
  }
  return [...marked].sort((a,b)=>a-b);
}
