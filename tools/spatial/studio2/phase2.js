// Phase II layer of Flint Spatial Studio: every entity owns its visual representation.
//
// An entity can carry several representations, each with a stated origin:
//   object_stereo   depth estimated for this object alone, on crops at original resolution
//   hull            volume carved from the object's silhouettes
//   revolve         body of revolution fitted to silhouettes (observed part)
//   global_segment  the object's share of the global dense cloud
//   *_inferred      geometry that follows from an assumption (symmetry), drawn stippled
//   cut-outs        the object's own pixels from the photographs, shown from the nearest captured direction
// Nothing here is a stock model. Hiding, isolating, moving or rotating an entity acts on all of them.

const MODES = [["photo", "Photorealistic"], ["geometry", "Geometric"], ["semantic", "Semantic instances"], ["capture", "Original capture"]];
const LABEL = {
  object_stereo: "object-specific stereo", hull: "silhouette hull", revolve: "revolution fit (observed)", revolve_inferred: "revolution fit (inferred by symmetry)",
  global_segment: "share of the global dense cloud", hull_head: "silhouette hull (camera, arm and panel)",
  hull_unseen: "hull surface no photograph saw", hull_head_unseen: "camera, arm and panel: surface no photograph saw",
};

export async function init(S) {
  const P = await fetch("/assets/phase2.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!P) return;
  const I = S.internals(), { THREE, el } = I, scene = I.scene, camera = I.camera;
  const world = I.world, root = new THREE.Group();
  scene.add(root);
  S.phase2 = P;
  S.replaced = new Set();
  const STANDING = new Set(["lemon_tree", "plant", "tree", "shrub", "irrigation", "vehicle", "pole", "building", "fence_post"]);
  // What draws an entity: 255 its own Phase II geometry, 128 its own points or cut-outs above inferred ground, 0 the terrain photograph.
  S.ownLevel = (e) => {
    if (state.mode === "capture") return 0;
    if (S.replaced.has(e.uuid)) return 255;
    const o = objects.get(e.uuid);
    if (o?.cutoutOn) return 255;  // while its photograph cut-out is shown, the coarse global points of a plant are not drawn over it
    if (o && (o.def.cutouts?.length || o.def.clouds?.length)) return 128;
    return STANDING.has(e.category) && !e.attrs?.polyline && (e.attrs?.points || 0) >= 40 && (e.attrs?.height_m || 0) > 0.3 ? 128 : 0;
  };
  const objects = new Map();
  const state = { mode: "photo", inspect: null, cutouts: true, clouds: true, saved: null };
  S.p2 = state;

  const cloudMaterial = (inferred) => new THREE.ShaderMaterial({
    uniforms: { size: { value: 0.02 }, scale: { value: 600 }, mode: { value: 0 }, tint: { value: new THREE.Color(1, 1, 1) }, sel: { value: 0 }, top: { value: 1 } },
    vertexShader: `attribute vec3 color; uniform float size, scale; varying vec3 vC; varying float vH;
      void main(){ vec4 mv=modelViewMatrix*vec4(position,1.); gl_Position=projectionMatrix*mv; vC=color; vH=position.y;
        gl_PointSize=clamp(size*scale*1.6/-mv.z,1.5,40.); }`,
    fragmentShader: `precision highp float; uniform float mode, sel, top; uniform vec3 tint; varying vec3 vC; varying float vH;
      void main(){ vec2 d=gl_PointCoord-.5; if(dot(d,d)>.25) discard;
        ${inferred ? "if(mod(floor(gl_FragCoord.x/2.)+floor(gl_FragCoord.y/2.),2.)<1.) discard;" : ""}
        vec3 c=vC; ${inferred ? "c=mix(vec3(dot(c,vec3(.33))),vec3(.45,.6,.95),.45);" : ""}
        if(mode>.5&&mode<1.5) c=vec3(.38+.55*clamp(vH/max(top,.1),0.,1.))${inferred ? "*vec3(.7,.8,1.)" : ""};
        else if(mode>1.5) c=tint*(.55+.45*clamp(vH/max(top,.1),0.,1.));
        gl_FragColor=vec4(mix(c,vec3(1.,.82,.25),sel*.12),1.); }`,
  });
  const CAT = { lemon_tree: [0.55, 0.9, 0.35], plant: [0.75, 0.8, 0.35], tree: [0.15, 0.6, 0.3], shrub: [0.45, 0.75, 0.5], ground_vegetation: [0.6, 0.7, 0.3], irrigation: [0.35, 0.7, 1], vehicle: [1, 1, 1], pole: [1, 0.55, 0.85], object: [0.9, 0.9, 0.9] };

  async function loadCloud(obj, rep) {
    const buf = await fetch(`/assets/${rep.file}`).then((r) => r.arrayBuffer());
    const n = Math.floor(buf.byteLength / 16), v = new DataView(buf), pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
    let top = 0.1;
    for (let i = 0, o = 0; i < n; i++, o += 16) {
      pos[i * 3] = v.getFloat32(o, true); pos[i * 3 + 1] = v.getFloat32(o + 8, true); pos[i * 3 + 2] = -v.getFloat32(o + 4, true);
      col[i * 3] = v.getUint8(o + 12) / 255; col[i * 3 + 1] = v.getUint8(o + 13) / 255; col[i * 3 + 2] = v.getUint8(o + 14) / 255;
      if (pos[i * 3 + 1] > top) top = pos[i * 3 + 1];
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    geo.computeBoundingSphere();
    const mat = cloudMaterial(rep.status === "inferred");
    mat.uniforms.size.value = rep.point_size_m || 0.02;
    mat.uniforms.top.value = top;
    const id = obj.entity.attrs?.index || 0, fr = (x) => x - Math.floor(x);  // same colour as the instance's footprint and global points
    mat.uniforms.tint.value.setRGB(...(id ? [fr(id * 0.618034) * 0.65 + 0.35, fr(id * 0.3717 + 0.2) * 0.65 + 0.35, fr(id * 0.7733 + 0.5) * 0.65 + 0.35] : CAT[obj.entity.category] || [0.85, 0.85, 0.85]));
    const pts = new THREE.Points(geo, mat);
    pts.userData = { rep, uuid: obj.uuid };
    obj.clouds.push(pts);
    obj.group.add(pts);
    obj.top = Math.max(obj.top, top);
    refresh();
  }

  const loader = new THREE.TextureLoader();
  for (const [uuid, def] of Object.entries(P.objects)) {
    const entity = S.entities.get(uuid);
    if (!entity || !entity.position) continue;
    const group = new THREE.Group();
    group.userData.uuid = uuid;
    const obj = { uuid, def, entity, group, clouds: [], top: 0.3, cutout: null, current: -1, textures: [] };
    objects.set(uuid, obj);
    root.add(group);
    if (!def.keep_global && (def.clouds || []).some((c) => c.kind !== "global_segment")) S.replaced.add(uuid);
    if (def.replaces_global) S.replaced.add(uuid);
    for (const rep of def.clouds || []) { if (rep.default_visible === false) (obj.layers ||= {})[rep.kind] = false; loadCloud(obj, rep).catch((err) => console.error(def.code, err)); }
    if (def.cutouts?.length) {
      const pivot = new THREE.Group();
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ transparent: false, alphaTest: 0.5, side: THREE.DoubleSide, visible: false }));
      mesh.userData.uuid = uuid;
      pivot.add(mesh);
      group.add(pivot);
      obj.cutout = { pivot, mesh };
    }
  }
  S.objects3d = objects;

  function showCutout(obj, k) {
    if (obj.current === k) return;
    obj.current = k;
    const c = obj.def.cutouts[k], { mesh } = obj.cutout;
    mesh.scale.set(c.width_m, c.height_m, 1);
    mesh.position.set((0.5 - c.anchor[0]) * c.width_m, (c.anchor[1] - 0.5) * c.height_m, 0);
    if (!obj.textures[k]) {
      obj.textures[k] = loader.load(`/assets/${c.file}`, (t) => { t.colorSpace = THREE.SRGBColorSpace; if (obj.current === k) { mesh.material.map = t; mesh.material.visible = true; mesh.material.needsUpdate = true; } });
    } else if (obj.textures[k].image) { mesh.material.map = obj.textures[k]; mesh.material.visible = true; mesh.material.needsUpdate = true; }
  }

  // ---- State: visibility, transforms, modes -----------------------------------------------------
  function refresh() {
    const st = S.resolved;
    if (!st) return;
    const iso = S.isolate ? new Set([S.isolate, ...I.descendants(S.isolate)]) : null;
    const modeId = { photo: 0, capture: 0, geometry: 1, semantic: 2 }[state.mode];
    for (const obj of objects.values()) {
      const it = st.get(obj.uuid);
      if (!it) { obj.group.visible = false; continue; }
      const inspected = state.inspect === obj.uuid;
      const hidden = !it.visible || S.viewHidden.has(obj.uuid) || (iso && !iso.has(obj.uuid)) || (state.inspect && !inspected) || state.mode === "capture";
      obj.group.visible = !hidden;
      obj.group.position.copy(world(it.position[0], it.position[1], it.position[2]));
      obj.group.rotation.y = THREE.MathUtils.degToRad(it.rot || 0);
      for (const c of obj.clouds) {
        c.material.uniforms.mode.value = modeId;
        c.material.uniforms.sel.value = S.selected === obj.uuid && !inspected ? 1 : 0;
        c.visible = state.clouds && (obj.layers ? obj.layers[c.userData.rep.kind] !== false : true);
      }
    }
    const t = I.terrainMat.uniforms;
    t.layered.value = state.mode === "capture" ? 0 : 1;
    if (state.mode === "geometry") t.mode.value = 1;
    else if (state.mode === "semantic") { t.mode.value = 0; t.showOrtho.value = 0; }
    else t.mode.value = Number(document.querySelector("#terrain-mode").value);
    if (state.mode !== "semantic") t.showOrtho.value = 1;
    t.sem.value = state.mode === "semantic" ? 1 : 0;
    if (I.pointsMat) I.pointsMat.uniforms.sem.value = t.sem.value;
    I.terrainMesh.visible = !state.inspect;
  }
  S.hooks = {
    apply: refresh,
    frame() {
      const h = I.renderer.domElement.clientHeight;
      const cp = camera.position;
      for (const obj of objects.values()) {
        if (!obj.group.visible) { if (obj.cutoutOn) obj.cutoutOn = false; continue; }
        for (const c of obj.clouds) c.material.uniforms.scale.value = h;
        if (!obj.cutout) continue;
        const g = obj.group.position, dx = cp.x - g.x, dy = cp.y - g.y, dz = cp.z - g.z, dist = Math.hypot(dx, dz);
        const elevation = Math.atan2(dy, dist) * 57.2958;
        const solid = S.replaced.has(obj.uuid);  // an object with its own geometry shows that; its cut-outs are an inspection layer
        const on = state.cutouts && state.mode === "photo" && elevation < 55 && Math.hypot(dist, dy) < 160 && (obj.layers?.cutouts ?? !solid);
        obj.cutout.pivot.visible = on;
        if (on !== !!obj.cutoutOn) {
            obj.cutoutOn = on;
            const i = obj.entity.attrs?.index;
            if (i) { I.stateData[i * 4 + 3] = S.ownLevel(obj.entity); I.stateTex.needsUpdate = true; }
        }
        if (!on) continue;
        obj.cutout.pivot.rotation.y = Math.atan2(dx, dz) - obj.group.rotation.y;
        const az = (Math.atan2(-dz, dx) * 57.2958 - (S.resolved?.get(obj.uuid)?.rot || 0) + 720) % 360;
        let best = 0, bd = 999;
        obj.def.cutouts.forEach((c, k) => { const d = Math.abs(((c.azimuth_deg - az + 540) % 360) - 180) + Math.abs(c.elevation_deg - elevation) * 0.3; if (d < bd) { bd = d; best = k; } });
        showCutout(obj, best);
        obj.viewGap = bd;
      }
      if (S.selected !== state.shown) { state.shown = S.selected; panel(); }
    },
    pick(ev) {
      const r = I.renderer.domElement.getBoundingClientRect();
      const ray = I.raycaster;
      ray.setFromCamera(new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1), camera);
      ray.params.Points.threshold = 0.06;
      const targets = [];
      for (const obj of objects.values()) {
        if (!obj.group.visible) continue;
        targets.push(...obj.clouds.filter((c) => c.visible));
        if (obj.cutout?.pivot.visible && obj.cutout.mesh.material.visible) targets.push(obj.cutout.mesh);
      }
      const ground = ray.intersectObject(I.terrainMesh)[0];
      const hit = ray.intersectObjects(targets, false).find((h) => !ground || h.distance < ground.distance + 0.3);
      return hit ? hit.object.userData.uuid : null;
    },
  };

  // ---- Controls ---------------------------------------------------------------------------------
  const header = document.querySelector("header");
  const modeSel = el("select", { id: "p2-mode", title: "Rendering" }, ...MODES.map(([v, t]) => el("option", { value: v, textContent: t })));
  modeSel.onchange = () => setMode(modeSel.value);
  const compare = el("button", { id: "p2-compare", textContent: "Compare with Phase I", title: "Show the Phase I reconstruction beside this one" });
  const badge = el("span", { id: "p2-badge", textContent: "Phase II", style: "margin-left:10px;padding:2px 8px;border-radius:10px;background:#3b82f6;color:#fff;font-size:11px;font-weight:600" });
  header.querySelector("b, strong, .brand")?.after(badge);
  const holder = el("span", { style: "display:flex;gap:8px;align-items:center;margin-left:auto;margin-right:12px" }, el("label", { textContent: "Rendering ", style: "font-size:12px;opacity:.8" }), modeSel, S.scene.compare ? compare : "");
  header.insertBefore(holder, header.querySelector("#state")?.closest("label, span, div") || header.lastElementChild);
  // Side by side: both versions as full-layout pages scaled into their half, so neither collapses to its narrow layout.
  const embedded = new URLSearchParams(location.search).has("embedded");
  if (embedded) compare.style.display = "none";
  function half(src, label) {
    const wrap = el("div", { style: "flex:1;position:relative;overflow:hidden;border-right:2px solid #f2c94c;background:#0d0f13" });
    const frame = el("iframe", { src, style: "position:absolute;left:0;top:26px;border:0;transform-origin:0 0" });
    wrap.append(el("div", { style: "height:26px;line-height:26px;padding:0 10px;font-size:12px;background:#171a21;white-space:nowrap;overflow:hidden", textContent: label }), frame);
    wrap.fit = () => { const w = wrap.clientWidth, h = wrap.clientHeight - 26, k = Math.min(1, w / 1320); frame.style.width = `${w / k}px`; frame.style.height = `${h / k}px`; frame.style.transform = `scale(${k})`; };
    return wrap;
  }
  let split = null;
  const fitSplit = () => split && [...split.children].forEach((c) => c.fit());
  addEventListener("resize", fitSplit);
  compare.onclick = () => {
    if (split) { split.remove(); split = null; compare.textContent = "Compare with Phase I"; return; }
    split = el("div", { id: "p2-split", style: "position:fixed;left:0;right:0;top:44px;bottom:0;z-index:40;display:flex" },
      half(S.scene.compare, `Phase I (${S.scene.compare}): 40 photographs, colour-based detection in the orthophoto, objects are shares of the global cloud`),
      half(`${location.origin}/?embedded=1`, "Phase II: 65 photographs in one model, multi-view detection, objects drawn by their own representations"));
    document.body.append(split);
    fitSplit();
    compare.textContent = "Close comparison";
  };
  function setMode(mode) {
    state.mode = mode; modeSel.value = mode;
    const capture = mode === "capture";
    S.layers.surface?.(capture);
    S.layers.objects?.(true);
    S.layers.markers?.(mode === "semantic");
    scene.background = new THREE.Color(mode === "photo" || capture ? 0xa9c4dd : 0x0d0f13);
    I.apply();
  }
  S.setMode = setMode;

  const aside = document.querySelector("#props")?.closest("section") || document.querySelector("aside:last-of-type section");
  const box = el("section", { id: "p2-panel" }, el("h2", { textContent: "Object reconstruction" }), el("div", { id: "p2-body" }));
  aside?.after(box);
  const kv = (k, v) => [el("dt", { textContent: k }), el("dd", {}, v instanceof Node ? v : String(v))];
  function panel() {
    const body = document.querySelector("#p2-body"), obj = objects.get(S.selected);
    if (!obj) { body.replaceChildren(el("p", { className: "note", textContent: S.selected ? "This entity has no object-level representation in Phase II." : "Select an object to see how it was reconstructed." })); return; }
    const d = obj.def, dl = el("dl", { className: "kv" });
    dl.append(...kv("Status", d.status || "unavailable"));
    dl.append(...kv("Representations", el("div", {}, ...(d.clouds || []).map((c) => el("div", { textContent: `${LABEL[c.kind] || c.kind}: ${c.count.toLocaleString("en")} points${c.status === "inferred" ? " (inferred, drawn stippled)" : ""}` })),
      d.cutouts?.length ? el("div", { textContent: `photograph cut-outs: ${d.cutouts.length} direction${d.cutouts.length === 1 ? "" : "s"}` }) : "")));
    for (const [k, v] of Object.entries(d.metrics || {})) dl.append(...kv(k, v === null ? el("span", { className: "na", textContent: "unavailable" }) : v));
    const buttons = el("div", { className: "row", style: "flex-wrap:wrap;gap:6px;margin:8px 0" },
      el("button", { id: "p2-inspect", textContent: state.inspect === obj.uuid ? "Leave inspection" : "Inspect object", onclick: () => inspect(state.inspect === obj.uuid ? null : obj.uuid) }));
    const toggles = el("div", {});
    if (state.inspect === obj.uuid) {
      obj.layers ||= {};
      const kinds = [...new Set((d.clouds || []).map((c) => c.kind))].map((k) => [k, LABEL[k] || k]);
      if (d.cutouts?.length) kinds.push(["cutouts", "photograph cut-outs"]);
      for (const [k, text] of kinds) {
        const cb = el("input", { type: "checkbox", checked: k === "cutouts" ? (obj.layers.cutouts ?? !S.replaced.has(obj.uuid)) : obj.layers[k] !== false });
        cb.onchange = () => { obj.layers[k] = cb.checked; refresh(); };
        toggles.append(el("label", { className: "chk" }, cb, text));
      }
    }
    const evidence = el("div", {});
    for (const [file, caption] of [[d.sheet, "Every photograph of this object, with its mask"], [d.compare, "Photograph beside the reconstruction rendered at the same camera"], [d.orbit, "Reconstruction rendered from directions no photograph was taken from"]]) {
      if (!file) continue;
      const img = el("img", { src: `/assets/${file}`, loading: "lazy", style: "width:100%;border-radius:6px;cursor:zoom-in;margin-top:6px", alt: caption });
      img.onclick = () => { document.querySelector("#modal img").src = img.src; document.querySelector("#modal-cap").textContent = `${d.code} · ${caption}`; document.querySelector("#modal").style.display = "flex"; };
      evidence.append(img, el("p", { className: "note", textContent: caption }));
    }
    body.replaceChildren(dl, buttons, toggles, ...(d.notes || []).map((t) => el("p", { className: "note", textContent: t })), evidence);
  }

  // ---- Object inspection --------------------------------------------------------------------------
  const stage = new THREE.Group();
  const disc = new THREE.Mesh(new THREE.RingGeometry(0.02, 1, 64), new THREE.MeshBasicMaterial({ color: 0x2a2f3a, side: THREE.DoubleSide }));
  disc.rotation.x = -Math.PI / 2;
  const sectors = new THREE.Group();
  stage.add(disc, sectors);
  stage.visible = false;
  scene.add(stage);
  function inspect(uuid) {
    const I2 = S.internals();
    if (!uuid) {
      state.inspect = null; stage.visible = false;
      if (state.saved) { camera.position.copy(state.saved.position); I2.controls.target.copy(state.saved.target); I2.markers.visible = state.saved.markers; if (I2.objectPoints) I2.objectPoints.visible = state.saved.points; scene.background = state.saved.background; }
      S.setNav?.("orbit"); I.apply(); panel(); return;
    }
    const obj = objects.get(uuid);
    if (!state.inspect) state.saved = { position: camera.position.clone(), target: I2.controls.target.clone(), markers: I2.markers.visible, points: I2.objectPoints?.visible, background: scene.background };
    state.inspect = uuid;
    S.setNav?.("orbit");
    I2.markers.visible = false;
    if (I2.objectPoints) I2.objectPoints.visible = false;
    if (I2.surfacePoints) I2.surfacePoints.visible = false;
    scene.background = new THREE.Color(0x14171d);
    const size = Math.max(1.2, obj.top * 1.3, ...(obj.def.cutouts || []).map((c) => c.width_m));
    const g = obj.group.position;
    stage.position.copy(g); stage.visible = true;
    disc.scale.setScalar(size * 0.9);
    sectors.clear();
    for (const az of obj.def.view_azimuths_deg || []) {  // where the photographs of this object were taken from
      const a = THREE.MathUtils.degToRad(az), r = size * 0.95;
      const tick = new THREE.Mesh(new THREE.ConeGeometry(size * 0.035, size * 0.12, 4), new THREE.MeshBasicMaterial({ color: 0xf2c94c }));
      tick.position.set(Math.cos(a) * r, 0.02, -Math.sin(a) * r);
      tick.lookAt(stage.position.clone().add(new THREE.Vector3(0, 0.02, 0)));
      tick.rotateX(Math.PI / 2);
      sectors.add(tick);
    }
    I2.controls.target.set(g.x, g.y + obj.top * 0.5, g.z);
    camera.position.set(g.x + size * 1.6, g.y + obj.top * 0.5 + size * 0.7, g.z + size * 1.6);
    I.apply(); panel();
  }
  S.inspect = inspect;
  addEventListener("keydown", (ev) => { if (ev.key === "Escape" && state.inspect) inspect(null); });

  const note = el("div", { id: "p2-note", style: "position:absolute;right:12px;bottom:12px;max-width:340px;padding:8px 10px;border-radius:8px;background:rgba(13,15,19,.82);font-size:12px;line-height:1.35;display:none;pointer-events:none" });
  document.querySelector("#view").append(note);
  setInterval(() => {
    const obj = objects.get(state.inspect);
    if (!obj) { note.style.display = "none"; return; }
    note.style.display = "block";
    const gap = obj.cutout?.pivot.visible ? obj.viewGap : null;
    note.textContent = `Inspecting ${obj.def.code}. Yellow marks on the ring: directions the photographs were taken from. ` +
      (gap === null ? "" : gap > 35 ? `You are looking from a side no photograph covers (${gap.toFixed(0)}° from the nearest); the cut-out shown is that nearest photograph, not this side.` : `Cut-out from a photograph ${gap.toFixed(0)}° from this viewing direction.`) + " Esc leaves inspection.";
  }, 400);

  setMode("photo");
  panel();
}
