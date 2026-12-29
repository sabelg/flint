// Flint Spatial Studio viewer. Every object drawn here comes from the project's
// reconstruction assets; proposed objects are drawn as schematic markers and labelled as such.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (s) => document.querySelector(s);
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  for (const k of kids) n.append(k);
  return n;
};
const api = async (path, method = "GET", body) => {
  const r = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json", "X-Flint-Spatial": "1" } : { "X-Flint-Spatial": "1" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
};
const toast = (text) => {
  const t = $("#toast");
  t.textContent = text;
  t.style.display = "block";
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.style.display = "none"), 2600);
};
const fmt = (v, d = 2, unit = "") => (v === null || v === undefined || Number.isNaN(v) ? null : `${Number(v).toFixed(d)}${unit}`);
const NA = () => el("span", { className: "na", textContent: "unavailable" });

const S = {
  scene: null, terrain: null, entities: new Map(), byIndex: new Map(), children: new Map(),
  selected: null, viewHidden: new Set(), isolate: null, ops: [], redo: [], tool: "select", nav: "orbit",
  pending: null, measure: [], open: new Set(), layers: {}, ready: false,
};
window.studio = S;

const STATE_W = 256, STATE_H = 64;
const stateData = new Uint8Array(STATE_W * STATE_H * 4);
const offsetData = new Float32Array(STATE_W * STATE_H * 4);
const pivotData = new Float32Array(STATE_W * STATE_H * 4);
const dataTex = (data, type) => {
  const t = new THREE.DataTexture(data, STATE_W, STATE_H, THREE.RGBAFormat, type);
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.needsUpdate = true;
  return t;
};
const stateTex = dataTex(stateData, THREE.UnsignedByteType);
const offsetTex = dataTex(offsetData, THREE.FloatType);
const pivotTex = dataTex(pivotData, THREE.FloatType);

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
$("#view").prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f1114);
const camera = new THREE.PerspectiveCamera(55, 1, 0.3, 1500);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.497;
const raycaster = new THREE.Raycaster();
const groups = { extras: new THREE.Group(), measure: new THREE.Group(), cameras: new THREE.Group(), rows: new THREE.Group(), missing: new THREE.Group() };
Object.values(groups).forEach((g) => scene.add(g));

// World: x east, y up (relative to the lowest terrain height), z south.
let T = null, dtm = null, prov = null, ownerPixels = null;
const world = (e, n, z) => new THREE.Vector3(e, z - T.z0, -n);
const heightAt = (e, n) => {
  const c = (e - T.west) / T.cell - 0.5, r = (T.north - n) / T.cell - 0.5;
  const c0 = Math.floor(c), r0 = Math.floor(r);
  if (c0 < 0 || r0 < 0 || c0 >= T.cols - 1 || r0 >= T.rows - 1) return NaN;
  const f = (rr, cc) => dtm[rr * T.cols + cc];
  const a = f(r0, c0), b = f(r0, c0 + 1), d = f(r0 + 1, c0), g = f(r0 + 1, c0 + 1);
  if ([a, b, d, g].some(Number.isNaN)) return NaN;
  const u = c - c0, v = r - r0;
  return a * (1 - u) * (1 - v) + b * u * (1 - v) + d * (1 - u) * v + g * u * v;
};
const provAt = (e, n) => {
  const c = Math.floor((e - T.west) / T.cell), r = Math.floor((T.north - n) / T.cell);
  return c < 0 || r < 0 || c >= T.cols || r >= T.rows ? 0 : prov[r * T.cols + c];
};
const PROV = ["unavailable", "directly observed", "interpolated", "inferred"];

const lookup = `
  vec2 slot(float i){ return vec2((mod(i,256.)+.5)/256., (floor(i/256.)+.5)/64.); }`;

let terrainMat, pointsMat, markerMat, surfaceMat, terrainMesh, objectPoints, surfacePoints, markers;

async function loadImage(url) {
  const img = new Image();
  img.src = url;
  await img.decode();
  return img;
}
function tex(img, nearest = false) {
  const t = new THREE.Texture(img);
  t.flipY = false;
  t.colorSpace = THREE.NoColorSpace; // shaders pass photograph colours through unchanged
  t.generateMipmaps = !nearest;
  t.minFilter = nearest ? THREE.NearestFilter : THREE.LinearMipmapLinearFilter;
  t.magFilter = nearest ? THREE.NearestFilter : THREE.LinearFilter;
  t.anisotropy = nearest ? 1 : 8;
  t.needsUpdate = true;
  return t;
}

function buildTerrain(ortho, ground, owner) {
  const { cols, rows, cell } = T;
  const pos = new Float32Array(cols * rows * 3), uv = new Float32Array(cols * rows * 2);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const i = r * cols + c, z = dtm[i];
      pos[i * 3] = T.west + (c + 0.5) * cell;
      pos[i * 3 + 1] = (Number.isNaN(z) ? T.z0 : z) - T.z0;
      pos[i * 3 + 2] = -(T.north - (r + 0.5) * cell);
      uv[i * 2] = (c + 0.5) / cols;
      uv[i * 2 + 1] = (r + 0.5) / rows;
    }
  const index = [];
  for (let r = 0; r < rows - 1; r++)
    for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c, b = a + 1, d = a + cols, g = d + 1;
      if (Number.isNaN(dtm[a]) || Number.isNaN(dtm[b]) || Number.isNaN(dtm[d]) || Number.isNaN(dtm[g])) continue;
      index.push(a, d, b, b, d, g);
    }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array(index), 1));
  geo.computeVertexNormals();
  const provTex = new THREE.DataTexture(prov, cols, rows, THREE.RedFormat, THREE.UnsignedByteType);
  provTex.minFilter = provTex.magFilter = THREE.NearestFilter;
  provTex.needsUpdate = true;
  terrainMat = new THREE.ShaderMaterial({
    uniforms: {
      ortho: { value: tex(ortho) }, ground: { value: tex(ground) }, owner: { value: tex(owner, true) },
      prov: { value: provTex }, state: { value: stateTex }, mode: { value: 0 }, contours: { value: 0 },
      interval: { value: T.contour_interval || 0.5 }, range: { value: T.zmax - T.z0 }, showOrtho: { value: 1 }, layered: { value: 0 }, sem: { value: 0 },
    },
    vertexShader: `varying vec2 vUv; varying float vH; varying vec3 vN;
      void main(){ vUv=uv; vH=position.y; vN=normal; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `precision highp float;
      uniform sampler2D ortho, ground, owner, prov, state; uniform float mode, contours, interval, range, showOrtho, layered, sem;
      vec3 inst(float i){ return vec3(fract(i*.618034),fract(i*.3717+.2),fract(i*.7733+.5))*.65+.35; }
      varying vec2 vUv; varying float vH; varying vec3 vN; ${lookup}
      vec3 ramp(float t){ t=clamp(t,0.,1.);
        return t<.25?mix(vec3(.16,.28,.55),vec3(.2,.6,.55),t*4.):t<.5?mix(vec3(.2,.6,.55),vec3(.55,.75,.35),(t-.25)*4.):
               t<.75?mix(vec3(.55,.75,.35),vec3(.9,.8,.4),(t-.5)*4.):mix(vec3(.9,.8,.4),vec3(.85,.4,.3),(t-.75)*4.); }
      void main(){
        vec4 o=texture2D(owner,vUv); float id=floor(o.r*255.+.5)+floor(o.g*255.+.5)*256.;
        vec4 st=texture2D(state,slot(id)); float p=floor(texture2D(prov,vUv).r*255.+.5);
        vec3 photo=texture2D(ortho,vUv).rgb; float removed=0., inferred=0.;
        if(id>0. && (st.r>.5||st.b>.5)){ photo=texture2D(ground,vUv).rgb; removed=1.; }
        else if(id>0. && layered>.5 && st.a>.25){ photo=texture2D(ground,vUv).rgb; inferred=1.; } // the object is drawn by its own layer, not baked into the ground
        vec3 col=photo*showOrtho+vec3(.42,.4,.36)*(1.-showOrtho);
        if(mode>.5&&mode<1.5) col=mix(ramp(vH/range),photo,.25);
        else if(mode>1.5&&mode<2.5){ float s=degrees(acos(clamp(normalize(vN).y,0.,1.))); col=mix(ramp(s/25.),photo,.25); }
        else if(mode>2.5){ vec3 c=p<.5?vec3(.1):p<1.5?vec3(.35,.7,.45):p<2.5?vec3(.35,.55,.9):vec3(.95,.55,.2); col=mix(c,photo,.45); }
        if(removed>.5){ float h=step(.5,fract((gl_FragCoord.x+gl_FragCoord.y)/9.)); col=mix(col,vec3(.95,.55,.2),.18+.22*h); }
        else if(inferred>.5){ float h=step(.5,fract((gl_FragCoord.x+gl_FragCoord.y)/9.)); col=mix(col,vec3(.95,.55,.2),.03+.08*h); } // ground under a standing object: not observed, lightly hatched
        if(contours>.5){ float f=vH/interval; float w=fwidth(f); float l=1.-smoothstep(0.,1.5*w,abs(fract(f+.5)-.5));
          float f5=vH/(interval*5.); float w5=fwidth(f5); float l5=1.-smoothstep(0.,2.5*w5,abs(fract(f5+.5)-.5));
          col=mix(col,vec3(1.,.95,.7),max(l*.55,l5*.9)); }
        if(sem>.5&&id>0.&&removed<.5) col=mix(col,inst(id),.8);
        if(id>0.&&st.g>.5) col=mix(col,vec3(1.,.82,.25),.45);
        gl_FragColor=vec4(col,1.); }`,
    side: THREE.DoubleSide,
  });
  terrainMesh = new THREE.Mesh(geo, terrainMat);
  scene.add(terrainMesh);
}

function pointMaterial(marker) {
  return new THREE.ShaderMaterial({
    uniforms: { state: { value: stateTex }, offs: { value: offsetTex }, piv: { value: pivotTex }, size: { value: 3 }, scale: { value: 600 }, dim: { value: 0 }, sem: { value: 0 } },
    vertexShader: `attribute float owner; attribute vec3 color; uniform sampler2D state, offs, piv; uniform float size, scale, sem; varying vec3 vC; varying float vSel; ${lookup}
      void main(){ vec2 s=slot(owner); vec4 st=texture2D(state,s); vec4 of=texture2D(offs,s); vec3 pv=texture2D(piv,s).xyz;
        vec3 p=position-pv; float c=cos(of.w), n=sin(of.w); p=vec3(c*p.x+n*p.z, p.y, -n*p.x+c*p.z)+pv+of.xyz;
        vec4 mv=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*mv; vC=(sem>.5&&owner>0.)?vec3(fract(owner*.618034),fract(owner*.3717+.2),fract(owner*.7733+.5))*.65+.35:color; vSel=st.g;
        ${marker ? "gl_PointSize=st.g>.5?16.:9.;" : "gl_PointSize=clamp(size*scale/-mv.z*.012,1.5,size*6.);"}
        if(owner>0. && (st.r>.5||st.a>.75)) gl_Position=vec4(2.,2.,2.,1.); }`,
    fragmentShader: `precision highp float; varying vec3 vC; varying float vSel; uniform float dim;
      void main(){ ${marker ? "vec2 d=gl_PointCoord-.5; float r=length(d); if(r>.5||r<.3) discard;" : ""}
        vec3 c=mix(vC,vec3(1.,.82,.25),vSel*${marker ? "1." : ".5"}); gl_FragColor=vec4(c*(1.-dim*.6),1.); }`,
    depthTest: !marker, transparent: marker,
  });
}

function pointCloud(buffer, count, material) {
  const view = new DataView(buffer), pos = new Float32Array(count * 3), col = new Float32Array(count * 3), own = new Float32Array(count);
  for (let i = 0, o = 0; i < count; i++, o += 20) {
    pos[i * 3] = view.getFloat32(o, true);
    pos[i * 3 + 1] = view.getFloat32(o + 8, true) - T.z0;
    pos[i * 3 + 2] = -view.getFloat32(o + 4, true);
    col[i * 3] = view.getUint8(o + 12) / 255;
    col[i * 3 + 1] = view.getUint8(o + 13) / 255;
    col[i * 3 + 2] = view.getUint8(o + 14) / 255;
    own[i] = view.getUint16(o + 16, true);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geo.setAttribute("owner", new THREE.BufferAttribute(own, 1));
  const p = new THREE.Points(geo, material);
  p.frustumCulled = false;
  return p;
}

const CAT_COLOR = { lemon_tree: [0.55, 0.9, 0.35], tree: [0.2, 0.7, 0.3], shrub: [0.5, 0.75, 0.5], ground_vegetation: [0.6, 0.7, 0.3], irrigation: [0.4, 0.75, 1], vehicle: [1, 1, 1], road: [0.9, 0.75, 0.5], path: [0.9, 0.75, 0.5], building: [1, 0.6, 0.6], fence: [0.9, 0.6, 0.9], fence_post: [0.9, 0.6, 0.9], rock: [0.7, 0.7, 0.7], object: [0.9, 0.9, 0.9] };
const leaf = (e) => e.category !== "group" && e.category !== "terrain";

function buildMarkers() {
  const list = [...S.entities.values()].filter((e) => leaf(e) && e.attrs?.index);
  const pos = new Float32Array(list.length * 3), col = new Float32Array(list.length * 3), own = new Float32Array(list.length);
  list.forEach((e, i) => {
    const w = world(e.position[0], e.position[1], e.position[2] + (e.attrs.height_m || 0) + 0.15);
    pos.set([w.x, w.y, w.z], i * 3);
    col.set(CAT_COLOR[e.category] || CAT_COLOR.object, i * 3);
    own[i] = e.attrs.index;
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geo.setAttribute("owner", new THREE.BufferAttribute(own, 1));
  markerMat = pointMaterial(true);
  markers = new THREE.Points(geo, markerMat);
  markers.frustumCulled = false;
  markers.renderOrder = 5;
  scene.add(markers);
}

// ---- Scene state -----------------------------------------------------------------------------
function resolve() {
  const st = new Map();
  for (const e of S.entities.values()) st.set(e.uuid, { visible: true, removed: false, position: [...e.position], rot: 0, origin: "reconstructed" });
  if ($("#state").value !== "proposal") return st;
  for (const op of S.ops) {
    if (op.op === "add") { st.set(op.id, { visible: true, removed: false, position: [...op.position], rot: 0, origin: "proposed", category: op.category }); continue; }
    const it = st.get(op.entity);
    if (!it) continue;
    if (op.op === "hide") it.visible = false;
    else if (op.op === "show") it.visible = true;
    else if (op.op === "remove") { it.removed = true; it.visible = false; }
    else if (op.op === "restore") { it.removed = false; it.visible = true; }
    else if (op.op === "move") it.position = [...op.position];
    else if (op.op === "rotate") it.rot = op.orientation[2];
    else if (op.op === "duplicate") st.set(op.id, { ...it, position: [...op.position], origin: "proposed", copyOf: op.entity });
  }
  return st;
}

function descendants(uuid, out = []) {
  for (const k of S.children.get(uuid) || []) { out.push(k); descendants(k, out); }
  return out;
}

function apply() {
  const st = resolve();
  S.resolved = st;
  stateData.fill(0); offsetData.fill(0);
  const iso = S.isolate ? new Set([S.isolate, ...descendants(S.isolate)]) : null;
  for (const e of S.entities.values()) {
    const i = e.attrs?.index;
    if (!i) continue;
    const it = st.get(e.uuid), o = i * 4;
    const hidden = !it.visible || S.viewHidden.has(e.uuid) || (iso && !iso.has(e.uuid));
    const moved = it.position.some((v, k) => Math.abs(v - e.position[k]) > 1e-6) || it.rot !== 0;
    stateData[o] = hidden ? 255 : 0;
    stateData[o + 1] = S.selected === e.uuid ? 255 : 0;
    stateData[o + 2] = moved ? 255 : 0;
    stateData[o + 3] = S.ownLevel?.(e) || 0; // 128: drawn by its own layer, so the terrain shows ground under it; 255: its share of the global cloud is replaced too
    offsetData[o] = it.position[0] - e.position[0];
    offsetData[o + 1] = it.position[2] - e.position[2];
    offsetData[o + 2] = -(it.position[1] - e.position[1]);
    offsetData[o + 3] = THREE.MathUtils.degToRad(it.rot);
  }
  stateTex.needsUpdate = offsetTex.needsUpdate = true;
  // Proposed additions and copies: schematic markers, never dressed up as captured geometry.
  groups.extras.clear();
  for (const [id, it] of st) {
    if (it.origin !== "proposed") continue;
    const p = world(it.position[0], it.position[1], it.position[2]);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.45, 0.6, 32), new THREE.MeshBasicMaterial({ color: 0x6aa9ff, side: THREE.DoubleSide, depthTest: false }));
    ring.rotation.x = -Math.PI / 2; ring.position.copy(p).y += 0.05; ring.renderOrder = 6;
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 1.2, 8), new THREE.MeshBasicMaterial({ color: 0x6aa9ff }));
    post.position.copy(p).y += 0.6;
    ring.userData.id = post.userData.id = id;
    groups.extras.add(ring, post);
  }
  $("#ops-note").textContent = $("#state").value === "proposal"
    ? `${S.ops.length} edit${S.ops.length === 1 ? "" : "s"} in this proposal. The reconstruction itself is unchanged.`
    : "Edits apply in the “Proposed modifications” state. Hiding in other states is a view setting only.";
  $("#undo").disabled = !S.ops.length; $("#redo").disabled = !S.redo.length;
  renderTree(); renderEdit();
  S.hooks?.apply?.(st, iso);
}

function push(op) {
  if ($("#state").value !== "proposal") { $("#state").value = "proposal"; toast("Switched to “Proposed modifications”"); }
  S.ops.push(op); S.redo.length = 0; apply();
}
S.push = push;

// ---- Hierarchy --------------------------------------------------------------------------------
function shown(e) {
  const it = S.resolved?.get(e.uuid);
  return it && it.visible && !S.viewHidden.has(e.uuid);
}
function renderTree() {
  const q = $("#search").value.trim().toLowerCase(), level = $("#filter").value;
  const match = (e) => (!q || `${e.code} ${e.name} ${e.category}`.toLowerCase().includes(q)) && (!level || e.maturity === level || (level === "needs_capture" && e.needs_capture));
  const visibleSet = new Set();
  if (q || level) for (const e of S.entities.values()) if (leaf(e) && match(e)) { let p = e; while (p) { visibleSet.add(p.uuid); p = S.entities.get(p.parent); } }
  const make = (uuid) => {
    const e = S.entities.get(uuid), kids = (S.children.get(uuid) || []).filter((k) => !(q || level) || visibleSet.has(k));
    const leaves = descendants(uuid).filter((k) => leaf(S.entities.get(k)));
    const open = S.open.has(uuid) || ((q || level) && kids.length && visibleSet.size < 80);
    const row = el("div", { className: `node${S.selected === uuid ? " sel" : ""}${leaf(e) && !shown(e) ? " off" : ""}` });
    row.dataset.uuid = uuid;
    row.append(el("span", { className: "tw", textContent: kids.length ? (open ? "▾" : "▸") : "" }), el("span", { className: "nm", textContent: e.category === "group" || e.category === "terrain" ? e.name : e.name === e.code ? e.code : `${e.code} · ${e.name}`, title: e.code }));
    if (leaves.length) row.append(el("span", { className: "ct", textContent: leaves.length }));
    const eye = el("button", { className: "eye", textContent: "👁", title: "Show or hide (view only)" });
    eye.onclick = (ev) => { ev.stopPropagation(); toggleView(uuid); };
    if (e.category !== "terrain") row.append(eye);
    row.onclick = (ev) => { if (ev.target.classList.contains("tw") || !leaf(e)) { S.open.has(uuid) ? S.open.delete(uuid) : S.open.add(uuid); if (e.category === "terrain" || leaf(e)) select(uuid); renderTree(); } else select(uuid, true); };
    const wrap = el("div", {}, row);
    if (kids.length && open) wrap.append(el("div", { className: "kids" }, ...kids.map(make)));
    return wrap;
  };
  const roots = [...S.entities.values()].filter((e) => !e.parent).map((e) => e.uuid);
  $("#tree").replaceChildren(...roots.map(make));
}
function toggleView(uuid) {
  const ids = [uuid, ...descendants(uuid)].filter((k) => leaf(S.entities.get(k)));
  const anyShown = ids.some((k) => !S.viewHidden.has(k));
  ids.forEach((k) => (anyShown ? S.viewHidden.add(k) : S.viewHidden.delete(k)));
  apply();
}

// ---- Selection and properties -----------------------------------------------------------------
async function select(uuid, focus = false) {
  S.selected = uuid;
  let p = S.entities.get(uuid)?.parent;
  while (p) { S.open.add(p); p = S.entities.get(p).parent; }
  apply();
  if (!uuid) { $("#props-body").replaceChildren(el("span", { className: "na", textContent: "Click an object in the scene or in the hierarchy." })); $("#photos").replaceChildren(); $("#photos-note").textContent = ""; return; }
  const e = await api(`/api/entity/${uuid}`);
  S.entities.set(uuid, { ...S.entities.get(uuid), ...e });
  renderProps(e); renderPhotos(e);
  if (focus) focusOn(uuid);
  document.querySelector(`.node[data-uuid="${uuid}"]`)?.scrollIntoView({ block: "nearest" });
}
S.select = select;
S.selectCode = (code) => { const e = [...S.entities.values()].find((x) => x.code === code); return e ? select(e.uuid, true) : null; };

const CATEGORIES = ["lemon_tree", "plant", "pole", "tree", "shrub", "ground_vegetation", "rock", "road", "path", "fence", "fence_post", "building", "wall", "irrigation", "vehicle", "object"];
function renderProps(e) {
  const a = e.attrs || {}, body = $("#props-body"), frame = S.scene.project.frame || {};
  const kv = el("dl", { className: "kv" });
  const add = (k, v) => kv.append(el("dt", { textContent: k }), el("dd", {}, v === null || v === undefined || v === "" ? NA() : v));
  const level = S.scene.maturity.indexOf(e.maturity);
  const steps = el("div", { className: "steps", title: e.maturity });
  S.scene.maturity.forEach((m, i) => steps.append(el("i", { className: i <= level ? "on" : "", title: m.replaceAll("_", " ") })));
  const name = el("input", { value: e.name, style: "width:100%" });
  name.onchange = () => correct(e.uuid, "name", name.value.trim() || null);
  const cat = el("select", {}, ...CATEGORIES.map((c) => el("option", { value: c, textContent: c.replaceAll("_", " "), selected: c === e.category })));
  cat.onchange = () => correct(e.uuid, "category", cat.value === e.reconstructed.category ? null : cat.value);
  add("Identifier", el("b", { textContent: e.code }));
  add("UUID", el("span", { textContent: e.uuid, style: "font-size:11px" }));
  add("Display name", name);
  if (leaf(e)) add("Category", cat);
  if (e.corrections && Object.keys(e.corrections).length) add("Reconstructed as", `${e.reconstructed.category.replaceAll("_", " ")} · ${e.reconstructed.name}`);
  if (e.category === "lemon_tree" || a.row !== undefined) {
    const row = el("input", { type: "number", value: a.row ?? "", style: "width:70px" });
    row.onchange = () => correct(e.uuid, "row", row.value === "" ? null : Number(row.value));
    add("Row (provisional)", el("span", {}, row, a.row_index ? ` position ${a.row_index}` : ""));
  }
  add("Parent", S.entities.get(e.parent)?.name);
  add("Maturity", el("div", {}, el("span", { className: "pill ok", textContent: e.maturity.replaceAll("_", " ") }), steps, e.needs_capture ? el("span", { className: "pill warn", textContent: "requires additional capture" }) : ""));
  add("Detection confidence", fmt(e.detection_confidence, 2));
  add("Reconstruction confidence", fmt(e.reconstruction_confidence, 2));
  add("Local position", `E ${fmt(e.position[0])} m, N ${fmt(e.position[1])} m, height ${fmt(e.position[2])} m`);
  add("Geographic", e.geo ? `${e.geo[0].toFixed(7)}, ${e.geo[1].toFixed(7)} (drone GPS, no RTK)` : null);
  add("Orientation", e.category === "lemon_tree" ? null : a.heading_deg !== undefined ? `${fmt(a.heading_deg, 0)}° from north` : null);
  add("Extent", a.canopy_diameter_m ? `${fmt(a.canopy_diameter_m)} m across` : a.length_m ? `${fmt(a.length_m, 1)} m long` : a.area_m2 ? `${fmt(a.area_m2, 1)} m²` : null);
  add("Footprint area", a.area_m2 ? `${fmt(a.area_m2, 2)} m²` : null);
  add("Height above ground", a.height_m !== undefined && a.height_m !== null ? `${fmt(a.height_m)} m (${a.height_basis || "surface model minus terrain"})` : null);
  add("Nearest neighbour", a.neighbour_m ? `${fmt(a.neighbour_m)} m` : null);
  add("3D points owned", a.points ?? null);
  add("Source photographs", e.observations?.length ? String(e.observations.length) : null);
  add("Measurement validity", el("span", { className: "pill warn", textContent: e.measurement_validity }));
  add("Capture date", e.capture_date);
  add("Version", `v${e.version}`);
  add("Evidence", a.evidence || null);
  const review = el("select", {}, ...[["", "not reviewed"], ["confirmed", "confirmed by a person"], ["rejected", "rejected (not this object)"], ["unsure", "unsure"]].map(([v, t]) => el("option", { value: v, textContent: t, selected: (a.review || "") === v })));
  review.onchange = () => correct(e.uuid, "review", review.value || null);
  if (leaf(e)) add("Manual review", review);
  const notes = el("textarea", { value: a.notes || "", rows: 2, style: "width:100%", placeholder: "Notes" });
  notes.onchange = () => correct(e.uuid, "notes", notes.value || null);
  add("Notes", notes);
  body.className = "";
  body.replaceChildren(kv);
}
async function correct(uuid, field, value) {
  try {
    const e = await api(`/api/entity/${uuid}`, "PATCH", { field, value });
    S.entities.set(uuid, { ...S.entities.get(uuid), ...e });
    toast("Correction saved. The reconstruction record is unchanged.");
    select(uuid);
  } catch (err) { toast(err.message); }
}
function renderPhotos(e) {
  const obs = (e.observations || []).filter((o) => o.x !== null).slice(0, 12), box = $("#photos");
  box.replaceChildren(...obs.map((o) => {
    const r = Math.max(120, (o.radius || 60) * 3), url = `/api/crop?photo=${encodeURIComponent(o.photo)}&x=${o.x}&y=${o.y}&r=${r}`;
    const fig = el("figure", {}, el("img", { src: `${url}&size=220`, loading: "lazy", alt: o.file }), el("figcaption", { textContent: `${o.file.replace(".JPG", "")} · ${fmt(o.distance, 0)} m` }));
    fig.onclick = () => { $("#modal img").src = `/api/crop?photo=${encodeURIComponent(o.photo)}&x=${o.x}&y=${o.y}&r=${r * 2.2}&size=1400`; $("#modal-cap").textContent = `${o.file} · original photograph, window around ${e.code} · ${o.source === "projection" ? "position projected from the reconstruction" : o.source}`; $("#modal").style.display = "flex"; };
    return fig;
  }));
  const manual = (e.observations || []).filter((o) => o.x === null).length;
  $("#photos-note").textContent = !leaf(e) ? "" : obs.length ? `Windows of the original photographs where this object projects.${manual ? ` ${manual} later photograph(s) attached manually.` : ""}` : "No registered photograph shows this object.";
}
$("#modal").onclick = () => ($("#modal").style.display = "none");

// ---- Editing ----------------------------------------------------------------------------------
function renderEdit() {
  const e = S.entities.get(S.selected), box = $("#edit-body"), it = e && S.resolved.get(e.uuid);
  const b = (text, fn, on = true, pressed = false) => { const x = el("button", { textContent: text, disabled: !on }); x.setAttribute("aria-pressed", pressed); x.onclick = fn; return x; };
  const isLeaf = e && leaf(e), hasPoints = isLeaf && e.attrs?.index;
  box.replaceChildren(
    el("div", { className: "row" },
      b(it && !it.visible && !it.removed ? "Show" : "Hide", () => push({ op: it.visible ? "hide" : "show", entity: e.uuid }), isLeaf && !it?.removed),
      b(S.isolate === S.selected && S.selected ? "End isolate" : "Isolate", () => { S.isolate = S.isolate === S.selected ? null : S.selected; apply(); }, !!e),
      b(it?.removed ? "Restore" : "Remove", () => push({ op: it.removed ? "restore" : "remove", entity: e.uuid }), isLeaf)),
    el("div", { className: "row" },
      b("Move…", () => arm("move"), hasPoints, S.pending === "move"),
      b("⟲ 15°", () => push({ op: "rotate", entity: e.uuid, orientation: [0, 0, (it.rot || 0) - 15] }), hasPoints),
      b("⟳ 15°", () => push({ op: "rotate", entity: e.uuid, orientation: [0, 0, (it.rot || 0) + 15] }), hasPoints),
      b("Duplicate…", () => arm("duplicate"), isLeaf, S.pending === "duplicate")),
    el("div", { className: "row" }, b("Add proposed lemon tree…", () => arm("add"), true, S.pending === "add")),
    el("p", { className: "note", textContent: S.pending ? "Click a place on the terrain." : it?.removed ? "Removed in this proposal. Its points are hidden and the ground beneath is drawn hatched because it was not observed." : "Edits are stored as a proposal; captured and reconstructed data are never altered." }),
  );
}
function arm(kind) { S.pending = S.pending === kind ? null : kind; renderEdit(); }
$("#undo").onclick = () => { if (S.ops.length) { S.redo.push(S.ops.pop()); apply(); } };
$("#redo").onclick = () => { if (S.redo.length) { S.ops.push(S.redo.pop()); apply(); } };
$("#state").onchange = () => apply();
$("#save").onclick = async () => {
  const name = $("#proposal-name").value.trim();
  if (!name) return toast("Give the proposal a name");
  try { const r = await api(`/api/proposals/${encodeURIComponent(name)}`, "PUT", { ops: S.ops }); listProposals(r.proposals, name); toast(`Saved “${name}”`); } catch (err) { toast(err.message); }
};
$("#load").onclick = async () => {
  const name = $("#proposal-list").value;
  if (!name) return;
  const p = await api(`/api/proposals/${encodeURIComponent(name)}`);
  S.ops = p.ops; S.redo = []; $("#proposal-name").value = name; $("#state").value = "proposal"; apply(); toast(`Opened “${name}”`);
};
$("#discard").onclick = () => { S.ops = []; S.redo = []; apply(); };
function listProposals(names, pick) { $("#proposal-list").replaceChildren(...(names.length ? names : [""]).map((n) => el("option", { value: n, textContent: n || "No saved proposals", selected: n === pick }))); }

// ---- Picking, measuring -----------------------------------------------------------------------
function terrainHit(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  raycaster.setFromCamera(new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1), camera);
  const hit = raycaster.intersectObject(terrainMesh)[0];
  return hit ? { e: hit.point.x, n: -hit.point.z, z: hit.point.y + T.z0, point: hit.point } : null;
}
function entityAt(h) {
  if (ownerPixels) {
    const c = Math.floor(((h.e - T.west) / (T.cols * T.cell)) * ownerPixels.width), r = Math.floor(((T.north - h.n) / (T.rows * T.cell)) * ownerPixels.height);
    if (c >= 0 && r >= 0 && c < ownerPixels.width && r < ownerPixels.height) {
      const o = (r * ownerPixels.width + c) * 4, id = ownerPixels.data[o] + ownerPixels.data[o + 1] * 256;
      if (id && S.byIndex.has(id)) return S.byIndex.get(id);
    }
  }
  let best = null, bd = 1.2;
  for (const e of S.entities.values()) {
    if (!leaf(e) || !e.attrs?.index || !shown(e)) continue;
    const p = S.resolved.get(e.uuid).position, d = Math.hypot(p[0] - h.e, p[1] - h.n);
    if (d < Math.max(bd, 0) && d < Math.max(1.2, (e.attrs.canopy_diameter_m || 0) / 2 + 0.5) && d < bd + 5) { if (d < bd || !best) { best = e.uuid; bd = d; } }
  }
  return best;
}
let down = null;
renderer.domElement.addEventListener("pointerdown", (ev) => (down = [ev.clientX, ev.clientY]));
renderer.domElement.addEventListener("pointerup", (ev) => {
  if (!down || Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) > 5) return;
  if (!S.pending && S.tool === "select" && S.hooks?.pick) { const u = S.hooks.pick(ev); if (u) return select(u); }
  const h = terrainHit(ev);
  if (!h) return;
  if (S.pending) {
    const kind = S.pending, e = S.entities.get(S.selected); S.pending = null;
    if (kind === "move") push({ op: "move", entity: e.uuid, position: [h.e, h.n, h.z] });
    else if (kind === "duplicate") push({ op: "duplicate", entity: e.uuid, id: `copy-${crypto.randomUUID()}`, position: [h.e, h.n, h.z] });
    else push({ op: "add", id: `new-${crypto.randomUUID()}`, category: "lemon_tree", position: [h.e, h.n, h.z] });
    return;
  }
  if (S.tool === "select") return select(entityAt(h));
  S.measure.push(h);
  if (S.tool !== "area" && S.measure.length > 2) S.measure = [h];
  drawMeasure();
});
renderer.domElement.addEventListener("dblclick", () => { if (S.tool === "area") drawMeasure(true); });
S.measureBetween = (a, b) => { S.measure = [a, b].map(([e, n]) => ({ e, n, z: heightAt(e, n), point: world(e, n, heightAt(e, n)) })); drawMeasure(); };

function drawMeasure(closed = false) {
  groups.measure.clear();
  const pts = S.measure, box = $("#measure"), limits = S.scene.project.limits || {};
  if (!pts.length || S.tool === "select") { box.style.display = "none"; return; }
  const line = pts.map((p) => p.point.clone().add(new THREE.Vector3(0, 0.08, 0)));
  if (S.tool === "area" && pts.length > 2) line.push(line[0]);
  const g = new THREE.Line(new THREE.BufferGeometry().setFromPoints(line), new THREE.LineBasicMaterial({ color: 0xf2c84b, depthTest: false }));
  g.renderOrder = 7; groups.measure.add(g);
  for (const p of line) { const m = new THREE.Mesh(new THREE.SphereGeometry(0.12, 12, 8), new THREE.MeshBasicMaterial({ color: 0xf2c84b, depthTest: false })); m.position.copy(p); m.renderOrder = 7; groups.measure.add(m); }
  box.style.display = "block";
  const chart = $("#chart"); chart.style.display = "none";
  const body = $("#measure-body"); body.replaceChildren();
  const info = (k, v) => body.append(el("div", {}, `${k}: `, el("b", { textContent: v })));
  const uncertain = pts.some((p) => provAt(p.e, p.n) !== 1);
  if (S.tool === "distance" || S.tool === "profile") {
    $("#measure-title").textContent = S.tool === "distance" ? "Distance" : "Elevation profile";
    if (pts.length < 2) { info("Next", "click the second point"); }
    else {
      const [a, b] = pts, hd = Math.hypot(b.e - a.e, b.n - a.n), dz = b.z - a.z;
      info("Horizontal", `${hd.toFixed(2)} m`); info("Along the slope", `${Math.hypot(hd, dz).toFixed(2)} m`); info("Height difference", `${dz >= 0 ? "+" : ""}${dz.toFixed(2)} m`); info("Mean gradient", `${hd ? ((dz / hd) * 100).toFixed(1) : "0"} %`);
      if (S.tool === "profile") {
        chart.style.display = "block";
        const n = 240, zs = [], ps = [];
        for (let i = 0; i <= n; i++) { const e = a.e + ((b.e - a.e) * i) / n, nn = a.n + ((b.n - a.n) * i) / n; zs.push(heightAt(e, nn)); ps.push(provAt(e, nn)); }
        const ok = zs.filter((z) => !Number.isNaN(z)), lo = Math.min(...ok), hi = Math.max(...ok), ctx = chart.getContext("2d"), W = chart.width, H = chart.height;
        ctx.clearRect(0, 0, W, H); ctx.font = "20px system-ui"; ctx.fillStyle = "#98a0ad";
        ctx.fillText(`${hi.toFixed(2)} m`, 6, 22); ctx.fillText(`${lo.toFixed(2)} m`, 6, H - 8); ctx.fillText(`${hd.toFixed(1)} m`, W - 90, H - 8);
        for (let i = 1; i <= n; i++) {
          if (Number.isNaN(zs[i]) || Number.isNaN(zs[i - 1])) continue;
          ctx.strokeStyle = ps[i] === 1 ? "#6fcf97" : ps[i] === 2 ? "#6aa9ff" : "#f2994a"; ctx.lineWidth = 3; ctx.beginPath();
          const y = (z) => H - 30 - ((z - lo) / Math.max(0.05, hi - lo)) * (H - 60);
          ctx.moveTo(((i - 1) / n) * W, y(zs[i - 1])); ctx.lineTo((i / n) * W, y(zs[i])); ctx.stroke();
        }
        info("Line colour", "green observed · blue interpolated · orange inferred");
      }
    }
  } else {
    $("#measure-title").textContent = "Area";
    if (pts.length < 3) info("Next", "click at least three points");
    else { let s = 0, per = 0; pts.forEach((p, i) => { const q = pts[(i + 1) % pts.length]; s += p.e * q.n - q.e * p.n; per += Math.hypot(q.e - p.e, q.n - p.n); }); info("Planimetric area", `${Math.abs(s / 2).toFixed(1)} m² (${(Math.abs(s / 2) / 10000).toFixed(4)} ha)`); info("Perimeter", `${per.toFixed(1)} m`); }
  }
  $("#measure-note").textContent = `${limits.measurement || "Relative measurement from a non-RTK drone reconstruction; not survey-grade."}${uncertain ? " At least one point lies on ground that was not directly observed." : ""}`;
}

// ---- Navigation -------------------------------------------------------------------------------
const keys = new Set();
let look = { yaw: 0, pitch: -0.3 }, home = null;
addEventListener("keydown", (e) => { if (!/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) keys.add(e.code); });
addEventListener("keyup", (e) => keys.delete(e.code));
function setNav(mode) {
  S.nav = mode;
  document.querySelectorAll("#nav [data-nav]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.nav === mode));
  controls.enabled = mode === "orbit" || mode === "top";
  controls.enableRotate = mode === "orbit";
  if (mode === "top") { const t = controls.target.clone(); camera.position.set(t.x, Math.max(60, camera.position.distanceTo(t)), t.z + 0.01); camera.lookAt(t); }
  if (mode === "walk" || mode === "fly") {
    const d = new THREE.Vector3(); camera.getWorldDirection(d); look.yaw = Math.atan2(-d.x, -d.z); look.pitch = mode === "walk" ? -0.08 : Math.asin(THREE.MathUtils.clamp(d.y, -1, 1));
    if (mode === "walk") { const t = controls.target, h = heightAt(t.x, -t.z); camera.position.set(t.x, (Number.isNaN(h) ? T.z0 : h) - T.z0 + 1.7, t.z); }
  }
}
S.setNav = setNav;
renderer.domElement.addEventListener("pointermove", (ev) => { if ((S.nav === "walk" || S.nav === "fly") && ev.buttons & 1) { look.yaw -= ev.movementX * 0.004; look.pitch = THREE.MathUtils.clamp(look.pitch - ev.movementY * 0.004, -1.5, 1.5); } });
function stepNav(dt) {
  const f = (keys.has("KeyW") || keys.has("ArrowUp") ? 1 : 0) - (keys.has("KeyS") || keys.has("ArrowDown") ? 1 : 0), s = (keys.has("KeyD") || keys.has("ArrowRight") ? 1 : 0) - (keys.has("KeyA") || keys.has("ArrowLeft") ? 1 : 0), u = (keys.has("KeyE") ? 1 : 0) - (keys.has("KeyQ") ? 1 : 0);
  const fast = keys.has("ShiftLeft") ? 4 : 1;
  if (S.nav === "walk" || S.nav === "fly") {
    camera.rotation.set(look.pitch, look.yaw, 0, "YXZ");
    const speed = (S.nav === "walk" ? 2.2 : 12) * fast * dt, dir = new THREE.Vector3(-Math.sin(look.yaw), 0, -Math.cos(look.yaw)), right = new THREE.Vector3(Math.cos(look.yaw), 0, -Math.sin(look.yaw));
    if (S.nav === "fly") dir.set(-Math.sin(look.yaw) * Math.cos(look.pitch), Math.sin(look.pitch), -Math.cos(look.yaw) * Math.cos(look.pitch));
    camera.position.addScaledVector(dir, f * speed).addScaledVector(right, s * speed); camera.position.y += u * speed;
    if (S.nav === "walk") { const h = heightAt(camera.position.x, -camera.position.z); if (!Number.isNaN(h)) camera.position.y = h - T.z0 + 1.7; }
    controls.target.copy(camera.position).addScaledVector(dir, 10);
  } else if (f || s) {
    const d = new THREE.Vector3(); camera.getWorldDirection(d); d.y = 0; d.normalize();
    const r = new THREE.Vector3(-d.z, 0, d.x), mv = d.multiplyScalar(f).add(r.multiplyScalar(s)).multiplyScalar(camera.position.distanceTo(controls.target) * 0.8 * dt * fast);
    camera.position.add(mv); controls.target.add(mv);
  }
}
function focusOn(uuid) {
  const e = S.entities.get(uuid);
  if (!e || !e.position) return;
  const p = S.resolved.get(uuid)?.position || e.position, w = world(p[0], p[1], p[2]), size = Math.max(4, (e.attrs?.canopy_diameter_m || e.attrs?.length_m || 2) * 3);
  if (S.nav !== "orbit" && S.nav !== "top") setNav("orbit");
  const dir = camera.position.clone().sub(controls.target).normalize();
  if (!leaf(e)) { controls.target.copy(home.target); camera.position.copy(home.position); return; }
  controls.target.copy(w); camera.position.copy(w).addScaledVector(S.nav === "top" ? new THREE.Vector3(0, 1, 0.001) : dir, size);
}
$("#focus").onclick = () => S.selected && focusOn(S.selected);
$("#reset").onclick = () => { setNav("orbit"); camera.position.copy(home.position); controls.target.copy(home.target); };
document.querySelectorAll("#nav [data-nav]").forEach((b) => (b.onclick = () => setNav(b.dataset.nav)));
document.querySelectorAll("#tools [data-tool]").forEach((b) => (b.onclick = () => { S.tool = b.dataset.tool; S.measure = []; drawMeasure(); document.querySelectorAll("#tools [data-tool]").forEach((x) => x.setAttribute("aria-pressed", x === b)); }));
$("#toggle-left").onclick = () => { const a = $("#app"); a.classList.toggle(innerWidth <= 900 ? "show-left" : "no-left"); a.classList.remove("show-right"); resize(); };
$("#toggle-right").onclick = () => { const a = $("#app"); a.classList.toggle(innerWidth <= 900 ? "show-right" : "no-right"); a.classList.remove("show-left"); resize(); };
$("#search").oninput = renderTree; $("#filter").onchange = renderTree;

// ---- Layers -----------------------------------------------------------------------------------
const LAYER_LIST = [
  ["ortho", "Orthophoto texture", true, (on) => (terrainMat.uniforms.showOrtho.value = on ? 1 : 0)],
  ["objects", "Object points (per entity)", true, (on) => (objectPoints.visible = on)],
  ["surface", "Dense surface points", false, (on) => surfacePoints && (surfacePoints.visible = on)],
  ["markers", "Entity markers", true, (on) => (markers.visible = on)],
  ["contours", "Contour lines", false, (on) => (terrainMat.uniforms.contours.value = on ? 1 : 0)],
  ["rows", "Provisional planting rows", false, (on) => (groups.rows.visible = on)],
  ["missing", "Possible missing positions", false, (on) => (groups.missing.visible = on)],
  ["cameras", "Camera positions", false, (on) => (groups.cameras.visible = on)],
];
function buildLayers() {
  $("#layers").replaceChildren(...LAYER_LIST.map(([key, text, on, fn]) => {
    const box = el("input", { type: "checkbox", checked: on });
    S.layers[key] = (v) => { box.checked = v; fn(v); };
    box.onchange = () => fn(box.checked); fn(on);
    return el("label", { className: "chk" }, box, text);
  }));
  $("#terrain-mode").onchange = (e) => (terrainMat.uniforms.mode.value = Number(e.target.value));
  $("#psize").oninput = (e) => { pointsMat.uniforms.size.value = Number(e.target.value); if (surfaceMat) surfaceMat.uniforms.size.value = Number(e.target.value); };
  $("#clip").oninput = (e) => { camera.far = Number(e.target.value); camera.updateProjectionMatrix(); };
}

function renderQuality() {
  const q = S.scene.project.quality || {}, lim = S.scene.project.limits || {}, dl = el("dl", { className: "kv" });
  for (const [k, v] of Object.entries(q)) dl.append(el("dt", { textContent: k }), el("dd", {}, v === null ? NA() : String(v)));
  $("#quality-body").replaceChildren(dl, ...Object.values(lim).map((t) => el("p", { className: "note", textContent: t })));
}

function resize() {
  const v = $("#view"), w = v.clientWidth, h = v.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / Math.max(1, h); camera.updateProjectionMatrix();
  if (pointsMat) pointsMat.uniforms.scale.value = h;
  if (surfaceMat) surfaceMat.uniforms.scale.value = h;
}
addEventListener("resize", resize);

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  stepNav(dt);
  if (controls.enabled) controls.update();
  S.hooks?.frame?.(dt);
  renderer.render(scene, camera);
  const lab = $("#label"), e = S.entities.get(S.selected);
  if (e && leaf(e) && S.resolved?.get(e.uuid)?.visible) {
    const p = S.resolved.get(e.uuid).position, w = world(p[0], p[1], p[2] + (e.attrs?.height_m || 0) + 0.4).project(camera);
    if (w.z < 1) { lab.style.display = "block"; lab.style.left = `${((w.x + 1) / 2) * renderer.domElement.clientWidth}px`; lab.style.top = `${((1 - w.y) / 2) * renderer.domElement.clientHeight}px`; lab.textContent = e.code; } else lab.style.display = "none";
  } else lab.style.display = "none";
  const t = controls.target, h = heightAt(t.x, -t.z);
  $("#hud").innerHTML = `<b>${S.nav}</b> · view centre E ${t.x.toFixed(1)} N ${(-t.z).toFixed(1)} · terrain ${Number.isNaN(h) ? "unavailable" : `${h.toFixed(2)} m (${PROV[provAt(t.x, -t.z)]})`} · eye ${(camera.position.y + T.z0).toFixed(1)} m`;
  requestAnimationFrame(frame);
}

async function start() {
  const [sc, terrain, pts, overlays] = await Promise.all([api("/api/scene"), api("/assets/terrain.json"), api("/assets/points.json"), api("/assets/overlays.json").catch(() => ({}))]);
  S.scene = sc; T = S.terrain = terrain;
  $("#project-title").textContent = `${sc.project.name || "Project"} · ${sc.entities.filter(leaf).length} entities · ${sc.photos.length} photographs`;
  document.title = `${sc.project.name || "Project"} · Flint Spatial Studio`;
  for (const e of sc.entities) { S.entities.set(e.uuid, e); if (e.attrs?.index) S.byIndex.set(e.attrs.index, e.uuid); if (!S.children.has(e.parent || "")) S.children.set(e.parent || "", []); S.children.get(e.parent || "").push(e.uuid); }
  for (const kids of S.children.values()) kids.sort((a, b) => S.entities.get(a).code.localeCompare(S.entities.get(b).code, "en", { numeric: true }));
  sc.entities.filter((e) => !e.parent).forEach((e) => { S.open.add(e.uuid); (S.children.get(e.uuid) || []).forEach((k) => S.entities.get(k).category === "group" && descendants(k).length < 12 && S.open.add(k)); });
  const [dtmBuf, provBuf, ortho, ground, owner, pointBuf] = await Promise.all([
    fetch("/assets/dtm.f32").then((r) => r.arrayBuffer()), fetch("/assets/provenance.u8").then((r) => r.arrayBuffer()),
    loadImage(`/assets/${T.ortho}`), loadImage(`/assets/${T.ground}`), loadImage(`/assets/${T.owner}`), fetch(`/assets/${pts.file}`).then((r) => r.arrayBuffer()),
  ]);
  dtm = new Float32Array(dtmBuf); prov = new Uint8Array(provBuf);
  const cv = Object.assign(document.createElement("canvas"), { width: owner.width, height: owner.height }), cx = cv.getContext("2d", { willReadFrequently: true });
  cx.drawImage(owner, 0, 0); ownerPixels = cx.getImageData(0, 0, owner.width, owner.height);
  buildTerrain(ortho, ground, owner);
  for (const e of S.entities.values()) if (e.attrs?.index && e.position) { const w = world(e.position[0], e.position[1], e.position[2]); pivotData.set([w.x, w.y, w.z, 0], e.attrs.index * 4); }
  pivotTex.needsUpdate = true;
  pointsMat = pointMaterial(false);
  objectPoints = pointCloud(pointBuf, pts.count, pointsMat); scene.add(objectPoints);
  buildMarkers();
  if (pts.surface) fetch(`/assets/${pts.surface.file}`).then((r) => r.arrayBuffer()).then((b) => { surfaceMat = pointMaterial(false); surfaceMat.uniforms.dim.value = 0; surfacePoints = pointCloud(b, pts.surface.count, surfaceMat); surfacePoints.visible = false; scene.add(surfacePoints); resize(); });
  for (const r of overlays.rows || []) { const a = world(r.a[0], r.a[1], (heightAt(r.a[0], r.a[1]) || T.z0) + 0.1), b = world(r.b[0], r.b[1], (heightAt(r.b[0], r.b[1]) || T.z0) + 0.1); const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), new THREE.LineBasicMaterial({ color: 0x8fd18f, depthTest: false })); l.renderOrder = 4; groups.rows.add(l); }
  for (const m of overlays.missing || []) { const h = heightAt(m.e, m.n); if (Number.isNaN(h)) continue; const ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.42, 20), new THREE.MeshBasicMaterial({ color: 0xeb5757, side: THREE.DoubleSide, depthTest: false })); ring.rotation.x = -Math.PI / 2; ring.position.copy(world(m.e, m.n, h + 0.06)); ring.renderOrder = 4; groups.missing.add(ring); }
  for (const p of sc.photos) { if (!p.pose) continue; const c = new THREE.Mesh(new THREE.ConeGeometry(0.6, 1.4, 4), new THREE.MeshBasicMaterial({ color: p.pose.component === "main" ? 0x6aa9ff : 0xf2994a, wireframe: true })); c.position.copy(world(...p.pose.centre)); const d = p.pose.direction; c.lookAt(c.position.clone().add(new THREE.Vector3(d[0], d[2], -d[1]))); c.rotateX(-Math.PI / 2); groups.cameras.add(c); }
  $("#filter").append(...sc.maturity.map((m) => el("option", { value: m, textContent: m.replaceAll("_", " ") })), el("option", { value: "needs_capture", textContent: "requires additional capture" }));
  buildLayers(); listProposals(sc.proposals); renderQuality();
  const cxm = T.west + (T.cols * T.cell) / 2, cnm = T.north - (T.rows * T.cell) / 2, span = Math.max(T.cols, T.rows) * T.cell;
  const centre = sc.project.frame?.focus || [cxm, cnm];
  controls.target.copy(world(centre[0], centre[1], heightAt(centre[0], centre[1]) || T.z0));
  camera.position.copy(controls.target).add(new THREE.Vector3(-span * 0.25, span * 0.35, span * 0.4));
  home = { position: camera.position.clone(), target: controls.target.clone() };
  resize(); apply();
  S.internals = () => ({ terrainMat, terrainMesh, objectPoints, surfacePoints, markers, groups, pointsMat, surfaceMat, renderer, scene, camera, controls, select, focusOn, raycaster, T, THREE, el, toast, descendants, leaf, world, heightAt, apply, stateData, stateTex });
  await import("/static/phase2.js").then((m) => m.init(S)).catch((err) => console.error("Phase II layer failed to load", err));
  $("#loading").style.display = "none";
  S.ready = true; S.three = scene; S.camera = camera; S.controls = controls; S.heightAt = heightAt; S.world = world; S.apply = apply; S.renderer = renderer;
  requestAnimationFrame(frame);
}
start().catch((err) => { $("#loading").textContent = `Could not load the scene: ${err.message}`; console.error(err); });
