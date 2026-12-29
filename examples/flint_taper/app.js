// Flint Taper — Live `.taper` Parametric Solid IDE + Pure-Mojo WASM32 + WebGPU Studio
import { TaperRenderer } from "./taper_webgpu.js";

const $ = (id) => document.getElementById(id);

const PRESETS = [
`// Two octaves and a final C. Drag knob or slider live!
design Instrument
param slider = 4mm
param knob = 18mm
part chassis = box(340mm,170mm,26mm) |> round(4mm) |> color(#24272B)
part panel = box(340mm,76mm,6mm) |> round(1.8mm)
  |> at(0mm,46mm,26mm) |> color(#EBE6D6)
component Cheek(w) {
  end = box(w,170mm,38mm) |> round(3mm) |> color(#FF5316)
}
instances sides = Cheek(12mm) at {left:(-176mm,0mm,0mm),right:(176mm,0mm,0mm)}

component Key(w) {
  ivory = box(w,86mm,7mm) |> round(1mm) |> color(#FFF8E4)
}
instances keys = Key(21mm) at [(-154mm+22mm*i,-39mm,26mm) for i in range(15)]
component Sharp(w) {
  ebony = box(w,55mm,9mm) |> round(1.4mm) |> color(#24262A)
}
instances black = Sharp(13mm) at {
  cs:(-143mm,-23mm,33mm), ds:(-121mm,-23mm,33mm), fs:(-77mm,-23mm,33mm),
  gs:(-55mm,-23mm,33mm), as:(-33mm,-23mm,33mm),
  upperCs:(11mm,-23mm,33mm), upperDs:(33mm,-23mm,33mm),
  upperFs:(77mm,-23mm,33mm), upperGs:(99mm,-23mm,33mm), upperAs:(121mm,-23mm,33mm)
}

component Dial(d,ink) {
  bezel = cylinder(d+4mm,1.5mm) |> round(0.4mm) |> color(#B3AE9F) |> metal(0.75)
  grip = cylinder(d,14mm) |> round(1mm) |> at(0mm,0mm,1.5mm) |> color(ink)
  pointer = box(1.8mm,6.5mm,0.8mm) |> at(0mm,4mm,15.5mm) |> color(#FAF5E6)
}
instances dials = Dial(knob,#232429) grouped at {
  gain:(-146mm,56mm,32mm), tone:(-111mm,56mm,32mm),
  bass:(-76mm,56mm,32mm), mix:(-41mm,56mm,32mm),
  level:(77mm,56mm,32mm)
}
override dials.gain.grip { color #FF5417 }
component Pad(ink) {
  button = box(14mm,10mm,4mm) |> round(1.5mm) |> color(ink)
}
instances pads = Pad(#424449) at [(-149mm+21mm*i,25mm,32mm) for i in range(6)]
instances rec = Pad(#FF5417) at (-23mm,25mm,32mm)

part screen = box(72mm,42mm,2mm) |> round(0.8mm)
  |> at(12mm,54mm,32mm) |> color(#181C21)
component Trace(h) {
  bar = box(2.2mm,h,0.8mm) |> color(#FF6728)
}
instances peaks = Trace(18mm) at [(-14mm+13mm*i,54mm,34mm) for i in range(5)]
instances rise = Trace(9mm) at [(-10mm+13mm*i,54mm,34mm) for i in range(5)]
component Vent(w) {
  slot = box(w,42mm,1mm) |> round(0.25mm) |> color(#2F3134)
}
instances grille = Vent(2mm) at [(106mm+5mm*i,48mm,32mm) for i in range(11)]
part fader = box(33mm,3mm,1mm) |> at(77mm,25mm,32mm) |> color(#222328)
part thumb = box(7mm,11mm,4mm) |> round(1mm) |> at(77mm+slider,25mm,33mm) |> color(#FF5417)`,

`// Vintage Bakelite Analog VU Meter
design AnalogMeter
param width = 136mm
param needle = 14mm
part case = box(width,98mm,56mm) |> round(5mm) |> color(#1F232A)
part bezel = box(width-12mm,84mm,4mm) |> round(3mm) |> at(0mm,3mm,56mm) |> color(#3A404A)
part faceplate = box(width-20mm,74mm,3mm) |> round(1.5mm) |> at(0mm,3mm,58mm) |> color(#F4EDD9)
part scale = box(76mm,4mm,0.8mm) |> at(0mm,24mm,61mm) |> color(#2A2E35)
part redzone = box(22mm,4mm,1mm) |> at(27mm,24mm,61.2mm) |> color(#E6392E)
part pivot = cylinder(15mm,4mm) |> round(0.8mm) |> at(0mm,-18mm,61mm) |> color(#262A30)
part pointer = box(2.2mm,44mm,1.2mm) |> at(needle,4mm,62mm) |> color(#E6392E)
component Post(ink) {
  collar = cylinder(16mm,3mm) |> color(#C5A059) |> metal(0.85)
  nut = cylinder(12mm,14mm) |> round(1.2mm) |> at(0mm,0mm,3mm) |> color(ink)
}
instances posts = Post(#C23328) at {pos:(-34mm,-34mm,60mm), neg:(34mm,-34mm,60mm)}
override posts.neg.nut { color #22262C }`,

`// Braun / Leica Minimalist Rangefinder Camera
design Rangefinder
param lens_d = 54mm
param lens_len = 36mm
part body = box(138mm,36mm,76mm) |> round(6mm) |> color(#202329)
part top_plate = box(138mm,36mm,18mm) |> round(3mm) |> at(0mm,0mm,76mm) |> color(#D2D5DB) |> metal(0.82)
part grip = box(28mm,40mm,72mm) |> round(5mm) |> at(-54mm,3mm,2mm) |> color(#17191E)
part barrel_base = cylinder(lens_d+8mm,10mm) |> round(1.5mm) |> rot(90deg,0deg,0deg) |> at(4mm,24mm,40mm) |> color(#C6CBD2) |> metal(0.85)
part barrel_ring = cylinder(lens_d,lens_len) |> round(1.5mm) |> rot(90deg,0deg,0deg) |> at(4mm,24mm+lens_len,40mm) |> color(#23272F)
part glass = cylinder(lens_d-12mm,4mm) |> rot(90deg,0deg,0deg) |> at(4mm,27mm+lens_len,40mm) |> color(#1D4E89) |> metal(0.9) |> rough(0.1)
part shutter = cylinder(11mm,6mm) |> round(1mm) |> at(-42mm,2mm,94mm) |> color(#FF5316)
part speed_dial = cylinder(20mm,7mm) |> round(1mm) |> at(-16mm,0mm,94mm) |> color(#2B3038)
part viewfinder = box(22mm,4mm,14mm) |> round(1mm) |> at(38mm,18mm,84mm) |> color(#1B2938)`,

`// Precision Slotted Machined L-Bracket & Titanium Hex Bolts
design PrecisionBracket
param span = 120mm
param bolt_d = 12mm
part base = box(span,72mm,14mm) |> round(2.5mm) |> color(#6B7A8C) |> metal(0.82) |> rough(0.32)
part wall = box(span,14mm,78mm) |> round(2.5mm) |> at(0mm,29mm,14mm) |> color(#6B7A8C) |> metal(0.82) |> rough(0.32)
component Gusset(w) {
  rib = box(w,42mm,52mm) |> round(1.5mm) |> color(#566475) |> metal(0.80)
}
instances ribs = Gusset(10mm) at {left:(-48mm,2mm,14mm), right:(48mm,2mm,14mm)}
component Bolt(d) {
  washer = cylinder(d+7mm,2.2mm) |> color(#C5A059) |> metal(0.90)
  head = cylinder(d,8mm) |> round(1mm) |> at(0mm,0mm,2.2mm) |> color(#DCE2EA) |> metal(0.92) |> rough(0.22)
}
instances bolts = Bolt(bolt_d) at [(-36mm+24mm*i,-14mm,14mm) for i in range(4)]`
];

const state = {
  wasm: null,
  mem: null,
  stPtr: 0,
  renderer: null,
  showEdges: true,
  designName: "Instrument",
  parts: [],
  cam: { yaw: 0.42, pitch: 0.62, dist: 0.54, target: [0, 0.02, 0] },
  dragging: false,
  panning: false,
  lastX: 0,
  lastY: 0,
};

// Lightweight exact `.taper` parser matching Pure-Mojo `taper_dsl.mojo`
function parseHex(s) {
  const m = /^#([0-9a-fA-F]{6})$/.exec(s.trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function splitTop(str, sep = ",") {
  const out = []; let cur = "", dp = 0, db = 0, dc = 0;
  for (let i = 0; i < str.length; i++) {
    const c = str[i];
    if (c === "(") dp++; else if (c === ")") dp--;
    else if (c === "[") db++; else if (c === "]") db--;
    else if (c === "{") dc++; else if (c === "}") dc--;
    else if (c === sep && dp === 0 && db === 0 && dc === 0) { if (cur.trim()) out.push(cur.trim()); cur = ""; continue; }
    cur += c;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

function splitPipes(str) {
  const out = []; let cur = "", dp = 0, db = 0, dc = 0;
  for (let i = 0; i < str.length; i++) {
    const c = str[i];
    if (c === "(") dp++; else if (c === ")") dp--;
    else if (c === "[") db++; else if (c === "]") db--;
    else if (c === "{") dc++; else if (c === "}") dc--;
    else if (c === "|" && str[i + 1] === ">" && dp === 0 && db === 0 && dc === 0) {
      if (cur.trim()) out.push(cur.trim()); cur = ""; i++; continue;
    }
    cur += c;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

function evalNum(expr, env) {
  // Replace physical units & named params safely, then evaluate arithmetic
  let s = expr.trim();
  s = s.replace(/(-?\d+(?:\.\d+)?)\s*(mm|cm|in|m|deg)\b/g, (_, num, u) => {
    const v = parseFloat(num);
    if (u === "cm") return String(v * 10);
    if (u === "m") return String(v * 1000);
    if (u === "in") return String(v * 25.4);
    return String(v);
  });
  s = s.replace(/\b([A-Za-z_][A-Za-z0-9_]*)\b/g, (id) => (id in env ? `(${env[id]})` : "0"));
  if (!/^[0-9eE.+\-*/()\s]+$/.test(s)) return 0;
  try { return Number(Function(`"use strict"; return (${s});`)()) || 0; } catch { return 0; }
}

function evalTuple(str, env) {
  const inner = str.trim().replace(/^\(/, "").replace(/\)$/, "");
  const p = splitTop(inner, ",");
  return [evalNum(p[0] || "0", env), evalNum(p[1] || "0", env), evalNum(p[2] || "0", env)];
}

function evalPipePart(name, expr, numEnv, colEnv) {
  const sp = { name, kind: 0, p0: 10, p1: 10, p2: 10, round: 0, pos: [0, 0, 0], rot: [0, 0, 0], col: [0.76, 0.78, 0.82], met: 0.14, rough: 0.44 };
  for (const stage of splitPipes(expr)) {
    const m = /^([a-zA-Z_]\w*)\s*\((.*)\)$/.exec(stage.trim());
    if (!m) continue;
    const fn = m[1], args = splitTop(m[2], ",");
    if (fn === "box" && args.length >= 3) { sp.kind = 0; sp.p0 = evalNum(args[0], numEnv); sp.p1 = evalNum(args[1], numEnv); sp.p2 = evalNum(args[2], numEnv); }
    else if (fn === "cylinder" && args.length >= 2) { sp.kind = 1; sp.p0 = evalNum(args[0], numEnv); sp.p1 = evalNum(args[1], numEnv); sp.p2 = sp.p1; }
    else if (fn === "sphere" && args.length >= 1) { sp.kind = 2; sp.p0 = evalNum(args[0], numEnv); sp.p1 = sp.p0; sp.p2 = sp.p0; }
    else if (fn === "cone" && args.length >= 3) { sp.kind = 3; sp.p0 = evalNum(args[0], numEnv); sp.p1 = evalNum(args[1], numEnv); sp.p2 = evalNum(args[2], numEnv); }
    else if ((fn === "round" || fn === "chamfer") && args.length >= 1) sp.round = evalNum(args[0], numEnv);
    else if (fn === "at" && args.length >= 3) { sp.pos[0] += evalNum(args[0], numEnv); sp.pos[1] += evalNum(args[1], numEnv); sp.pos[2] += evalNum(args[2], numEnv); }
    else if (fn === "rot" && args.length >= 3) { sp.rot[0] += evalNum(args[0], numEnv); sp.rot[1] += evalNum(args[1], numEnv); sp.rot[2] += evalNum(args[2], numEnv); }
    else if (fn === "color" && args.length >= 1) { const h = parseHex(args[0]) || colEnv[args[0].trim()]; if (h) sp.col = [...h]; }
    else if (fn === "metal" && args.length >= 1) sp.met = Math.max(0, Math.min(1, evalNum(args[0], numEnv)));
    else if (fn === "rough" && args.length >= 1) sp.rough = Math.max(0.05, Math.min(1, evalNum(args[0], numEnv)));
  }
  return sp;
}

function parseTaperSource(src) {
  const rawLines = src.split(/\r?\n/).map((l) => l.replace(/\/\/.*$/, "").trim()).filter(Boolean);
  const stmts = [];
  let acc = "", depth = 0;
  for (const l of rawLines) {
    if (acc && (depth > 0 || l.startsWith("|>"))) acc += " " + l;
    else { if (acc) stmts.push(acc); acc = l; }
    for (const ch of l) { if ("([{".includes(ch)) depth++; else if (")]}".includes(ch)) depth--; }
  }
  if (acc) stmts.push(acc);

  let designName = "Untitled";
  const params = [];
  const numEnv = {}, colEnv = {}, comps = {}, parts = [];

  for (const st of stmts) {
    if (st.startsWith("design ")) { designName = st.slice(7).trim(); }
    else if (st.startsWith("param ")) {
      const eq = st.indexOf("=");
      if (eq > 0) {
        const name = st.slice(6, eq).trim(), valStr = st.slice(eq + 1).trim();
        const hx = parseHex(valStr);
        if (hx) colEnv[name] = hx;
        else { const v = evalNum(valStr, numEnv); numEnv[name] = v; params.push({ name, value: v, raw: valStr }); }
      }
    } else if (st.startsWith("part ")) {
      const eq = st.indexOf("=");
      if (eq > 0) parts.push(evalPipePart(st.slice(5, eq).trim(), st.slice(eq + 1).trim(), numEnv, colEnv));
    } else if (st.startsWith("component ")) {
      const m = /^component\s+(\w+)\s*\(([^)]*)\)\s*\{([\s\S]*)\}$/.exec(st);
      if (m) {
        const body = [];
        const re = /(\w+)\s*=\s*([^=]+?)(?=\s+\w+\s*=|$)/g;
        let bm;
        while ((bm = re.exec(m[3].trim()))) body.push([bm[1].trim(), bm[2].trim()]);
        comps[m[1]] = { args: splitTop(m[2], ","), body };
      }
    } else if (st.startsWith("instances ")) {
      const m = /^instances\s+(\w+)\s*=\s*(\w+)\s*\(([^)]*)\)(?:\s+grouped)?\s+at\s+([\s\S]+)$/.exec(st);
      if (!m || !comps[m[2]]) continue;
      const [, instName, cname, argStr, locStr] = m;
      const cdef = comps[cname], callArgs = splitTop(argStr, ",");
      const lNum = { ...numEnv }, lCol = { ...colEnv };
      cdef.args.forEach((an, i) => {
        const av = (callArgs[i] || "").trim();
        const hx = parseHex(av) || colEnv[av];
        if (hx) lCol[an] = hx; else lNum[an] = evalNum(av, numEnv);
      });
      const places = [];
      const ls = locStr.trim();
      if (ls.startsWith("{") && ls.endsWith("}")) {
        for (const ent of splitTop(ls.slice(1, -1), ",")) {
          const ci = ent.indexOf(":");
          if (ci > 0) places.push([ent.slice(0, ci).trim(), evalTuple(ent.slice(ci + 1), numEnv)]);
        }
      } else if (ls.startsWith("[") && ls.endsWith("]")) {
        const cm = /^([\s\S]+?)\s+for\s+(\w+)\s+in\s+range\s*\(([^)]+)\)$/.exec(ls.slice(1, -1).trim());
        if (cm) {
          const n = Math.max(0, Math.min(64, Math.round(evalNum(cm[3], numEnv))));
          for (let i = 0; i < n; i++) places.push([String(i), evalTuple(cm[1], { ...numEnv, [cm[2]]: i })]);
        }
      } else {
        places.push(["0", evalTuple(ls, numEnv)]);
      }
      for (const [pname, off] of places) {
        for (const [subName, subExpr] of cdef.body) {
          const p = evalPipePart(`${instName}.${pname}.${subName}`, subExpr, lNum, lCol);
          p.pos[0] += off[0]; p.pos[1] += off[1]; p.pos[2] += off[2];
          parts.push(p);
        }
      }
    } else if (st.startsWith("override ")) {
      const m = /^override\s+([\w.]+)\s*\{([\s\S]*)\}$/.exec(st);
      if (m) {
        const cm = /color\s+(#[0-9a-fA-F]{6})/.exec(m[2]);
        const hx = cm ? parseHex(cm[1]) : null;
        if (hx) for (const p of parts) if (p.name === m[1]) p.col = [...hx];
      }
    }
  }
  return { designName, params, parts };
}

function buildParamSliders(params) {
  const host = $("param-sliders");
  host.innerHTML = "";
  for (const pm of params) {
    const row = document.createElement("div");
    row.className = "slider-row";
    const span = Math.max(12, Math.abs(pm.value) * 0.75);
    const lo = pm.value <= 8 ? -16 : Math.max(4, Math.floor(pm.value - span));
    const hi = Math.ceil(pm.value + span);
    row.innerHTML = `<label title="${pm.name}">${pm.name}</label><input type="range" min="${lo}" max="${hi}" step="1" value="${pm.value}" /><span class="val">${pm.value.toFixed(0)}mm</span>`;
    const inp = row.querySelector("input"), valEl = row.querySelector(".val");
    inp.oninput = () => {
      const nv = Number(inp.value);
      valEl.textContent = `${nv.toFixed(0)}mm`;
      const re = new RegExp(`(^\\s*param\\s+${pm.name}\\s*=\\s*)([^\\n]+)`, "m");
      $("code-editor").value = $("code-editor").value.replace(re, `$1${nv}mm`);
      evaluateEditor(false);
    };
    host.appendChild(row);
  }
}

function evaluateEditor(rebuildSliders = true) {
  const t0 = performance.now();
  const parsed = parseTaperSource($("code-editor").value);
  state.designName = parsed.designName;
  state.parts = parsed.parts;
  if (rebuildSliders) buildParamSliders(parsed.params);

  const ex = state.wasm.exports;
  const nOps = Math.min(256, parsed.parts.length);
  const opsView = new Float32Array(state.mem.buffer, ex.tp_ops_ptr(state.stPtr), 256 * 16);
  for (let i = 0; i < nOps; i++) {
    const p = parsed.parts[i], o = i * 16;
    opsView[o + 0] = p.kind; opsView[o + 1] = p.p0; opsView[o + 2] = p.p1; opsView[o + 3] = p.p2;
    opsView[o + 4] = p.round; opsView[o + 5] = p.pos[0]; opsView[o + 6] = p.pos[1]; opsView[o + 7] = p.pos[2];
    opsView[o + 8] = p.rot[0]; opsView[o + 9] = p.rot[1]; opsView[o + 10] = p.rot[2];
    opsView[o + 11] = p.col[0]; opsView[o + 12] = p.col[1]; opsView[o + 13] = p.col[2];
    opsView[o + 14] = p.met; opsView[o + 15] = p.rough;
  }

  const vc = ex.tp_exec_ops(state.stPtr, nOps);
  const ec = ex.tp_get_edge_vert_count(state.stPtr);
  const vol = ex.tp_get_volume_cm3(state.stPtr);
  const bmin = new Float32Array(state.mem.buffer, ex.tp_bbox_min_ptr(state.stPtr), 3);
  const bmax = new Float32Array(state.mem.buffer, ex.tp_bbox_max_ptr(state.stPtr), 3);
  const verts = new Float32Array(state.mem.buffer, ex.tp_verts_ptr(state.stPtr), vc * 12);
  const edges = new Float32Array(state.mem.buffer, ex.tp_edges_ptr(state.stPtr), ec * 7);
  state.renderer.upload(verts, edges, state.showEdges);

  const dt = performance.now() - t0;
  const dx = ((bmax[0] - bmin[0]) * 1000).toFixed(0);
  const dy = ((bmax[1] - bmin[1]) * 1000).toFixed(0);
  const dz = ((bmax[2] - bmin[2]) * 1000).toFixed(0);
  $("eval-pill").textContent = `${dt.toFixed(1)} ms`;
  $("m-geo").textContent = `${nOps} parts / ${(vc / 3).toLocaleString()} tris`;
  $("m-vol").textContent = `${vol.toFixed(1)} cm³ · ${dx}×${dz}×${dy} mm`;
  $("hud-design").textContent = parsed.designName;
  $("hud-parts").textContent = `${nOps} parts`;
  $("hud-tris").textContent = `${(vc / 3).toLocaleString()} tris`;

  const pl = $("parts-list");
  pl.innerHTML = "";
  for (let i = 0; i < Math.min(28, parsed.parts.length); i++) {
    const p = parsed.parts[i];
    const hex = `rgb(${Math.round(p.col[0]*255)},${Math.round(p.col[1]*255)},${Math.round(p.col[2]*255)})`;
    const chip = document.createElement("span");
    chip.className = "part-chip";
    chip.innerHTML = `<i class="part-sw" style="background:${hex}"></i>${p.name}`;
    pl.appendChild(chip);
  }
  if (parsed.parts.length > 28) {
    const more = document.createElement("span");
    more.className = "part-chip";
    more.textContent = `+${parsed.parts.length - 28} more`;
    pl.appendChild(more);
  }
}

function downloadBlob(blob, fname) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a"); a.href = url; a.download = fname; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportGLB() {
  const ex = state.wasm.exports;
  const vc = ex.tp_get_vert_count(state.stPtr);
  const verts = new Float32Array(state.mem.buffer, ex.tp_verts_ptr(state.stPtr), vc * 12);
  const pos = new Float32Array(vc * 3), nrm = new Float32Array(vc * 3), col = new Float32Array(vc * 4);
  let mnx=1e9,mny=1e9,mnz=1e9,mxx=-1e9,mxy=-1e9,mxz=-1e9;
  for (let i = 0; i < vc; i++) {
    const o = i * 12;
    const x = verts[o], y = verts[o+1], z = verts[o+2];
    pos[i*3]=x; pos[i*3+1]=y; pos[i*3+2]=z;
    nrm[i*3]=verts[o+3]; nrm[i*3+1]=verts[o+4]; nrm[i*3+2]=verts[o+5];
    col[i*4]=verts[o+6]; col[i*4+1]=verts[o+7]; col[i*4+2]=verts[o+8]; col[i*4+3]=1;
    if (x<mnx) mnx=x; if (y<mny) mny=y; if (z<mnz) mnz=z;
    if (x>mxx) mxx=x; if (y>mxy) mxy=y; if (z>mxz) mxz=z;
  }
  const binLen = (pos.byteLength + nrm.byteLength + col.byteLength + 3) & ~3;
  const bin = new Uint8Array(binLen);
  bin.set(new Uint8Array(pos.buffer), 0);
  bin.set(new Uint8Array(nrm.buffer), pos.byteLength);
  bin.set(new Uint8Array(col.buffer), pos.byteLength + nrm.byteLength);
  const gltf = {
    asset: { version: "2.0", generator: "Flint Taper WASM" }, scene: 0, scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: state.designName }],
    materials: [{ pbrMetallicRoughness: { metallicFactor: 0.25, roughnessFactor: 0.45 } }],
    meshes: [{ primitives: [{ mode: 4, material: 0, attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 } }] }],
    buffers: [{ byteLength: binLen }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: pos.byteLength, target: 34962 },
      { buffer: 0, byteOffset: pos.byteLength, byteLength: nrm.byteLength, target: 34962 },
      { buffer: 0, byteOffset: pos.byteLength + nrm.byteLength, byteLength: col.byteLength, target: 34962 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: vc, type: "VEC3", min: [mnx,mny,mnz], max: [mxx,mxy,mxz] },
      { bufferView: 1, componentType: 5126, count: vc, type: "VEC3" },
      { bufferView: 2, componentType: 5126, count: vc, type: "VEC4" },
    ],
  };
  const jb = new TextEncoder().encode(JSON.stringify(gltf));
  const jPad = (jb.length + 3) & ~3;
  const tot = 12 + 8 + jPad + 8 + binLen;
  const glb = new ArrayBuffer(tot), dv = new DataView(glb), u8 = new Uint8Array(glb);
  dv.setUint32(0, 0x46546C67, true); dv.setUint32(4, 2, true); dv.setUint32(8, tot, true);
  dv.setUint32(12, jPad, true); dv.setUint32(16, 0x4E4F534A, true); u8.set(jb, 20);
  for (let i = jb.length; i < jPad; i++) u8[20 + i] = 0x20;
  dv.setUint32(20 + jPad, binLen, true); dv.setUint32(24 + jPad, 0x004E4942, true); u8.set(bin, 28 + jPad);
  downloadBlob(new Blob([glb], { type: "model/gltf-binary" }), `${state.designName.toLowerCase()}.glb`);
  $("status").textContent = `Delivered ${state.designName.toLowerCase()}.glb (${(tot/1024).toFixed(1)} KiB)`;
}

function exportSTEP() {
  let s = `ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Flint Taper AP242 Solid Assembly'),'2;1');\nFILE_NAME('${state.designName}.step','2026-12-25T00:00:00',('Flint'),('Flint Engine v6'),'Flint Taper','Flint','');\nFILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n#1=APPLICATION_CONTEXT('managed model based 3d engineering');\n#2=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n#3=PRODUCT('${state.designName}','${state.designName}','',(#1));\n#4=PRODUCT_DEFINITION_FORMATION('1','',#3);\n#5=PRODUCT_DEFINITION('root','',#4,#1);\n`;
  let id = 10;
  for (const p of state.parts) {
    s += `#${id}=CARTESIAN_POINT('${p.name}',(${p.pos[0]},${p.pos[1]},${p.pos[2]}));\n`;
    s += `#${id+1}=AXIS2_PLACEMENT_3D('${p.name}',#${id},$,$);\n`;
    s += `#${id+2}=COLOUR_RGB('',${p.col[0].toFixed(4)},${p.col[1].toFixed(4)},${p.col[2].toFixed(4)});\n`;
    s += `#${id+3}=STYLED_ITEM('${p.name}',(#${id+2}),#${id+1});\n`;
    s += `#${id+4}=NEXT_ASSEMBLY_USAGE_OCCURRENCE('${p.name}','${p.name}','',#5,#5,$);\n`;
    id += 5;
  }
  s += "ENDSEC;\nEND-ISO-10303-21;\n";
  downloadBlob(new Blob([s], { type: "application/step" }), `${state.designName.toLowerCase()}.step`);
  $("status").textContent = `Delivered ${state.designName.toLowerCase()}.step (${state.parts.length} AP242 parts)`;
}

function exportSTL() {
  const ex = state.wasm.exports;
  const vc = ex.tp_get_vert_count(state.stPtr), nt = vc / 3;
  const verts = new Float32Array(state.mem.buffer, ex.tp_verts_ptr(state.stPtr), vc * 12);
  const buf = new ArrayBuffer(84 + nt * 50), dv = new DataView(buf);
  new Uint8Array(buf, 0, 80).set(new TextEncoder().encode("Flint Taper Binary STL (mm)"));
  dv.setUint32(80, nt, true);
  let off = 84;
  for (let t = 0; t < nt; t++) {
    const a = (t * 3) * 12, b = (t * 3 + 1) * 12, c = (t * 3 + 2) * 12;
    dv.setFloat32(off, verts[a+3], true); dv.setFloat32(off+4, verts[a+4], true); dv.setFloat32(off+8, verts[a+5], true);
    dv.setFloat32(off+12, verts[a]*1000, true); dv.setFloat32(off+16, verts[a+1]*1000, true); dv.setFloat32(off+20, verts[a+2]*1000, true);
    dv.setFloat32(off+24, verts[b]*1000, true); dv.setFloat32(off+28, verts[b+1]*1000, true); dv.setFloat32(off+32, verts[b+2]*1000, true);
    dv.setFloat32(off+36, verts[c]*1000, true); dv.setFloat32(off+40, verts[c+1]*1000, true); dv.setFloat32(off+44, verts[c+2]*1000, true);
    off += 50;
  }
  downloadBlob(new Blob([buf], { type: "model/stl" }), `${state.designName.toLowerCase()}.stl`);
  $("status").textContent = `Delivered ${state.designName.toLowerCase()}.stl (${nt} tris, mm scale)`;
}

function loadPreset(idx) {
  $("code-editor").value = PRESETS[idx];
  state.cam = idx === 0
    ? { yaw: 0.36, pitch: 0.64, dist: 0.52, target: [0, 0.015, 0] }
    : idx === 1
    ? { yaw: 0.44, pitch: 0.46, dist: 0.30, target: [0, 0.03, 0] }
    : idx === 2
    ? { yaw: 0.52, pitch: 0.38, dist: 0.32, target: [0, 0.04, 0] }
    : { yaw: 0.58, pitch: 0.48, dist: 0.28, target: [0, 0.035, 0] };
  evaluateEditor(true);
}

async function boot() {
  const wasmBytes = await (await fetch("./flint_taper.wasm")).arrayBuffer();
  const env = {
    sin: Math.sin, cos: Math.cos, sqrt: Math.sqrt, fabs: Math.abs, fmin: Math.min, fmax: Math.max,
    sinf: Math.sin, cosf: Math.cos, sqrtf: Math.sqrt, fabsf: Math.abs, fminf: Math.min, fmaxf: Math.max,
  };
  const { instance } = await WebAssembly.instantiate(wasmBytes, { env });
  state.wasm = instance;
  state.mem = instance.exports.memory;
  const ptr = ((instance.exports.__heap_base.value + 15) & ~15);
  const need = ptr + instance.exports.tp_state_size() + 65536;
  if (state.mem.buffer.byteLength < need) state.mem.grow(Math.ceil((need - state.mem.buffer.byteLength) / 65536));
  state.stPtr = ptr;
  $("wasm-pill").textContent = `Pure-Mojo WASM (${(wasmBytes.byteLength / 1024).toFixed(1)} KiB)`;

  state.renderer = new TaperRenderer($("viewport"));
  const backend = await state.renderer.init();
  $("gpu-pill").textContent = backend;

  $("preset-select").onchange = (e) => loadPreset(Number(e.target.value));
  $("chk-edges").onchange = (e) => { state.showEdges = e.target.checked; evaluateEditor(false); };
  $("code-editor").oninput = () => evaluateEditor(true);
  $("btn-glb").onclick = exportGLB;
  $("btn-step").onclick = exportSTEP;
  $("btn-stl").onclick = exportSTL;
  $("btn-taper").onclick = () => downloadBlob(new Blob([$("code-editor").value], { type: "text/plain" }), `${state.designName.toLowerCase()}.taper`);

  const canvas = $("viewport");
  canvas.oncontextmenu = (e) => e.preventDefault();
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    state.lastX = e.clientX; state.lastY = e.clientY;
    if (e.button === 2 || e.button === 1) state.panning = true; else state.dragging = true;
  });
  canvas.addEventListener("pointermove", (e) => {
    const dx = e.clientX - state.lastX, dy = e.clientY - state.lastY;
    state.lastX = e.clientX; state.lastY = e.clientY;
    if (state.dragging) {
      state.cam.yaw -= dx * 0.008;
      state.cam.pitch = Math.max(-1.42, Math.min(1.48, state.cam.pitch + dy * 0.008));
    } else if (state.panning) {
      const sc = state.cam.dist * 0.0016;
      const cy = Math.cos(state.cam.yaw), sy = Math.sin(state.cam.yaw);
      state.cam.target[0] -= cy * dx * sc; state.cam.target[2] += sy * dx * sc; state.cam.target[1] += dy * sc;
    }
  });
  const endD = () => { state.dragging = false; state.panning = false; };
  canvas.addEventListener("pointerup", endD);
  canvas.addEventListener("pointercancel", endD);
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    state.cam.dist = Math.max(0.08, Math.min(1.8, state.cam.dist * (1 + e.deltaY * 0.001)));
  }, { passive: false });

  loadPreset(0);
  $("status").textContent = `Ready · ${backend} · Pure-Mojo Taper WASM32 (${(wasmBytes.byteLength / 1024).toFixed(1)} KiB)`;

  let frames = 0, lastFps = performance.now();
  function tick(now) {
    state.renderer.render(state.cam);
    frames++;
    if (now - lastFps >= 500) {
      $("hud-fps").textContent = `${Math.round((frames * 1000) / (now - lastFps))} FPS`;
      frames = 0; lastFps = now;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

boot().catch((err) => { console.error(err); $("status").textContent = `Init error: ${err.message}`; });
