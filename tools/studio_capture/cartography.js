// Extend the private platform's contour records and photographic materials.
import * as T from "three";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import {
  $,
  binary,
  degrees,
  downloads,
  evidence,
  loadGrid,
  url,
} from "./survey.js";
import { installMeasures } from "./measure.js";

const terrain = ["#204e81", "#47a6a2", "#cfdb97", "#d88c51", "#a94349"];
const grade = ["#d2eee1", "#84c699", "#f0d470", "#e28546", "#993e61"];
const compassColors = [
  "#53636d",
  "#f5af4e",
  "#f27165",
  "#bf688d",
  "#856aed",
  "#63a9fe",
  "#35b8c2",
  "#8ed58a",
  "#dbe071",
];
const hydro = ["flow", "accum"];

function paint(g, mesh, native, shaded, dots) {
  const mode = $("mapMode").value,
    overlay = $("overlay").value;
  const photo = ["ortho", "atlas"].includes(mode);
  dots.visible = mode === "points";
  mesh.visible = !dots.visible;
  mesh.material = photo ? native : shaded;
  native.vertexColors = Boolean(overlay);
  native.needsUpdate = true;
  const {
    geo,
    range: [, low, , high],
    slope,
    z,
    flags,
    accum,
    direction,
    counts,
  } = g;
  const slopeMap = ["slope", "percent"].includes(mode);
  const ramp = mode === "flow" ? compassColors : slopeMap ? grade : terrain;
  const palette = ramp.map((c) => new T.Color(c)),
    col = new T.Color();
  const legend = $("legend");
  legend.hidden = photo || ["topo", "relief"].includes(mode);
  legend.style.background = "linear-gradient(90deg," + ramp.join(",") + ")";
  const desc = {
    atlas: "Orthophoto",
    ortho: "Orthophoto",
    topo: "Shaded contours",
    relief: "Light from northwest",
    slope: "0° · 5° · 10° · 15° · ≥20°",
    percent: "0% · 10% · 20% · 30% · ≥40%",
    flow: "Flat · E · SE · S · SW · W · NW · N · NE",
    accum: "Upstream area · log scale · 0 to ≥100 m²",
  };
  document.querySelector("output").textContent =
    desc[mode] ||
    "Elevation · ≤" + low.toFixed(2) + " to ≥" + high.toFixed(2) + " m";
  $("support").textContent =
    {
      coverage:
        "Magenta below 3 views · amber below 8 · green 8+. Plane footprints only. Occlusion unknown.",
      flags:
        "Red edge or spike · magenta sparse support or few views · amber surface gap. Heuristic only.",
      gap: "Amber where DSM and DTM differ by >0.75 m. May include structures, vegetation or noise.",
      unstable:
        "Pink where direction changes after smoothing. " +
        g.flagCounts[5].toLocaleString() +
        " of " +
        g.flowCells.toLocaleString() +
        " cells.",
    }[overlay] ||
    (hydro.includes(mode)
      ? "Dark gaps excluded. D8 follows steepest descent and stops at pits. " +
        ((100 * g.flagCounts[5]) / g.flowCells).toFixed(0) +
        "% sensitive to smoothing. Exploratory only."
      : "");
  if (!photo || overlay) {
    const colors =
      geo.attributes.color ||
      new T.BufferAttribute(new Float32Array(z.length * 3), 3);
    const v = new T.Vector3(),
      sun = new T.Vector3(-0.55, 0.8, -0.4).normalize(),
      tint = new T.Color();
    for (let i = 0; i < z.length; i++) {
      if (!Number.isFinite(z[i])) continue;
      const flag = flags[i];
      if (photo) col.set(0xffffff);
      else if (mode === "flow")
        col.copy(palette[direction[i]] || tint.set(0x192128));
      else if (mode === "topo" || mode === "relief") {
        v.fromBufferAttribute(geo.attributes.normal, i);
        col
          .set(mode === "topo" ? 0xe8e2ca : 0xd8dcd4)
          .multiplyScalar(0.38 + 0.62 * Math.max(0, v.dot(sun)));
      } else {
        const t =
          mode === "slope"
            ? degrees(slope[i]) / 20
            : mode === "percent"
              ? slope[i] / 40
              : mode === "accum"
                ? Math.log1p(accum[i]) / Math.log(101)
                : (z[i] - low) / (high - low || 1);
        if (!Number.isFinite(t)) col.set(0x192128);
        else {
          const u = T.MathUtils.clamp(t, 0, 1) * 4,
            j = Math.min(3, Math.floor(u));
          col.copy(palette[j]).lerp(palette[j + 1], u - j);
        }
      }
      let mark = 0;
      if (overlay === "coverage")
        mark = counts[i] < 3 ? 0xff20ad : counts[i] < 8 ? 0xffb733 : 0x5feb94;
      if (overlay === "gap" && flag & 8) mark = 0xffad18;
      if (overlay === "unstable" && flag & 32) mark = 0xff3289;
      if (overlay === "flags")
        mark =
          flag & 3 ? 0xff3226 : flag & 20 ? 0xff19bf : flag & 8 ? 0xffb419 : 0;
      if (mark) col.lerp(tint.set(mark), photo ? 0.96 : 0.82);
      colors.setXYZ(i, col.r, col.g, col.b);
    }
    geo.setAttribute("color", colors);
    g.samples.setAttribute("color", colors);
    colors.needsUpdate = true;
  }
}

function contours(array, step, base) {
  const groups = [[], []],
    labels = [];
  for (let i = 0; i < array.length; ) {
    const h = array[i++],
      n = array[i++];
    if (!Number.isInteger(n) || n < 2 || i + 2 * n > array.length)
      throw Error("Invalid contour record");
    const xy = array.subarray(i, i + 2 * n);
    i += 2 * n;
    const major = Math.round(h / step) % 5 === 0,
      dest = groups[+major],
      y = h - base + 0.025;
    for (let j = 2; j < xy.length; j += 2)
      dest.push(xy[j - 2], y, xy[j - 1], xy[j], y, xy[j + 1]);
    if (n >= 22) {
      const k = 2 * Math.floor(n / 2);
      labels.push({
        h: +h.toFixed(3),
        p: new T.Vector3(xy[k], y, xy[k + 1]),
        n,
        major,
      });
    }
  }
  labels.sort((a, b) => b.major - a.major || b.n - a.n);
  return { groups, labels };
}
export async function installCartography(context) {
  const { meta, active, mesh, scene, camera, orbit, canvas, draw, exit } =
    context;
  const model = $("model"),
    select = $("mapMode"),
    step = $("mapInterval"),
    overlay = $("overlay"),
    lines = new T.Group();
  const native = mesh.material,
    shaded = new T.MeshBasicMaterial({
      vertexColors: true,
      side: T.DoubleSide,
    });
  const dots = new T.Points(
    new T.BufferGeometry(),
    new T.PointsMaterial({
      size: 2,
      sizeAttenuation: false,
      vertexColors: true,
    }),
  );
  scene.add(lines, dots);
  const measures = installMeasures(context);
  let grid,
    version = 0,
    labels = [],
    current = "",
    custom = 0.1;
  for (const i of [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100])
    step.add(new Option(i + " m", i));
  step.add(new Option("Custom…", "custom"));
  step.value = String(
    meta.interval <= 0.25 ? 0.25 : meta.interval <= 1 ? 5 : meta.interval,
  );
  if (!step.value) step.value = "5";
  const interval = () =>
    step.value === "custom" ? custom : Number(step.value);
  downloads(interval);
  function compass() {
    const cam = camera(),
      d = cam.position.clone().sub(orbit.target),
      w = canvas.clientWidth,
      h = canvas.clientHeight;
    $("north").style.transform = "rotate(" + Math.atan2(d.x, d.z) + "rad)";
    const mpp =
      (cam.isOrthographicCamera
        ? (cam.top - cam.bottom) / cam.zoom
        : 2 *
          d.length() *
          Math.tan(T.MathUtils.degToRad(cam.getEffectiveFOV() / 2))) /
      Math.max(1, h);
    const unit = 10 ** Math.floor(Math.log10(Math.max(0.001, 110 * mpp)));
    const length = +(
      unit * ((110 * mpp) / unit >= 5 ? 5 : (110 * mpp) / unit >= 2 ? 2 : 1)
    ).toPrecision(4);
    $("mapScale").style.width = length / mpp + "px";
    $("mapScale").textContent =
      (cam.isOrthographicCamera ? "" : "≈ ") + length + " m";
    $("tags").replaceChildren();
    if (!lines.visible || !$("labels").checked || !orbit.enabled) return;
    const seen = new Map(),
      placed = [],
      p = new T.Vector3();
    for (const l of labels) {
      if ((seen.get(l.h) || 0) >= 2) continue;
      p.copy(l.p).project(cam);
      const x = ((1 + p.x) * w) / 2,
        y = ((1 - p.y) * h) / 2;
      if (
        Math.abs(p.z) > 1 ||
        x < 44 ||
        x > w - 44 ||
        y < 17 ||
        y > h - 34 ||
        placed.some(([a, b]) => Math.abs(x - a) < 106 && Math.abs(y - b) < 56)
      )
        continue;
      const tag = document.createElement("span");
      tag.textContent = l.h + " m";
      tag.style.left = x + "px";
      tag.style.top = y + "px";
      if (l.major) tag.style.color = "#ffc057";
      $("tags").append(tag);
      seen.set(l.h, (seen.get(l.h) || 0) + 1);
      placed.push([x, y]);
      if (placed.length === 16) break;
    }
  }
  function dispose() {
    for (const line of [...lines.children]) {
      lines.remove(line);
      line.geometry.dispose();
      line.material.dispose();
    }
    labels = [];
    current = "";
  }
  async function refresh() {
    const id = ++version,
      spacing = interval(),
      path = url(grid.mode, "lines", spacing);
    const enabled = $("lines").checked;
    $("lineNote").textContent = enabled
      ? "Index every " + +(spacing * 5).toFixed(3) + " m · gold over cyan"
      : "";
    document.querySelector("output").textContent =
      document
        .querySelector("output")
        .textContent.split(" · index contours")[0] +
      (enabled ? " · index contours" : "");
    $("alert").hidden = !enabled || spacing >= 0.25;
    $("alert").textContent =
      "Fine interval · Noise may exceed " + spacing + " m";
    $("progress").hidden = true;
    lines.visible = enabled && current === path;
    draw();
    if (!enabled || current === path) return;
    dispose();
    $("progress").hidden = false;
    $("progress").textContent = "Tracing " + spacing + " m contours…";
    try {
      const a = new Float32Array(await binary(path));
      if (id !== version) return;
      const data = contours(a, spacing, meta.origin[2]);
      labels = data.labels;
      data.groups.forEach((arr, i) => {
        if (!arr.length) return;
        const geom = new LineSegmentsGeometry().setPositions(
          new Float32Array(arr),
        );
        for (const dark of [true, false]) {
          const mat = new LineMaterial({
            color: dark ? 0x081920 : i ? 0xffbb3b : 0xaefbff,
            linewidth: (i ? 2.2 : 1.2) + (dark ? 1.55 : 0),
            transparent: true,
            opacity: dark ? 0.73 : 0.94,
            depthWrite: false,
          });
          const line = new LineSegments2(geom, mat);
          line.renderOrder = 1 + 2 * i + Number(!dark);
          lines.add(line);
        }
      });
      if (!a.length)
        $("lineNote").textContent = "No crossings. Reduce the interval.";
      lines.visible = true;
      current = path;
      draw();
    } catch (e) {
      if (id === version) $("lineNote").textContent = e.message;
    } finally {
      if (id === version) $("progress").hidden = true;
    }
  }
  function update() {
    paint(grid, mesh, native, shaded, dots);
    refresh();
  }
  async function source() {
    exit();
    version++;
    $("progress").hidden = false;
    $("progress").textContent = "Reading elevation and coverage…";
    $("mapTools").inert = true;
    try {
      const g = await loadGrid(model.value, meta.origin);
      measures.setGrid(g);
      dots.geometry.dispose();
      mesh.geometry.dispose();
      grid = g;
      dots.geometry = g.samples;
      mesh.geometry = g.geo;
      const ground = Boolean(g.flowCells);
      for (const opt of select.options)
        opt.disabled = !ground && hydro.includes(opt.value);
      for (const opt of overlay.options)
        opt.disabled =
          (!ground && opt.value === "unstable") ||
          (!g.footprints && opt.value === "coverage") ||
          (!g.reference && opt.value === "gap");
      if (select.selectedOptions[0].disabled) select.value = "height";
      if (overlay.selectedOptions[0].disabled) overlay.value = "";
      $("travel").disabled = !ground;
      if (!ground) $("travel").value = "fly";
      evidence(g, active, meta);
      $("mapTools").hidden = false;
      update();
    } catch (e) {
      if (!grid) throw e;
      model.value = grid.mode;
      $("progress").textContent = e.message;
    } finally {
      $("mapTools").inert = false;
    }
  }
  model.querySelector("[value=dsm]").disabled = !active.products.dsm;
  model.onchange = source;
  select.onchange = () => {
    $("lines").checked = ["topo", "atlas"].includes(select.value);
    update();
  };
  overlay.onchange = update;
  step.onchange = () => {
    $("custom").hidden = step.value !== "custom";
    if ($("custom").hidden) {
      $("lines").checked = true;
      refresh();
    } else $("custom").requestSubmit();
  };
  $("custom").onsubmit = (e) => {
    e.preventDefault();
    custom = Number($("customStep").value);
    $("lines").checked = true;
    refresh();
  };
  $("lines").onchange = refresh;
  $("labels").onchange = draw;
  await source();
  return { compass };
}
