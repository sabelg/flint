import * as T from "three";
import { $, degrees, directions, warnings } from "./survey.js";

const fmt = (x) => (Number.isFinite(x) ? x.toFixed(2) : "—");
const horizontal = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
function simple(vertices) {
  const n = vertices.length;
  const side = (a, b, p) =>
    (b.x - a.x) * (p.z - a.z) - (p.x - a.x) * (b.z - a.z);
  for (let i = 0; i < n; i++) {
    const a = vertices[i],
      b = vertices[(i + 1) % n];
    if (horizontal(a, b) < 1e-5) return false;
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      const c = vertices[j],
        d = vertices[(j + 1) % n];
      if (
        Math.max(a.x, b.x) < Math.min(c.x, d.x) ||
        Math.max(c.x, d.x) < Math.min(a.x, b.x) ||
        Math.max(a.z, b.z) < Math.min(c.z, d.z) ||
        Math.max(c.z, d.z) < Math.min(a.z, b.z)
      )
        continue;
      if (
        side(a, b, c) * side(a, b, d) <= 0 &&
        side(c, d, a) * side(c, d, b) <= 0
      )
        return false;
    }
  }
  return true;
}

// Intersect each cell-center scanline with the polygon. No interpolation across holes.
export function integrate(g, points, plane) {
  let cut = 0,
    fill = 0,
    skipped = 0,
    used = 0;
  const x0 = g.left - g.origin[0] + g.dx / 2,
    cell = g.dx * g.dy;
  for (let r = 0; r < g.height; r++) {
    const z = g.origin[1] - g.top + (r + 0.5) * g.dy,
      edges = [];
    points.forEach((a, i) => {
      const b = points[(i + 1) % points.length];
      if (a.z > z !== b.z > z)
        edges.push(a.x + ((z - a.z) * (b.x - a.x)) / (b.z - a.z));
    });
    edges.sort((a, b) => a - b);
    for (let j = 0; j < edges.length; j += 2) {
      for (
        let c = Math.max(0, Math.ceil((edges[j] - x0) / g.dx));
        c < g.width && x0 + c * g.dx < edges[j + 1];
        c++
      ) {
        const i = r * g.width + c,
          h = g.z[i];
        if (!Number.isFinite(h) || g.flags[i] & 31) {
          skipped++;
          continue;
        }
        used++;
        cut += Math.max(0, h - plane) * cell;
        fill += Math.max(0, plane - h) * cell;
      }
    }
  }
  return { cut, fill, used, skipped, area: used * cell };
}

function profile(g, points, hover) {
  const samples = [],
    step = Math.min(g.dx, g.dy);
  let length = 0,
    lo = Infinity,
    hi = -Infinity,
    missing = 0,
    flagged = 0;
  for (let j = 1; j < points.length; j++) {
    const a = points[j - 1],
      b = points[j],
      d = horizontal(a, b),
      n = Math.max(1, Math.ceil(d / step));
    for (let k = j === 1 ? 0 : 1; k <= n; k++) {
      const p = a.clone().lerp(b, k / n),
        i = g.index(p.x, p.z),
        z = g.z[i];
      if (!Number.isFinite(z)) missing++;
      else {
        lo = Math.min(lo, z);
        hi = Math.max(hi, z);
        p.y = z - g.origin[2];
        if (g.flags[i] & 31) flagged++;
      }
      samples.push({ p, h: z, d: length + (d * k) / n, f: g.flags[i] });
    }
    length += d;
  }
  if (!Number.isFinite(lo) || length === 0) return;
  $("profile").hidden = false;
  $("range").textContent =
    fmt(length) +
    " m horizontal · " +
    fmt(lo) +
    " to " +
    fmt(hi) +
    " m elevation · " +
    missing +
    " missing samples · " +
    flagged +
    " flagged";
  const chart = $("chart"),
    ratio = Math.min(2, devicePixelRatio),
    w = chart.clientWidth || 260,
    h = 112;
  chart.width = w * ratio;
  chart.height = h * ratio;
  const ctx = chart.getContext("2d");
  ctx.scale(ratio, ratio);
  function paint(hit) {
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "#324147";
    ctx.lineWidth = 1;
    for (const y of [11, 55, 99]) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    ctx.beginPath();
    let gap = true;
    for (const s of samples) {
      if (!Number.isFinite(s.h)) {
        gap = true;
        continue;
      }
      const x = (w * s.d) / length,
        y = hi === lo ? 55 : 99 - (88 * (s.h - lo)) / (hi - lo);
      if (gap) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      gap = false;
    }
    ctx.strokeStyle = "#8ceacc";
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.font = "11px system-ui";
    ctx.fillStyle = "#bccdd5";
    ctx.fillText(fmt(hi) + " m", 5, 11);
    ctx.textAlign = "right";
    ctx.fillText(fmt(lo) + " m", w - 5, 108);
    ctx.textAlign = "left";
    if (hit) {
      const x = (hit.d * w) / length;
      ctx.strokeStyle = "#ffc777";
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
  }
  paint();
  chart.onpointermove = chart.onpointerdown = (e) => {
    const d = (e.offsetX * length) / chart.clientWidth;
    let low = 0,
      high = samples.length - 1;
    while (high > low) {
      const mid = (low + high) >> 1;
      if (samples[mid].d < d) low = mid + 1;
      else high = mid;
    }
    const s = samples[low];
    paint(s);
    hover(Number.isFinite(s.h) ? s.p : null);
    $("cursor").textContent =
      fmt(s.d) +
      " m along · " +
      (Number.isFinite(s.h)
        ? fmt(s.h) + " m elevation" + (s.f & 31 ? " · flagged" : "")
        : "No data");
  };
  chart.onpointerleave = () => {
    paint();
    hover(null);
    $("cursor").textContent = "";
  };
  $("save").onclick = () => {
    const rows = [
      "distance_m,east_m,north_m,estimated_height_m,flags,crs,source",
    ];
    for (const { d, p, h, f } of samples)
      rows.push(
        [
          d,
          g.origin[0] + p.x,
          g.origin[1] - p.z,
          Number.isFinite(h) ? h : "",
          f,
          g.crs,
          g.mode,
        ].join(","),
      );
    const a = document.createElement("a");
    a.download = "estimated-profile-" + g.mode + ".csv";
    a.href = URL.createObjectURL(
      new Blob([rows.join("\n")], { type: "text/csv" }),
    );
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  };
}

export function installMeasures({ scene, camera, canvas, mesh, orbit, draw }) {
  const ray = new T.Raycaster(),
    tool = $("tool"),
    level = $("reference"),
    metrics = $("metrics");
  const style = { depthTest: false, depthWrite: false, transparent: true };
  const path = new T.Line(
    new T.BufferGeometry(),
    new T.LineBasicMaterial({ ...style, color: 0xff5071 }),
  );
  const dots = new T.Points(
    new T.BufferGeometry(),
    new T.PointsMaterial({
      ...style,
      size: 8,
      sizeAttenuation: false,
      color: 0xffffff,
    }),
  );
  const marker = new T.Points(
    new T.BufferGeometry().setFromPoints([new T.Vector3()]),
    new T.PointsMaterial({
      ...style,
      size: 11,
      sizeAttenuation: false,
      color: 0xffb122,
    }),
  );
  for (const [i, o] of [path, dots, marker].entries()) {
    o.visible = false;
    o.renderOrder = 10 + i;
    scene.add(o);
  }
  const hover = (p) => {
    marker.visible = !!p;
    if (p) marker.position.copy(p);
    draw();
  };
  let g,
    start,
    points = [];
  function update() {
    const mode = tool.value,
      n = points.length,
      polygon = ["area", "volume"].includes(mode);
    $("plane").hidden = mode !== "volume";
    $("profile").hidden = true;
    $("cursor").textContent = "";
    metrics.textContent = "";
    marker.visible = false;
    $("tip").textContent = {
      inspect: "Click a point · Shift-click for a profile.",
      section: "Click along a section. Hover the graph to inspect.",
      line: "Click successive points to measure.",
      area: "Mark a simple polygon. Closes automatically.",
      volume: "Mark a polygon and set a level. Flagged cells excluded.",
      trace:
        "Click to follow local descent. Stops at pits, flats or masked boundaries.",
    }[mode];
    for (const o of [path, dots]) {
      o.geometry.dispose();
      o.visible = n > 0;
      o.geometry = new T.BufferGeometry().setFromPoints(
        o === path && polygon && n >= 3 ? [...points, points[0]] : points,
      );
    }
    dots.visible = n > 0 && mode !== "trace";
    draw();
    if (mode === "trace" && n) {
      const last = points[n - 1],
        area = g.accum[g.index(last.x, last.z)];
      metrics.textContent =
        n +
        " cells · " +
        fmt(points[0].y - last.y) +
        " m drop · " +
        fmt(area) +
        " m² upstream at stop. Exploratory only.";
      return;
    }
    if (n < 2) return;
    let distance = 0,
      plan = 0,
      area = 0;
    points.forEach((a, i) => {
      const b = points[(i + 1) % n];
      if (i < n - 1) {
        distance += a.distanceTo(b);
        plan += horizontal(a, b);
      }
      area += a.x * b.z - a.z * b.x;
    });
    metrics.textContent =
      fmt(plan) +
      " m plan · " +
      fmt(distance) +
      " m 3D chords · ΔH " +
      fmt(points[n - 1].y - points[0].y) +
      " m";
    if (polygon && n >= 3) {
      if (!simple(points)) {
        metrics.textContent =
          "Crossing or repeated vertices. Undo the last mark.";
        return;
      }
      metrics.textContent = "Plan area " + fmt(Math.abs(area) / 2) + " m²";
      if (mode === "volume" && Number.isFinite(level.valueAsNumber)) {
        const v = integrate(g, points, level.valueAsNumber);
        metrics.textContent +=
          "\n" +
          (v.used
            ? "Cut " + fmt(v.cut) + " m³ · Fill " + fmt(v.fill) + " m³"
            : "No supported cells") +
          "\n" +
          fmt(v.area) +
          " m² sampled · " +
          v.skipped +
          " cells excluded. Estimated.";
      }
    } else if (!polygon) profile(g, points, hover);
  }
  function clear() {
    points = [];
    $("mapCoord").textContent = "Click the map for coordinates and elevation.";
    update();
  }
  $("clear").onclick = tool.onchange = clear;
  $("undo").onclick = () => {
    if (tool.value === "trace") clear();
    else {
      points.pop();
      update();
    }
  };
  level.oninput = update;
  canvas.addEventListener("pointerdown", (e) => {
    start = e.isPrimary && e.button === 0 ? e : null;
  });
  canvas.addEventListener("pointercancel", () => (start = null));
  canvas.addEventListener("pointerup", (e) => {
    if (
      !g ||
      !orbit.enabled ||
      !start ||
      e.pointerId !== start.pointerId ||
      Math.hypot(e.clientX - start.clientX, e.clientY - start.clientY) > 4
    )
      return;
    const box = canvas.getBoundingClientRect();
    ray.setFromCamera(
      {
        x: (2 * (e.clientX - box.left)) / box.width - 1,
        y: 1 - (2 * (e.clientY - box.top)) / box.height,
      },
      camera(),
    );
    const hit = ray.intersectObject(mesh, false)[0],
      p = hit?.point,
      i = p ? g.index(p.x, p.z) : -1;
    if (!Number.isFinite(g.z[i])) {
      $("mapCoord").textContent = "No usable elevation at this location.";
      return;
    }
    p.y = g.z[i] - g.origin[2];
    const f = g.flags[i];
    $("mapCoord").textContent = [
      fmt(p.x + g.origin[0]) + " E · " + fmt(g.origin[1] - p.z) + " N",
      fmt(g.z[i]) +
        " m · " +
        fmt(degrees(g.slope[i])) +
        "° · " +
        fmt(g.slope[i]) +
        "%",
      g.footprints ? g.counts[i] + " potential views" : "",
      Number.isFinite(g.accum[i]) && g.flowCells
        ? "D8 " + directions[g.direction[i]] + " · " + fmt(g.accum[i]) + " m²"
        : "",
      warnings.filter((_, j) => f & (1 << j)).join(" · "),
    ]
      .filter(Boolean)
      .join("\n");
    if (e.shiftKey && tool.value === "inspect") {
      tool.value = "section";
      points = [];
    }
    if (tool.value === "trace") {
      points = [];
      if (!Number.isFinite(g.accum[i])) {
        update();
        metrics.textContent = "Excluded from flow analysis.";
        return;
      }
      let j = i;
      while (points.length < g.z.length) {
        points.push(g.point(j));
        const code = g.direction[j];
        if (!code || code === 255) break;
        j += [
          0,
          1,
          g.width + 1,
          g.width,
          g.width - 1,
          -1,
          -g.width - 1,
          -g.width,
          1 - g.width,
        ][code];
      }
    } else if (tool.value === "inspect") points = [p];
    else if (points.length < 128) points.push(p);
    update();
  });
  return {
    setGrid(grid) {
      g = grid;
      for (const opt of tool.options)
        opt.disabled =
          (opt.value === "trace" && !g.flowCells) ||
          (opt.value === "volume" && g.mode === "dsm");
      if (tool.selectedOptions[0].disabled) tool.value = "inspect";
      level.value = fmt(g.range[2]);
      clear();
    },
  };
}
