// Reused from the private platform at 6ca069f.
import * as T from "three";

export async function installCartography({
  meta,
  asset,
  model,
  scene,
  camera,
  orbit,
  canvas,
  draw,
}) {
  const panel = document.getElementById("mapTools");
  panel.hidden = false;
  const select = panel.querySelector("#mapMode"),
    step = panel.querySelector("#mapInterval");
  const legend = panel.querySelector("output"),
    info = panel.querySelector("#mapCoord");
  const north = document.querySelector("#north"),
    scale = document.querySelector("#mapScale");
  const mesh = model.getObjectByProperty("isMesh", true),
    geometry = mesh.geometry;
  if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
  const native = mesh.material,
    xyz = geometry.getAttribute("position"),
    normals = geometry.getAttribute("normal");
  const shaded = new T.MeshBasicMaterial({
    vertexColors: true,
    side: T.DoubleSide,
  });
  const points = new T.BufferGeometry();
  points.setAttribute("position", xyz);
  const dots = new T.Points(
    points,
    new T.PointsMaterial({ size: 0.8, vertexColors: true }),
  );
  const lines = new T.Group();
  scene.add(lines, dots);
  dots.visible = false;
  const colors = new T.Float32BufferAttribute(
    new Float32Array(xyz.count * 3),
    3,
  );
  const palette = ["#3c6255", "#91a974", "#e7d9a0", "#bd8958", "#f4ebdb"].map(
    (c) => new T.Color(c),
  );
  const slope = ["#e7ecca", "#9dbc73", "#e1bf6d", "#c1774b", "#884b54"].map(
    (c) => new T.Color(c),
  );
  const col = new T.Color(),
    sun = new T.Vector3(-0.55, 0.8, -0.4).normalize(),
    v = new T.Vector3();
  const supported = [0.25, 0.5, 1, 2, 5, 10, 20, 50, 100].filter(
    (i) =>
      i >= meta.interval &&
      Math.abs(i / meta.interval - Math.round(i / meta.interval)) < 1e-6,
  );
  for (const i of supported) step.add(new Option(i + " m", i));
  step.value = String(supported.includes(2) ? 2 : supported[0]);
  const indexMaterial = new T.LineBasicMaterial({ color: 0x66462e }),
    minorMaterial = new T.LineBasicMaterial({ color: 0x988568 });
  let recordsPromise,
    version = 0;
  function records() {
    return (recordsPromise ||= asset("contours.isolines")
      .then((r) => r.arrayBuffer())
      .then((buf) => {
        const a = new Float32Array(buf),
          records = [];
        for (let i = 0; i < a.length; ) {
          const h = a[i++],
            n = a[i++];
          if (!Number.isInteger(n) || n < 2 || i + 2 * n > a.length)
            throw Error("Invalid contour");
          records.push({ h, xy: a.subarray(i, i + 2 * n) });
          i += 2 * n;
        }
        return records;
      })
      .catch((err) => {
        recordsPromise = null;
        throw err;
      }));
  }
  async function change() {
    const id = ++version,
      mode = select.value,
      interval = Number(step.value);
    const contours = mode === "topo" || mode === "atlas";
    const photo = mode === "ortho" || mode === "atlas";
    step.hidden = !contours;
    for (const line of [...lines.children]) {
      lines.remove(line);
      line.geometry.dispose();
      if (line.isSprite) {
        line.material.map.dispose();
        line.material.dispose();
      }
    }
    dots.visible = mode === "points";
    mesh.visible = !dots.visible;
    mesh.material = photo ? native : shaded;
    legend.textContent =
      mode === "atlas"
        ? "Orthophoto · index contours every " + 5 * interval + " m"
        : mode === "ortho"
          ? "Orthophoto on " + meta.surface
          : mode === "slope"
            ? "Slope · green 0° · ochre 20° · red ≥40°"
            : mode === "topo"
              ? "Index contours every " + 5 * interval + " m"
              : mode === "points"
                ? "Grid samples from " + meta.surface
                : mode === "relief"
                  ? "Light from northwest"
                  : "Elevation · " +
                    meta.range.map((x) => x.toFixed(1)).join(" – ") +
                    " m";
    if (!photo) {
      for (let i = 0; i < xyz.count; i++) {
        v.fromBufferAttribute(normals, i).normalize();
        const shade = 0.6 + 0.4 * Math.max(0, v.dot(sun));
        const t =
          mode === "slope"
            ? (Math.acos(T.MathUtils.clamp(v.y, -1, 1)) * 180) / Math.PI / 40
            : (xyz.getY(i) + meta.origin[2] - meta.range[0]) /
              (meta.range[1] - meta.range[0] || 1);
        const ramp = mode === "slope" ? slope : palette,
          u = T.MathUtils.clamp(t, 0, 1) * 4,
          j = Math.min(3, Math.floor(u));
        if (mode === "topo" || mode === "relief")
          col.set(mode === "topo" ? 0xe8e2ca : 0xc2c5bd);
        else col.copy(ramp[j]).lerp(ramp[j + 1], u - j);
        col.multiplyScalar(shade);
        colors.setXYZ(i, col.r, col.g, col.b);
      }
      geometry.setAttribute("color", colors);
      points.setAttribute("color", colors);
      colors.needsUpdate = true;
    }
    draw();
    if (!contours) return;
    indexMaterial.color.setHex(photo ? 0xfce4a0 : 0x66462e);
    minorMaterial.color.setHex(photo ? 0xc6ad77 : 0x988568);
    const source = await records();
    if (id !== version) return;
    const groups = [[], []],
      labels = new Map();
    for (const { h, xy } of source) {
      if (Math.abs(h / interval - Math.round(h / interval)) > 0.001) continue;
      const major = Math.round(h / interval) % 5 === 0,
        dest = groups[Number(major)];
      for (let i = 2; i < xy.length; i += 2)
        dest.push(
          xy[i - 2] + meta.line_offset[0],
          h - meta.origin[2] + 0.12,
          xy[i - 1] + meta.line_offset[1],
          xy[i] + meta.line_offset[0],
          h - meta.origin[2] + 0.12,
          xy[i + 1] + meta.line_offset[1],
        );
      if (
        major &&
        xy.length > 120 &&
        (!labels.has(h) || labels.get(h).length < xy.length)
      )
        labels.set(h, xy);
    }
    groups.forEach((arr, i) => {
      const g = new T.BufferGeometry();
      g.setAttribute("position", new T.Float32BufferAttribute(arr, 3));
      lines.add(new T.LineSegments(g, i ? indexMaterial : minorMaterial));
    });
    for (const [h, xy] of labels) {
      const c = document.createElement("canvas");
      c.width = 128;
      c.height = 40;
      const ctx = c.getContext("2d");
      ctx.fillStyle = "#f7f0d8";
      ctx.fillRect(0, 0, 128, 40);
      ctx.font = "bold 24px sans-serif";
      ctx.fillStyle = "#50442e";
      ctx.textAlign = "center";
      ctx.fillText(h + " m", 64, 29);
      const tex = new T.CanvasTexture(c);
      tex.colorSpace = T.SRGBColorSpace;
      const s = new T.Sprite(
          new T.SpriteMaterial({ map: tex, depthWrite: false }),
        ),
        i = 2 * Math.floor(xy.length / 4);
      s.scale.set(16, 5, 1);
      s.position.set(
        xy[i] + meta.line_offset[0],
        h - meta.origin[2] + 1,
        xy[i + 1] + meta.line_offset[1],
      );
      lines.add(s);
    }
    draw();
  }
  function refresh() {
    change().catch((err) => (legend.textContent = err.message));
  }
  select.onchange = step.onchange = refresh;
  const ray = new T.Raycaster();
  canvas.addEventListener("pointerup", (e) => {
    const box = canvas.getBoundingClientRect();
    ray.setFromCamera(
      {
        x: (2 * (e.clientX - box.left)) / box.width - 1,
        y: 1 - (2 * (e.clientY - box.top)) / box.height,
      },
      camera,
    );
    const hit = ray.intersectObject(mesh)[0];
    if (hit) {
      const p = hit.point;
      info.textContent =
        (meta.origin[0] + p.x).toFixed(1) +
        " E · " +
        (meta.origin[1] - p.z).toFixed(1) +
        " N · " +
        (meta.origin[2] + p.y).toFixed(1) +
        " m";
    }
  });
  function compass() {
    const d = camera.position.clone().sub(orbit.target);
    north.style.transform = "rotate(" + -Math.atan2(d.x, d.z) + "rad)";
    const metersPerPixel =
      (2 *
        d.length() *
        Math.tan(T.MathUtils.degToRad(camera.getEffectiveFOV() / 2))) /
      Math.max(1, canvas.clientHeight);
    const length =
      10 ** Math.floor(Math.log10(Math.max(0.01, 90 * metersPerPixel)));
    scale.style.width = length / metersPerPixel + "px";
    scale.textContent = length + " m";
  }
  orbit.addEventListener("change", compass);
  new ResizeObserver(compass).observe(canvas);
  panel.querySelector("#mapDatum").textContent =
    meta.crs + " · " + meta.vertical;
  compass();
  refresh();
  return {
    setMode(value) {
      if ([...select.options].some((o) => o.value === value)) {
        select.value = value;
        refresh();
      }
    },
    setInterval(value) {
      if (supported.includes(value)) {
        step.value = String(value);
        refresh();
      }
    },
  };
}
