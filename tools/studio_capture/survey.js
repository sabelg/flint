// Survey reads raster-derived products only. Never sample the editor scene.
import * as T from "three";
export const $ = (id) => document.getElementById(id);
export const directions = [
  "Flat / pit",
  "E",
  "SE",
  "S",
  "SW",
  "W",
  "NW",
  "N",
  "NE",
];
export const warnings = [
  "Edge",
  "Possible spike",
  "Sparse dense support",
  "Surface gap >0.75 m",
  "Under 3 views",
  "Unstable flow",
];
export const degrees = (p) => (Math.atan(p / 100) * 180) / Math.PI;
export const url = (model, kind, step) =>
  "/survey/" +
  location.pathname.split("/").pop() +
  "/" +
  model +
  "/" +
  kind +
  (step ? "?step=" + step : "");
export async function binary(path) {
  const r = await fetch(path);
  if (!r.ok) throw Error((await r.text()) || r.statusText);
  return r.arrayBuffer();
}

export async function loadGrid(mode, origin) {
  const buf = await binary(url(mode, "grid"));
  const length = new DataView(buf).getUint32(0, true),
    off = length + 4;
  const g = JSON.parse(
    new TextDecoder().decode(new Uint8Array(buf, 4, length)),
  );
  const {
      width: w,
      height: h,
      left,
      top,
      dx,
      dy,
      photo: [west, south, east, north],
    } = g,
    n = w * h;
  if (buf.byteLength !== off + n * 16 || g.mode !== mode)
    throw Error("Incomplete survey grid. Reload the page.");
  const z = new Float32Array(buf, off, n);
  Object.assign(g, {
    z,
    origin,
    slope: new Float32Array(buf, off + 4 * n, n),
    accum: new Float32Array(buf, off + 8 * n, n),
    counts: new Uint16Array(buf, off + 12 * n, n),
    flags: new Uint8Array(buf, off + 14 * n, n),
    direction: new Uint8Array(buf, off + 15 * n, n),
  });
  const pos = new Float32Array(n * 3),
    uv = new Float32Array(n * 2),
    faces = new Uint32Array(n * 6),
    ids = new Uint32Array(g.valid);
  let count = 0,
    k = 0;
  const limit = Math.max(0.65, 3.5 * Math.max(dx, dy));
  function triangle(a, b, c) {
    const spread = Math.max(z[a], z[b], z[c]) - Math.min(z[a], z[b], z[c]);
    if (spread <= limit) {
      faces[count++] = a;
      faces[count++] = b;
      faces[count++] = c;
    } else if (Number.isFinite(spread)) g.omitted++;
  }
  g.omitted = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(z[i])) continue;
    ids[k++] = i;
    const x = left + ((i % w) + 0.5) * dx,
      y = top - (Math.floor(i / w) + 0.5) * dy;
    pos[3 * i] = x - origin[0];
    pos[3 * i + 1] = z[i] - origin[2];
    pos[3 * i + 2] = origin[1] - y;
    uv[2 * i] = (x - west) / (east - west);
    uv[2 * i + 1] = (north - y) / (north - south);
  }
  for (let r = 0; r < h - 1; r++)
    for (let i = r * w; i < (r + 1) * w - 1; i++) {
      triangle(i, i + w, i + 1);
      triangle(i + 1, i + w, i + w + 1);
    }
  g.geo = new T.BufferGeometry();
  g.geo.setIndex(new T.BufferAttribute(faces.subarray(0, count), 1));
  g.geo.setAttribute("position", new T.BufferAttribute(pos, 3));
  g.geo.setAttribute("uv", new T.BufferAttribute(uv, 2));
  g.geo.computeVertexNormals();
  g.samples = new T.BufferGeometry();
  g.samples.setAttribute("position", g.geo.attributes.position);
  g.samples.setIndex(new T.BufferAttribute(ids, 1));
  g.index = (x, s) => {
    const c = Math.floor((x + origin[0] - left) / dx),
      r = Math.floor((top + s - origin[1]) / dy);
    return r < 0 || c < 0 || r >= h || c >= w ? -1 : r * w + c;
  };
  g.point = (i) => new T.Vector3().fromArray(pos, 3 * i);
  return g;
}

export function evidence(g, active, meta) {
  const {
    range: [lo, , mid, , hi],
    native,
    gsd,
    dx,
    dy,
    crs,
    views,
    gps,
    valid,
    width,
    height,
  } = g;
  $("grid").textContent =
    crs +
    " · " +
    (dx * 100).toFixed(1) +
    " × " +
    (dy * 100).toFixed(1) +
    " cm grid · Estimated";
  $("mapDatum").textContent = [
    crs + " · East / north in metres",
    meta.vertical,
    "Grid heights " +
      lo.toFixed(2) +
      " – " +
      hi.toFixed(2) +
      " m · median " +
      mid.toFixed(2) +
      " m",
    "Source cells " +
      native.map((x) => x.toFixed(3)).join(" × ") +
      " m · Filter: " +
      g.filter,
    g.omitted +
      " steep triangles hidden to limit stretching. Raster values retained.",
  ].join("\n");
  $("coverage").textContent = [
    active.coverage,
    views
      ? views +
        " cameras · " +
        gps +
        " GPS priors · " +
        (gsd
          ? "estimated GSD " + (gsd * 100).toFixed(2) + " cm"
          : "GSD unknown")
      : "Camera and GPS data unavailable",
    (100 * (1 - valid / (width * height))).toFixed(1) +
      "% of grid rectangle has no elevation. Avoid edges, abrupt steps and sparse support.",
    g.support
      ? "Dense support uses nearby matching cloud samples."
      : "No dense support check available.",
  ]
    .filter(Boolean)
    .join("\n");
  $("accuracy").textContent =
    "Horizontal and vertical errors unknown. No independent checkpoints. Grid spacing and GSD do not establish accuracy. Surface gaps may reflect vegetation, structures or noise.";
  if (active.products.coverageMap) {
    $("coverageMap").hidden = false;
    $("coverageMap").href = "/file/" + active.key + "/coverageMap";
  }
  const fmt = $("format");
  fmt.replaceChildren();
  for (const [id, name] of Object.entries({
    geojson: "Contours · GeoJSON (WGS84)",
    csv: "Contours · CSV",
    dxf: "Contours · DXF 3D",
    height: "Elevation",
    slope: "Slope °",
    percent: "Slope %",
    flags: "Confidence flags",
    coverage: "View counts",
    flow: "D8 direction",
    accum: "Contributing area",
  })) {
    if (
      (!g.footprints && id === "coverage") ||
      (!g.flowCells && ["flow", "accum"].includes(id))
    )
      continue;
    fmt.add(
      new Option(
        name + (["geojson", "csv", "dxf"].includes(id) ? "" : " · GeoTIFF"),
        id,
      ),
    );
  }
  for (const id of [
    "dtm",
    "dsm",
    "ortho",
    "cloud",
    "glb",
    "canopy",
    "shots",
    "map",
    "volume",
    "surface",
    "coverageMap",
  ]) {
    if (active.products[id])
      fmt.add(
        new Option(
          "Source · " + active.products[id],
          "/file/" + active.key + "/" + id,
        ),
      );
  }
  fmt.onchange = () => {
    $("exportNote").textContent = fmt.value.startsWith("/")
      ? "Original project product."
      : "Current analysis grid · " +
        g.mode.toUpperCase() +
        ". Contour exports use the selected interval.";
  };
  fmt.onchange();
}
export function downloads(interval) {
  $("download").onclick = async () => {
    const kind = $("format").value,
      a = document.createElement("a");
    if (kind.startsWith("/")) {
      a.href = kind;
      a.download = "";
      a.click();
      return;
    }
    const step = interval(),
      path = url($("model").value, kind, step);
    $("download").disabled = true;
    $("exportNote").textContent = "Preparing export…";
    try {
      const res = await fetch(path);
      if (!res.ok) throw Error(await res.text());
      a.href = URL.createObjectURL(await res.blob());
      a.download = res.headers.get("Content-Disposition").split('"')[1];
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 30000);
      $("exportNote").textContent = "Prepared " + a.download;
    } catch (e) {
      $("exportNote").textContent = e.message;
    } finally {
      $("download").disabled = false;
    }
  };
}
