// Metres, Y up, forward +Z. Author parts in vehicle coordinates, then
// batch only within one rigid component and convert to joint-local space.
import * as T from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
export const V = T.Vector3,
  pi = Math.PI;
export function workshop(refined = true) {
  const root = new T.Group(),
    parts = new Map(),
    mats = {};
  function part(
    name,
    pivot = [0, 0, 0],
    motion = null,
    parent = root,
    source = "Reference-derived",
  ) {
    if (parts.has(name)) throw Error("Duplicate component " + name);
    const g = new T.Group();
    g.name = name;
    g.position.set(...pivot).sub(parent.getWorldPosition(new V()));
    g.userData = { component: name, source, motion };
    parent.add(g);
    parts.set(name, g);
    return g;
  }
  function material(id, color, roughness = 0.5, metalness = 0, options = {}) {
    return (mats[id] = new T.MeshPhysicalMaterial({
      name: id,
      color,
      roughness,
      metalness,
      side: T.DoubleSide,
      ...options,
    }));
  }
  function add(g, m, geo, p = [0, 0, 0], r = [0, 0, 0]) {
    const mesh = new T.Mesh(geo, m);
    mesh.position.set(...p).sub(g.getWorldPosition(new V()));
    mesh.rotation.set(...r);
    g.add(mesh);
    return mesh;
  }
  function box(g, m, p, d, b = 0.008, r) {
    const radius = Math.min(...d.map((x) => x * 0.46), b);
    if (refined && radius > 0.002) {
      const depth = Math.min(...d);
      const divisions = depth > 0.09 ? 4 : depth > 0.038 ? 2 : 1;
      return add(g, m, padded(d, radius, divisions, 0), p, r);
    }
    const geo = new T.BoxGeometry(...d, ...Array(3).fill(radius ? 3 : 1));
    if (radius) {
      const a = geo.attributes.position,
        n = geo.attributes.normal;
      for (let i = 0; i < a.count; i++) {
        const v = new V().fromBufferAttribute(a, i),
          q = v.clone();
        for (let k = 0; k < 3; k++)
          q.setComponent(k, Math.sign(v.getComponent(k)) * (d[k] / 2 - radius));
        const normal = new V(
          ...v
            .toArray()
            .map((x, k) => (Math.abs(x) > d[k] * 0.4 ? Math.sign(x) : 0)),
        ).normalize();
        a.setXYZ(i, ...q.addScaledVector(normal, radius).toArray());
        n.setXYZ(i, ...normal.toArray());
      }
    }
    return add(g, m, geo, p, r);
  }
  function cyl(g, m, p, rad, len, axis = "y", segments = 24, base = rad) {
    return add(
      g,
      m,
      new T.CylinderGeometry(rad, base, len, segments),
      p,
      axis === "x"
        ? [0, 0, -pi / 2]
        : axis === "z"
          ? [pi / 2, 0, 0]
          : undefined,
    );
  }
  function pipe(g, m, points, r = 0.01, smooth = false) {
    const pts = points.map((q) => new V(...q));
    if (smooth)
      return add(
        g,
        m,
        new T.TubeGeometry(
          new T.CatmullRomCurve3(pts),
          points.length * 5,
          r,
          8,
          false,
        ),
      );
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1],
        b = pts[i],
        d = b.clone().sub(a);
      const mesh = cyl(
        g,
        m,
        a.clone().lerp(b, 0.5).toArray(),
        r,
        d.length() + r * 0.2,
        "y",
        10,
      );
      mesh.quaternion.setFromUnitVectors(new V(0, 1, 0), d.normalize());
    }
  }
  function ring(g, m, p, R, r, axis = "z", scale = [1, 1, 1]) {
    const mesh = add(
      g,
      m,
      new T.TorusGeometry(R, r, 10, 56),
      p,
      axis === "x" ? [0, pi / 2, 0] : axis === "y" ? [pi / 2, 0, 0] : undefined,
    );
    mesh.scale.set(...scale);
    return mesh;
  }
  function panel(g, m, pts, axis, at, depth, b = 0.006) {
    const s = new T.Shape(pts.map((a) => new T.Vector2(...a)));
    const geo = new T.ExtrudeGeometry(s, {
      depth,
      bevelThickness: b,
      bevelSize: b,
      bevelSegments: 2,
      bevelEnabled: !!b,
    });
    geo.translate(0, 0, -depth / 2);
    if (axis === "x") {
      geo.rotateY(pi / 2);
      geo.scale(1, 1, -1);
    }
    if (axis === "y") geo.rotateX(pi / 2);
    return add(
      g,
      m,
      geo,
      axis === "x" ? [at, 0, 0] : axis === "y" ? [0, at, 0] : [0, 0, at],
    );
  }
  function sheet(g, m, rows, smooth = refined) {
    if (smooth) rows = loft(rows);
    const width = rows[0].length,
      verts = [],
      index = [],
      uv = [];
    rows.forEach((row, j) =>
      row.forEach((p, i) => {
        const n = verts.length / 3;
        verts.push(...p);
        uv.push(i / (width - 1), j / (rows.length - 1));
        if (i && j)
          index.push(n - width - 1, n - width, n, n - width - 1, n, n - 1);
      }),
    );
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", new T.Float32BufferAttribute(verts, 3));
    geo.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
    geo.setIndex(index);
    geo.computeVertexNormals();
    return add(g, m, geo);
  }
  function decal(
    g,
    text,
    p,
    w,
    h,
    rotation = [0, 0, 0],
    color = "#17191d",
    bg = null,
  ) {
    const c = document.createElement("canvas");
    c.width = 768;
    c.height = 128;
    const ctx = c.getContext("2d");
    if (bg) {
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, 768, 128);
    }
    ctx.font = "italic 900 108px sans-serif";
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.fillText(text, 384, 105, 740);
    const map = new T.CanvasTexture(c);
    map.colorSpace = T.SRGBColorSpace;
    const mat = material(text + g.name, 0xffffff, 0.45, 0.15, {
      map,
      alphaTest: 0.38,
      side: T.FrontSide,
    });
    return add(g, mat, new T.PlaneGeometry(w, h), p, rotation);
  }
  function finish() {
    for (const g of parts.values()) {
      const bins = new Map();
      for (const mesh of [...g.children])
        if (mesh.isMesh) {
          mesh.updateMatrix();
          let geo = mesh.geometry;
          if (geo.index) geo = geo.toNonIndexed();
          geo.applyMatrix4(mesh.matrix);
          if (!geo.attributes.position.array.every(Number.isFinite))
            throw Error(
              "Invalid geometry " +
                g.name +
                " " +
                mesh.geometry.type +
                " " +
                mesh.position.toArray() +
                " " +
                mesh.rotation.toArray() +
                " " +
                JSON.stringify(mesh.geometry.parameters)?.slice(0, 160),
            );
          if (!bins.has(mesh.material)) bins.set(mesh.material, []);
          bins.get(mesh.material).push(geo);
          g.remove(mesh);
        }
      g.userData.materials = [];
      for (const [m, list] of bins) {
        const mesh = new T.Mesh(mergeGeometries(list), m);
        mesh.name = m.name;
        g.userData.materials.push(m.name);
        g.add(mesh);
      }
    }
    return { root, parts, mats };
  }
  return {
    refined,
    add,
    root,
    parts,
    mats,
    part,
    material,
    box,
    cyl,
    pipe,
    ring,
    panel,
    sheet,
    decal,
    finish,
  };
}

// Seeded, tileable micro-normal textures. Paint uses a sparse flake distribution,
// upholstery uses a short alternating weave. Keep the clear layer optically smooth.
export function microfinish(material, kind, scale, repeat) {
  const size = kind === "paint" ? 512 : 256,
    bytes = new Uint8Array(size * size * 4);
  let seed = 337;
  function noise() {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  for (let j = 0; j < size; j++)
    for (let i = 0; i < size; i++) {
      const index = (j * size + i) * 4;
      const r = kind === "paint" ? (noise() > 0.935 ? 1 : 0.12) : 0.7;
      const x =
        kind === "weave" ? Math.cos((i * pi) / 3) * 0.59 : (noise() - 0.5) * r;
      const y =
        kind === "weave" ? Math.sin((j * pi) / 3) * 0.59 : (noise() - 0.5) * r;
      bytes.set([128 + 120 * x, 128 + 120 * y, 255, 255], index);
    }
  // Canvas-backed normals preserve the byte layout and also support the
  // Studio glTF exporter's resampling path for non-unit normal strength.
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.putImageData(
    new ImageData(new Uint8ClampedArray(bytes.buffer), size, size),
    0,
    0,
  );
  const map = new T.CanvasTexture(canvas);
  map.flipY = false;
  map.wrapS = map.wrapT = T.RepeatWrapping;
  map.repeat.setScalar(repeat);
  map.generateMipmaps = true;
  map.anisotropy = 4;
  map.minFilter = T.LinearMipmapLinearFilter;
  map.magFilter = T.LinearFilter;
  map.needsUpdate = true;
  material.normalMap = map;
  material.normalScale.setScalar(scale);
}

// Interpolating tensor-product patches for stamped panels. Centripetal knots
// preserve tight creases next to long spans without uniform spline overshoot.
function loft(grid, steps = 4) {
  const sample = (line) =>
    line.length < 3
      ? line
      : new T.CatmullRomCurve3(line.map((p) => new V(...p)))
          .getPoints((line.length - 1) * steps)
          .map((v) => v.toArray());
  const transpose = (rows) => rows[0].map((_, i) => rows.map((row) => row[i]));
  return transpose(transpose(grid.map(sample)).map(sample));
}

// Variable roll radius and crowned faces. Samples cluster near rolled seams.
function padded(d, r, n, bulge) {
  const count = 2 * n + 1,
    geo = new T.BoxGeometry(...d, count, count, count),
    a = geo.attributes.position;
  const pos = new V(),
    normal = new V();
  for (let i = 0; i < a.count; i++) {
    pos.fromBufferAttribute(a, i);
    for (let j = 0; j < 3; j++) {
      const k = pos.getComponent(j),
        u = Math.abs((2 * k) / d[j]);
      normal.setComponent(
        j,
        Math.sign(k) * Math.max(0, (u * count - 1) / (count - 1)),
      );
      pos.setComponent(j, Math.sign(k) * (d[j] * 0.5 - r));
    }
    normal.normalize();
    pos.addScaledVector(normal, r);
    if (bulge) pos.addScaledVector(normal, bulge * r);
    a.setXYZ(i, pos.x, pos.y, pos.z);
    geo.attributes.normal.setXYZ(i, normal.x, normal.y, normal.z);
  }
  return geo;
}

// Bake local cavity shading on rigid assemblies. Restrict the range so motion
// cannot leave a large persistent ground shadow on an opened panel.
export function occlusion(root) {
  const size = 192,
    bounds = new T.Box3().setFromObject(root, true),
    extent = bounds.getSize(new V()),
    center = bounds.getCenter(new V()),
    step = Math.min(
      32,
      (size - 16) / Math.max(0.01, extent.x, extent.y, extent.z),
    ),
    voxels = new Uint8Array(size ** 3),
    meshes = [];
  const key = (x, y, z) =>
    Math.floor((x - center.x) * step + 96) +
    size *
      (Math.floor((y - center.y) * step + 96) +
        size * Math.floor((z - center.z) * step + 96));
  root.updateMatrixWorld(true);
  root.traverse((o) => {
    if (!o.isMesh || o.material.transparent || o.material.map) return;
    const p = o.geometry.attributes.position,
      offset = o.getWorldPosition(new V());
    meshes.push([o, p, offset]);
    for (let j = 0; j < p.count; j += 3) {
      const a = new V().fromBufferAttribute(p, j).add(offset),
        b = new V().fromBufferAttribute(p, j + 1).add(offset),
        c = new V().fromBufferAttribute(p, j + 2).add(offset);
      const n = Math.max(
        1,
        Math.ceil(
          step * Math.max(a.distanceTo(b), b.distanceTo(c), a.distanceTo(c)),
        ),
      );
      for (let v = 0; v <= n; v++)
        for (let u = 0; u <= n - v; u++) {
          const w = n - u - v;
          voxels[
            key(
              (a.x * w + b.x * u + c.x * v) / n,
              (a.y * w + b.y * u + c.y * v) / n,
              (a.z * w + b.z * u + c.z * v) / n,
            )
          ] = 1;
        }
    }
  });
  const dirs = Array.from({ length: 26 }, (_, j) => {
    const y = (j + 0.5) / 13 - 1,
      t = 2.4 * j,
      r = Math.sqrt(1 - y * y);
    return [Math.cos(t) * r, y, Math.sin(t) * r];
  });
  const cache = new Map();
  for (const [o, p, offset] of meshes) {
    const n = o.geometry.attributes.normal,
      colors = new Uint8Array(p.count * 3);
    for (let i = 0; i < p.count; i++) {
      const x = offset.x + p.getX(i),
        y = offset.y + p.getY(i),
        z = offset.z + p.getZ(i),
        nx = n.getX(i),
        ny = n.getY(i),
        nz = n.getZ(i);
      const id =
        key(x, y, z) * 1000 +
        Math.round(4 + nx * 4) * 100 +
        Math.round(4 + ny * 4) * 10 +
        Math.round(4 + nz * 4);
      let value = cache.get(id);
      if (value === undefined) {
        let weight = 0,
          sum = 0;
        for (const [a, b, c] of dirs) {
          const cosine = nx * a + ny * b + nz * c;
          if (cosine < 0.21) continue;
          weight += cosine;
          for (let j = 2; j <= 6; j++) {
            const d = j / step;
            if (voxels[key(x + d * a, y + d * b, z + d * c)]) {
              sum += cosine * (1.24 - j * 0.145);
              break;
            }
          }
        }
        value = Math.round(
          255 * Math.max(0.34, 1 - (0.82 * sum) / Math.max(weight, 0.1)),
        );
        cache.set(id, value);
      }
      colors.fill(value, i * 3, i * 3 + 3);
    }
    o.geometry.setAttribute("color", new T.BufferAttribute(colors, 3, true));
    o.material.vertexColors = true;
  }
}

// Bend paired corners in the common rest pose, including the adjacent lens
// and trim. Transform normals using the inverse transpose of the same warp.
export function taper(root, ends) {
  root.updateMatrixWorld(true);
  root.traverse((o) => {
    if (!o.isMesh) return;
    const base = o.getWorldPosition(new V()),
      { position: p, normal: n } = o.geometry.attributes;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i) + base.x,
        z = p.getZ(i) + base.z;
      const sign = Math.sign(z),
        [edge, depth, gain] = ends[sign === 1 ? 0 : 1];
      const dx = Math.max(Math.abs(x) - edge, 0),
        dz = Math.max(Math.abs(z) - depth, 0);
      if (!dx || !dz) continue;
      const f = gain * dx * dx,
        normal = new V().fromBufferAttribute(n, i);
      if (!Number.isFinite(f) || f >= 1)
        throw Error("Corner taper would fold the surface");
      p.setZ(i, p.getZ(i) - sign * dz * f);
      normal.z /= 1 - f;
      normal.x += normal.z * 2 * gain * dx * dz * sign * Math.sign(x);
      normal.normalize();
      n.setXYZ(i, normal.x, normal.y, normal.z);
    }
  });
}
