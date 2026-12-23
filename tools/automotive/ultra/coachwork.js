// Metres, Y up, forward +Z. Author parts in vehicle coordinates, then
// batch only within one rigid component and convert to joint-local space.
import * as T from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
export const V = T.Vector3,
  pi = Math.PI;
export function workshop() {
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
  function sheet(g, m, rows) {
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
  const size = 128,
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
  const map = new T.DataTexture(bytes, size, size);
  map.wrapS = map.wrapT = T.RepeatWrapping;
  map.repeat.setScalar(repeat);
  map.generateMipmaps = true;
  map.minFilter = T.LinearMipmapLinearFilter;
  map.magFilter = T.LinearFilter;
  map.needsUpdate = true;
  material.normalMap = map;
  material.normalScale.setScalar(scale);
}
