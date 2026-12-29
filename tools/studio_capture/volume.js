// All inspection layers share the DTM's local Y-up frame. No editing transforms.
import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { shared } from "./splats.js";

const titles = {
  ground: "DTM",
  canopy: "DSM",
  volume: "Dense mesh",
  dense: "Dense points",
  sparse: "Sparse points",
  appearance: "Gaussian splats",
  hybrid: "Hybrid",
  photo: "Orthomosaic",
};
const warnings = {
  ground: "Estimated ground · not an obstacle model",
  canopy: "DSM · top surfaces only · discontinuities left open",
  dense: "Decimated dense cloud · color from matched views",
  sparse: "Registered feature tracks · sparse geometry",
  volume: "Textured reconstruction · inspect gaps and bridging",
  appearance: "Experimental splats · aerial appearance only",
  hybrid: "Photo splats with mesh depth · experimental",
  photo: "Orthomosaic · planar projection",
};

function points(bytes) {
  if (!bytes.byteLength || bytes.byteLength % 16)
    throw Error("Invalid point layer");
  const raw = new Uint8Array(bytes),
    data = new Float32Array(bytes),
    n = bytes.byteLength / 16;
  const pos = new Float32Array(n * 3),
    colors = new Float32Array(n * 3);
  const color = new T.Color();
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < 3; j++) pos[i * 3 + j] = data[i * 4 + j];
    const k = 16 * i + 12;
    color
      .setRGB(
        raw[k] / 255,
        raw[k + 1] / 255,
        raw[k + 2] / 255,
        T.SRGBColorSpace,
      )
      .toArray(colors, i * 3);
  }
  const geo = new T.BufferGeometry();
  geo.setAttribute("position", new T.BufferAttribute(pos, 3));
  geo.setAttribute("color", new T.BufferAttribute(colors, 3));
  return new T.Points(
    geo,
    new T.PointsMaterial({
      vertexColors: true,
      size: n > 100000 ? 0.16 : 0.35,
      toneMapped: false,
    }),
  );
}

export function layerMatrix([x, y, z]) {
  return new T.Matrix4().set(1, 0, 0, x, 0, 0, 1, z, 0, -1, 0, -y, 0, 0, 0, 1);
}

export function inspectLayers({
  flight,
  ground,
  scene,
  renderer,
  draw,
  dispose,
  say,
  onChange,
}) {
  const choice = document.getElementById("layer");
  const flags = flight.products;
  const keys = flight.partial ? [] : ["ground"];
  if (flags.canopy) keys.push("canopy");
  if (flags.frame) {
    for (const k of ["volume", "dense", "sparse", "appearance"])
      if (flags[k]) keys.push(k);
    if (flags.volume && flags.appearance) keys.push("hybrid");
  }
  if (flags.ortho) keys.push("photo");
  choice.replaceChildren(...keys.map((k) => new Option(titles[k], k)));
  const cache = new Map(),
    pending = new Map(),
    controller = new AbortController();
  const textures = streamAtlases(flight.key, renderer, draw, controller.signal);
  let foot, barrier;
  let transform,
    frame,
    gs,
    active = flight.partial ? "volume" : "ground",
    serial = 0;
  async function bytes(key) {
    const res = await fetch(
      (flight.partial ? "/inspection/" : "/file/") + flight.key + "/" + key,
      {
        signal: AbortSignal.any([
          controller.signal,
          AbortSignal.timeout(120000),
        ]),
      },
    );
    if (!res.ok) throw Error(titles[key] + " unavailable · HTTP " + res.status);
    const total = Number(res.headers.get("Content-Length"));
    if (!res.body || !total || total < 5000000) return res.arrayBuffer();
    const reader = res.body.getReader(),
      data = new Uint8Array(total);
    let offset = 0,
      last = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      data.set(value, offset);
      offset += value.length;
      if (
        performance.now() - last > 200 &&
        (choice.value === key ||
          (choice.value === "hybrid" && ["appearance", "volume"].includes(key)))
      ) {
        say(
          "Loading " +
            titles[key] +
            " · " +
            Math.floor((100 * offset) / total) +
            "%",
        );
        last = performance.now();
      }
    }
    if (offset !== total) throw Error("Incomplete download");
    return data.buffer;
  }
  async function assemble(key) {
    let item;
    if (key === "photo") {
      item = ground.clone(true);
      item.traverse((part) => {
        if (!part.isMesh) return;
        part.geometry = part.geometry.clone();
        const p = part.geometry.attributes.position;
        for (let i = 0; i < p.count; i++) p.setY(i, 0);
        part.geometry.computeBoundingSphere();
        part.material = new T.MeshBasicMaterial({
          map: part.material.map,
          side: T.DoubleSide,
          toneMapped: false,
        });
      });
    } else {
      const buf = await bytes(key);
      if (key === "appearance") {
        gs = shared(T, buf, renderer.capabilities.maxTextureSize);
        gs.setComponentTransform(0, buf.byteLength / 32, transform.elements);
        item = gs.mesh;
      } else if (key === "dense" || key === "sparse") {
        item = points(buf);
        item.applyMatrix4(transform);
      } else {
        const manager = new T.LoadingManager();
        manager.setURLModifier((u) => {
          if (!u.startsWith("blob:")) throw Error("Expected embedded texture");
          return u;
        });
        const decoded = await new GLTFLoader(manager).parseAsync(buf, "");
        item = decoded.scene;
        item.traverse((part) => {
          if (!part.isMesh) return;
          const original = part.material;
          if (!original.map) throw Error("Missing photographic texture");
          original.map.anisotropy = Math.min(
            renderer.capabilities.getMaxAnisotropy(),
            8,
          );
          original.map.generateMipmaps = true;
          original.map.minFilter = T.LinearMipmapLinearFilter;
          part.material = new T.MeshBasicMaterial({
            map: original.map,
            side: T.DoubleSide,
            toneMapped: false,
          });
          part.userData.atlasIndex =
            decoded.parser.associations.get(original)?.materials;
          original.dispose();
        });
        if (key === "volume") item.applyMatrix4(transform);
      }
    }
    if (controller.signal.aborted) {
      if (key === "appearance") gs.dispose();
      else dispose(item);
      return;
    }
    item.visible = false;
    cache.set(key, item);
    scene.add(item);
    item.updateMatrixWorld(true);
    if (key === "volume" && flags.sourceAtlas && frame?.atlases)
      item.traverse((o) => {
        if (o.isMesh)
          textures.register(o, frame.atlases[o.userData.atlasIndex]);
      });
  }
  function load(key) {
    if (flight.partial && key === "volume") return;
    if (!pending.has(key))
      pending.set(
        key,
        assemble(key).catch((e) => {
          pending.delete(key);
          throw e;
        }),
      );
    return pending.get(key);
  }
  async function select(key) {
    const request = ++serial;
    choice.value = key;
    const visible =
      key === "hybrid"
        ? ["volume", "appearance"]
        : key === "ground"
          ? []
          : [key];
    try {
      if (visible.length) say("Loading " + titles[key] + "…");
      if (
        flags.frame &&
        !frame &&
        visible.some((k) => !["canopy", "photo"].includes(k))
      ) {
        frame = JSON.parse(new TextDecoder().decode(await bytes("frame")));
        transform = layerMatrix(frame.offset);
      }
      if (controller.signal.aborted || serial !== request) return;
      await Promise.all(visible.map(load));
      if (controller.signal.aborted || serial !== request) return;
      active = key;
      ground.visible =
        key === "ground" || (!!flight.partial && visible.includes("volume"));
      for (const [k, item] of cache) item.visible = visible.includes(k);
      say(warnings[key]);
      onChange(titles[key]);
      draw();
    } catch (e) {
      if (controller.signal.aborted || serial !== request) return;
      choice.value = active;
      say("Layer could not load · " + e.message + " · Select again to retry");
    }
  }
  return {
    select,
    get active() {
      return active;
    },
    get floor() {
      return (foot ??= walkSurface(ground));
    },
    get obstacle() {
      if (!cache.has("volume")) return null;
      return (barrier ??= walkSurface(cache.get("volume")));
    },
    beforeDraw(camera, canvas) {
      textures.tick(camera, cache.get("volume")?.visible);
      if (gs?.mesh.visible) gs.update(camera, canvas);
    },
    release() {
      controller.abort();
      textures.dispose();
      ground.visible = true;
      for (const [key, item] of cache) {
        scene.remove(item);
        if (key === "appearance") gs.dispose();
        else {
          if (key === "photo")
            item.traverse((p) => {
              if (p.isMesh) p.material.map = null;
            });
          dispose(item);
        }
      }
    },
  };
}

// Index only the immutable capture copy, without changing the render geometry.
// Each projected triangle goes in every cell overlapped by its XZ bounds.
// Only short walk rays use this path. Aerial picking keeps Three's raycaster.
export function walkSurface(root) {
  const cells = new Map(),
    large = [],
    side = 3;
  const grid = (v) => Math.floor(v / side);
  const key = (x, z) => x + "," + z;
  root.updateWorldMatrix(true, true);
  root.traverse((part) => {
    if (!part.isMesh) return;
    const p = part.geometry.getAttribute("position").clone();
    p.applyMatrix4(part.matrixWorld);
    const indices = part.geometry.index;
    const local = new Map();
    for (let i = 0; i < (indices?.count ?? p.count); i += 3) {
      const a = indices ? indices.getX(i) : i,
        b = indices ? indices.getX(i + 1) : i + 1,
        c = indices ? indices.getX(i + 2) : i + 2;
      const x0 = grid(Math.min(p.getX(a), p.getX(b), p.getX(c)));
      const x1 = grid(Math.max(p.getX(a), p.getX(b), p.getX(c)));
      const z0 = grid(Math.min(p.getZ(a), p.getZ(b), p.getZ(c)));
      const z1 = grid(Math.max(p.getZ(a), p.getZ(b), p.getZ(c)));
      if ((x1 - x0 + 1) * (z1 - z0 + 1) > 25) {
        large.push([p, [a, b, c]]);
        continue;
      }
      for (let x = x0; x <= x1; ++x)
        for (let z = z0; z <= z1; ++z) {
          const k = key(x, z);
          if (!local.has(k)) local.set(k, []);
          local.get(k).push(a, b, c);
        }
    }
    for (const [k, ids] of local) {
      if (!cells.has(k)) cells.set(k, []);
      cells.get(k).push([p, new Uint32Array(ids)]);
    }
  });
  const proxy = new T.Group();
  const a = new T.Vector3(),
    b = a.clone(),
    c = a.clone(),
    point = a.clone(),
    end = a.clone();
  proxy.raycast = ({ ray, near, far }, hits) => {
    const origin = ray.origin;
    if (
      !Number.isFinite(far) &&
      (ray.direction.x !== 0 || ray.direction.z !== 0)
    )
      throw Error("Expected vertical or bounded walk probe");
    ray.at(Number.isFinite(far) ? far : 0, end);
    const test = (list) => {
      for (const [p, ids] of list) {
        for (let i = 0; i < ids.length; i += 3) {
          a.fromBufferAttribute(p, ids[i]);
          b.fromBufferAttribute(p, ids[i + 1]);
          c.fromBufferAttribute(p, ids[i + 2]);
          if (!ray.intersectTriangle(a, b, c, false, point)) continue;
          const distance = origin.distanceTo(point);
          if (distance >= near && distance <= far)
            hits.push({
              distance,
              point: point.clone(),
              face: { normal: T.Triangle.getNormal(a, b, c, new T.Vector3()) },
            });
        }
      }
    };
    test(large);
    for (
      let x = grid(Math.min(origin.x, end.x));
      x <= grid(Math.max(origin.x, end.x));
      ++x
    )
      for (
        let z = grid(Math.min(origin.z, end.z));
        z <= grid(Math.max(origin.z, end.z));
        ++z
      )
        test(cells.get(key(x, z)) || []);
  };
  return proxy;
}

// Restore close-range source texture detail without decoding every atlas.
// Range requests use byte spans from the validated local GLB, never arbitrary URLs.
function streamAtlases(id, renderer, draw, signal) {
  const targets = [],
    loaded = new Map(),
    failed = new Set();
  let next = 0,
    queue = [],
    busy = false;
  const p = new T.Vector3(),
    dir = new T.Vector3(),
    d = new T.Vector3();
  function register(mesh, range) {
    if (!range) return;
    const pos = mesh.geometry.attributes.position;
    const samples = [];
    mesh.updateWorldMatrix(true, false);
    for (
      let i = 0;
      i < pos.count;
      i += Math.max(1, Math.ceil(pos.count / 768))
    ) {
      samples.push(
        new T.Vector3()
          .fromBufferAttribute(pos, i)
          .applyMatrix4(mesh.matrixWorld),
      );
    }
    targets.push({ mesh, range, samples, base: mesh.material.map });
  }
  function drop(t) {
    const tex = loaded.get(t);
    t.mesh.material.map = t.base;
    tex.dispose();
    tex.image.close();
    loaded.delete(t);
  }
  async function pump() {
    if (busy || signal.aborted) return;
    const t = queue.find((v) => !loaded.has(v) && !failed.has(v));
    if (!t) return;
    busy = true;
    try {
      const [start, size] = t.range;
      const response = await fetch("/file/" + id + "/sourceAtlas", {
        signal,
        headers: { Range: "bytes=" + start + "-" + (start + size - 1) },
      });
      if (response.status !== 206) {
        await response.body?.cancel();
        throw Error("Expected partial texture");
      }
      const bitmap = await createImageBitmap(await response.blob(), {
        colorSpaceConversion: "none",
      });
      if (signal.aborted || !queue.includes(t)) {
        bitmap.close();
        return;
      }
      const tex = new T.Texture(bitmap);
      tex.colorSpace = T.SRGBColorSpace;
      tex.flipY = false;
      tex.anisotropy = Math.min(12, renderer.capabilities.getMaxAnisotropy());
      tex.needsUpdate = true;
      loaded.set(t, tex);
      t.mesh.material.map = tex;
      draw();
    } catch (e) {
      if (!signal.aborted) {
        failed.add(t);
        console.warn("Kept the embedded texture for this material.", e.message);
      }
    } finally {
      busy = false;
      void pump();
    }
  }
  return {
    register,
    tick(camera, visible) {
      if (!targets.length || performance.now() < next) return;
      next = performance.now() + 500;
      const quality = document.getElementById("quality").value;
      const slots = visible
        ? quality === "Ultra"
          ? 3
          : quality === "High"
            ? 1
            : 0
        : 0;
      p.copy(camera.position);
      camera.getWorldDirection(dir);
      const choices = [];
      if (slots)
        for (const t of targets) {
          const [, length, w, h] = t.range;
          if (
            Math.max(w, h) > renderer.capabilities.maxTextureSize ||
            length <= 0 ||
            failed.has(t)
          )
            continue;
          let score = 0;
          for (const point of t.samples) {
            d.subVectors(point, p);
            const r = d.lengthSq();
            if (r > 360 || r < 0.1) continue;
            const c = d.dot(dir) / Math.sqrt(r);
            if (c > 0.64) score += (c - 0.63) / (1 + r);
          }
          if (score) choices.push([score * (loaded.has(t) ? 1.55 : 1), t]);
        }
      queue = choices
        .sort((a, b) => b[0] - a[0])
        .slice(0, slots)
        .map((pair) => pair[1]);
      for (const t of loaded.keys()) if (!queue.includes(t)) drop(t);
      void pump();
    },
    dispose() {
      queue = [];
      for (const t of loaded.keys()) drop(t);
    },
  };
}
