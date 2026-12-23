// Display-only environment for Studio. This graph is excluded from GLB and evidence layers.
import * as T from "three";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
export async function showroom({ stage, renderer, vehicle, draw, dispose }) {
  const hall = new T.Group(),
    bounds = [],
    batches = new Map(),
    unit = new T.BoxGeometry(),
    cars = [];
  hall.name = "Flint showroom";
  const sky = await new HDRLoader()
    .loadAsync("/three/dealer-v1/urban_street_04.hdr")
    .catch(() => new HDRLoader().loadAsync("/library/day.hdr"));
  sky.mapping = T.EquirectangularReflectionMapping;
  const finish = (color, roughness = 0.65, metalness = 0.02, extra = {}) =>
    new T.MeshStandardMaterial({
      color,
      roughness,
      metalness,
      side: T.DoubleSide,
      ...extra,
    });
  const frame = finish(0x262a2b, 0.31, 0.58),
    plaster = finish(0xe8e6dc),
    concrete = finish(0xb5b1a8),
    oak = finish(0xa56c42),
    honey = finish(0xbc875e),
    slate = finish(0x252d31),
    leather = finish(0x885134, 0.41),
    white = finish(0xf5f6f6, 0.34),
    steel = finish(0x8b9092, 0.27, 0.83);
  const windowPane = finish(0x9cc7d1, 0.055, 0.1, {
    transparent: true,
    opacity: 0.112,
    depthWrite: false,
  });
  const lamp = new T.MeshBasicMaterial({ color: new T.Color(6.1, 5.8, 5.35) }),
    gold = new T.MeshBasicMaterial({ color: new T.Color(3.5, 1.69, 0.64) });
  const box = (m, x, y, z, w, h, d, angle = 0) => {
    const dummy = new T.Object3D();
    dummy.scale.set(w, h, d);
    dummy.position.set(x, y, z);
    dummy.rotation.y = angle;
    dummy.updateMatrix();
    if (!batches.has(m)) batches.set(m, []);
    batches.get(m).push(dummy.matrix);
  };
  const block = (x, z, w, d) =>
    bounds.push([
      x - w / 2 - 0.24,
      x + w / 2 + 0.24,
      z - d / 2 - 0.24,
      z + d / 2 + 0.24,
    ]);
  const label = (name, x, y, z, w, h) => {
    const c = document.createElement("canvas");
    c.width = 1536;
    c.height = 256;
    const ctx = c.getContext("2d");
    ctx.font = "600 170px sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = "#fff";
    ctx.fillText(name, 768, 196, 1500);
    const t = new T.CanvasTexture(c);
    t.colorSpace = T.SRGBColorSpace;
    const mesh = new T.Mesh(
      new T.PlaneGeometry(w, h),
      new T.MeshBasicMaterial({
        map: t,
        color: new T.Color(2, 1.97, 1.79),
        transparent: true,
        depthWrite: false,
      }),
    );
    mesh.position.set(x, y, z);
    hall.add(mesh);
  };
  // Full-height structural glazing on three sides.
  for (const s of [-1, 1]) {
    box(slate, 12 * s, 5.42, 0, 0.19, 0.81, 21);
    box(frame, 12 * s, 0.235, 0, 0.22, 0.47, 21);
  }
  box(slate, 0, 5.421, 10, 24, 0.796, 0.29);
  box(plaster, 0, 5.76, 0, 27, 0.18, 23);
  for (const s of [-1, 1]) {
    box(windowPane, s * 12, 2.72, 0, 0.02, 5.51, 21);
    for (let j = -5; j <= 5; j++)
      box(frame, 12 * s, 2.7, j * 2, 0.132, 5.55, 0.089);
    for (const y of [0.12, 3.6, 5.31])
      box(frame, s * 12, y, 0, 0.169, 0.084, 21);
    for (const z of [-7.7, 0, 7.7]) {
      box(concrete, s * 9.6, 2.74, z, 0.56, 5.6, 0.61);
      box(steel, s * 9.6, 0.122, z, 0.59, 0.244, 0.64);
      block(s * 9.6, z, 0.63, 0.67);
    }
  }
  for (let j = -6; j <= 6; j++)
    box(frame, j * 2, 2.687, 10, 0.087, 5.67, 0.138);
  for (const y of [0.15, 3.59, 5.39]) box(frame, 0, y, 10, 24, 0.08, 0.144);
  box(windowPane, 0, 2.72, 10, 24, 5.46, 0.028);
  for (let j = -3; j <= 3; j++) {
    const x = j * 3.32;
    box(plaster, x, 5.473, 0, 0.265, 0.477, 21);
    for (let i = -2; i <= 2; i++) {
      box(frame, x + 1.5, 5.452, i * 4, 0.179, 0.141, 3.58);
      box(lamp, x + 1.5, 5.375, i * 4, 0.131, 0.015, 3.51);
    }
  }
  for (const s of [-1, 1])
    for (const j of [-1, 1]) {
      box(lamp, 2.16 * s, 4.72, j * 1.83, 0.096, 0.062, 3.67);
      box(frame, 2.16 * s, 4.763, j * 1.83, 0.125, 0.035, 3.67);
      box(lamp, 1.08 * s, 4.72, j * 3.66, 2.18, 0.062, 0.096);
      box(frame, 2.16 * s, 5.211, j * 3.66, 0.014, 1, 0.014);
    }
  // Reception wall, backlit oak fins, desk, customer seating and side offices.
  box(plaster, 0, 2.81, -10, 24, 5.62, 0.15);
  box(slate, -4.7, 2.71, -9.78, 10, 5.53, 0.27);
  for (let j = 0; j < 137; j++) {
    const x = -9.55 + j * 0.072;
    box(j % 5 === 0 ? honey : oak, x, 2.756, -9.596, 0.043, 5.51, 0.113);
  }
  box(slate, -4.61, 2.454, -9.47, 6.34, 2.137, 0.182);
  label("F L I N T", -4.61, 2.573, -9.361, 5.18, 1.05);
  box(gold, -4.61, 1.385, -9.44, 6.31, 0.026, 0.11);
  box(slate, -4.67, 0.511, -7.94, 5.31, 1.022, 0.958);
  box(white, -4.67, 0.603, -7.45, 5.356, 0.856, 0.065);
  box(oak, -4.67, 1.061, -7.94, 5.54, 0.08, 1.084);
  box(gold, -4.67, 0.166, -7.47, 5.27, 0.035, 0.12);
  block(-4.67, -7.94, 5.55, 1.08);
  for (const x of [-5.96, -3.69]) {
    box(frame, x, 1.279, -7.99, 0.041, 0.356, 0.061);
    box(slate, x, 1.456, -8, 0.667, 0.39, 0.052);
    box(steel, x, 1.12, -7.99, 0.32, 0.022, 0.189);
  }
  for (let j = 1; j < 12; j++) {
    box(frame, j, 1.567, -8.54, 0.055, 3.13, 0.1);
    box(windowPane, j - 0.5, 1.57, -8.54, 0.942, 3.13, 0.034);
  }
  box(slate, 6, 3.271, -9.25, 12, 0.261, 1.62);
  block(6, -9.28, 12, 1.5);
  for (const x of [2.6, 6.5]) {
    box(oak, x, 0.365, -6.94, 1.05, 0.053, 0.735);
    box(frame, x, 0.183, -6.94, 0.322, 0.366, 0.322);
    for (const s of [-1, 1]) {
      const a = x + 1.14 * s;
      box(leather, a, 0.38, -6.94, 0.82, 0.26, 1.04);
      box(leather, a + s * 0.38, 0.659, -6.94, 0.19, 0.739, 1.04);
      for (const dz of [-0.462, 0.462])
        box(leather, a, 0.596, -6.94, 0.792, 0.281, 0.118);
      box(frame, a, 0.129, -6.94, 0.593, 0.258, 0.81);
    }
    block(x, -6.94, 3.442, 1.04);
  }
  for (const [m, matrix] of batches) {
    const batch = new T.InstancedMesh(unit, m, matrix.length);
    matrix.forEach((a, i) => batch.setMatrixAt(i, a));
    batch.receiveShadow = true;
    hall.add(batch);
  }
  // Stock display variants share the reference geometry only. No captured
  // condition or vehicle identity follows a mesh into a background bay.
  const bins = new Map(),
    prepared = [];
  vehicle.root.updateMatrixWorld(true);
  for (const [n, p] of vehicle.parts) {
    if (
      !/Cab|bed|bumper|Grille|lights|Hood|Tailgate|Windshield|window|door|glass|mirror|wheel|tire|seat|Dashboard|frame|Wheel wells/.test(
        n,
      )
    )
      continue;
    for (const o of p.children) {
      if (!o.isMesh || o.material.map) continue;
      const mat = o.material,
        cat =
          mat === undefined
            ? "other"
            : mat.name === "Celestial silver study"
              ? "paint"
              : mat.transparent
                ? "glass"
                : mat.name === "Machined alloy"
                  ? "alloy"
                  : mat.name === "Tail lens"
                    ? "red"
                    : "trim";
      const g = o.geometry.clone();
      g.deleteAttribute("color");
      g.applyMatrix4(o.matrixWorld);
      if (!bins.has(cat)) bins.set(cat, []);
      bins.get(cat).push(g);
    }
  }
  for (const [name, items] of bins) {
    prepared.push([name, mergeGeometries(items)]);
    items.forEach((o) => o.dispose());
  }
  const mats = {
    glass: finish(0x1b262f, 0.112, 0.55),
    alloy: steel,
    trim: finish(0x17191d, 0.57),
    red: finish(0xa51b17, 0.26),
  };
  for (const [x, z, yaw, color] of [
    [-6.68, -0.87, 0.405, 0x702221],
    [6.35, -1.31, -0.52, 0x263745],
    [-6.21, 6.44, 2.65, 0xe0dfd9],
  ]) {
    const car = new T.Group();
    for (const [name, g] of prepared)
      car.add(new T.Mesh(g, mats[name] || finish(color, 0.24, 0.66)));
    const far = new T.Group();
    for (const mesh of car.children)
      if (
        mesh.geometry.attributes.position.count > 620 ||
        mesh.material === mats.glass
      )
        far.add(mesh.clone());
    const lod = new T.LOD();
    lod.addLevel(car, 0);
    lod.addLevel(far, 15, 0.08);
    lod.rotation.y = yaw;
    lod.position.set(x, 0, z);
    cars.push(lod);
    hall.add(lod);
    block(x, z, 4.13, 5.79);
  }
  const pad = new T.Mesh(new T.PlaneGeometry(28, 24), finish(0x888682));
  pad.rotation.x = -Math.PI / 2;
  hall.add(pad);
  const room = new T.Scene();
  room.background = sky;
  room.backgroundIntensity = 1.64;
  room.environment = sky;
  room.environmentIntensity = 0.74;
  room.add(hall, new T.HemisphereLight(0xf6fbff, 0xe7d4bd, 1.28));
  const pmrem = new T.PMREMGenerator(renderer);
  const probe = pmrem.fromScene(room, 0.018, 0.05, 60, {
    size: 256,
    position: new T.Vector3(0, 1.25, 0),
  });
  pmrem.dispose();
  hall.remove(pad);
  pad.geometry.dispose();
  pad.material.dispose();
  stage.add(hall);
  return {
    sky,
    probe,
    hall,
    bounds,
    cars,
    dispose() {
      stage.remove(hall);
      dispose(hall);
      hall.traverse((o) => {
        if (o.isInstancedMesh) o.dispose();
      });
      probe.dispose();
      sky.dispose();
    },
  };
}
