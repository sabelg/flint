// Consume the original Flint Mojo/WASM geometry and texture ABI used by Nature Villa.
import * as T from "three";

async function materials() {
  const r = await fetch("/library/villa.wasm");
  const {
    instance: { exports: w },
  } = await WebAssembly.instantiate(await r.arrayBuffer(), {
    env: window.flintWasmMathImports(),
  });
  const state = (Number(w.__heap_base.value) + 63) & ~63;
  const end = state + w.flint_nv_state_size() + 65536;
  if (end > w.memory.buffer.byteLength)
    w.memory.grow(Math.ceil((end - w.memory.buffer.byteLength) / 65536));
  w.flint_nv_init(state);

  const maps = new Map();
  function texture(i) {
    if (maps.has(i)) return maps.get(i);
    const n = w.flint_nv_gen_texture(state, i);
    const bytes = new Uint8Array(
      w.memory.buffer,
      w.flint_nv_tex_ptr(state),
      n * n * 4,
    ).slice();
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = n;
    canvas
      .getContext("2d")
      .putImageData(
        new ImageData(new Uint8ClampedArray(bytes.buffer), n, n),
        0,
        0,
      );
    const t = new T.CanvasTexture(canvas);
    t.flipY = false;
    t.wrapS = t.wrapT = T.RepeatWrapping;
    if ([0, 3, 6, 9, 12, 15, 19, 22].includes(i))
      t.colorSpace = T.SRGBColorSpace;
    maps.set(i, t);
    return t;
  }
  return { w, state, texture };
}
export async function vegetationMaps() {
  const { texture } = await materials();
  return { leaf: texture(15), bark: texture(19), normal: texture(20) };
}
export async function villa() {
  const { w, state, texture } = await materials();
  const group = new T.Group();
  const names = [
    "Brick",
    "Stucco",
    "Timber",
    "Steel",
    "Stone",
    "Street",
    "Fabric",
    "Glass",
    "Bark",
    "Foliage · shade",
    "Foliage · sun",
    "Lighting",
    "Decor",
  ];
  const base = [0, 6, 3, -1, 9, 12, 22, -1, 19, 15, 15, -1, -1];
  const tint = [
    [1.02, 0.81, 0.89],
    [1.1, 1.07, 1.04],
    [1.04, 0.96, 0.9],
    [0.037, 0.041, 0.044],
    [1, 0.98, 0.94],
    [1.24, 1.16, 1.06],
    [0.84, 0.8, 0.73],
    [0.29, 0.25, 0.22],
    [1.02, 0.96, 0.89],
    [0.44, 0.31, 0.24],
    [0.92, 0.58, 0.36],
    [1, 0.88, 0.65],
    [0.76, 0.44, 0.28],
  ];
  for (let i = 0; i < names.length; i++) {
    const n = w.flint_nv_build_mesh(state, i);
    const g = new T.BufferGeometry();
    for (const [name, slot, size] of [
      ["position", "pos", 3],
      ["normal", "norm", 3],
      ["uv", "uv", 2],
      ["uv1", "uv1", 2],
    ]) {
      const pointer = w["flint_nv_static_" + slot + "_ptr"];
      if (pointer)
        g.setAttribute(
          name,
          new T.BufferAttribute(
            new Float32Array(w.memory.buffer, pointer(state), n * size).slice(),
            size,
          ),
        );
    }
    g.setAttribute(
      "color",
      new T.BufferAttribute(
        new Uint8Array(
          w.memory.buffer,
          w.flint_nv_static_rgba_ptr(state),
          n * 4,
        ).slice(),
        4,
        true,
      ),
    );
    g.setIndex(
      new T.BufferAttribute(
        new Uint32Array(
          w.memory.buffer,
          w.flint_nv_static_idx_ptr(state),
          w.flint_nv_static_idx_count(state),
        ).slice(),
        1,
      ),
    );
    const m = new T.MeshPhysicalMaterial({
      vertexColors: true,
      color: new T.Color(...tint[i]),
      roughness: [
        0.85, 0.88, 0.58, 0.34, 0.88, 0.85, 0.92, 0.04, 0.92, 0.99, 0.92, 0.2,
        0.42,
      ][i],
    });
    const first = base[i];
    if (first >= 0) {
      m.map = texture(first);
      m.normalMap = texture(first + 1);
      m.roughnessMap = texture(first + 2);
      if ([0, 1, 2, 4, 6].includes(i) && g.hasAttribute("uv1")) {
        m.lightMap = texture(18);
        m.lightMap.channel = 1;
        m.lightMapIntensity = 0.17;
      }
    }
    if (i === 2 || i === 3) m.clearcoat = 0.22;
    if (i === 3) m.metalness = 0.78;
    if (i === 7)
      Object.assign(m, {
        transparent: true,
        opacity: 0.21,
        depthWrite: false,
        side: T.DoubleSide,
        clearcoat: 1,
      });
    if (i === 9 || i === 10)
      Object.assign(m, { alphaTest: 0.42, side: T.DoubleSide });
    if (i === 11) m.emissive.setRGB(2.15, 1.63, 1.0);
    const mesh = new T.Mesh(g, m);
    mesh.name = names[i];
    group.add(mesh);
  }
  w.flint_nv_step(state, 0, 0, 0, 0, 0, 0, 0, 16 / 9);
  const camera = new Float32Array(
    w.memory.buffer,
    w.flint_nv_camera_ptr(state),
    32,
  );
  group.userData.street = Array.from(camera.slice(16, 29));
  return group;
}
