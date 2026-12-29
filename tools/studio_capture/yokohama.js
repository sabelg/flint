// Decode the PLATEAU chunk layout from Flint gallery 54601db and platform 6ca069f.
import * as T from "three";
export async function yokohama(progress) {
  const manifest = await (await fetch("/plateau/manifest.json")).json();
  const root = new T.Group(),
    parts = [],
    textures = new Map();
  const loader = new T.TextureLoader();
  let cursor = 0,
    count = 0;
  async function read() {
    while (cursor < manifest.chunks.length) {
      const index = cursor++,
        chunk = manifest.chunks[index];
      const buffer = await (await fetch("/plateau/" + chunk.bin)).arrayBuffer();
      const [nv, ni] = new Uint32Array(buffer, 0, 2);
      if (nv !== chunk.nv || ni !== chunk.ni)
        throw Error("Unexpected PLATEAU geometry");
      const g = new T.BufferGeometry();
      const vertices = new T.InterleavedBuffer(
        new Float32Array(buffer, 8, nv * 8),
        8,
      );
      for (const [key, n, offset] of [
        ["position", 3, 0],
        ["normal", 3, 3],
        ["uv", 2, 6],
      ])
        g.setAttribute(
          key,
          new T.InterleavedBufferAttribute(vertices, n, offset),
        );
      g.setIndex(
        new T.BufferAttribute(new Uint32Array(buffer, 8 + nv * 32, ni), 1),
      );
      const m = new T.MeshStandardMaterial({
        roughness: 0.91,
        side: T.DoubleSide,
      });
      if (chunk.tex) {
        if (!textures.has(chunk.tex))
          textures.set(chunk.tex, loader.loadAsync("/plateau/" + chunk.tex));
        m.map = await textures.get(chunk.tex);
        m.map.flipY = false;
        m.map.colorSpace = T.SRGBColorSpace;
      } else if (chunk.bcf) m.color.fromArray(chunk.bcf);
      const mesh = new T.Mesh(g, m);
      mesh.name = chunk.src + " · " + index;
      parts[index] = mesh;
      progress(++count, manifest.chunks.length);
    }
  }
  await Promise.all(Array.from({ length: 6 }, read));
  root.add(...parts);
  root.userData.attribution = manifest.attribution;
  return root;
}
