// Zero-dependency Skinned Binary glTF 2.0 (.glb) Loader for Flint Character Studio

export async function loadSkinnedGlb(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
  const buf = await resp.arrayBuffer();
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error("Invalid GLB magic header");

  let off = 12;
  let gltf = null;
  let binOffset = 0;
  while (off + 8 <= buf.byteLength) {
    const len = dv.getUint32(off, true);
    const type = dv.getUint32(off + 4, true);
    off += 8;
    if (type === 0x4e4f534a) {
      gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, off, len)));
    } else if (type === 0x004e4942) {
      binOffset = off;
    }
    off += len;
  }

  const readAcc = (idx) => {
    const acc = gltf.accessors[idx];
    const bv = gltf.bufferViews[acc.bufferView];
    const start = binOffset + (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const comps = acc.type === "SCALAR" ? 1 : acc.type === "VEC2" ? 2 : acc.type === "VEC3" ? 3 : 4;
    const n = acc.count * comps;
    if (acc.componentType === 5126) return new Float32Array(buf, start, n);
    if (acc.componentType === 5125) return new Uint32Array(buf, start, n);
    if (acc.componentType === 5121) return new Uint8Array(buf, start, n);
    if (acc.componentType === 5123) return new Uint16Array(buf, start, n);
    throw new Error(`Unsupported componentType ${acc.componentType}`);
  };

  const parts = [];
  let totalVerts = 0;
  let totalTris = 0;

  for (let p = 0; p < gltf.meshes[0].primitives.length; p++) {
    const prim = gltf.meshes[0].primitives[p];
    const pos = readAcc(prim.attributes.POSITION);
    const nrm = readAcc(prim.attributes.NORMAL);
    const uv = readAcc(prim.attributes.TEXCOORD_0);
    const col = readAcc(prim.attributes.COLOR_0);
    const jnt = readAcc(prim.attributes.JOINTS_0);
    const wgt = readAcc(prim.attributes.WEIGHTS_0);
    const indices = readAcc(prim.indices);

    const nv = pos.length / 3;
    const nt = indices.length / 3;
    totalVerts += nv;
    totalTris += nt;

    // Interleave: pos(3) + nrm(3) + uv(2) + col(4) + joints(4) + weights(4) = 20 floats (80 B/vert)
    const interleaved = new Float32Array(nv * 20);
    for (let i = 0; i < nv; i++) {
      const o = i * 20;
      interleaved[o + 0] = pos[i * 3 + 0];
      interleaved[o + 1] = pos[i * 3 + 1];
      interleaved[o + 2] = pos[i * 3 + 2];
      interleaved[o + 3] = nrm[i * 3 + 0];
      interleaved[o + 4] = nrm[i * 3 + 1];
      interleaved[o + 5] = nrm[i * 3 + 2];
      interleaved[o + 6] = uv[i * 2 + 0];
      interleaved[o + 7] = uv[i * 2 + 1];
      interleaved[o + 8] = col[i * 4 + 0];
      interleaved[o + 9] = col[i * 4 + 1];
      interleaved[o + 10] = col[i * 4 + 2];
      interleaved[o + 11] = col[i * 4 + 3];
      interleaved[o + 12] = jnt[i * 4 + 0];
      interleaved[o + 13] = jnt[i * 4 + 1];
      interleaved[o + 14] = jnt[i * 4 + 2];
      interleaved[o + 15] = jnt[i * 4 + 3];
      interleaved[o + 16] = wgt[i * 4 + 0];
      interleaved[o + 17] = wgt[i * 4 + 1];
      interleaved[o + 18] = wgt[i * 4 + 2];
      interleaved[o + 19] = wgt[i * 4 + 3];
    }

    const mat = gltf.materials[prim.material] || {};
    const pbr = mat.pbrMetallicRoughness || {};
    const partId = prim.extras?.part_id ?? p;
    const name = prim.extras?.part_name || mat.name || `Part ${p}`;

    parts.push({
      partId,
      name,
      roughness: pbr.roughnessFactor ?? 0.5,
      metallic: pbr.metallicFactor ?? 0.05,
      vertCount: nv,
      triCount: nt,
      interleaved,
      indices,
      visible: true,
    });
  }

  return { rawGlb: buf, parts, totalVerts, totalTris };
}

export function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
