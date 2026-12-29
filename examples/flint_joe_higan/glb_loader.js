// Zero-dependency Binary glTF 2.0 (.glb) Parser & Exporter for Flint Pure-Mojo Busts

export async function loadFlintGlb(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
  }
  const buf = await resp.arrayBuffer();
  return parseGlbBuffer(buf);
}

export function parseGlbBuffer(arrayBuffer) {
  const dv = new DataView(arrayBuffer);
  if (dv.getUint32(0, true) !== 0x46546c67) {
    throw new Error("Invalid GLB magic header (expected 'glTF')");
  }
  const version = dv.getUint32(4, true);
  if (version !== 2) {
    throw new Error(`Unsupported glTF version ${version}`);
  }

  let off = 12;
  let gltf = null;
  let binOffset = 0;

  while (off + 8 <= arrayBuffer.byteLength) {
    const chunkLen = dv.getUint32(off, true);
    const chunkType = dv.getUint32(off + 4, true);
    off += 8;
    if (chunkType === 0x4e4f534a) {
      const jsonBytes = new Uint8Array(arrayBuffer, off, chunkLen);
      gltf = JSON.parse(new TextDecoder().decode(jsonBytes));
    } else if (chunkType === 0x004e4942) {
      binOffset = off;
    }
    off += chunkLen;
  }

  if (!gltf || !gltf.meshes || gltf.meshes.length === 0) {
    throw new Error("GLB contains no meshes");
  }

  const readAccessor = (accIdx) => {
    const acc = gltf.accessors[accIdx];
    const bv = gltf.bufferViews[acc.bufferView];
    const byteStart = binOffset + (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const comps = acc.type === "SCALAR" ? 1 : acc.type === "VEC2" ? 2 : acc.type === "VEC3" ? 3 : 4;
    const count = acc.count * comps;
    if (acc.componentType === 5126) {
      return new Float32Array(arrayBuffer, byteStart, count);
    }
    if (acc.componentType === 5125) {
      return new Uint32Array(arrayBuffer, byteStart, count);
    }
    if (acc.componentType === 5123) {
      const u16 = new Uint16Array(arrayBuffer, byteStart, count);
      const u32 = new Uint32Array(count);
      for (let i = 0; i < count; i++) u32[i] = u16[i];
      return u32;
    }
    throw new Error(`Unsupported accessor componentType ${acc.componentType}`);
  };

  const parts = [];
  let totalVerts = 0;
  let totalTris = 0;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  const mesh = gltf.meshes[0];
  for (let p = 0; p < mesh.primitives.length; p++) {
    const prim = mesh.primitives[p];
    const pos = readAccessor(prim.attributes.POSITION);
    const nrm = readAccessor(prim.attributes.NORMAL);
    const uv = readAccessor(prim.attributes.TEXCOORD_0);
    const col = readAccessor(prim.attributes.COLOR_0);
    const indices = readAccessor(prim.indices);
    const nv = pos.length / 3;
    const nt = indices.length / 3;
    totalVerts += nv;
    totalTris += nt;

    // Interleave: pos(3) + nrm(3) + uv(2) + col(4) = 12 floats (48 bytes/vert)
    const interleaved = new Float32Array(nv * 12);
    for (let i = 0; i < nv; i++) {
      const x = pos[i * 3 + 0];
      const y = pos[i * 3 + 1];
      const z = pos[i * 3 + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;

      const o = i * 12;
      interleaved[o + 0] = x;
      interleaved[o + 1] = y;
      interleaved[o + 2] = z;
      interleaved[o + 3] = nrm[i * 3 + 0];
      interleaved[o + 4] = nrm[i * 3 + 1];
      interleaved[o + 5] = nrm[i * 3 + 2];
      interleaved[o + 6] = uv[i * 2 + 0];
      interleaved[o + 7] = uv[i * 2 + 1];
      interleaved[o + 8] = col[i * 4 + 0];
      interleaved[o + 9] = col[i * 4 + 1];
      interleaved[o + 10] = col[i * 4 + 2];
      interleaved[o + 11] = col[i * 4 + 3];
    }

    const mat = gltf.materials && gltf.materials[prim.material] ? gltf.materials[prim.material] : null;
    const roughness = mat && mat.pbrMetallicRoughness ? (mat.pbrMetallicRoughness.roughnessFactor ?? 0.55) : 0.55;
    const partId = prim.extras && prim.extras.part_id !== undefined ? prim.extras.part_id : p;
    const name = (prim.extras && prim.extras.part_name) || (mat && mat.name) || `part_${p}`;

    parts.push({
      partId,
      name,
      roughness,
      vertCount: nv,
      triCount: nt,
      interleaved,
      pos,
      nrm,
      uv,
      col,
      indices,
      visible: true,
    });
  }

  return {
    rawGlb: arrayBuffer,
    parts,
    totalVerts,
    totalTris,
    bounds: {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5],
      size: [maxX - minX, maxY - minY, maxZ - minZ],
    },
  };
}

export function exportVisibleObj(model) {
  let out = "# Flint Engine v5 — Joe Higan Stylized 3D Bust (.obj export)\n";
  let vOff = 1;
  for (const part of model.parts) {
    if (!part.visible) continue;
    out += `g ${part.name}\n`;
    for (let i = 0; i < part.vertCount; i++) {
      const p3 = i * 3;
      const c4 = i * 4;
      out += `v ${part.pos[p3].toFixed(5)} ${part.pos[p3 + 1].toFixed(5)} ${part.pos[p3 + 2].toFixed(5)} ${part.col[c4].toFixed(4)} ${part.col[c4 + 1].toFixed(4)} ${part.col[c4 + 2].toFixed(4)}\n`;
    }
    for (let i = 0; i < part.vertCount; i++) {
      const p3 = i * 3;
      out += `vn ${part.nrm[p3].toFixed(5)} ${part.nrm[p3 + 1].toFixed(5)} ${part.nrm[p3 + 2].toFixed(5)}\n`;
    }
    for (let t = 0; t < part.triCount; t++) {
      const a = part.indices[t * 3 + 0] + vOff;
      const b = part.indices[t * 3 + 1] + vOff;
      const c = part.indices[t * 3 + 2] + vOff;
      out += `f ${a}//${a} ${b}//${b} ${c}//${c}\n`;
    }
    vOff += part.vertCount;
  }
  return out;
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
