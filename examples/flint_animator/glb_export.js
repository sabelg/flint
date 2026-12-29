// Flint Animator — Real Binary glTF 2.0 (.glb) Exporter
// Pure ES module, zero external dependencies.

import { buildNinjaPartsMeshData, qNorm } from './rig.js';
import { evaluateClip } from './ik_timeline.js';

const GLB_MAGIC = 0x46546c67; // 'glTF'
const GLB_VERSION = 2;
const CHUNK_JSON = 0x4e4f534a; // 'JSON'
const CHUNK_BIN = 0x004e4942;  // 'BIN\0'

const COMPONENT_UNSIGNED_INT = 5125;
const COMPONENT_FLOAT = 5126;
const TARGET_ARRAY_BUFFER = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER = 34963;

class BinaryAccumulator {
  constructor() {
    this.chunks = [];
    this.byteLength = 0;
  }

  align4() {
    const rem = this.byteLength & 3;
    if (rem !== 0) {
      const pad = 4 - rem;
      this.chunks.push(new Uint8Array(pad));
      this.byteLength += pad;
    }
  }

  appendTypedArray(arr) {
    this.align4();
    const offset = this.byteLength;
    const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
    // Copy to avoid any shared-buffer aliasing
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    this.chunks.push(copy);
    this.byteLength += copy.byteLength;
    return { byteOffset: offset, byteLength: copy.byteLength };
  }

  finish() {
    this.align4();
    const out = new Uint8Array(this.byteLength);
    let pos = 0;
    for (let i = 0; i < this.chunks.length; i++) {
      out.set(this.chunks[i], pos);
      pos += this.chunks[i].byteLength;
    }
    return out;
  }
}

function computeVec3MinMax(floatArr) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < floatArr.length; i += 3) {
    const x = floatArr[i];
    const y = floatArr[i + 1];
    const z = floatArr[i + 2];
    if (x < min[0]) min[0] = x;
    if (y < min[1]) min[1] = y;
    if (z < min[2]) min[2] = z;
    if (x > max[0]) max[0] = x;
    if (y > max[1]) max[1] = y;
    if (z > max[2]) max[2] = z;
  }
  return { min, max };
}

/**
 * Bakes frames 0..clip.length with quaternion double-cover continuity and packs
 * the articulated 19-bone ninja skeleton, stylized meshes, katana prop, and
 * `animations[0]` TRS samplers/channels into a valid binary glTF 2.0 `.glb`.
 *
 * @param {object} rig
 * @param {object} clip
 * @returns {Uint8Array}
 */
export function exportClipToGLB(rig, clip) {
  const bin = new BinaryAccumulator();
  const bufferViews = [];
  const accessors = [];
  const materials = [];
  const materialCache = new Map();
  const meshes = [];
  const nodes = [];

  const addBufferView = (typedArr, target = undefined) => {
    const { byteOffset, byteLength } = bin.appendTypedArray(typedArr);
    const bv = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    bufferViews.push(bv);
    return bufferViews.length - 1;
  };

  const addAccessor = (typedArr, componentType, type, count, target = undefined, minMax = null) => {
    const bufferView = addBufferView(typedArr, target);
    const acc = { bufferView, byteOffset: 0, componentType, count, type };
    if (minMax) {
      acc.min = minMax.min;
      acc.max = minMax.max;
    }
    accessors.push(acc);
    return accessors.length - 1;
  };

  const getMaterialIndex = (roughness = 0.6, metallic = 0.1, emissive = 0) => {
    const r = Math.round(roughness * 100) / 100;
    const m = Math.round(metallic * 100) / 100;
    const e = Math.round(emissive * 100) / 100;
    const key = `${r}_${m}_${e}`;
    if (materialCache.has(key)) return materialCache.get(key);
    const mat = {
      name: `Mat_R${r}_M${m}_E${e}`,
      pbrMetallicRoughness: {
        baseColorFactor: [1, 1, 1, 1],
        metallicFactor: Math.min(1, Math.max(0, m)),
        roughnessFactor: Math.min(1, Math.max(0.04, r)),
      },
    };
    if (e > 0.05) {
      // Subtle cyan-tinted emissive boost for glowing visor / steel gleam
      const ef = Math.min(1, e * 0.55);
      mat.emissiveFactor = e > 0.5 ? [ef * 0.15, ef * 0.9, ef] : [ef * 0.5, ef * 0.5, ef * 0.5];
    }
    const idx = materials.length;
    materials.push(mat);
    materialCache.set(key, idx);
    return idx;
  };

  const buildPrimitive = (part) => {
    const vCount = part.positions.length / 3;
    const posAcc = addAccessor(
      part.positions,
      COMPONENT_FLOAT,
      'VEC3',
      vCount,
      TARGET_ARRAY_BUFFER,
      computeVec3MinMax(part.positions)
    );
    const nrmAcc = addAccessor(
      part.normals,
      COMPONENT_FLOAT,
      'VEC3',
      vCount,
      TARGET_ARRAY_BUFFER
    );
    const colAcc = addAccessor(
      part.colors,
      COMPONENT_FLOAT,
      'VEC3',
      vCount,
      TARGET_ARRAY_BUFFER
    );
    const idxAcc = addAccessor(
      part.indices,
      COMPONENT_UNSIGNED_INT,
      'SCALAR',
      part.indices.length,
      TARGET_ELEMENT_ARRAY_BUFFER
    );
    const material = getMaterialIndex(part.roughness, part.metallic, part.emissive);
    return {
      attributes: {
        POSITION: posAcc,
        NORMAL: nrmAcc,
        COLOR_0: colAcc,
      },
      indices: idxAcc,
      material,
    };
  };

  // Resolve mesh parts (use cached rig meshes or generate on demand)
  let bodyParts = rig.bodyParts;
  let propMesh = rig.propMesh;
  if (!bodyParts || !propMesh) {
    const built = buildNinjaPartsMeshData(rig);
    bodyParts = built.parts;
    propMesh = built.katana;
  }

  // Group geometry parts by boneIdx
  const partsByBone = new Map();
  for (let i = 0; i < bodyParts.length; i++) {
    const part = bodyParts[i];
    if (!partsByBone.has(part.boneIdx)) partsByBone.set(part.boneIdx, []);
    partsByBone.get(part.boneIdx).push(part);
  }

  // Build child lists for the 19-bone skeleton hierarchy
  const boneCount = rig.bones.length;
  const childrenMap = Array.from({ length: boneCount }, () => []);
  for (let i = 0; i < boneCount; i++) {
    const p = rig.bones[i].parent;
    if (p >= 0 && p < boneCount) {
      childrenMap[p].push(i);
    }
  }

  // Nodes 0..18: Skeleton joints with attached articulated meshes
  for (let i = 0; i < boneCount; i++) {
    const b = rig.bones[i];
    const node = {
      name: b.name,
      translation: [b.restLocalP[0], b.restLocalP[1], b.restLocalP[2]],
      rotation: [b.restLocalQ[0], b.restLocalQ[1], b.restLocalQ[2], b.restLocalQ[3]],
    };
    if (childrenMap[i].length > 0) {
      node.children = childrenMap[i];
    }
    const bParts = partsByBone.get(i);
    if (bParts && bParts.length > 0) {
      const primitives = bParts.map(buildPrimitive);
      const meshIdx = meshes.length;
      meshes.push({ name: `${b.name}_mesh`, primitives });
      node.mesh = meshIdx;
    }
    nodes.push(node);
  }

  // Node 19: Katana Prop (world-space animated so seamless hand-offs across spine/rightHand/leftHand work in every viewer!)
  const katanaNodeIdx = nodes.length;
  const katanaMeshIdx = meshes.length;
  meshes.push({
    name: 'Katana_mesh',
    primitives: [buildPrimitive(propMesh)],
  });
  nodes.push({
    name: 'Katana',
    mesh: katanaMeshIdx,
    translation: [0, 1, 0],
    rotation: [0, 0, 0, 1],
    scale: [1, 1, 1],
  });

  // ============================================================================
  // Bake Animation Frames 0..clip.length with Quaternion Double-Cover Continuity
  // ============================================================================
  const fps = clip.fps || 30;
  const totalFrames = Math.max(1, Math.round(clip.length || 30));
  const frameCount = totalFrames + 1;

  const times = new Float32Array(frameCount);
  const boneRotData = Array.from({ length: boneCount }, () => new Float32Array(frameCount * 4));
  const bonePosData = Array.from({ length: boneCount }, () => new Float32Array(frameCount * 3));
  const bonePosAnimated = new Array(boneCount).fill(false);
  bonePosAnimated[0] = true; // Always export hips root translation

  const katanaPosData = new Float32Array(frameCount * 3);
  const katanaRotData = new Float32Array(frameCount * 4);
  const katanaScaleData = new Float32Array(frameCount * 3);

  const prevBoneQ = new Array(boneCount).fill(null);
  let prevKatanaQ = null;

  for (let f = 0; f < frameCount; f++) {
    times[f] = f / fps;
    const pose = evaluateClip(rig, clip, f);

    for (let i = 0; i < boneCount; i++) {
      const lp = pose.localP[i];
      const rp = rig.bones[i].restLocalP;
      if (
        Math.abs(lp[0] - rp[0]) > 1e-5 ||
        Math.abs(lp[1] - rp[1]) > 1e-5 ||
        Math.abs(lp[2] - rp[2]) > 1e-5
      ) {
        bonePosAnimated[i] = true;
      }
      bonePosData[i][f * 3 + 0] = lp[0];
      bonePosData[i][f * 3 + 1] = lp[1];
      bonePosData[i][f * 3 + 2] = lp[2];

      // Quaternion double-cover continuity (dot < 0 => negate)
      let q = qNorm(pose.localQ[i]);
      if (prevBoneQ[i]) {
        const pq = prevBoneQ[i];
        const dot = pq[0] * q[0] + pq[1] * q[1] + pq[2] * q[2] + pq[3] * q[3];
        if (dot < 0) q = [-q[0], -q[1], -q[2], -q[3]];
      }
      prevBoneQ[i] = q;
      boneRotData[i][f * 4 + 0] = q[0];
      boneRotData[i][f * 4 + 1] = q[1];
      boneRotData[i][f * 4 + 2] = q[2];
      boneRotData[i][f * 4 + 3] = q[3];
    }

    // Katana world transform
    const kp = pose.prop.worldP;
    katanaPosData[f * 3 + 0] = kp[0];
    katanaPosData[f * 3 + 1] = kp[1];
    katanaPosData[f * 3 + 2] = kp[2];

    let kq = qNorm(pose.prop.worldQ);
    if (prevKatanaQ) {
      const dot = prevKatanaQ[0] * kq[0] + prevKatanaQ[1] * kq[1] + prevKatanaQ[2] * kq[2] + prevKatanaQ[3] * kq[3];
      if (dot < 0) kq = [-kq[0], -kq[1], -kq[2], -kq[3]];
    }
    prevKatanaQ = kq;
    katanaRotData[f * 4 + 0] = kq[0];
    katanaRotData[f * 4 + 1] = kq[1];
    katanaRotData[f * 4 + 2] = kq[2];
    katanaRotData[f * 4 + 3] = kq[3];

    const ks = pose.prop.visible ? 1 : 0;
    katanaScaleData[f * 3 + 0] = ks;
    katanaScaleData[f * 3 + 1] = ks;
    katanaScaleData[f * 3 + 2] = ks;
  }

  // Initialize Katana rest node TRS from frame 0
  nodes[katanaNodeIdx].translation = [katanaPosData[0], katanaPosData[1], katanaPosData[2]];
  nodes[katanaNodeIdx].rotation = [katanaRotData[0], katanaRotData[1], katanaRotData[2], katanaRotData[3]];
  nodes[katanaNodeIdx].scale = [katanaScaleData[0], katanaScaleData[1], katanaScaleData[2]];

  const timeAcc = addAccessor(times, COMPONENT_FLOAT, 'SCALAR', frameCount, undefined, {
    min: [times[0]],
    max: [times[frameCount - 1]],
  });

  const samplers = [];
  const channels = [];

  const addAnimChannel = (nodeIdx, path, dataArr, type) => {
    const outAcc = addAccessor(dataArr, COMPONENT_FLOAT, type, frameCount);
    const samplerIdx = samplers.length;
    samplers.push({ input: timeAcc, interpolation: 'LINEAR', output: outAcc });
    channels.push({ sampler: samplerIdx, target: { node: nodeIdx, path } });
  };

  for (let i = 0; i < boneCount; i++) {
    if (bonePosAnimated[i]) {
      addAnimChannel(i, 'translation', bonePosData[i], 'VEC3');
    }
    addAnimChannel(i, 'rotation', boneRotData[i], 'VEC4');
  }

  // Animate Katana prop node
  addAnimChannel(katanaNodeIdx, 'translation', katanaPosData, 'VEC3');
  addAnimChannel(katanaNodeIdx, 'rotation', katanaRotData, 'VEC4');
  addAnimChannel(katanaNodeIdx, 'scale', katanaScaleData, 'VEC3');

  // Finalize BIN buffer
  const binBytes = bin.finish();

  // Assemble glTF 2.0 JSON document
  const gltf = {
    asset: {
      version: '2.0',
      generator: 'Flint Animator (Pure WebGPU ES Module)',
    },
    scene: 0,
    scenes: [
      {
        name: clip.name || 'FlintNinja',
        nodes: [0, katanaNodeIdx],
      },
    ],
    nodes,
    materials,
    meshes,
    animations: [
      {
        name: clip.name || 'Animation',
        channels,
        samplers,
      },
    ],
    buffers: [
      {
        byteLength: binBytes.byteLength,
      },
    ],
    bufferViews,
    accessors,
  };

  // Encode JSON chunk padded to 4-byte boundary with spaces (0x20)
  const jsonStr = JSON.stringify(gltf);
  const rawJsonBytes = new TextEncoder().encode(jsonStr);
  const jsonPad = (4 - (rawJsonBytes.byteLength & 3)) & 3;
  const jsonChunkLen = rawJsonBytes.byteLength + jsonPad;

  const binChunkLen = binBytes.byteLength; // already 4-byte aligned
  const totalLength = 12 + 8 + jsonChunkLen + 8 + binChunkLen;

  const glb = new Uint8Array(totalLength);
  const dv = new DataView(glb.buffer);

  // 12-byte GLB header
  dv.setUint32(0, GLB_MAGIC, true);
  dv.setUint32(4, GLB_VERSION, true);
  dv.setUint32(8, totalLength, true);

  // Chunk 0: JSON
  dv.setUint32(12, jsonChunkLen, true);
  dv.setUint32(16, CHUNK_JSON, true);
  glb.set(rawJsonBytes, 20);
  for (let i = 0; i < jsonPad; i++) {
    glb[20 + rawJsonBytes.byteLength + i] = 0x20;
  }

  // Chunk 1: BIN
  const binHeaderOffset = 20 + jsonChunkLen;
  dv.setUint32(binHeaderOffset, binChunkLen, true);
  dv.setUint32(binHeaderOffset + 4, CHUNK_BIN, true);
  glb.set(binBytes, binHeaderOffset + 8);

  return glb;
}
