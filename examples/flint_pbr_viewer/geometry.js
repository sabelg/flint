/* ==========================================================================
 * Flint PBR Viewer — Geometry & Binary glTF 2.0 (.glb) Codec
 * Pure-JS, zero-dependency module exposed as `window.FlintGeo`.
 *
 * Canonical Interleaved Vertex Layout (12 floats = 48 bytes / vertex):
 *   0..2  : pos     (vec3<f32>)
 *   3..5  : normal  (vec3<f32>, unit length)
 *   6..7  : uv      (vec2<f32>)
 *   8..11 : tangent (vec4<f32>, xyz = unit tangent, w = handedness +1/-1)
 * ========================================================================== */
(function (root) {
  'use strict';

  const VERTEX_STRIDE_FLOATS = 12;
  const VERTEX_STRIDE_BYTES = 48;
  const TAU = Math.PI * 2.0;

  // ------------------------------------------------------------------------
  // Vector & Matrix Math Helpers
  // ------------------------------------------------------------------------
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(edge0, edge1, x) {
    const t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function vec3Normalize(x, y, z, fx, fy, fz) {
    const len = Math.hypot(x, y, z);
    if (len > 1e-10) {
      const inv = 1.0 / len;
      return [x * inv, y * inv, z * inv];
    }
    return [fx !== undefined ? fx : 0.0, fy !== undefined ? fy : 1.0, fz !== undefined ? fz : 0.0];
  }

  function vec3Cross(ax, ay, az, bx, by, bz) {
    return [
      ay * bz - az * by,
      az * bx - ax * bz,
      ax * by - ay * bx
    ];
  }

  function vec3Dot(ax, ay, az, bx, by, bz) {
    return ax * bx + ay * by + az * bz;
  }

  function mat4Identity() {
    const m = new Float64Array(16);
    m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
    return m;
  }

  function mat4Multiply(a, b) {
    const out = new Float64Array(16);
    for (let col = 0; col < 4; col++) {
      const b0 = b[col * 4 + 0];
      const b1 = b[col * 4 + 1];
      const b2 = b[col * 4 + 2];
      const b3 = b[col * 4 + 3];
      out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function mat4FromTRS(t, q, s) {
    const tx = t ? t[0] : 0, ty = t ? t[1] : 0, tz = t ? t[2] : 0;
    const qx = q ? q[0] : 0, qy = q ? q[1] : 0, qz = q ? q[2] : 0, qw = q ? q[3] : 1;
    const sx = s ? s[0] : 1, sy = s ? s[1] : 1, sz = s ? s[2] : 1;

    const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const xx = qx * x2, xy = qx * y2, xz = qx * z2;
    const yy = qy * y2, yz = qy * z2, zz = qz * z2;
    const wx = qw * x2, wy = qw * y2, wz = qw * z2;

    const m = new Float64Array(16);
    m[0] = (1 - (yy + zz)) * sx;
    m[1] = (xy + wz) * sx;
    m[2] = (xz - wy) * sx;
    m[3] = 0;

    m[4] = (xy - wz) * sy;
    m[5] = (1 - (xx + zz)) * sy;
    m[6] = (yz + wx) * sy;
    m[7] = 0;

    m[8] = (xz + wy) * sz;
    m[9] = (yz - wx) * sz;
    m[10] = (1 - (xx + yy)) * sz;
    m[11] = 0;

    m[12] = tx;
    m[13] = ty;
    m[14] = tz;
    m[15] = 1;
    return m;
  }

  function mat3NormalFromMat4(m) {
    const a00 = m[0], a01 = m[1], a02 = m[2];
    const a10 = m[4], a11 = m[5], a12 = m[6];
    const a20 = m[8], a21 = m[9], a22 = m[10];

    const c00 = a11 * a22 - a12 * a21;
    const c01 = -(a10 * a22 - a12 * a20);
    const c02 = a10 * a21 - a11 * a20;

    const c10 = -(a01 * a22 - a02 * a21);
    const c11 = a00 * a22 - a02 * a20;
    const c12 = -(a00 * a21 - a01 * a20);

    const c20 = a01 * a12 - a02 * a11;
    const c21 = -(a00 * a12 - a02 * a10);
    const c22 = a00 * a11 - a01 * a10;

    const det = a00 * c00 + a01 * c01 + a02 * c02;
    const invDet = Math.abs(det) > 1e-12 ? 1.0 / det : 1.0;

    // Column-major inverse transpose of upper 3x3
    return {
      det: det,
      m: new Float64Array([
        c00 * invDet, c01 * invDet, c02 * invDet,
        c10 * invDet, c11 * invDet, c12 * invDet,
        c20 * invDet, c21 * invDet, c22 * invDet
      ])
    };
  }

  function orthonormalFallbackTangent(nx, ny, nz, px, py, pz, axis) {
    // Prefer azimuthal tangent around specified axis so brushed metal forms crisp circular highlights
    let tx = 0, ty = 0, tz = 0;
    if (axis === 'z') {
      tx = -py; ty = px; tz = 0.0;
    } else if (axis === 'x') {
      tx = 0.0; ty = -pz; tz = py;
    } else {
      // Default azimuthal around Y axis
      tx = -pz; ty = 0.0; tz = px;
    }

    // Project orthogonal to N
    let dotNT = nx * tx + ny * ty + nz * tz;
    tx -= nx * dotNT;
    ty -= ny * dotNT;
    tz -= nz * dotNT;
    let len = Math.hypot(tx, ty, tz);

    if (len < 1e-6) {
      // Pole fallback: pick least-aligned cardinal axis
      const ax = Math.abs(nx) < 0.9 ? 1.0 : 0.0;
      const ay = Math.abs(nx) < 0.9 ? 0.0 : 1.0;
      const az = 0.0;
      tx = ny * az - nz * ay;
      ty = nz * ax - nx * az;
      tz = nx * ay - ny * ax;
      len = Math.hypot(tx, ty, tz);
    }

    const inv = len > 1e-10 ? 1.0 / len : 1.0;
    return [tx * inv, ty * inv, tz * inv, 1.0];
  }

  // ------------------------------------------------------------------------
  // Canonical Mesh Part Finalizer (12 floats = 48 bytes / vertex)
  // ------------------------------------------------------------------------
  function finalizeMeshPart(name, partId, positions, normals, uvs, indices, materialPreset, options) {
    const opts = options || {};
    const vertexCount = Math.floor(positions.length / 3);
    const idxArray = indices instanceof Uint32Array ? indices : new Uint32Array(indices);
    const triCount = Math.floor(idxArray.length / 3);

    // 1. Positions
    const pos = positions instanceof Float32Array ? positions : new Float32Array(positions);

    // 2. Smooth area-weighted normals if missing/empty
    let nrm;
    if (normals && normals.length === vertexCount * 3) {
      nrm = new Float32Array(normals.length);
      for (let i = 0; i < vertexCount; i++) {
        const i3 = i * 3;
        const u = vec3Normalize(normals[i3], normals[i3 + 1], normals[i3 + 2], 0, 1, 0);
        nrm[i3] = u[0];
        nrm[i3 + 1] = u[1];
        nrm[i3 + 2] = u[2];
      }
    } else {
      nrm = new Float32Array(vertexCount * 3);
      for (let t = 0; t < triCount; t++) {
        const i0 = idxArray[t * 3 + 0];
        const i1 = idxArray[t * 3 + 1];
        const i2 = idxArray[t * 3 + 2];
        if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) continue;
        const p0x = pos[i0 * 3], p0y = pos[i0 * 3 + 1], p0z = pos[i0 * 3 + 2];
        const e1x = pos[i1 * 3] - p0x, e1y = pos[i1 * 3 + 1] - p0y, e1z = pos[i1 * 3 + 2] - p0z;
        const e2x = pos[i2 * 3] - p0x, e2y = pos[i2 * 3 + 1] - p0y, e2z = pos[i2 * 3 + 2] - p0z;
        // Area-weighted unnormalized cross product
        const cx = e1y * e2z - e1z * e2y;
        const cy = e1z * e2x - e1x * e2z;
        const cz = e1x * e2y - e1y * e2x;
        nrm[i0 * 3] += cx; nrm[i0 * 3 + 1] += cy; nrm[i0 * 3 + 2] += cz;
        nrm[i1 * 3] += cx; nrm[i1 * 3 + 1] += cy; nrm[i1 * 3 + 2] += cz;
        nrm[i2 * 3] += cx; nrm[i2 * 3 + 1] += cy; nrm[i2 * 3 + 2] += cz;
      }
      for (let i = 0; i < vertexCount; i++) {
        const i3 = i * 3;
        const u = vec3Normalize(nrm[i3], nrm[i3 + 1], nrm[i3 + 2], 0, 1, 0);
        nrm[i3] = u[0];
        nrm[i3 + 1] = u[1];
        nrm[i3 + 2] = u[2];
      }
    }

    // 3. UVs (spherical/cylindrical fallback if missing)
    let uv;
    if (uvs && uvs.length === vertexCount * 2) {
      uv = uvs instanceof Float32Array ? uvs : new Float32Array(uvs);
    } else {
      uv = new Float32Array(vertexCount * 2);
      for (let i = 0; i < vertexCount; i++) {
        const px = pos[i * 3], py = pos[i * 3 + 1], pz = pos[i * 3 + 2];
        const r = Math.hypot(px, py, pz) || 1.0;
        uv[i * 2] = 0.5 + Math.atan2(pz, px) / TAU;
        uv[i * 2 + 1] = 0.5 - Math.asin(clamp(py / r, -1.0, 1.0)) / Math.PI;
      }
    }

    // 4. Tangents (vec4: xyz = unit orthogonal tangent, w = handedness +1/-1)
    const tan = new Float32Array(vertexCount * 4);
    const tangentAxis = opts.tangentAxis || 'y';

    if (opts.tangents && opts.tangents.length === vertexCount * 4) {
      // Explicit tangents supplied (e.g. glTF TANGENT or custom azimuthal brushed field)
      const src = opts.tangents;
      for (let i = 0; i < vertexCount; i++) {
        const i3 = i * 3;
        const i4 = i * 4;
        const nx = nrm[i3], ny = nrm[i3 + 1], nz = nrm[i3 + 2];
        let tx = src[i4], ty = src[i4 + 1], tz = src[i4 + 2];
        const tw = src[i4 + 3] < 0 ? -1.0 : 1.0;
        // Gram-Schmidt orthogonalize
        const d = nx * tx + ny * ty + nz * tz;
        tx -= nx * d; ty -= ny * d; tz -= nz * d;
        const len = Math.hypot(tx, ty, tz);
        if (len > 1e-6) {
          const inv = 1.0 / len;
          tan[i4] = tx * inv;
          tan[i4 + 1] = ty * inv;
          tan[i4 + 2] = tz * inv;
          tan[i4 + 3] = tw;
        } else {
          const fb = orthonormalFallbackTangent(nx, ny, nz, pos[i3], pos[i3 + 1], pos[i3 + 2], tangentAxis);
          tan[i4] = fb[0]; tan[i4 + 1] = fb[1]; tan[i4 + 2] = fb[2]; tan[i4 + 3] = fb[3];
        }
      }
    } else if (opts.tangentMode === 'azimuthal') {
      const cx = opts.tangentCenter ? opts.tangentCenter[0] : 0.0;
      const cy = opts.tangentCenter ? opts.tangentCenter[1] : 0.0;
      const cz = opts.tangentCenter ? opts.tangentCenter[2] : 0.0;
      for (let i = 0; i < vertexCount; i++) {
        const i3 = i * 3;
        const i4 = i * 4;
        const fb = orthonormalFallbackTangent(
          nrm[i3], nrm[i3 + 1], nrm[i3 + 2],
          pos[i3] - cx, pos[i3 + 1] - cy, pos[i3 + 2] - cz,
          tangentAxis
        );
        tan[i4] = fb[0]; tan[i4 + 1] = fb[1]; tan[i4 + 2] = fb[2]; tan[i4 + 3] = fb[3];
      }
    } else {
      // Lengyel UV-gradient tangent accumulation with azimuthal Gram-Schmidt fallback
      const tan1 = new Float64Array(vertexCount * 3);
      const tan2 = new Float64Array(vertexCount * 3);

      for (let t = 0; t < triCount; t++) {
        const i0 = idxArray[t * 3 + 0];
        const i1 = idxArray[t * 3 + 1];
        const i2 = idxArray[t * 3 + 2];
        if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) continue;

        const x1 = pos[i1 * 3] - pos[i0 * 3];
        const y1 = pos[i1 * 3 + 1] - pos[i0 * 3 + 1];
        const z1 = pos[i1 * 3 + 2] - pos[i0 * 3 + 2];

        const x2 = pos[i2 * 3] - pos[i0 * 3];
        const y2 = pos[i2 * 3 + 1] - pos[i0 * 3 + 1];
        const z2 = pos[i2 * 3 + 2] - pos[i0 * 3 + 2];

        const s1 = uv[i1 * 2] - uv[i0 * 2];
        const t1 = uv[i1 * 2 + 1] - uv[i0 * 2 + 1];
        const s2 = uv[i2 * 2] - uv[i0 * 2];
        const t2 = uv[i2 * 2 + 1] - uv[i0 * 2 + 1];

        const denom = s1 * t2 - s2 * t1;
        if (Math.abs(denom) < 1e-10) continue;
        const r = 1.0 / denom;

        const sx = (t2 * x1 - t1 * x2) * r;
        const sy = (t2 * y1 - t1 * y2) * r;
        const sz = (t2 * z1 - t1 * z2) * r;

        const tx = (s1 * x2 - s2 * x1) * r;
        const ty = (s1 * y2 - s2 * y1) * r;
        const tz = (s1 * z2 - s2 * z1) * r;

        tan1[i0 * 3] += sx; tan1[i0 * 3 + 1] += sy; tan1[i0 * 3 + 2] += sz;
        tan1[i1 * 3] += sx; tan1[i1 * 3 + 1] += sy; tan1[i1 * 3 + 2] += sz;
        tan1[i2 * 3] += sx; tan1[i2 * 3 + 1] += sy; tan1[i2 * 3 + 2] += sz;

        tan2[i0 * 3] += tx; tan2[i0 * 3 + 1] += ty; tan2[i0 * 3 + 2] += tz;
        tan2[i1 * 3] += tx; tan2[i1 * 3 + 1] += ty; tan2[i1 * 3 + 2] += tz;
        tan2[i2 * 3] += tx; tan2[i2 * 3 + 1] += ty; tan2[i2 * 3 + 2] += tz;
      }

      for (let i = 0; i < vertexCount; i++) {
        const i3 = i * 3;
        const i4 = i * 4;
        const nx = nrm[i3], ny = nrm[i3 + 1], nz = nrm[i3 + 2];
        let tx = tan1[i3], ty = tan1[i3 + 1], tz = tan1[i3 + 2];

        // Gram-Schmidt orthogonalize T against N
        const ndott = nx * tx + ny * ty + nz * tz;
        tx -= nx * ndott;
        ty -= ny * ndott;
        tz -= nz * ndott;

        const len = Math.hypot(tx, ty, tz);
        if (len > 1e-6) {
          const inv = 1.0 / len;
          tx *= inv; ty *= inv; tz *= inv;
          // Handedness w = sign(dot(cross(N, T), B))
          const cx = ny * tz - nz * ty;
          const cy = nz * tx - nx * tz;
          const cz = nx * ty - ny * tx;
          const bx = tan2[i3], by = tan2[i3 + 1], bz = tan2[i3 + 2];
          const w = (cx * bx + cy * by + cz * bz) < 0.0 ? -1.0 : 1.0;
          tan[i4] = tx; tan[i4 + 1] = ty; tan[i4 + 2] = tz; tan[i4 + 3] = w;
        } else {
          const fb = orthonormalFallbackTangent(nx, ny, nz, pos[i3], pos[i3 + 1], pos[i3 + 2], tangentAxis);
          tan[i4] = fb[0]; tan[i4 + 1] = fb[1]; tan[i4 + 2] = fb[2]; tan[i4 + 3] = fb[3];
        }
      }
    }

    // 5. Pack tightly into interleaved Float32Array (stride = 12 floats = 48 bytes)
    const vertices = new Float32Array(vertexCount * VERTEX_STRIDE_FLOATS);
    for (let i = 0; i < vertexCount; i++) {
      const o = i * VERTEX_STRIDE_FLOATS;
      const i3 = i * 3;
      const i2 = i * 2;
      const i4 = i * 4;
      vertices[o + 0] = pos[i3 + 0];
      vertices[o + 1] = pos[i3 + 1];
      vertices[o + 2] = pos[i3 + 2];
      vertices[o + 3] = nrm[i3 + 0];
      vertices[o + 4] = nrm[i3 + 1];
      vertices[o + 5] = nrm[i3 + 2];
      vertices[o + 6] = uv[i2 + 0];
      vertices[o + 7] = uv[i2 + 1];
      vertices[o + 8] = tan[i4 + 0];
      vertices[o + 9] = tan[i4 + 1];
      vertices[o + 10] = tan[i4 + 2];
      vertices[o + 11] = tan[i4 + 3];
    }

    return {
      name: String(name || ('part_' + partId)),
      partId: partId | 0,
      vertices: vertices,
      indices: idxArray,
      materialPreset: materialPreset || {},
      vertexCount: vertexCount,
      triCount: triCount
    };
  }

  // ------------------------------------------------------------------------
  // Bounding Box & Studio Grounding Normalization
  // ------------------------------------------------------------------------
  function computeModelBounds(parts) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    for (let p = 0; p < parts.length; p++) {
      const v = parts[p].vertices;
      const vc = parts[p].vertexCount;
      for (let i = 0; i < vc; i++) {
        const o = i * VERTEX_STRIDE_FLOATS;
        const x = v[o], y = v[o + 1], z = v[o + 2];
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
    }

    if (!Number.isFinite(minX)) {
      return { min: [0, 0, 0], max: [0, 0, 0], center: [0, 0, 0], size: [0, 0, 0], radius: 0 };
    }

    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    const cz = 0.5 * (minZ + maxZ);

    let maxR2 = 0;
    for (let p = 0; p < parts.length; p++) {
      const v = parts[p].vertices;
      const vc = parts[p].vertexCount;
      for (let i = 0; i < vc; i++) {
        const o = i * VERTEX_STRIDE_FLOATS;
        const dx = v[o] - cx, dy = v[o + 1] - cy, dz = v[o + 2] - cz;
        const r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > maxR2) maxR2 = r2;
      }
    }

    return {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      center: [cx, cy, cz],
      size: [maxX - minX, maxY - minY, maxZ - minZ],
      radius: Math.sqrt(maxR2)
    };
  }

  function normalizeModelParts(parts, targetMinY, targetRadius) {
    const floorY = targetMinY !== undefined ? targetMinY : -0.85;
    const desiredRadius = targetRadius !== undefined ? targetRadius : 0.95;
    const b = computeModelBounds(parts);
    if (b.radius < 1e-8) return b;

    const scale = desiredRadius / b.radius;
    const cx = b.center[0];
    const cz = b.center[2];
    const minY = b.min[1];

    for (let p = 0; p < parts.length; p++) {
      const v = parts[p].vertices;
      const vc = parts[p].vertexCount;
      for (let i = 0; i < vc; i++) {
        const o = i * VERTEX_STRIDE_FLOATS;
        v[o + 0] = (v[o + 0] - cx) * scale;
        v[o + 1] = (v[o + 1] - minY) * scale + floorY;
        v[o + 2] = (v[o + 2] - cz) * scale;
      }
    }

    return computeModelBounds(parts);
  }

  function rotatePartVerticesX(part, angleRad) {
    const c = Math.cos(angleRad);
    const s = Math.sin(angleRad);
    const v = part.vertices;
    const vc = part.vertexCount;
    for (let i = 0; i < vc; i++) {
      const o = i * VERTEX_STRIDE_FLOATS;
      const py = v[o + 1], pz = v[o + 2];
      v[o + 1] = py * c - pz * s;
      v[o + 2] = py * s + pz * c;

      const ny = v[o + 4], nz = v[o + 5];
      v[o + 4] = ny * c - nz * s;
      v[o + 5] = ny * s + nz * c;

      const ty = v[o + 9], tz = v[o + 10];
      v[o + 9] = ty * c - tz * s;
      v[o + 10] = ty * s + tz * c;
    }
  }

  // ------------------------------------------------------------------------
  // Internal Procedural Mesh Builder
  // Supports mixing smooth sub-meshes and flat-faceted sub-meshes cleanly.
  // ------------------------------------------------------------------------
  function createBuilder() {
    return {
      positions: [],
      normals: [],
      uvs: [],
      tangents: [],
      indices: [],
      hasTangents: false
    };
  }

  function builderPushVertex(b, px, py, pz, nx, ny, nz, u, v, tan4) {
    const idx = b.positions.length / 3;
    b.positions.push(px, py, pz);
    b.normals.push(nx, ny, nz);
    b.uvs.push(u, v);
    if (tan4) {
      if (!b.hasTangents) {
        // Backfill previous vertices if tangents become active mid-builder
        for (let k = 0; k < idx; k++) b.tangents.push(1, 0, 0, 1);
        b.hasTangents = true;
      }
      b.tangents.push(tan4[0], tan4[1], tan4[2], tan4[3]);
    } else if (b.hasTangents) {
      b.tangents.push(1, 0, 0, 1);
    }
    return idx;
  }

  function builderAddSubMeshSmooth(b, subPos, subUV, subIdx, subTan) {
    const vc = Math.floor(subPos.length / 3);
    const tc = Math.floor(subIdx.length / 3);
    const accN = new Float64Array(vc * 3);

    for (let t = 0; t < tc; t++) {
      const i0 = subIdx[t * 3 + 0];
      const i1 = subIdx[t * 3 + 1];
      const i2 = subIdx[t * 3 + 2];
      const p0x = subPos[i0 * 3], p0y = subPos[i0 * 3 + 1], p0z = subPos[i0 * 3 + 2];
      const e1x = subPos[i1 * 3] - p0x, e1y = subPos[i1 * 3 + 1] - p0y, e1z = subPos[i1 * 3 + 2] - p0z;
      const e2x = subPos[i2 * 3] - p0x, e2y = subPos[i2 * 3 + 1] - p0y, e2z = subPos[i2 * 3 + 2] - p0z;
      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;
      accN[i0 * 3] += cx; accN[i0 * 3 + 1] += cy; accN[i0 * 3 + 2] += cz;
      accN[i1 * 3] += cx; accN[i1 * 3 + 1] += cy; accN[i1 * 3 + 2] += cz;
      accN[i2 * 3] += cx; accN[i2 * 3 + 1] += cy; accN[i2 * 3 + 2] += cz;
    }

    const base = b.positions.length / 3;
    for (let i = 0; i < vc; i++) {
      const n = vec3Normalize(accN[i * 3], accN[i * 3 + 1], accN[i * 3 + 2], 0, 1, 0);
      const t4 = subTan ? [subTan[i * 4], subTan[i * 4 + 1], subTan[i * 4 + 2], subTan[i * 4 + 3]] : null;
      builderPushVertex(
        b,
        subPos[i * 3], subPos[i * 3 + 1], subPos[i * 3 + 2],
        n[0], n[1], n[2],
        subUV[i * 2], subUV[i * 2 + 1],
        t4
      );
    }
    for (let i = 0; i < subIdx.length; i++) {
      b.indices.push(base + subIdx[i]);
    }
  }

  function builderAddFlatTriOutward(b, p0, p1, p2, refCenter, uv0, uv1, uv2) {
    let a = p0, c1 = p1, c2 = p2;
    let ua = uv0 || [0, 0], ub = uv1 || [1, 0], uc = uv2 || [0.5, 1];
    let e1x = c1[0] - a[0], e1y = c1[1] - a[1], e1z = c1[2] - a[2];
    let e2x = c2[0] - a[0], e2y = c2[1] - a[1], e2z = c2[2] - a[2];
    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;

    if (refCenter) {
      const fcx = (a[0] + c1[0] + c2[0]) / 3.0 - refCenter[0];
      const fcy = (a[1] + c1[1] + c2[1]) / 3.0 - refCenter[1];
      const fcz = (a[2] + c1[2] + c2[2]) / 3.0 - refCenter[2];
      if (nx * fcx + ny * fcy + nz * fcz < 0.0) {
        const tmp = c1; c1 = c2; c2 = tmp;
        const tu = ub; ub = uc; uc = tu;
        nx = -nx; ny = -ny; nz = -nz;
      }
    }
    const n = vec3Normalize(nx, ny, nz, 0, 1, 0);
    const i0 = builderPushVertex(b, a[0], a[1], a[2], n[0], n[1], n[2], ua[0], ua[1]);
    const i1 = builderPushVertex(b, c1[0], c1[1], c1[2], n[0], n[1], n[2], ub[0], ub[1]);
    const i2 = builderPushVertex(b, c2[0], c2[1], c2[2], n[0], n[1], n[2], uc[0], uc[1]);
    b.indices.push(i0, i1, i2);
  }

  function builderAddFlatQuadOutward(b, p0, p1, p2, p3, refCenter) {
    builderAddFlatTriOutward(b, p0, p1, p2, refCenter, [0, 0], [1, 0], [1, 1]);
    builderAddFlatTriOutward(b, p0, p2, p3, refCenter, [0, 0], [1, 1], [0, 1]);
  }

  function builderAddFlatBox(b, cx, cy, cz, hx, hy, hz, yawRad, pitchRad) {
    const cyaw = Math.cos(yawRad || 0), syaw = Math.sin(yawRad || 0);
    const cp = Math.cos(pitchRad || 0), sp = Math.sin(pitchRad || 0);

    function xform(lx, ly, lz) {
      // Pitch around X, then yaw around Y
      const y1 = ly * cp - lz * sp;
      const z1 = ly * sp + lz * cp;
      const x2 = lx * cyaw + z1 * syaw;
      const z2 = -lx * syaw + z1 * cyaw;
      return [cx + x2, cy + y1, cz + z2];
    }

    const c = [cx, cy, cz];
    const v000 = xform(-hx, -hy, -hz);
    const v100 = xform( hx, -hy, -hz);
    const v110 = xform( hx,  hy, -hz);
    const v010 = xform(-hx,  hy, -hz);
    const v001 = xform(-hx, -hy,  hz);
    const v101 = xform( hx, -hy,  hz);
    const v111 = xform( hx,  hy,  hz);
    const v011 = xform(-hx,  hy,  hz);

    builderAddFlatQuadOutward(b, v001, v101, v111, v011, c); // +Z
    builderAddFlatQuadOutward(b, v100, v000, v010, v110, c); // -Z
    builderAddFlatQuadOutward(b, v101, v100, v110, v111, c); // +X
    builderAddFlatQuadOutward(b, v000, v001, v011, v010, c); // -X
    builderAddFlatQuadOutward(b, v011, v111, v110, v010, c); // +Y
    builderAddFlatQuadOutward(b, v000, v100, v101, v001, c); // -Y
  }

  // Smooth tube along 3D curve using Bishop parallel-transport frame (zero twist!)
  function builderAddTube(b, sampleFn, segsAlong, segsAround, capStart, capEnd) {
    const pts = [];
    const radii = [];
    const tans = [];
    for (let i = 0; i <= segsAlong; i++) {
      const t = i / segsAlong;
      const s = sampleFn(t);
      pts.push(s.p);
      radii.push(s.r);
    }
    for (let i = 0; i <= segsAlong; i++) {
      const pPrev = pts[Math.max(0, i - 1)];
      const pNext = pts[Math.min(segsAlong, i + 1)];
      tans.push(vec3Normalize(pNext[0] - pPrev[0], pNext[1] - pPrev[1], pNext[2] - pPrev[2], 0, 1, 0));
    }

    // Initial normal perpendicular to tans[0]
    const t0 = tans[0];
    const ref = Math.abs(t0[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    let n = vec3Normalize(
      ref[1] * t0[2] - ref[2] * t0[1],
      ref[2] * t0[0] - ref[0] * t0[2],
      ref[0] * t0[1] - ref[1] * t0[0],
      1, 0, 0
    );
    const normalsF = [n];
    const binormalsF = [vec3Cross(t0[0], t0[1], t0[2], n[0], n[1], n[2])];

    for (let i = 1; i <= segsAlong; i++) {
      const ti = tans[i];
      const d = vec3Dot(n[0], n[1], n[2], ti[0], ti[1], ti[2]);
      n = vec3Normalize(n[0] - ti[0] * d, n[1] - ti[1] * d, n[2] - ti[2] * d, 1, 0, 0);
      const bi = vec3Normalize(
        ti[1] * n[2] - ti[2] * n[1],
        ti[2] * n[0] - ti[0] * n[2],
        ti[0] * n[1] - ti[1] * n[0],
        0, 0, 1
      );
      normalsF.push(n);
      binormalsF.push(bi);
    }

    const subPos = [];
    const subUV = [];
    const subIdx = [];
    const ringStride = segsAround + 1;

    for (let i = 0; i <= segsAlong; i++) {
      const p = pts[i];
      const r = radii[i];
      const nf = normalsF[i];
      const bf = binormalsF[i];
      const u = i / segsAlong;
      for (let j = 0; j <= segsAround; j++) {
        const v = j / segsAround;
        const a = v * TAU;
        const ca = Math.cos(a), sa = Math.sin(a);
        const ox = nf[0] * ca + bf[0] * sa;
        const oy = nf[1] * ca + bf[1] * sa;
        const oz = nf[2] * ca + bf[2] * sa;
        subPos.push(p[0] + ox * r, p[1] + oy * r, p[2] + oz * r);
        subUV.push(u, v);
      }
    }

    for (let i = 0; i < segsAlong; i++) {
      for (let j = 0; j < segsAround; j++) {
        const a = i * ringStride + j;
        const c = a + 1;
        const d = (i + 1) * ringStride + j;
        const e = d + 1;
        // Winding: (t_along) x (t_around): at a=0, t_around = +bf, t_along = +ti; ti x bf = -nf, so bf x ti = +nf (outward!)
        subIdx.push(a, c, e, a, e, d);
      }
    }

    if (capStart) {
      const p = pts[0];
      const ti = tans[0];
      const r = radii[0];
      const tipIdx = subPos.length / 3;
      subPos.push(p[0] - ti[0] * r * 0.65, p[1] - ti[1] * r * 0.65, p[2] - ti[2] * r * 0.65);
      subUV.push(0, 0.5);
      for (let j = 0; j < segsAround; j++) {
        subIdx.push(tipIdx, j + 1, j);
      }
    }

    if (capEnd) {
      const p = pts[segsAlong];
      const ti = tans[segsAlong];
      const r = radii[segsAlong];
      const lastRing = segsAlong * ringStride;
      const tipIdx = subPos.length / 3;
      subPos.push(p[0] + ti[0] * r * 0.85, p[1] + ti[1] * r * 0.85, p[2] + ti[2] * r * 0.85);
      subUV.push(1, 0.5);
      for (let j = 0; j < segsAround; j++) {
        subIdx.push(tipIdx, lastRing + j, lastRing + j + 1);
      }
    }

    builderAddSubMeshSmooth(b, subPos, subUV, subIdx);
  }

  // Surface of revolution around Y axis with exact outward winding & optional sharp creases
  // profile: array of { r, y, sharp?: bool } ordered from bottom to top
  function builderAddLatheY(b, profile, segs, radiusModFn) {
    // Split profile into smooth segments wherever sharp === true
    const strips = [];
    let current = [];
    for (let i = 0; i < profile.length; i++) {
      current.push(profile[i]);
      if (profile[i].sharp && i > 0 && i < profile.length - 1) {
        strips.push(current);
        current = [profile[i]];
      }
    }
    if (current.length >= 2) strips.push(current);

    for (let s = 0; s < strips.length; s++) {
      const pts = strips[s];
      const rings = pts.length;
      const subPos = [];
      const subUV = [];
      const subIdx = [];
      const stride = segs + 1;

      for (let j = 0; j < rings; j++) {
        const pr = pts[j];
        const v = j / Math.max(1, rings - 1);
        for (let i = 0; i <= segs; i++) {
          const u = i / segs;
          const theta = u * TAU;
          const r = radiusModFn ? radiusModFn(pr.r, pr.y, theta, j, s) : pr.r;
          const x = r * Math.cos(theta);
          const z = -r * Math.sin(theta);
          subPos.push(x, pr.y, z);
          subUV.push(u, v);
        }
      }

      for (let j = 0; j < rings - 1; j++) {
        for (let i = 0; i < segs; i++) {
          const a = j * stride + i;
          const c = a + 1;
          const d = (j + 1) * stride + i;
          const e = d + 1;
          // At theta=0: dP/dtheta=(0,0,-1), dP/dv=(dr, +dy, 0) => cross = (+dy, 0, 0) outward!
          subIdx.push(a, c, e, a, e, d);
        }
      }

      builderAddSubMeshSmooth(b, subPos, subUV, subIdx);
    }
  }

  // ------------------------------------------------------------------------
  // MODEL 0: Solitaire Diamond Ring
  // ------------------------------------------------------------------------
  function buildRingModel() {
    // --- Part 0: Cathedral 18k Gold Band + Gallery Collet + 6 Sculpted Prongs ---
    const band = createBuilder();
    const uSegs = 96;
    const vSegs = 32;
    const baseR = 0.72;
    const subPos = [];
    const subUV = [];
    const subIdx = [];
    const vStride = vSegs + 1;

    for (let iu = 0; iu <= uSegs; iu++) {
      const uFrac = iu / uSegs;
      const theta = uFrac * TAU; // 0 = +X, PI/2 = +Y (top under diamond), 3PI/2 = -Y (bottom)
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      // Cathedral shoulder lift peaking gracefully near the diamond setting (theta = PI/2)
      const topProx = Math.max(0.0, sinT);
      const shoulderArch = Math.pow(topProx, 3.0);
      // Slight pinch at very top center so the band cradles the gallery cleanly
      const topPinch = Math.exp(-Math.pow((theta - Math.PI * 0.5) / 0.19, 2.0));

      const ringR = baseR + 0.065 * shoulderArch - 0.045 * topPinch;
      const halfWidthZ = lerp(0.115, 0.068, shoulderArch) * (1.0 - 0.12 * topPinch);
      const halfThickR = lerp(0.052, 0.072, shoulderArch) * (1.0 - 0.25 * topPinch);

      const cx = ringR * cosT;
      const cy = ringR * sinT;

      for (let iv = 0; iv <= vSegs; iv++) {
        const vFrac = iv / vSegs;
        const phi = vFrac * TAU;
        const cp = Math.cos(phi); // radial outward (+1 = outer, -1 = inner finger side)
        const sp = Math.sin(phi); // lateral Z

        // Comfort-fit D-profile: softly flattened inside, voluptuously domed outside
        const signC = cp >= 0 ? 1.0 : -1.0;
        const signS = sp >= 0 ? 1.0 : -1.0;
        const radLocal = signC * Math.pow(Math.abs(cp), cp >= 0 ? 0.88 : 0.72) * halfThickR;
        const zLocal = signS * Math.pow(Math.abs(sp), 0.82) * halfWidthZ;

        const px = cx + radLocal * cosT;
        const py = cy + radLocal * sinT;
        const pz = zLocal;

        subPos.push(px, py, pz);
        subUV.push(uFrac * 4.0, vFrac);
      }
    }

    for (let iu = 0; iu < uSegs; iu++) {
      for (let iv = 0; iv < vSegs; iv++) {
        const a = iu * vStride + iv;
        const c = a + 1;
        const d = (iu + 1) * vStride + iv;
        const e = d + 1;
        // Verify outward winding at theta=0, phi=0:
        // dP/du = (0, +R, 0), dP/dv = (0, 0, +Z) -> dP/du x dP/dv = (+1, 0, 0) outward!
        subIdx.push(a, d, e, a, e, c);
      }
    }
    builderAddSubMeshSmooth(band, subPos, subUV, subIdx);

    // Gallery Collet Ring under diamond pavilion
    const gY = 0.80;
    const gR = 0.195;
    const gTube = 0.024;
    const gU = 48, gV = 16;
    const gPos = [], gUV = [], gIdx = [];
    for (let iu = 0; iu <= gU; iu++) {
      const th = (iu / gU) * TAU;
      const ct = Math.cos(th), st = Math.sin(th);
      for (let iv = 0; iv <= gV; iv++) {
        const ph = (iv / gV) * TAU;
        const cp = Math.cos(ph), sp = Math.sin(ph);
        const rr = gR + gTube * cp;
        gPos.push(rr * ct, gY + gTube * sp, -rr * st);
        gUV.push(iu / gU, iv / gV);
      }
    }
    for (let iu = 0; iu < gU; iu++) {
      for (let iv = 0; iv < gV; iv++) {
        const a = iu * (gV + 1) + iv;
        const c = a + 1;
        const d = (iu + 1) * (gV + 1) + iv;
        const e = d + 1;
        // At th=0, ph=0: dP/du = (0,0,-1), dP/dv = (0,+1,0) => dP/du x dP/dv = (+1,0,0) outward!
        gIdx.push(a, d, e, a, e, c);
      }
    }
    builderAddSubMeshSmooth(band, gPos, gUV, gIdx);

    // 6 Sculpted Cathedral Prongs cradling the diamond
    const yGirdle = 1.00;
    const diamR = 0.335;
    for (let k = 0; k < 6; k++) {
      const ang = (k / 6) * TAU + Math.PI / 6;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      builderAddTube(band, function (t) {
        // Sweep from band top (y=0.69, r=0.14) -> past gallery (y=0.80, r=0.20) -> outside girdle (y=1.00, r=0.355) -> claw tip over crown (y=1.105, r=0.282)
        const r = t < 0.72
          ? lerp(0.135, diamR + 0.022, smoothstep(0.0, 0.72, t))
          : lerp(diamR + 0.022, diamR - 0.048, smoothstep(0.72, 1.0, t));
        const y = t < 0.78
          ? lerp(0.68, yGirdle + 0.075, t / 0.78)
          : lerp(yGirdle + 0.075, yGirdle + 0.112, smoothstep(0.78, 1.0, t));
        const rad = lerp(0.028, 0.017, t);
        return { p: [r * ca, y, r * sa], r: rad };
      }, 20, 12, true, true);
    }

    const goldMat = {
      name: '18k Polished Gold',
      baseColor: [1.0, 0.78, 0.34],
      metallic: 1.0,
      roughness: 0.08,
      clearcoat: 0.3,
      clearcoatRoughness: 0.05,
      ior: 1.5
    };

    const bandPart = finalizeMeshPart(
      'band', 0, band.positions, band.normals, band.uvs, band.indices, goldMat
    );

    // --- Part 1: Brilliant-Cut Faceted Diamond (57/58 Tolkowsky facets, crisp flat normals) ---
    const diam = createBuilder();
    const Rg = diamR;
    const center = [0, yGirdle - 0.04, 0];

    const yTable = yGirdle + 0.33 * Rg;       // Crown height ~16.5% of diameter
    const rTable = 0.56 * Rg;
    const yStar = yGirdle + 0.175 * Rg;
    const rStar = 0.79 * Rg;
    const yGTop = yGirdle + 0.022 * Rg;
    const yGBot = yGirdle - 0.022 * Rg;
    const yPavMid = yGirdle - 0.42 * Rg;
    const rPavMid = 0.44 * Rg;
    const yCulet = yGirdle - 0.86 * Rg;       // Pavilion depth ~43% of diameter

    const tableRing = [];
    const starRing = [];
    const pavRing = [];
    const gTopRing = [];
    const gBotRing = [];

    for (let k = 0; k < 8; k++) {
      const a = (k / 8) * TAU;
      tableRing.push([rTable * Math.cos(a), yTable, -rTable * Math.sin(a)]);
      const aHalf = ((k + 0.5) / 8) * TAU;
      starRing.push([rStar * Math.cos(aHalf), yStar, -rStar * Math.sin(aHalf)]);
      pavRing.push([rPavMid * Math.cos(aHalf), yPavMid, -rPavMid * Math.sin(aHalf)]);
    }
    for (let j = 0; j < 16; j++) {
      const a = (j / 16) * TAU;
      gTopRing.push([Rg * Math.cos(a), yGTop, -Rg * Math.sin(a)]);
      gBotRing.push([Rg * Math.cos(a), yGBot, -Rg * Math.sin(a)]);
    }
    const tableCenter = [0, yTable, 0];
    const culet = [0, yCulet, 0];

    // 1. Octagonal Table (8 coplanar triangles with exact +Y normal)
    for (let k = 0; k < 8; k++) {
      const kn = (k + 1) % 8;
      builderAddFlatTriOutward(diam, tableCenter, tableRing[k], tableRing[kn], center);
    }

    // 2. Crown: 8 Star facets + 8 Bezel (Kite) facets + 16 Upper Girdle facets
    for (let k = 0; k < 8; k++) {
      const kn = (k + 1) % 8;
      const kp = (k + 7) % 8;
      const g0 = (2 * k) % 16;
      const g1 = (2 * k + 1) % 16;
      const g2 = (2 * k + 2) % 16;

      // Star facet
      builderAddFlatTriOutward(diam, tableRing[k], starRing[k], tableRing[kn], center);

      // Bezel (kite) facet: T[k] - S[k-1] - GTop[2k] - S[k]
      builderAddFlatQuadOutward(diam, tableRing[k], starRing[kp], gTopRing[g0], starRing[k], center);

      // 2 Upper Girdle facets per octant (16 total)
      builderAddFlatTriOutward(diam, starRing[k], gTopRing[g0], gTopRing[g1], center);
      builderAddFlatTriOutward(diam, starRing[k], gTopRing[g1], gTopRing[g2], center);
    }

    // 3. 16 Girdle Edge Facets
    for (let j = 0; j < 16; j++) {
      const jn = (j + 1) % 16;
      builderAddFlatQuadOutward(diam, gTopRing[j], gBotRing[j], gBotRing[jn], gTopRing[jn], center);
    }

    // 4. Pavilion: 16 Lower Girdle facets + 8 Pavilion Main Kite facets meeting at Culet
    for (let k = 0; k < 8; k++) {
      const kp = (k + 7) % 8;
      const g0 = (2 * k) % 16;
      const g1 = (2 * k + 1) % 16;
      const g2 = (2 * k + 2) % 16;

      // 2 Lower Girdle facets per octant (16 total)
      builderAddFlatTriOutward(diam, gBotRing[g0], pavRing[k], gBotRing[g1], center);
      builderAddFlatTriOutward(diam, gBotRing[g1], pavRing[k], gBotRing[g2], center);

      // Pavilion main kite facet: GBot[2k] -> Pav[k-1] -> Culet -> Pav[k]
      builderAddFlatQuadOutward(diam, gBotRing[g0], pavRing[kp], culet, pavRing[k], center);
    }

    const diamondMat = {
      name: 'Diamond Dispersion',
      baseColor: [0.97, 0.99, 1.0],
      metallic: 0.0,
      roughness: 0.02,
      transmission: 0.96,
      ior: 2.42,
      dispersion: 0.85,
      clearcoat: 0.2,
      clearcoatRoughness: 0.02
    };

    const diamondPart = finalizeMeshPart(
      'diamond', 1, diam.positions, diam.normals, diam.uvs, diam.indices, diamondMat
    );

    const parts = [bandPart, diamondPart];
    const bounds = normalizeModelParts(parts, -0.85, 0.95);
    return finalizeShowcaseRecord(
      'ring',
      'Solitaire Diamond Ring',
      '18k Polished Gold Cathedral Band · Brilliant-Cut Diamond',
      goldMat,
      parts,
      bounds
    );
  }

  // ------------------------------------------------------------------------
  // MODEL 1: Sculpted Supercar Speedform
  // ------------------------------------------------------------------------
  function buildSpeedformModel() {
    // --- Part 0: 96 x 48 Sculpted Aerodynamic Coupe Body ---
    const uSegs = 96; // along length X: u=0 tail (-1.0) -> u=1 nose (+1.0)
    const vSegs = 48; // around cross-section
    const bodyPos = [];
    const bodyUV = [];
    const bodyIdx = [];
    const vStride = vSegs + 1;

    function evalBodyPoint(u, phi) {
      // Smoothly taper end-caps using sin-mapped longitudinal parameter
      const x = lerp(-1.02, 1.02, u);
      const endEnvelope = Math.pow(Math.sin(clamp(u, 0.0, 1.0) * Math.PI), 0.36);

      // Planform half-width: muscular rear haunches (u~0.24), coke-bottle waist (u~0.50), front fenders (u~0.76)
      const rearHaunch = Math.exp(-Math.pow((u - 0.24) / 0.17, 2.0));
      const frontFender = Math.exp(-Math.pow((u - 0.76) / 0.16, 2.0));
      const waistTuck = Math.exp(-Math.pow((u - 0.50) / 0.13, 2.0));
      const halfW = (0.41 + 0.075 * rearHaunch + 0.048 * frontFender - 0.032 * waistTuck) * endEnvelope;

      // Cross-section parameter phi in [0, 2PI]:
      // cos(phi) = lateral (-1..+1 -> Z), sin(phi) = vertical (-1 bottom .. +1 top)
      const c = Math.cos(phi);
      const s = Math.sin(phi);
      const lat = Math.abs(c); // 0 on centerline, 1 at side flank

      // Squircle lateral profile for taut automotive surfacing
      const zSign = c >= 0 ? 1.0 : -1.0;
      const zFactor = zSign * Math.pow(lat, 0.78);
      // Slight tumblehome (narrower upper shoulder than lower rocker)
      const tumblehome = s > 0 ? (1.0 - 0.18 * Math.pow(s, 1.6)) : (1.0 - 0.06 * Math.pow(-s, 2.0));
      let z = halfW * zFactor * tumblehome;

      // Underbody flat floor + aggressive upswept rear diffuser + front chin splitter
      const diffuserLift = 0.095 * Math.pow(smoothstep(0.20, 0.0, u), 1.5);
      const frontChinLift = 0.045 * Math.pow(smoothstep(0.88, 1.0, u), 1.5);
      const bottomY = 0.02 + diffuserLift + frontChinLift;

      // Upper roofline & hood height ABOVE bottomY (guaranteed >= 0 everywhere so ends close cleanly!)
      const cabinArch = Math.exp(-Math.pow((u - 0.44) / 0.22, 2.0));
      const noseSlope = smoothstep(1.0, 0.68, u);
      const ducktail = 0.065 * Math.exp(-Math.pow((u - 0.08) / 0.065, 2.0));

      // Sculpted fender arches bulging proud of the central hood/deck valley
      const sideFenderRidge = Math.pow(smoothstep(0.30, 0.82, lat), 1.4);
      const frontArchBump = 0.055 * frontFender * sideFenderRidge;
      const rearArchBump = 0.062 * rearHaunch * sideFenderRidge;
      // Central hood power bulge
      const hoodBulge = 0.022 * Math.exp(-Math.pow((u - 0.74) / 0.14, 2.0)) * Math.exp(-Math.pow(lat / 0.28, 2.0));
      // Sleek recessed windshield/canopy bed so separate tinted canopy sits flush
      const canopyRecess = -0.022 * Math.exp(-Math.pow((u - 0.47) / 0.17, 2.0)) * Math.exp(-Math.pow(lat / 0.56, 2.0));

      const bodyHeight = Math.max(0.0,
        (0.115 + 0.095 * noseSlope + 0.195 * cabinArch + ducktail + frontArchBump + rearArchBump + hoodBulge + canopyRecess) * endEnvelope
      );
      const beltY = bottomY + 0.26 * bodyHeight;
      const topY = bottomY + bodyHeight;

      // Subtle side air-intake scallop on lower door flank
      const intakeScallop = 0.032 * Math.exp(-Math.pow((u - 0.46) / 0.12, 2.0)) * Math.exp(-Math.pow((s + 0.10) / 0.40, 2.0)) * smoothstep(0.7, 1.0, lat) * endEnvelope;
      z -= zSign * intakeScallop;

      let y;
      if (s >= 0.0) {
        y = lerp(beltY, topY, Math.pow(s, 0.74));
      } else {
        y = lerp(beltY, bottomY, Math.pow(-s, 0.58));
      }

      // Smooth rear diffuser strake undulations on underbody
      if (s < -0.35 && u < 0.17 && u > 0.02) {
        const strakeEnv = smoothstep(0.02, 0.06, u) * smoothstep(0.17, 0.09, u) * smoothstep(-0.35, -0.75, s);
        const strake = 0.014 * Math.pow(Math.max(0.0, Math.cos(lat * Math.PI * 3.0)), 2.0) * strakeEnv;
        y -= strake;
      }

      return [x, y, z];
    }

    // Add clean tail pole (idx 0) + lofted rings (iu = 0..uSegs mapped to u in [0.005..0.995]) + nose pole
    const tailPoleIdx = 0;
    const pTail = evalBodyPoint(0.0, 0.0);
    bodyPos.push(pTail[0], pTail[1], pTail[2]);
    bodyUV.push(0.0, 0.5);

    const ringBase = 1;
    for (let iu = 0; iu <= uSegs; iu++) {
      const u = lerp(0.005, 0.995, iu / uSegs);
      for (let iv = 0; iv <= vSegs; iv++) {
        const v = iv / vSegs;
        const phi = v * TAU;
        const p = evalBodyPoint(u, phi);
        bodyPos.push(p[0], p[1], p[2]);
        bodyUV.push(u * 2.0, v);
      }
    }

    const nosePoleIdx = bodyPos.length / 3;
    const pNose = evalBodyPoint(1.0, 0.0);
    bodyPos.push(pNose[0], pNose[1], pNose[2]);
    bodyUV.push(2.0, 0.5);

    // Tail cap fan (outward -X)
    for (let iv = 0; iv < vSegs; iv++) {
      const a = ringBase + iv;
      const c = a + 1;
      bodyIdx.push(tailPoleIdx, a, c);
    }

    // Main body loft quads
    for (let iu = 0; iu < uSegs; iu++) {
      for (let iv = 0; iv < vSegs; iv++) {
        const a = ringBase + iu * vStride + iv;
        const c = a + 1;
        const d = ringBase + (iu + 1) * vStride + iv;
        const e = d + 1;
        // At phi=0 (+Z): dP/du = (+1,0,0), dP/dv = (0,+1,0) => dP/du x dP/dv = (0,0,+1) outward!
        bodyIdx.push(a, d, e, a, e, c);
      }
    }

    // Nose cap fan (outward +X)
    const lastRingBase = ringBase + uSegs * vStride;
    for (let iv = 0; iv < vSegs; iv++) {
      const a = lastRingBase + iv;
      const c = a + 1;
      bodyIdx.push(a, nosePoleIdx, c);
    }

    const bodyBuilder = createBuilder();
    builderAddSubMeshSmooth(bodyBuilder, bodyPos, bodyUV, bodyIdx);

    const bodyMat = {
      name: 'Metallic Crimson Clearcoat',
      baseColor: [0.78, 0.06, 0.12],
      metallic: 0.85,
      roughness: 0.22,
      clearcoat: 1.0,
      clearcoatRoughness: 0.04,
      ior: 1.5
    };
    const bodyPart = finalizeMeshPart(
      'body', 0, bodyBuilder.positions, bodyBuilder.normals, bodyBuilder.uvs, bodyBuilder.indices, bodyMat
    );

    // --- Part 1: Tinted Wraparound Glass Canopy & Greenhouse ---
    const canopyBuilder = createBuilder();
    const cU = 44, cV = 28;
    const cPos = [], cUV = [], cIdx = [];
    for (let iu = 0; iu <= cU; iu++) {
      const u = iu / cU; // 0 = rear deck glass, 1 = windshield base
      const env = Math.pow(Math.sin(u * Math.PI), 0.55);
      const x = lerp(-0.46, 0.34, u);
      const halfW = (0.295 - 0.045 * u) * env;
      const peakY = 0.245 + 0.185 * Math.pow(Math.sin(u * Math.PI), 0.72) * (1.0 - 0.12 * (u - 0.5));
      const baseY = 0.235 - 0.03 * u;

      for (let iv = 0; iv <= cV; iv++) {
        const v = iv / cV;
        const phi = v * TAU;
        const cp = Math.cos(phi), sp = Math.sin(phi);
        const z = halfW * (cp >= 0 ? 1 : -1) * Math.pow(Math.abs(cp), 0.86);
        const y = sp >= 0
          ? lerp(baseY, peakY, Math.pow(sp, 0.76))
          : lerp(baseY, baseY - 0.025 * env, Math.pow(-sp, 0.7));
        cPos.push(x, y, z);
        cUV.push(u, v);
      }
    }
    for (let iu = 0; iu < cU; iu++) {
      for (let iv = 0; iv < cV; iv++) {
        const a = iu * (cV + 1) + iv;
        const c = a + 1;
        const d = (iu + 1) * (cV + 1) + iv;
        const e = d + 1;
        cIdx.push(a, d, e, a, e, c);
      }
    }
    builderAddSubMeshSmooth(canopyBuilder, cPos, cUV, cIdx);

    const canopyMat = {
      name: 'Tinted Aero Canopy Glass',
      baseColor: [0.04, 0.07, 0.11],
      metallic: 0.1,
      roughness: 0.04,
      clearcoat: 1.0,
      clearcoatRoughness: 0.02,
      transmission: 0.45,
      ior: 1.52
    };
    const canopyPart = finalizeMeshPart(
      'canopy', 1, canopyBuilder.positions, canopyBuilder.normals, canopyBuilder.uvs, canopyBuilder.indices, canopyMat
    );

    // --- Part 2: Brushed Alloy Wheel-Disc Inserts & Aero Splitter Accents ---
    const trimBuilder = createBuilder();

    // 4 Concave Spun-Alloy Wheel Discs (positioned cleanly in the sculpted fender wells)
    const wheelCoords = [
      [-0.55, 0.142,  0.415,  1],
      [-0.55, 0.142, -0.415, -1],
      [ 0.55, 0.140,  0.395,  1],
      [ 0.55, 0.140, -0.395, -1]
    ];
    for (let w = 0; w < wheelCoords.length; w++) {
      const wx = wheelCoords[w][0], wy = wheelCoords[w][1], wz = wheelCoords[w][2], side = wheelCoords[w][3];
      const wSegs = 40;
      const wProfile = [
        { r: 0.001, z: -0.055 * side },
        { r: 0.138, z: -0.055 * side },
        { r: 0.142, z:  0.032 * side },
        { r: 0.128, z:  0.042 * side },
        { r: 0.095, z:  0.022 * side },
        { r: 0.040, z:  0.034 * side },
        { r: 0.001, z:  0.036 * side }
      ];
      // Revolve around Z axis at (wx, wy, wz)
      const wPos = [], wUV = [], wIdx = [];
      const rings = wProfile.length;
      const stride = wSegs + 1;
      for (let j = 0; j < rings; j++) {
        const pr = wProfile[j];
        for (let i = 0; i <= wSegs; i++) {
          const th = (i / wSegs) * TAU;
          const x = wx + pr.r * Math.cos(th);
          const y = wy + pr.r * Math.sin(th);
          const z = wz + pr.z;
          wPos.push(x, y, z);
          wUV.push(i / wSegs, j / (rings - 1));
        }
      }
      for (let j = 0; j < rings - 1; j++) {
        for (let i = 0; i < wSegs; i++) {
          const a = j * stride + i;
          const c = a + 1;
          const d = (j + 1) * stride + i;
          const e = d + 1;
          if (side > 0) {
            wIdx.push(a, d, e, a, e, c);
          } else {
            wIdx.push(a, c, e, a, e, d);
          }
        }
      }
      builderAddSubMeshSmooth(trimBuilder, wPos, wUV, wIdx);
    }

    // Front Aero Splitter Blade & Side Rocker Blades
    builderAddFlatBox(trimBuilder, 0.90, 0.036, 0.0, 0.14, 0.012, 0.36, 0, 0);
    builderAddFlatBox(trimBuilder, 0.0,  0.032,  0.415, 0.42, 0.012, 0.035, 0, 0);
    builderAddFlatBox(trimBuilder, 0.0,  0.032, -0.415, 0.42, 0.012, 0.035, 0, 0);
    builderAddFlatBox(trimBuilder, -0.94, 0.085, 0.0, 0.05, 0.014, 0.32, 0, 0);

    const trimMat = {
      name: 'Brushed Alloy Trim',
      baseColor: [0.85, 0.87, 0.90],
      metallic: 1.0,
      roughness: 0.24,
      anisotropy: 0.85,
      clearcoat: 0.15
    };
    const trimPart = finalizeMeshPart(
      'trim', 2, trimBuilder.positions, trimBuilder.normals, trimBuilder.uvs, trimBuilder.indices, trimMat,
      { tangentMode: 'azimuthal', tangentAxis: 'z' }
    );

    const parts = [bodyPart, canopyPart, trimPart];
    const bounds = normalizeModelParts(parts, -0.85, 0.95);
    return finalizeShowcaseRecord(
      'speedform',
      'Sculpted Supercar Speedform',
      'Metallic Crimson Clearcoat · Tinted Canopy · Brushed Alloy',
      bodyMat,
      parts,
      bounds
    );
  }

  // ------------------------------------------------------------------------
  // MODEL 2: Luxury Chrono Watch Case & Brushed Bezel
  // ------------------------------------------------------------------------
  function buildWatchModel() {
    // Build natively in local Y-up watch coordinates (dial facing +Y, 12 o'clock = -Z, 3 o'clock = +X),
    // compute exact azimuthal brushed tangents around local Y, then stand upright tilted back 18 deg!
    const bezelBuilder = createBuilder();

    // 1. Chamfered Circular Watch Case & Brushed Bezel (96 radial segments)
    const caseProfile = [
      { r: 0.001, y: -0.145 },
      { r: 0.720, y: -0.145, sharp: true },
      { r: 0.840, y: -0.110, sharp: true },
      { r: 0.910, y: -0.040 },
      { r: 0.925, y:  0.040 },
      { r: 0.910, y:  0.115, sharp: true },
      { r: 0.860, y:  0.165, sharp: true }, // crisp 45 deg bezel chamfer
      { r: 0.725, y:  0.185, sharp: true }, // wide brushed titanium bezel top ring
      { r: 0.705, y:  0.160, sharp: true }, // inner rehaut lip
      { r: 0.695, y:  0.065, sharp: true }, // rehaut wall down to dial
      { r: 0.001, y:  0.065 }
    ];
    builderAddLatheY(bezelBuilder, caseProfile, 96);

    // 2. 4 Sculpted Curved Lugs (12 o'clock & 6 o'clock pairs)
    const lugAngles = [
      { zSign: -1, xSign: -1 },
      { zSign: -1, xSign:  1 },
      { zSign:  1, xSign: -1 },
      { zSign:  1, xSign:  1 }
    ];
    for (let l = 0; l < lugAngles.length; l++) {
      const zs = lugAngles[l].zSign;
      const xs = lugAngles[l].xSign;
      builderAddTube(bezelBuilder, function (t) {
        const z = zs * lerp(0.76, 1.24, t);
        const x = xs * lerp(0.42, 0.36, t);
        const y = lerp(0.055, -0.135, Math.pow(t, 1.45));
        const r = lerp(0.115, 0.058, t);
        return { p: [x, y, z], r: r };
      }, 16, 14, true, true);
    }

    // 3. Fluted Side Crown at 3 o'clock (+X) + 2 Chrono Pushers at 2 & 4 o'clock
    function addFlutedCylinderX(b, x0, x1, radius, flutes, fluteDepth, centerZ, angleY) {
      const segs = flutes * 4;
      const rings = 10;
      const cPos = [], cUV = [], cIdx = [];
      const ca = Math.cos(angleY || 0), sa = Math.sin(angleY || 0);
      const stride = segs + 1;

      function place(lx, ly, lz) {
        return [lx * ca + lz * sa, ly, -lx * sa + lz * ca + (centerZ || 0)];
      }

      for (let j = 0; j < rings; j++) {
        const f = j / (rings - 1);
        let lx, lr;
        if (j === 0) { lx = x0; lr = 0.001; }
        else if (j === 1) { lx = x0; lr = radius; }
        else if (j === rings - 2) { lx = x1; lr = radius * 0.90; }
        else if (j === rings - 1) { lx = x1 + 0.015; lr = 0.001; }
        else {
          const ft = (j - 1) / (rings - 3);
          lx = lerp(x0, x1, ft);
          lr = radius;
        }
        for (let i = 0; i <= segs; i++) {
          const u = i / segs;
          const th = u * TAU;
          const mod = (j >= 2 && j <= rings - 3) ? (1.0 + fluteDepth * Math.cos(flutes * th)) : 1.0;
          const r = lr * mod;
          const p = place(lx, r * Math.sin(th), r * Math.cos(th));
          cPos.push(p[0], p[1], p[2]);
          cUV.push(u, f);
        }
      }
      for (let j = 0; j < rings - 1; j++) {
        for (let i = 0; i < segs; i++) {
          const a = j * stride + i;
          const c = a + 1;
          const d = (j + 1) * stride + i;
          const e = d + 1;
          // At th=0 (z=+r, y=0): dP/du = (0,+1,0), dP/dv = (+1,0,0) => dP/dv x dP/du = (0,0,+1) outward!
          cIdx.push(a, d, e, a, e, c);
        }
      }
      builderAddSubMeshSmooth(b, cPos, cUV, cIdx);
    }

    // Main fluted crown at 3 o'clock
    addFlutedCylinderX(bezelBuilder, 0.86, 1.07, 0.115, 24, 0.065, 0, 0);
    // Chrono pushers at 2 o'clock (-30 deg) & 4 o'clock (+30 deg)
    addFlutedCylinderX(bezelBuilder, 0.87, 1.03, 0.068, 12, 0.0, 0,  Math.PI / 6);
    addFlutedCylinderX(bezelBuilder, 0.87, 1.03, 0.068, 12, 0.0, 0, -Math.PI / 6);
    // Crown guards
    builderAddFlatBox(bezelBuilder, 0.90, 0.01, -0.155, 0.065, 0.065, 0.032, 0.22, 0);
    builderAddFlatBox(bezelBuilder, 0.90, 0.01,  0.155, 0.065, 0.065, 0.032, -0.22, 0);

    const titaniumMat = {
      name: 'Brushed Anisotropic Titanium',
      baseColor: [0.78, 0.80, 0.83],
      metallic: 1.0,
      roughness: 0.26,
      anisotropy: 0.92,
      clearcoat: 0.1
    };
    const bezelPart = finalizeMeshPart(
      'bezel', 0, bezelBuilder.positions, bezelBuilder.normals, bezelBuilder.uvs, bezelBuilder.indices, titaniumMat,
      { tangentMode: 'azimuthal', tangentAxis: 'y' }
    );

    // --- Part 1: Sunburst Sapphire-Blue Dial + Raised Hour Indices + Dauphine Hands ---
    const dialBuilder = createBuilder();
    const dialProfile = [
      { r: 0.001, y: 0.072 },
      { r: 0.180, y: 0.073 },
      { r: 0.360, y: 0.074 },
      { r: 0.540, y: 0.075 },
      { r: 0.692, y: 0.077, sharp: true },
      { r: 0.692, y: 0.062 }
    ];
    builderAddLatheY(dialBuilder, dialProfile, 96);

    // 12 Raised Baton Hour Indices
    for (let h = 0; h < 12; h++) {
      const ang = (h / 12) * TAU;
      const isCardinal = (h % 3 === 0);
      const rMid = isCardinal ? 0.575 : 0.595;
      const len = isCardinal ? 0.072 : 0.052;
      const wid = isCardinal ? 0.018 : 0.011;
      const cx = Math.sin(ang) * rMid;
      const cz = -Math.cos(ang) * rMid;
      if (h === 0) {
        // Double baton at 12 o'clock
        builderAddFlatBox(dialBuilder, -0.022, 0.088, -rMid, 0.013, 0.014, len, 0, 0);
        builderAddFlatBox(dialBuilder,  0.022, 0.088, -rMid, 0.013, 0.014, len, 0, 0);
      } else {
        builderAddFlatBox(dialBuilder, cx, 0.086, cz, wid, 0.013, len, -ang, 0);
      }
    }

    // Classic 10:10 Dauphine Hands + Central Cap + Seconds Hand
    // Hour hand (10 o'clock = -60 deg)
    const hrAng = -Math.PI / 3;
    builderAddFlatBox(dialBuilder, Math.sin(hrAng) * 0.18, 0.106, -Math.cos(hrAng) * 0.18, 0.022, 0.008, 0.21, -hrAng, 0);
    // Minute hand (2 o'clock = +60 deg)
    const minAng = Math.PI / 3;
    builderAddFlatBox(dialBuilder, Math.sin(minAng) * 0.25, 0.120, -Math.cos(minAng) * 0.25, 0.016, 0.007, 0.29, -minAng, 0);
    // Central seconds hand (6 o'clock)
    builderAddFlatBox(dialBuilder, 0.0, 0.132, 0.14, 0.006, 0.004, 0.34, 0, 0);
    // Center pinion boss
    builderAddLatheY(dialBuilder, [
      { r: 0.044, y: 0.075 },
      { r: 0.044, y: 0.140, sharp: true },
      { r: 0.001, y: 0.145 }
    ], 24);

    const dialMat = {
      name: 'Sunburst Sapphire Dial',
      baseColor: [0.06, 0.14, 0.34],
      metallic: 0.85,
      roughness: 0.22,
      anisotropy: 0.75,
      clearcoat: 0.2
    };
    const dialPart = finalizeMeshPart(
      'dial', 1, dialBuilder.positions, dialBuilder.normals, dialBuilder.uvs, dialBuilder.indices, dialMat,
      { tangentMode: 'azimuthal', tangentAxis: 'y' }
    );

    // --- Part 2: Domed Sapphire Crystal Lens ---
    const crystalBuilder = createBuilder();
    const cProfile = [];
    const domeSteps = 18;
    const cRadius = 0.706;
    const yBase = 0.162;
    const domeH = 0.092;

    // Outer convex dome (from rim up to apex)
    cProfile.push({ r: cRadius, y: yBase - 0.018, sharp: true });
    for (let k = 0; k <= domeSteps; k++) {
      const t = k / domeSteps;
      const r = cRadius * Math.cos(t * Math.PI * 0.5);
      const y = yBase + domeH * Math.sin(t * Math.PI * 0.5);
      cProfile.push({ r: Math.max(0.001, r), y: y });
    }
    builderAddLatheY(crystalBuilder, cProfile, 72);

    const crystalMat = {
      name: 'Domed Sapphire Crystal',
      baseColor: [0.96, 0.98, 1.0],
      metallic: 0.0,
      roughness: 0.02,
      transmission: 0.92,
      ior: 1.77,
      dispersion: 0.25,
      clearcoat: 0.6,
      clearcoatRoughness: 0.02
    };
    const crystalPart = finalizeMeshPart(
      'crystal', 2, crystalBuilder.positions, crystalBuilder.normals, crystalBuilder.uvs, crystalBuilder.indices, crystalMat
    );

    // Stand watch gracefully upright facing camera (tilted back 22 deg to catch studio softbox!)
    const standAngle = (68.0 * Math.PI) / 180.0;
    const parts = [bezelPart, dialPart, crystalPart];
    for (let p = 0; p < parts.length; p++) {
      rotatePartVerticesX(parts[p], standAngle);
    }

    const bounds = normalizeModelParts(parts, -0.85, 0.95);
    return finalizeShowcaseRecord(
      'watch',
      'Luxury Chrono Watch',
      'Brushed Anisotropic Titanium · Sunburst Dial · Sapphire Crystal',
      titaniumMat,
      parts,
      bounds
    );
  }

  // ------------------------------------------------------------------------
  // MODEL 3: Draped Velvet Cloth Sculpture (96 x 96 organic gravity folds)
  // ------------------------------------------------------------------------
  function buildClothModel() {
    const N = 96;
    const stride = N + 1;
    const gridPos = new Float32Array(stride * stride * 3);
    const gridUV = new Float32Array(stride * stride * 2);

    const sphereR = 0.42;
    const sphereCenterY = 0.72;
    const dropStart = 0.46; // parametric radius where cloth leaves top sphere cap

    for (let j = 0; j <= N; j++) {
      const vFrac = j / N;
      const v = (vFrac - 0.5) * 2.0; // -1..+1
      for (let i = 0; i <= N; i++) {
        const uFrac = i / N;
        const u = (uFrac - 0.5) * 2.0; // -1..+1

        const rho = Math.hypot(u, v);
        const theta = Math.atan2(v, u);

        // Multi-harmonic organic gravity pleats (asymmetric natural folds)
        const f1 = Math.cos(7.0 * theta + 0.35);
        const f2 = 0.55 * Math.cos(11.0 * theta - 0.90);
        const f3 = 0.30 * Math.sin(15.0 * theta + 1.45);
        const f4 = 0.40 * Math.cos(4.0 * theta - 0.25); // corner weight modulation
        const pleatWave = f1 + f2 + f3 + f4;

        let r, y;
        if (rho <= dropStart) {
          // Smoothly hugs invisible spherical pedestal crown
          const arc = (rho / dropStart) * (Math.PI * 0.48);
          const subtleTension = 0.008 * Math.pow(rho / dropStart, 2.5) * pleatWave;
          r = (sphereR + subtleTension) * Math.sin(arc);
          y = sphereCenterY + (sphereR + subtleTension) * Math.cos(arc);
        } else {
          // Cascading gravity skirt with deepening radial pleats + soft floor pooling
          const s = rho - dropStart; // 0 .. ~0.95 at corners
          const pleatAmp = (0.045 * smoothstep(0.0, 0.22, s) + 0.082 * Math.pow(s, 1.35));
          const flare = 0.24 * Math.pow(s, 1.25);
          r = sphereR + flare + pleatAmp * pleatWave;

          // Gravity fall smoothly approaching studio floor (y = 0) and pooling into soft hem waves
          const rawY = sphereCenterY - 0.98 * s - 0.14 * s * s;
          // Soft-clamp near floor (y >= 0.0) so fabric pools horizontally instead of clipping!
          const floorPool = smoothstep(0.18, -0.25, rawY);
          r += 0.18 * floorPool * (1.0 + 0.25 * pleatWave);
          y = rawY > 0.06
            ? rawY
            : 0.06 * Math.exp((rawY - 0.06) * 5.0) + 0.018 * (0.5 + 0.5 * f1) * floorPool;
        }

        const x = r * Math.cos(theta);
        const z = r * Math.sin(theta);

        const idx = j * stride + i;
        gridPos[idx * 3 + 0] = x;
        gridPos[idx * 3 + 1] = y;
        gridPos[idx * 3 + 2] = z;
        gridUV[idx * 2 + 0] = uFrac;
        gridUV[idx * 2 + 1] = vFrac;
      }
    }

    // Build top surface indices with consistent upward (+Y) / outward winding
    const topIdx = [];
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        const a = j * stride + i;
        const b = a + 1;
        const c = (j + 1) * stride + i;
        const d = c + 1;
        // As i increases (+x), j increases (+z): (b-a) x (c-a) = (+1,0,0) x (0,0,+1) = (0,-1,0),
        // so CCW upward (+Y) is (a, c, d) and (a, d, b)!
        topIdx.push(a, c, d, a, d, b);
      }
    }

    // Compute smooth top normals so we can extrude a thin watertight velvet sheet (no backface holes!)
    const vc = stride * stride;
    const topN = new Float32Array(vc * 3);
    for (let t = 0; t < topIdx.length; t += 3) {
      const i0 = topIdx[t], i1 = topIdx[t + 1], i2 = topIdx[t + 2];
      const p0x = gridPos[i0 * 3], p0y = gridPos[i0 * 3 + 1], p0z = gridPos[i0 * 3 + 2];
      const e1x = gridPos[i1 * 3] - p0x, e1y = gridPos[i1 * 3 + 1] - p0y, e1z = gridPos[i1 * 3 + 2] - p0z;
      const e2x = gridPos[i2 * 3] - p0x, e2y = gridPos[i2 * 3 + 1] - p0y, e2z = gridPos[i2 * 3 + 2] - p0z;
      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;
      topN[i0 * 3] += cx; topN[i0 * 3 + 1] += cy; topN[i0 * 3 + 2] += cz;
      topN[i1 * 3] += cx; topN[i1 * 3 + 1] += cy; topN[i1 * 3 + 2] += cz;
      topN[i2 * 3] += cx; topN[i2 * 3 + 1] += cy; topN[i2 * 3 + 2] += cz;
    }
    for (let k = 0; k < vc; k++) {
      const n = vec3Normalize(topN[k * 3], topN[k * 3 + 1], topN[k * 3 + 2], 0, 1, 0);
      topN[k * 3] = n[0]; topN[k * 3 + 1] = n[1]; topN[k * 3 + 2] = n[2];
    }

    // Assemble watertight thin velvet sheet (top + underside + outward-normal stitched hem)
    const thickness = 0.014;
    const clothBuilder = createBuilder();

    // Top surface
    for (let k = 0; k < vc; k++) {
      const k3 = k * 3, k2 = k * 2;
      builderPushVertex(
        clothBuilder,
        gridPos[k3], gridPos[k3 + 1], gridPos[k3 + 2],
        topN[k3], topN[k3 + 1], topN[k3 + 2],
        gridUV[k2], gridUV[k2 + 1]
      );
    }
    for (let t = 0; t < topIdx.length; t++) clothBuilder.indices.push(topIdx[t]);

    // Underside offset along -N
    for (let k = 0; k < vc; k++) {
      const k3 = k * 3, k2 = k * 2;
      const nx = topN[k3], ny = topN[k3 + 1], nz = topN[k3 + 2];
      builderPushVertex(
        clothBuilder,
        gridPos[k3] - nx * thickness,
        gridPos[k3 + 1] - ny * thickness,
        gridPos[k3 + 2] - nz * thickness,
        -nx, -ny, -nz,
        gridUV[k2], gridUV[k2 + 1]
      );
    }
    for (let t = 0; t < topIdx.length; t += 3) {
      clothBuilder.indices.push(vc + topIdx[t], vc + topIdx[t + 2], vc + topIdx[t + 1]);
    }

    // Stitch 4 perimeter hem edges with exact outward edge normals
    function stitchEdge(edgeIndices) {
      for (let k = 0; k < edgeIndices.length - 1; k++) {
        const i0 = edgeIndices[k], i1 = edgeIndices[k + 1];
        const p0 = [gridPos[i0 * 3], gridPos[i0 * 3 + 1], gridPos[i0 * 3 + 2]];
        const p1 = [gridPos[i1 * 3], gridPos[i1 * 3 + 1], gridPos[i1 * 3 + 2]];
        const b0 = [p0[0] - topN[i0 * 3] * thickness, p0[1] - topN[i0 * 3 + 1] * thickness, p0[2] - topN[i0 * 3 + 2] * thickness];
        const b1 = [p1[0] - topN[i1 * 3] * thickness, p1[1] - topN[i1 * 3 + 1] * thickness, p1[2] - topN[i1 * 3 + 2] * thickness];

        // Outward face normal = (p1 - p0) x (b1 - p0)
        const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
        const e2x = b1[0] - p0[0], e2y = b1[1] - p0[1], e2z = b1[2] - p0[2];
        const en = vec3Normalize(
          e1y * e2z - e1z * e2y,
          e1z * e2x - e1x * e2z,
          e1x * e2y - e1y * e2x,
          0, 1, 0
        );

        const uv0 = [gridUV[i0 * 2], gridUV[i0 * 2 + 1]];
        const uv1 = [gridUV[i1 * 2], gridUV[i1 * 2 + 1]];
        const v0 = builderPushVertex(clothBuilder, p0[0], p0[1], p0[2], en[0], en[1], en[2], uv0[0], uv0[1]);
        const v1 = builderPushVertex(clothBuilder, p1[0], p1[1], p1[2], en[0], en[1], en[2], uv1[0], uv1[1]);
        const v2 = builderPushVertex(clothBuilder, b1[0], b1[1], b1[2], en[0], en[1], en[2], uv1[0], uv1[1]);
        const v3 = builderPushVertex(clothBuilder, b0[0], b0[1], b0[2], en[0], en[1], en[2], uv0[0], uv0[1]);
        clothBuilder.indices.push(v0, v1, v2, v0, v2, v3);
      }
    }
    const eTop = [], eRight = [], eBot = [], eLeft = [];
    for (let i = 0; i <= N; i++) eTop.push(i);
    for (let j = 0; j <= N; j++) eRight.push(j * stride + N);
    for (let i = N; i >= 0; i--) eBot.push(N * stride + i);
    for (let j = N; j >= 0; j--) eLeft.push(j * stride);
    stitchEdge(eTop);
    stitchEdge(eRight);
    stitchEdge(eBot);
    stitchEdge(eLeft);

    const velvetMat = {
      name: 'Royal Emerald Velvet',
      baseColor: [0.10, 0.32, 0.28],
      metallic: 0.0,
      roughness: 0.82,
      sheen: 1.0,
      sheenColor: [0.35, 0.78, 0.64],
      sheenRoughness: 0.38,
      subsurface: 0.25,
      ior: 1.45
    };

    const drapePart = finalizeMeshPart(
      'drape', 0, clothBuilder.positions, clothBuilder.normals, clothBuilder.uvs, clothBuilder.indices, velvetMat
    );

    const parts = [drapePart];
    const bounds = normalizeModelParts(parts, -0.85, 0.95);
    return finalizeShowcaseRecord(
      'cloth',
      'Draped Velvet Cloth',
      'Royal Emerald Velvet · Grazing Sheen · Organic Gravity Folds',
      velvetMat,
      parts,
      bounds
    );
  }

  // ------------------------------------------------------------------------
  // MODEL 4: Crystal Perfume Decanter (16-Flute Crystal Bottle + Gold Cap)
  // ------------------------------------------------------------------------
  function buildDecanterModel() {
    // --- Part 0: Fluted Luxury Glass Perfume Bottle (96 x 48 lathe, 16 crisp flutes) ---
    const bottleBuilder = createBuilder();
    const segs = 96; // Exact 6 segments per flute (16 flutes) for symmetric peaks & troughs!
    const vStations = 48;
    const profile = [];

    for (let k = 0; k <= vStations; k++) {
      const t = k / vStations;
      let y, r, sharp = false;
      if (k === 0) {
        y = 0.0; r = 0.001;
      } else if (k <= 4) {
        // Flat heavy crystal base & chamfered plinth
        const f = k / 4;
        y = lerp(0.0, 0.06, Math.pow(f, 2.0));
        r = lerp(0.46, 0.56, f);
        if (k === 4) sharp = true;
      } else if (k <= 32) {
        // Architectural fluted body tapering gently outward to shoulder
        const f = (k - 4) / 28;
        y = lerp(0.06, 1.12, f);
        r = lerp(0.56, 0.60, Math.sin(f * Math.PI * 0.5)) - 0.015 * Math.sin(f * Math.PI);
      } else if (k <= 42) {
        // Thick lush rounded crystal shoulder curving cleanly into neck
        const f = (k - 32) / 10;
        const a = f * Math.PI * 0.5;
        y = 1.12 + 0.24 * Math.sin(a);
        r = 0.20 + 0.385 * Math.cos(a);
      } else if (k < vStations) {
        // Glass bottle neck collar
        const f = (k - 42) / (vStations - 43);
        y = lerp(1.36, 1.50, f);
        r = 0.20 + 0.012 * Math.sin(f * Math.PI);
      } else {
        y = 1.50; r = 0.001;
      }
      profile.push({ r: r, y: y, sharp: sharp });
    }

    builderAddLatheY(bottleBuilder, profile, segs, function (baseR, y, theta) {
      // Smoothly envelope 16 vertical architectural flutes on main body (y in 0.10 .. 1.16)
      const envBot = smoothstep(0.08, 0.22, y);
      const envTop = smoothstep(1.22, 1.04, y);
      const fluteEnv = envBot * envTop;
      if (fluteEnv <= 1e-4) return baseR;
      // Architectural concave-ribbed flute profile
      const c = Math.cos(16.0 * theta);
      const flute = 0.032 * (0.65 * c + 0.35 * (c * c * 2.0 - 1.0));
      return baseR + fluteEnv * flute;
    });

    const crystalMat = {
      name: 'Dispersive Crystal Glass',
      baseColor: [0.94, 0.86, 0.72],
      metallic: 0.0,
      roughness: 0.04,
      transmission: 0.92,
      ior: 1.56,
      dispersion: 0.55,
      clearcoat: 0.8,
      clearcoatRoughness: 0.03
    };
    const bottlePart = finalizeMeshPart(
      'bottle', 0, bottleBuilder.positions, bottleBuilder.normals, bottleBuilder.uvs, bottleBuilder.indices, crystalMat
    );

    // --- Part 1: Heavy Knurled Brushed-Gold Collar + Faceted Octagonal Stopper Cap ---
    const capBuilder = createBuilder();

    // Knurled brushed-gold collar around bottle neck (32 vertical knurls)
    const collarProfile = [
      { r: 0.001, y: 1.37 },
      { r: 0.232, y: 1.37, sharp: true },
      { r: 0.242, y: 1.39 },
      { r: 0.244, y: 1.44 },
      { r: 0.244, y: 1.51 },
      { r: 0.236, y: 1.54, sharp: true },
      { r: 0.215, y: 1.56, sharp: true },
      { r: 0.001, y: 1.56 }
    ];
    builderAddLatheY(capBuilder, collarProfile, 96, function (baseR, y, theta) {
      if (y > 1.385 && y < 1.535 && baseR > 0.15) {
        return baseR + 0.007 * Math.cos(32.0 * theta);
      }
      return baseR;
    });

    // Heavy Faceted Octagonal Crystal/Gold Architectural Stopper Cap (flat-shaded crisp facets!)
    const capCenter = [0, 1.74, 0];
    const rCapBot = 0.27;
    const rCapMid = 0.355;
    const rCapTop = 0.255;
    const yC0 = 1.555;
    const yC1 = 1.615;
    const yC2 = 1.845;
    const yC3 = 1.915;

    const r0 = [], r1 = [], r2 = [], r3 = [];
    for (let k = 0; k < 8; k++) {
      const a = (k / 8) * TAU + Math.PI / 8;
      const ca = Math.cos(a), sa = -Math.sin(a);
      r0.push([rCapBot * ca, yC0, rCapBot * sa]);
      r1.push([rCapMid * ca, yC1, rCapMid * sa]);
      r2.push([rCapMid * ca, yC2, rCapMid * sa]);
      r3.push([rCapTop * ca, yC3, rCapTop * sa]);
    }
    const botC = [0, yC0, 0];
    const topC = [0, yC3, 0];

    for (let k = 0; k < 8; k++) {
      const kn = (k + 1) % 8;
      builderAddFlatTriOutward(capBuilder, botC, r0[kn], r0[k], capCenter);
      builderAddFlatQuadOutward(capBuilder, r0[k], r0[kn], r1[kn], r1[k], capCenter);
      builderAddFlatQuadOutward(capBuilder, r1[k], r1[kn], r2[kn], r2[k], capCenter);
      builderAddFlatQuadOutward(capBuilder, r2[k], r2[kn], r3[kn], r3[k], capCenter);
      builderAddFlatTriOutward(capBuilder, topC, r3[k], r3[kn], capCenter);
    }

    const capMat = {
      name: 'Brushed Gold Stopper',
      baseColor: [0.96, 0.76, 0.35],
      metallic: 1.0,
      roughness: 0.16,
      anisotropy: 0.65,
      clearcoat: 0.25,
      clearcoatRoughness: 0.06
    };
    const capPart = finalizeMeshPart(
      'cap', 1, capBuilder.positions, capBuilder.normals, capBuilder.uvs, capBuilder.indices, capMat,
      { tangentMode: 'azimuthal', tangentAxis: 'y' }
    );

    const parts = [bottlePart, capPart];
    const bounds = normalizeModelParts(parts, -0.85, 0.95);
    return finalizeShowcaseRecord(
      'decanter',
      'Crystal Perfume Decanter',
      '16-Flute Dispersive Crystal Bottle · Knurled Brushed-Gold Stopper',
      crystalMat,
      parts,
      bounds
    );
  }

  function finalizeShowcaseRecord(id, title, subtitle, defaultMaterial, parts, bounds, textures) {
    let totalVertices = 0;
    let totalTriangles = 0;
    for (let i = 0; i < parts.length; i++) {
      totalVertices += parts[i].vertexCount;
      totalTriangles += parts[i].triCount;
    }
    return {
      id: id,
      title: title,
      subtitle: subtitle,
      defaultMaterial: defaultMaterial,
      parts: parts,
      bounds: bounds,
      totalVertices: totalVertices,
      totalTriangles: totalTriangles,
      textures: textures || []
    };
  }

  const SHOWCASE_MODELS = [
    { index: 0, id: 'ring',      title: 'Solitaire Diamond Ring',      subtitle: '18k Gold · Brilliant-Cut Diamond' },
    { index: 1, id: 'speedform', title: 'Sculpted Supercar Speedform', subtitle: 'Crimson Clearcoat · Tinted Canopy · Brushed Alloy' },
    { index: 2, id: 'watch',     title: 'Luxury Chrono Watch',         subtitle: 'Brushed Titanium · Sunburst Dial · Sapphire Crystal' },
    { index: 3, id: 'cloth',     title: 'Draped Velvet Cloth',         subtitle: 'Royal Emerald Velvet · Grazing Sheen' },
    { index: 4, id: 'decanter',  title: 'Crystal Perfume Decanter',    subtitle: 'Fluted Crystal Glass · Knurled Gold Stopper' }
  ];

  function buildShowcaseModel(idOrIndex) {
    const key = typeof idOrIndex === 'number'
      ? (SHOWCASE_MODELS[idOrIndex] ? SHOWCASE_MODELS[idOrIndex].id : 'ring')
      : String(idOrIndex || 'ring').toLowerCase();

    switch (key) {
      case '0':
      case 'ring':
        return buildRingModel();
      case '1':
      case 'speedform':
        return buildSpeedformModel();
      case '2':
      case 'watch':
        return buildWatchModel();
      case '3':
      case 'cloth':
        return buildClothModel();
      case '4':
      case 'decanter':
        return buildDecanterModel();
      default:
        throw new Error('Unknown showcase model id: ' + idOrIndex);
    }
  }

  // ------------------------------------------------------------------------
  // Real Binary glTF 2.0 (.glb) Parser
  // ------------------------------------------------------------------------
  const GLB_MAGIC = 0x46546C67; // "glTF"
  const GLB_CHUNK_JSON = 0x4E4F534A; // "JSON"
  const GLB_CHUNK_BIN = 0x004E4942;  // "BIN\0"

  const ACCESSOR_NUM_COMPONENTS = {
    SCALAR: 1,
    VEC2: 2,
    VEC3: 3,
    VEC4: 4,
    MAT2: 4,
    MAT3: 9,
    MAT4: 16
  };

  const COMPONENT_BYTE_SIZE = {
    5120: 1, // BYTE
    5121: 1, // UNSIGNED_BYTE
    5122: 2, // SHORT
    5123: 2, // UNSIGNED_SHORT
    5125: 4, // UNSIGNED_INT
    5126: 4  // FLOAT
  };

  function decodeBase64ToBytes(b64) {
    if (typeof Buffer !== 'undefined') {
      const buf = Buffer.from(b64, 'base64');
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function resolveGlbBufferBytes(gltf, binChunk, bufferIndex) {
    const idx = bufferIndex || 0;
    const bufDef = gltf.buffers && gltf.buffers[idx];
    if (!bufDef || !bufDef.uri) {
      if (!binChunk) throw new Error('glTF references binary chunk but BIN chunk is missing');
      return binChunk;
    }
    if (bufDef.uri.indexOf('data:') === 0) {
      const comma = bufDef.uri.indexOf(',');
      return decodeBase64ToBytes(bufDef.uri.slice(comma + 1));
    }
    throw new Error('External glTF buffer URIs are not supported in standalone .glb mode: ' + bufDef.uri);
  }

  function readComponent(dv, offset, componentType, normalized) {
    let v;
    switch (componentType) {
      case 5120: v = dv.getInt8(offset); return normalized ? Math.max(-1.0, v / 127.0) : v;
      case 5121: v = dv.getUint8(offset); return normalized ? v / 255.0 : v;
      case 5122: v = dv.getInt16(offset, true); return normalized ? Math.max(-1.0, v / 32767.0) : v;
      case 5123: v = dv.getUint16(offset, true); return normalized ? v / 65535.0 : v;
      case 5125: return dv.getUint32(offset, true);
      case 5126: return dv.getFloat32(offset, true);
      default: throw new Error('Unsupported glTF componentType: ' + componentType);
    }
  }

  function readAccessorAsFloat32(gltf, binChunk, accessorIndex) {
    const acc = gltf.accessors[accessorIndex];
    const numComp = ACCESSOR_NUM_COMPONENTS[acc.type];
    const compSize = COMPONENT_BYTE_SIZE[acc.componentType];
    if (!numComp || !compSize) {
      throw new Error('Unsupported glTF accessor type/componentType: ' + acc.type + '/' + acc.componentType);
    }
    const count = acc.count;
    const out = new Float32Array(count * numComp);

    if (acc.bufferView !== undefined) {
      const bv = gltf.bufferViews[acc.bufferView];
      const bytes = resolveGlbBufferBytes(gltf, binChunk, bv.buffer);
      const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const baseOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const stride = bv.byteStride || (numComp * compSize);
      const norm = !!acc.normalized;

      for (let i = 0; i < count; i++) {
        const elemOff = baseOffset + i * stride;
        for (let c = 0; c < numComp; c++) {
          out[i * numComp + c] = readComponent(dv, elemOff + c * compSize, acc.componentType, norm);
        }
      }
    }

    // Apply sparse accessor overrides if present
    if (acc.sparse && acc.sparse.count > 0) {
      const sp = acc.sparse;
      const idxBv = gltf.bufferViews[sp.indices.bufferView];
      const idxBytes = resolveGlbBufferBytes(gltf, binChunk, idxBv.buffer);
      const idxDv = new DataView(idxBytes.buffer, idxBytes.byteOffset, idxBytes.byteLength);
      const idxBase = (idxBv.byteOffset || 0) + (sp.indices.byteOffset || 0);
      const idxSize = COMPONENT_BYTE_SIZE[sp.indices.componentType];

      const valBv = gltf.bufferViews[sp.values.bufferView];
      const valBytes = resolveGlbBufferBytes(gltf, binChunk, valBv.buffer);
      const valDv = new DataView(valBytes.buffer, valBytes.byteOffset, valBytes.byteLength);
      const valBase = (valBv.byteOffset || 0) + (sp.values.byteOffset || 0);

      for (let k = 0; k < sp.count; k++) {
        const targetIndex = readComponent(idxDv, idxBase + k * idxSize, sp.indices.componentType, false);
        for (let c = 0; c < numComp; c++) {
          out[targetIndex * numComp + c] = readComponent(
            valDv, valBase + (k * numComp + c) * compSize, acc.componentType, !!acc.normalized
          );
        }
      }
    }

    return out;
  }

  function readAccessorAsUint32(gltf, binChunk, accessorIndex) {
    const acc = gltf.accessors[accessorIndex];
    const bv = gltf.bufferViews[acc.bufferView];
    const bytes = resolveGlbBufferBytes(gltf, binChunk, bv.buffer);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const baseOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const compSize = COMPONENT_BYTE_SIZE[acc.componentType];
    const stride = bv.byteStride || compSize;
    const count = acc.count;
    const out = new Uint32Array(count);

    for (let i = 0; i < count; i++) {
      const off = baseOffset + i * stride;
      if (acc.componentType === 5123) out[i] = dv.getUint16(off, true);
      else if (acc.componentType === 5125) out[i] = dv.getUint32(off, true);
      else if (acc.componentType === 5121) out[i] = dv.getUint8(off);
      else throw new Error('Unsupported glTF index componentType: ' + acc.componentType);
    }
    return out;
  }

  function extractGlbImage(gltf, binChunk, textureInfo) {
    if (!textureInfo || textureInfo.index === undefined) return null;
    const tex = gltf.textures && gltf.textures[textureInfo.index];
    if (!tex || tex.source === undefined) return null;
    const img = gltf.images && gltf.images[tex.source];
    if (!img) return null;

    let bytes = null;
    let mimeType = img.mimeType || 'image/png';

    if (img.bufferView !== undefined) {
      const bv = gltf.bufferViews[img.bufferView];
      const src = resolveGlbBufferBytes(gltf, binChunk, bv.buffer);
      const start = bv.byteOffset || 0;
      bytes = src.slice(start, start + bv.byteLength);
    } else if (img.uri && img.uri.indexOf('data:') === 0) {
      const semi = img.uri.indexOf(';');
      if (semi > 5) mimeType = img.uri.slice(5, semi);
      const comma = img.uri.indexOf(',');
      bytes = decodeBase64ToBytes(img.uri.slice(comma + 1));
    }

    if (!bytes) return null;
    const blob = typeof Blob !== 'undefined' ? new Blob([bytes], { type: mimeType }) : null;
    return {
      name: img.name || ('texture_' + tex.source),
      mimeType: mimeType,
      bytes: bytes,
      blob: blob
    };
  }

  function extractGlbMaterial(gltf, binChunk, matIndex, texturesOut) {
    if (matIndex === undefined || !gltf.materials || !gltf.materials[matIndex]) {
      return {
        name: 'Default PBR',
        baseColor: [0.85, 0.85, 0.88],
        metallic: 0.0,
        roughness: 0.5,
        ior: 1.5
      };
    }

    const m = gltf.materials[matIndex];
    const pbr = m.pbrMetallicRoughness || {};
    const bcf = pbr.baseColorFactor || [1.0, 1.0, 1.0, 1.0];
    const ext = m.extensions || {};
    const extras = m.extras || {};

    const preset = {
      name: m.name || ('Material_' + matIndex),
      baseColor: [bcf[0], bcf[1], bcf[2]],
      metallic: pbr.metallicFactor !== undefined ? pbr.metallicFactor : 1.0,
      roughness: pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 1.0
    };

    if (bcf.length >= 4 && bcf[3] < 1.0) {
      preset.alpha = bcf[3];
    }

    if (m.emissiveFactor) {
      preset.emissive = [m.emissiveFactor[0], m.emissiveFactor[1], m.emissiveFactor[2]];
    }

    if (ext.KHR_materials_clearcoat) {
      const cc = ext.KHR_materials_clearcoat;
      preset.clearcoat = cc.clearcoatFactor !== undefined ? cc.clearcoatFactor : 0.0;
      preset.clearcoatRoughness = cc.clearcoatRoughnessFactor !== undefined ? cc.clearcoatRoughnessFactor : 0.0;
    }

    if (ext.KHR_materials_transmission) {
      const tr = ext.KHR_materials_transmission;
      preset.transmission = tr.transmissionFactor !== undefined ? tr.transmissionFactor : 0.0;
    }

    if (ext.KHR_materials_ior) {
      preset.ior = ext.KHR_materials_ior.ior !== undefined ? ext.KHR_materials_ior.ior : 1.5;
    } else if (extras.ior !== undefined) {
      preset.ior = extras.ior;
    }

    if (ext.KHR_materials_dispersion) {
      preset.dispersion = ext.KHR_materials_dispersion.dispersion !== undefined
        ? ext.KHR_materials_dispersion.dispersion : 0.0;
    }

    if (ext.KHR_materials_anisotropy) {
      preset.anisotropy = ext.KHR_materials_anisotropy.anisotropyStrength !== undefined
        ? ext.KHR_materials_anisotropy.anisotropyStrength : 0.0;
    }

    if (ext.KHR_materials_sheen) {
      const sh = ext.KHR_materials_sheen;
      const sc = sh.sheenColorFactor || [0, 0, 0];
      preset.sheenColor = [sc[0], sc[1], sc[2]];
      preset.sheenRoughness = sh.sheenRoughnessFactor !== undefined ? sh.sheenRoughnessFactor : 0.0;
      preset.sheen = extras.sheen !== undefined
        ? extras.sheen
        : (Math.max(sc[0], sc[1], sc[2]) > 0.0 ? 1.0 : 0.0);
    }

    if (extras.subsurface !== undefined) {
      preset.subsurface = extras.subsurface;
    }

    if (pbr.baseColorTexture) {
      const texObj = extractGlbImage(gltf, binChunk, pbr.baseColorTexture);
      if (texObj) {
        preset.baseColorTexture = texObj;
        texturesOut.push(texObj);
      }
    }

    return preset;
  }

  function parseGlbArrayBuffer(arrayBuffer, filename) {
    let rawBytes;
    if (arrayBuffer instanceof ArrayBuffer) {
      rawBytes = new Uint8Array(arrayBuffer);
    } else if (ArrayBuffer.isView(arrayBuffer)) {
      rawBytes = new Uint8Array(arrayBuffer.buffer, arrayBuffer.byteOffset, arrayBuffer.byteLength);
    } else {
      throw new Error('parseGlbArrayBuffer expects an ArrayBuffer or TypedArray');
    }

    if (rawBytes.byteLength < 20) {
      throw new Error('Invalid GLB: file too short (' + rawBytes.byteLength + ' bytes)');
    }

    const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
    const magic = dv.getUint32(0, true);
    const version = dv.getUint32(4, true);
    const totalLength = dv.getUint32(8, true);

    if (magic !== GLB_MAGIC) {
      throw new Error('Invalid GLB magic: 0x' + magic.toString(16) + ' (expected 0x46546c67)');
    }
    if (version !== 2) {
      throw new Error('Unsupported GLB version: ' + version + ' (only glTF 2.0 supported)');
    }
    if (totalLength > rawBytes.byteLength) {
      throw new Error('Truncated GLB: header declares ' + totalLength + ' bytes, got ' + rawBytes.byteLength);
    }

    let gltf = null;
    let binChunk = null;
    let offset = 12;

    while (offset + 8 <= totalLength) {
      const chunkLength = dv.getUint32(offset, true);
      const chunkType = dv.getUint32(offset + 4, true);
      const dataStart = offset + 8;
      if (dataStart + chunkLength > totalLength) {
        throw new Error('Truncated GLB chunk at offset ' + offset);
      }
      if (chunkType === GLB_CHUNK_JSON) {
        const jsonBytes = rawBytes.subarray(dataStart, dataStart + chunkLength);
        const jsonText = new TextDecoder('utf-8').decode(jsonBytes);
        gltf = JSON.parse(jsonText);
      } else if (chunkType === GLB_CHUNK_BIN) {
        binChunk = rawBytes.subarray(dataStart, dataStart + chunkLength);
      }
      offset = dataStart + chunkLength;
    }

    if (!gltf) {
      throw new Error('Invalid GLB: missing JSON chunk');
    }

    const parts = [];
    const textures = [];

    function processMesh(meshIndex, worldMat, nodeName) {
      const mesh = gltf.meshes && gltf.meshes[meshIndex];
      if (!mesh || !mesh.primitives) return;

      const normInfo = mat3NormalFromMat4(worldMat);
      const nm = normInfo.m;
      const flipped = normInfo.det < 0.0;

      for (let p = 0; p < mesh.primitives.length; p++) {
        const prim = mesh.primitives[p];
        const mode = prim.mode !== undefined ? prim.mode : 4; // 4 = TRIANGLES
        if (mode !== 4 && mode !== 5 && mode !== 6) continue;
        if (!prim.attributes || prim.attributes.POSITION === undefined) continue;

        const rawPos = readAccessorAsFloat32(gltf, binChunk, prim.attributes.POSITION);
        const vc = Math.floor(rawPos.length / 3);
        const xPos = new Float32Array(vc * 3);

        for (let i = 0; i < vc; i++) {
          const i3 = i * 3;
          const x = rawPos[i3], y = rawPos[i3 + 1], z = rawPos[i3 + 2];
          xPos[i3 + 0] = worldMat[0] * x + worldMat[4] * y + worldMat[8] * z + worldMat[12];
          xPos[i3 + 1] = worldMat[1] * x + worldMat[5] * y + worldMat[9] * z + worldMat[13];
          xPos[i3 + 2] = worldMat[2] * x + worldMat[6] * y + worldMat[10] * z + worldMat[14];
        }

        let xNrm = null;
        if (prim.attributes.NORMAL !== undefined) {
          const rawNrm = readAccessorAsFloat32(gltf, binChunk, prim.attributes.NORMAL);
          xNrm = new Float32Array(vc * 3);
          for (let i = 0; i < vc; i++) {
            const i3 = i * 3;
            const nx = rawNrm[i3], ny = rawNrm[i3 + 1], nz = rawNrm[i3 + 2];
            const tx = nm[0] * nx + nm[3] * ny + nm[6] * nz;
            const ty = nm[1] * nx + nm[4] * ny + nm[7] * nz;
            const tz = nm[2] * nx + nm[5] * ny + nm[8] * nz;
            const u = vec3Normalize(tx, ty, tz, 0, 1, 0);
            xNrm[i3] = u[0]; xNrm[i3 + 1] = u[1]; xNrm[i3 + 2] = u[2];
          }
        }

        const uv = prim.attributes.TEXCOORD_0 !== undefined
          ? readAccessorAsFloat32(gltf, binChunk, prim.attributes.TEXCOORD_0)
          : null;

        let xTan = null;
        if (prim.attributes.TANGENT !== undefined) {
          const rawTan = readAccessorAsFloat32(gltf, binChunk, prim.attributes.TANGENT);
          xTan = new Float32Array(vc * 4);
          for (let i = 0; i < vc; i++) {
            const i4 = i * 4;
            const tx = rawTan[i4], ty = rawTan[i4 + 1], tz = rawTan[i4 + 2], tw = rawTan[i4 + 3];
            const rx = worldMat[0] * tx + worldMat[4] * ty + worldMat[8] * tz;
            const ry = worldMat[1] * tx + worldMat[5] * ty + worldMat[9] * tz;
            const rz = worldMat[2] * tx + worldMat[6] * ty + worldMat[10] * tz;
            const u = vec3Normalize(rx, ry, rz, 1, 0, 0);
            xTan[i4] = u[0]; xTan[i4 + 1] = u[1]; xTan[i4 + 2] = u[2];
            xTan[i4 + 3] = flipped ? -tw : tw;
          }
        }

        let rawIdx;
        if (prim.indices !== undefined) {
          rawIdx = readAccessorAsUint32(gltf, binChunk, prim.indices);
        } else {
          rawIdx = new Uint32Array(vc);
          for (let i = 0; i < vc; i++) rawIdx[i] = i;
        }

        // Convert TRIANGLE_STRIP (5) or TRIANGLE_FAN (6) to TRIANGLES (4)
        let triIdx;
        if (mode === 4) {
          triIdx = rawIdx;
        } else if (mode === 5) {
          const list = [];
          for (let i = 0; i + 2 < rawIdx.length; i++) {
            if ((i & 1) === 0) list.push(rawIdx[i], rawIdx[i + 1], rawIdx[i + 2]);
            else list.push(rawIdx[i + 1], rawIdx[i], rawIdx[i + 2]);
          }
          triIdx = new Uint32Array(list);
        } else {
          const list = [];
          for (let i = 1; i + 1 < rawIdx.length; i++) {
            list.push(rawIdx[0], rawIdx[i], rawIdx[i + 1]);
          }
          triIdx = new Uint32Array(list);
        }

        if (flipped) {
          const flippedIdx = new Uint32Array(triIdx.length);
          for (let i = 0; i + 2 < triIdx.length; i += 3) {
            flippedIdx[i] = triIdx[i];
            flippedIdx[i + 1] = triIdx[i + 2];
            flippedIdx[i + 2] = triIdx[i + 1];
          }
          triIdx = flippedIdx;
        }

        const matPreset = extractGlbMaterial(gltf, binChunk, prim.material, textures);
        const partName = mesh.name || nodeName || ('mesh_' + meshIndex + '_' + p);
        const part = finalizeMeshPart(
          partName,
          parts.length,
          xPos,
          xNrm,
          uv,
          triIdx,
          matPreset,
          xTan ? { tangents: xTan } : undefined
        );
        parts.push(part);
      }
    }

    function traverseNode(nodeIndex, parentMat) {
      const node = gltf.nodes && gltf.nodes[nodeIndex];
      if (!node) return;
      const localMat = node.matrix
        ? new Float64Array(node.matrix)
        : mat4FromTRS(node.translation, node.rotation, node.scale);
      const worldMat = mat4Multiply(parentMat, localMat);

      if (node.mesh !== undefined) {
        processMesh(node.mesh, worldMat, node.name);
      }
      if (node.children) {
        for (let c = 0; c < node.children.length; c++) {
          traverseNode(node.children[c], worldMat);
        }
      }
    }

    const identity = mat4Identity();
    if (gltf.scenes && gltf.scenes.length > 0) {
      const scene = gltf.scenes[gltf.scene !== undefined ? gltf.scene : 0] || gltf.scenes[0];
      const rootNodes = scene.nodes || [];
      for (let i = 0; i < rootNodes.length; i++) {
        traverseNode(rootNodes[i], identity);
      }
    } else if (gltf.nodes && gltf.nodes.length > 0) {
      // Find nodes that are not children of any other node
      const childSet = new Set();
      for (let i = 0; i < gltf.nodes.length; i++) {
        const ch = gltf.nodes[i].children;
        if (ch) for (let k = 0; k < ch.length; k++) childSet.add(ch[k]);
      }
      for (let i = 0; i < gltf.nodes.length; i++) {
        if (!childSet.has(i)) traverseNode(i, identity);
      }
    } else if (gltf.meshes && gltf.meshes.length > 0) {
      for (let i = 0; i < gltf.meshes.length; i++) {
        processMesh(i, identity, gltf.meshes[i].name);
      }
    }

    if (parts.length === 0) {
      throw new Error('GLB contains no renderable triangle meshes');
    }

    const bounds = normalizeModelParts(parts, -0.85, 0.95);
    const title = (gltf.asset && gltf.asset.extras && gltf.asset.extras.title)
      || (filename ? filename.replace(/\.glb$/i, '') : 'Imported glTF 2.0 Model');
    const subtitle = (gltf.asset && gltf.asset.extras && gltf.asset.extras.subtitle)
      || ('glTF 2.0 Binary · ' + parts.length + (parts.length === 1 ? ' part' : ' parts'));

    return finalizeShowcaseRecord(
      (gltf.asset && gltf.asset.extras && gltf.asset.extras.id) || 'glb_import',
      title,
      subtitle,
      parts[0].materialPreset,
      parts,
      bounds,
      textures
    );
  }

  // ------------------------------------------------------------------------
  // Real Binary glTF 2.0 (.glb) Exporter
  // ------------------------------------------------------------------------
  function exportModelToGlb(model) {
    if (!model || !model.parts || model.parts.length === 0) {
      throw new Error('exportModelToGlb requires a model with at least one part');
    }

    const binParts = [];
    let binByteLength = 0;

    function appendToBin(typedArray) {
      // Align each bufferView to 4-byte boundary
      const pad = (4 - (binByteLength % 4)) % 4;
      if (pad > 0) {
        binParts.push(new Uint8Array(pad));
        binByteLength += pad;
      }
      const byteOffset = binByteLength;
      const bytes = new Uint8Array(typedArray.buffer, typedArray.byteOffset, typedArray.byteLength);
      binParts.push(bytes);
      binByteLength += bytes.byteLength;
      return { byteOffset: byteOffset, byteLength: bytes.byteLength };
    }

    const bufferViews = [];
    const accessors = [];
    const materials = [];
    const meshes = [];
    const nodes = [];
    const extensionsUsedSet = new Set();

    for (let p = 0; p < model.parts.length; p++) {
      const part = model.parts[p];
      const vc = part.vertexCount;
      const v = part.vertices;

      const posArr = new Float32Array(vc * 3);
      const nrmArr = new Float32Array(vc * 3);
      const uvArr = new Float32Array(vc * 2);
      const tanArr = new Float32Array(vc * 4);

      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

      for (let i = 0; i < vc; i++) {
        const o = i * VERTEX_STRIDE_FLOATS;
        const px = v[o + 0], py = v[o + 1], pz = v[o + 2];
        posArr[i * 3 + 0] = px; posArr[i * 3 + 1] = py; posArr[i * 3 + 2] = pz;
        if (px < minX) minX = px; if (px > maxX) maxX = px;
        if (py < minY) minY = py; if (py > maxY) maxY = py;
        if (pz < minZ) minZ = pz; if (pz > maxZ) maxZ = pz;

        nrmArr[i * 3 + 0] = v[o + 3]; nrmArr[i * 3 + 1] = v[o + 4]; nrmArr[i * 3 + 2] = v[o + 5];
        uvArr[i * 2 + 0] = v[o + 6];  uvArr[i * 2 + 1] = v[o + 7];
        tanArr[i * 4 + 0] = v[o + 8]; tanArr[i * 4 + 1] = v[o + 9];
        tanArr[i * 4 + 2] = v[o + 10]; tanArr[i * 4 + 3] = v[o + 11];
      }

      const useU16 = vc <= 65535;
      const idxArr = useU16 ? new Uint16Array(part.indices) : new Uint32Array(part.indices);

      // BufferViews & Accessors
      const posSlice = appendToBin(posArr);
      const posBv = bufferViews.length;
      bufferViews.push({ buffer: 0, byteOffset: posSlice.byteOffset, byteLength: posSlice.byteLength, target: 34962 });
      const posAcc = accessors.length;
      accessors.push({
        bufferView: posBv, componentType: 5126, count: vc, type: 'VEC3',
        min: [minX, minY, minZ], max: [maxX, maxY, maxZ]
      });

      const nrmSlice = appendToBin(nrmArr);
      const nrmBv = bufferViews.length;
      bufferViews.push({ buffer: 0, byteOffset: nrmSlice.byteOffset, byteLength: nrmSlice.byteLength, target: 34962 });
      const nrmAcc = accessors.length;
      accessors.push({ bufferView: nrmBv, componentType: 5126, count: vc, type: 'VEC3' });

      const uvSlice = appendToBin(uvArr);
      const uvBv = bufferViews.length;
      bufferViews.push({ buffer: 0, byteOffset: uvSlice.byteOffset, byteLength: uvSlice.byteLength, target: 34962 });
      const uvAcc = accessors.length;
      accessors.push({ bufferView: uvBv, componentType: 5126, count: vc, type: 'VEC2' });

      const tanSlice = appendToBin(tanArr);
      const tanBv = bufferViews.length;
      bufferViews.push({ buffer: 0, byteOffset: tanSlice.byteOffset, byteLength: tanSlice.byteLength, target: 34962 });
      const tanAcc = accessors.length;
      accessors.push({ bufferView: tanBv, componentType: 5126, count: vc, type: 'VEC4' });

      const idxSlice = appendToBin(idxArr);
      const idxBv = bufferViews.length;
      bufferViews.push({ buffer: 0, byteOffset: idxSlice.byteOffset, byteLength: idxSlice.byteLength, target: 34963 });
      const idxAcc = accessors.length;
      accessors.push({ bufferView: idxBv, componentType: useU16 ? 5123 : 5125, count: idxArr.length, type: 'SCALAR' });

      // Material + KHR_materials_* extensions
      const mp = part.materialPreset || {};
      const bc = mp.baseColor || [0.85, 0.85, 0.88];
      const matDef = {
        name: mp.name || part.name,
        pbrMetallicRoughness: {
          baseColorFactor: [bc[0], bc[1], bc[2], mp.alpha !== undefined ? mp.alpha : 1.0],
          metallicFactor: mp.metallic !== undefined ? mp.metallic : 0.0,
          roughnessFactor: mp.roughness !== undefined ? mp.roughness : 0.5
        }
      };

      const ext = {};
      const extras = {};

      if (mp.clearcoat !== undefined && mp.clearcoat > 0.0) {
        extensionsUsedSet.add('KHR_materials_clearcoat');
        ext.KHR_materials_clearcoat = {
          clearcoatFactor: mp.clearcoat,
          clearcoatRoughnessFactor: mp.clearcoatRoughness !== undefined ? mp.clearcoatRoughness : 0.0
        };
      }
      if (mp.transmission !== undefined && mp.transmission > 0.0) {
        extensionsUsedSet.add('KHR_materials_transmission');
        ext.KHR_materials_transmission = {
          transmissionFactor: mp.transmission
        };
      }
      if (mp.ior !== undefined && Math.abs(mp.ior - 1.5) > 1e-5) {
        extensionsUsedSet.add('KHR_materials_ior');
        ext.KHR_materials_ior = { ior: mp.ior };
      } else if (mp.ior !== undefined) {
        extras.ior = mp.ior;
      }
      if (mp.dispersion !== undefined && mp.dispersion > 0.0) {
        extensionsUsedSet.add('KHR_materials_dispersion');
        ext.KHR_materials_dispersion = { dispersion: mp.dispersion };
      }
      if (mp.anisotropy !== undefined && mp.anisotropy > 0.0) {
        extensionsUsedSet.add('KHR_materials_anisotropy');
        ext.KHR_materials_anisotropy = { anisotropyStrength: mp.anisotropy };
      }
      if ((mp.sheen !== undefined && mp.sheen > 0.0) || mp.sheenColor) {
        extensionsUsedSet.add('KHR_materials_sheen');
        const sc = mp.sheenColor || [1.0, 1.0, 1.0];
        ext.KHR_materials_sheen = {
          sheenColorFactor: [sc[0], sc[1], sc[2]],
          sheenRoughnessFactor: mp.sheenRoughness !== undefined ? mp.sheenRoughness : 0.5
        };
        if (mp.sheen !== undefined) extras.sheen = mp.sheen;
      }
      if (mp.subsurface !== undefined && mp.subsurface > 0.0) {
        extras.subsurface = mp.subsurface;
      }
      if (mp.emissive) {
        matDef.emissiveFactor = [mp.emissive[0], mp.emissive[1], mp.emissive[2]];
      }

      if (Object.keys(ext).length > 0) matDef.extensions = ext;
      if (Object.keys(extras).length > 0) matDef.extras = extras;

      const matIdx = materials.length;
      materials.push(matDef);

      const meshIdx = meshes.length;
      meshes.push({
        name: part.name,
        primitives: [{
          attributes: {
            POSITION: posAcc,
            NORMAL: nrmAcc,
            TEXCOORD_0: uvAcc,
            TANGENT: tanAcc
          },
          indices: idxAcc,
          material: matIdx,
          mode: 4
        }]
      });

      nodes.push({ name: part.name, mesh: meshIdx });
    }

    // Pad BIN chunk to 4-byte boundary with 0x00
    const binPad = (4 - (binByteLength % 4)) % 4;
    if (binPad > 0) {
      binParts.push(new Uint8Array(binPad));
      binByteLength += binPad;
    }

    const gltf = {
      asset: {
        version: '2.0',
        generator: 'Flint PBR Viewer Geometry & glTF 2.0 Codec',
        extras: {
          id: model.id || 'flint_export',
          title: model.title || 'Flint Showcase Model',
          subtitle: model.subtitle || ''
        }
      },
      scene: 0,
      scenes: [{ name: model.title || 'Scene', nodes: nodes.map(function (_, i) { return i; }) }],
      nodes: nodes,
      meshes: meshes,
      materials: materials,
      accessors: accessors,
      bufferViews: bufferViews,
      buffers: [{ byteLength: binByteLength }]
    };

    if (extensionsUsedSet.size > 0) {
      gltf.extensionsUsed = Array.from(extensionsUsedSet);
    }

    const jsonRaw = new TextEncoder().encode(JSON.stringify(gltf));
    const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
    const jsonChunkLen = jsonRaw.byteLength + jsonPad;

    const totalLen = 12 + 8 + jsonChunkLen + 8 + binByteLength;
    const glb = new Uint8Array(totalLen);
    const dv = new DataView(glb.buffer);

    // 12-byte GLB header
    dv.setUint32(0, GLB_MAGIC, true);
    dv.setUint32(4, 2, true);
    dv.setUint32(8, totalLen, true);

    // JSON chunk
    let off = 12;
    dv.setUint32(off, jsonChunkLen, true);
    dv.setUint32(off + 4, GLB_CHUNK_JSON, true);
    off += 8;
    glb.set(jsonRaw, off);
    off += jsonRaw.byteLength;
    for (let i = 0; i < jsonPad; i++) glb[off++] = 0x20; // ASCII space padding per spec

    // BIN chunk
    dv.setUint32(off, binByteLength, true);
    dv.setUint32(off + 4, GLB_CHUNK_BIN, true);
    off += 8;
    for (let i = 0; i < binParts.length; i++) {
      glb.set(binParts[i], off);
      off += binParts[i].byteLength;
    }

    return glb;
  }

  // ------------------------------------------------------------------------
  // Public API Export (`window.FlintGeo`)
  // ------------------------------------------------------------------------
  const FlintGeo = {
    VERTEX_STRIDE_FLOATS: VERTEX_STRIDE_FLOATS,
    VERTEX_STRIDE_BYTES: VERTEX_STRIDE_BYTES,
    SHOWCASE_MODELS: SHOWCASE_MODELS,
    finalizeMeshPart: finalizeMeshPart,
    computeModelBounds: computeModelBounds,
    normalizeModelParts: normalizeModelParts,
    buildShowcaseModel: buildShowcaseModel,
    parseGlbArrayBuffer: parseGlbArrayBuffer,
    exportModelToGlb: exportModelToGlb
  };

  if (typeof window !== 'undefined') {
    window.FlintGeo = FlintGeo;
  }
  if (root && (typeof window === 'undefined' || root !== window)) {
    root.FlintGeo = FlintGeo;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = FlintGeo;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
