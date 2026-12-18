// CPU storage and optional WebGL uploads for meshes edited by the Wasm callback.
function makeFlintGeometry(gl, geometry, draws, firstHandle = draws.length) {
  const maxElements = 1 << 20, maxMeshes = 4096;
  let ownedVertices = 0, ownedTriangles = 0, ownedMeshes = 0;
  let sums = new Float64Array(0);
  let memory;
  const pending = new Set();
  const captured = draws.length, generated = new Map(), freeGeometry = [];
  let nextHandle = firstHandle;
  const owned = new Set();
  const shared = new WeakMap();

  function drawAt(handle) {
    return handle >= 0 && handle < captured ? draws[handle] : draws[generated.get(handle)];
  }

  function meshAt(draw) {
    return geometry[drawAt(draw)?.id];
  }

  function storeGeometry(mesh) {
    const slot = freeGeometry.pop() ?? geometry.length;
    geometry[slot] = mesh;
    return slot;
  }

  function triangleCount(mesh) {
    return Math.floor((mesh.indices || mesh.vertices) / 3);
  }

  function allocate(vertices, triangles, source, replacing=null) {
    if (vertices < 3 || triangles < 1 || ownedMeshes - Number(Boolean(replacing)) >= maxMeshes ||
        vertices > maxElements - ownedVertices + (replacing?.vertices || 0) ||
        triangles > maxElements - ownedTriangles + (replacing ? triangleCount(replacing) : 0))
      return null;
    const indices = source?.indices?.length
      ? source.indices.slice(0, triangles * 3)
      : new Uint32Array(triangles * 3);
    if (source && !source.indices?.length) {
      // DrawArrays groups consecutive vertices into triangles.
      for (let i = 0; i < indices.length; i++) indices[i] = i;
    }
    const mesh = {
      mutable: true, vao: null, buffers: null, vertices, indices: indices.length,
      source: {
        positions: source ? source.positions.slice() : new Float32Array(3 * vertices),
        normals: source?.normals?.length === 3 * vertices ? source.normals.slice() : null,
        uvs: source?.uvs?.length === 2 * vertices ? source.uvs.slice() : null,
        uvs1: source?.uvs1?.length === 2 * vertices ? source.uvs1.slice() : null,
        colors: source?.colors?.length === 4 * vertices ? source.colors.slice() : null,
        indices, meshlets: source?.meshlets || null,
      },
      positionRevision: 0, dirty: {},
    };
    owned.add(mesh);
    ownedMeshes++;
    ownedVertices += vertices;
    ownedTriangles += triangles;
    pending.add(mesh);
    return mesh;
  }

  function editable(draw, original) {
    // CPU edits and GPU buffers belong to the draw on its first mutation.
    if (original.mutable && (original.references ?? 1) === 1) {
      if (original.shareKey) {shared.delete(original.shareKey);delete original.shareKey;}
      return original;
    }
    const copy = allocate(original.vertices, triangleCount(original), original.source);
    if (copy) {
      if(original.references>1)original.references--;
      drawAt(draw).id = storeGeometry(copy);
    }
    return copy;
  }

  // Coalesce scalar and bulk edits into one GPU upload per attribute per frame.
  function changed(mesh, field, start, end) {
    if (field === "positions" || field === "indices") mesh.source.meshlets = null;
    const range = mesh.dirty[field];
    if (range) {
      range[0] = Math.min(start, range[0]);
      range[1] = Math.max(end, range[1]);
    } else {
      mesh.dirty[field] = [start, end];
    }
    if (field === "positions") mesh.positionRevision++;
    pending.add(mesh);
  }

  function createMesh(vertices, triangles, source = null) {
    if (nextHandle > 0x7fffffff) return -1;
    const mesh = allocate(vertices, triangles, source);
    if (!mesh) return -1;
    return newDraw(storeGeometry(mesh));
  }

  function newDraw(id) {
    const handle = nextHandle++;
    generated.set(handle, draws.length);
    draws.push({
      id, handle,
      matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      color: [1, 1, 1], emission: [0, 0, 0], surface: [0.45, 0, 1, 0],
      uvScale: [1, 1], coat: [0, .08], blend: 0, maps: [0, 0, 0, 0],
    });
    return handle;
  }

  function releaseStorage(mesh) {
    pending.delete(mesh);
    owned.delete(mesh);
    if (mesh.buffers) {
      gl.deleteVertexArray(mesh.vao);
      for (const buffer of Object.values(mesh.buffers)) gl.deleteBuffer(buffer);
    }
    ownedVertices -= mesh.vertices;
    ownedTriangles -= triangleCount(mesh);
    ownedMeshes--;
  }

  function removeMesh(handle) {
    const slot = generated.get(handle);
    if (slot === undefined) return 0;
    const id = draws[slot].id;
    const mesh=geometry[id];
    if(mesh.references>1)mesh.references--;
    else{
      if(mesh.shareKey)shared.delete(mesh.shareKey);
      releaseStorage(mesh);
      geometry[id]=null;
      freeGeometry.push(id);
    }
    const last = draws.pop();
    if (slot < draws.length) {
      draws[slot] = last;
      generated.set(last.handle, slot);
    }
    generated.delete(handle);
    return 1;
  }

  function setVertex(draw, vertex, x, y, z) {
    const mesh = meshAt(draw);
    if (!mesh || vertex < 0 || vertex >= mesh.vertices ||
        !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return 0;
    const p = mesh.source.positions, i = 3 * vertex;
    if (p[i] === x && p[i + 1] === y && p[i + 2] === z) return 1;
    const target = editable(draw, mesh);
    if (!target) return 0;
    const out = target.source.positions;
    out[i] = x;
    out[i + 1] = y;
    out[i + 2] = z;
    changed(target, "positions", i, i + 3);
    return 1;
  }

  function setTriangle(draw, triangle, a, b, c) {
    const mesh = meshAt(draw);
    if (!mesh || triangle < 0 || triangle >= triangleCount(mesh) ||
        a < 0 || a >= mesh.vertices || b < 0 || b >= mesh.vertices ||
        c < 0 || c >= mesh.vertices) return 0;
    const old = mesh.source.indices, i = 3 * triangle;
    if (old?.length ? old[i] === a && old[i + 1] === b && old[i + 2] === c
                    : i === a && i + 1 === b && i + 2 === c) return 1;
    const target = editable(draw, mesh);
    if (!target) return 0;
    const out = target.source.indices;
    out[i] = a;
    out[i + 1] = b;
    out[i + 2] = c;
    changed(target, "indices", i, i + 3);
    return 1;
  }

  function setUV(draw, vertex, u, v) {
    const mesh = meshAt(draw);
    if (!mesh || vertex < 0 || vertex >= mesh.vertices || !Number.isFinite(u) || !Number.isFinite(v))
      return 0;
    const old = mesh.source.uvs, i = vertex * 2;
    if ((old?.[i] ?? 0) === u && (old?.[i + 1] ?? 0) === v) return 1;
    const target = editable(draw, mesh);
    if (!target) return 0;
    const data = target.source.uvs ??= new Float32Array(target.vertices * 2);
    data[i] = u;
    data[i + 1] = v;
    changed(target, "uvs", i, i + 2);
    return 1;
  }

  function colorByte(value) {
    return Math.round(Math.max(0, Math.min(1, value)) * 255);
  }

  function setVertexColor(draw, vertex, r, g, b, a) {
    const mesh = meshAt(draw);
    if (!mesh || vertex < 0 || vertex >= mesh.vertices || !Number.isFinite(r) ||
        !Number.isFinite(g) || !Number.isFinite(b) || !Number.isFinite(a)) return 0;
    const red = colorByte(r), green = colorByte(g), blue = colorByte(b), alpha = colorByte(a);
    const old = mesh.source.colors, i = vertex * 4;
    if ((old?.[i] ?? 255) === red && (old?.[i + 1] ?? 255) === green &&
        (old?.[i + 2] ?? 255) === blue && (old?.[i + 3] ?? 255) === alpha) return 1;
    const target = editable(draw, mesh);
    if (!target) return 0;
    const data = target.source.colors ??= new Uint8Array(target.vertices * 4).fill(255);
    data[i] = red;
    data[i + 1] = green;
    data[i + 2] = blue;
    data[i + 3] = alpha;
    changed(target, "colors", i, i + 4);
    return 1;
  }

  function setRange(draw, first, address, length, field, width, Type) {
    const mesh = meshAt(draw);
    if (!mesh || !Number.isInteger(first) || !Number.isInteger(length) ||
        first < 0 || length < 0 || length % width) return 0;
    const indexed = field === "indices";
    const capacity = indexed ? triangleCount(mesh) : mesh.vertices;
    if (first + length / width > capacity) return 0;
    if (!length) return 1;
    const offset = address >>> 0, bytes = Type.BYTES_PER_ELEMENT;
    // Obtain the current buffer for every call: memory.grow detaches the previous one.
    if (!memory || !offset || offset % bytes || offset + length * bytes > memory.buffer.byteLength) return 0;
    const input = new Type(memory.buffer, offset, length);
    const base = first * width, old = mesh.source[field];
    let left = length, right = 0;
    // Validate the entire source before allocating a private copy or touching live data.
    for (let i = 0; i < length; i++) {
      const value = input[i];
      if ((indexed && value >= mesh.vertices) || (Type === Float32Array && !Number.isFinite(value)))
        return 0;
      const previous = old?.[base + i] ?? (indexed ? base + i : field === "colors" ? 255 : 0);
      if (value !== previous) {
        if (i < left) left = i;
        right = i + 1;
      }
    }
    if (left === length) return 1;
    const target = editable(draw, mesh);
    if (!target) return 0;
    if (!target.source[field]) {
      target.source[field] = new Type(capacity * width);
      if (field === "colors") target.source[field].fill(255);
    }
    target.source[field].set(input.subarray(left, right), base + left);
    changed(target, field, base + left, base + right);
    return 1;
  }

  function rebuildNormals({ positions, indices, normals }) {
    if (sums.length < positions.length) sums = new Float64Array(positions.length);
    sums.fill(0, 0, positions.length);
    // Area-weight face contributions in double precision before storing float normals.
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
      const abx = positions[b] - positions[a], acx = positions[c] - positions[a];
      const aby = positions[b + 1] - positions[a + 1], acy = positions[c + 1] - positions[a + 1];
      const abz = positions[b + 2] - positions[a + 2], acz = positions[c + 2] - positions[a + 2];
      const nx = aby * acz - abz * acy, ny = abz * acx - abx * acz, nz = abx * acy - aby * acx;
      for (let k = i; k < i + 3; k++) {
        const j = indices[k] * 3;
        sums[j] += nx;
        sums[j + 1] += ny;
        sums[j + 2] += nz;
      }
    }
    for (let i = 0; i < normals.length; i += 3) {
      const length = Math.hypot(sums[i], sums[i + 1], sums[i + 2]) || 1;
      normals[i] = sums[i] / length;
      normals[i + 1] = sums[i + 1] / length;
      normals[i + 2] = sums[i + 2] / length;
    }
  }

  function uploadRange(target, values, range) {
    const [start, end] = range;
    gl.bufferSubData(target, start * values.BYTES_PER_ELEMENT, values, start, end - start);
  }

  function uploadAttribute(mesh, name, location, size, type, range) {
    const values = mesh.source[name];
    if (!values) return;
    const buffer = mesh.buffers[name];
    if (buffer) {
      if (range) {
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        uploadRange(gl.ARRAY_BUFFER, values, range);
      }
      return;
    }
    mesh.buffers[name] = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffers[name]);
    gl.bufferData(gl.ARRAY_BUFFER, values, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, size, type, type === gl.UNSIGNED_BYTE, 0, 0);
  }

  function flush() {
    for (const mesh of pending) {
      const dirty = mesh.dirty;
      if (dirty.positions || dirty.indices) mesh.topologyRevision = (mesh.topologyRevision || 0) + 1;
      const shapeChanged = dirty.positions || dirty.indices;
      if (shapeChanged && (!dirty.posed || dirty.indices)) {
        mesh.source.normals ??= new Float32Array(mesh.vertices * 3);
        rebuildNormals(mesh.source);
      }
      if (!gl) {
        mesh.uploadRevision = (mesh.uploadRevision || 0) + 1;
        mesh.dirty = {};
        continue;
      }
      if (!mesh.buffers) {
        mesh.vao = gl.createVertexArray();
        mesh.buffers = {};
      }
      gl.bindVertexArray(mesh.vao);
      uploadAttribute(mesh, "positions", 0, 3, gl.FLOAT, dirty.positions);
      uploadAttribute(mesh, "normals", 1, 3, gl.FLOAT, shapeChanged && [0, mesh.vertices * 3]);
      uploadAttribute(mesh, "uvs", 2, 2, gl.FLOAT, dirty.uvs);
      uploadAttribute(mesh, "uvs1", 8, 2, gl.FLOAT);
      uploadAttribute(mesh, "colors", 3, 4, gl.UNSIGNED_BYTE, dirty.colors);
      // A VAO retains its element buffer binding.
      if (!mesh.buffers.indices) {
        mesh.buffers.indices = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.buffers.indices);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.source.indices, gl.DYNAMIC_DRAW);
      } else if (dirty.indices) uploadRange(gl.ELEMENT_ARRAY_BUFFER, mesh.source.indices, dirty.indices);
      mesh.dirty = {};
    }
    pending.clear();
  }

  return {
    flush, draw: drawAt,
    resources:()=>({editableMeshes:ownedMeshes,editableVertices:ownedVertices,editableTriangles:ownedTriangles}),
    importMesh(source, shareKey=null) {
      if(shareKey && shared.has(shareKey)){
        if(nextHandle>0x7fffffff)throw Error("No model draw handles available");
        const id=shared.get(shareKey);
        geometry[id].references++;
        return drawAt(newDraw(id));
      }
      const handle=createMesh(source.positions.length/3,source.indices.length/3,source);
      if(handle<0)throw Error("The model exceeds the viewer geometry budget");
      const mesh=meshAt(handle);
      if(shareKey){
        mesh.shareKey=shareKey;
        mesh.references=1;
        shared.set(shareKey,drawAt(handle).id);
      }
      if(!mesh.source.normals)mesh.dirty.positions=[0,source.positions.length];
      return drawAt(handle);
    },
    refineMesh(handle,source) {
      const draw=drawAt(handle);
      if(!draw || !generated.has(handle))throw Error("The preview was removed");
      const original=geometry[draw.id], sharedByOthers=original.references>1;
      const next=allocate(source.positions.length/3,source.indices.length/3,source,sharedByOthers?null:original);
      if(!next)throw Error("Full detail exceeds the viewer geometry budget");
      if(!next.source.normals)next.dirty.positions=[0,source.positions.length];
      if(sharedByOthers){
        original.references--;
        draw.id=storeGeometry(next);
      }else{
        if(original.shareKey)shared.delete(original.shareKey);
        releaseStorage(original);
        geometry[draw.id]=next;
      }
    },
    remove:removeMesh,
    skinTarget(draw, vertices) {
      const source = meshAt(draw);
      if (!source || source.vertices !== vertices) throw Error("Skin vertex count differs from the captured mesh");
      const mesh = editable(draw, source);
      if (!mesh) throw Error("Skinned mesh exceeds the runtime geometry budget");
      mesh.source.normals ??= new Float32Array(vertices * 3);
      return {
        positions:mesh.source.positions, normals:mesh.source.normals,
        commit() {
          changed(mesh, "positions", 0, vertices * 3);
          mesh.dirty.posed = true;
        },
      };
    },
    restore(context=gl) {
      gl=context;
      for (const mesh of owned) {
        mesh.buffers = null;
        pending.add(mesh);
      }
      flush();
    },
    setMemory(value) { memory = value; },
    imports: {
      flint_create_mesh: createMesh,
      flint_remove_mesh: removeMesh,
      flint_set_vertex: setVertex,
      flint_set_uv: setUV,
      flint_set_vertex_color: setVertexColor,
      flint_set_triangle: setTriangle,
      flint_set_positions: (draw, first, address, length) =>
        setRange(draw, first, address, length, "positions", 3, Float32Array),
      flint_set_uvs: (draw, first, address, length) =>
        setRange(draw, first, address, length, "uvs", 2, Float32Array),
      flint_set_vertex_colors: (draw, first, address, length) =>
        setRange(draw, first, address, length, "colors", 4, Uint8Array),
      flint_set_triangles: (draw, first, address, length) =>
        setRange(draw, first, address, length, "indices", 3, Uint32Array),
      flint_mesh_vertex_count: (draw) => meshAt(draw)?.vertices ?? 0,
      flint_vertex_component(draw, vertex, axis) {
        const mesh = meshAt(draw);
        if (!mesh || vertex < 0 || vertex >= mesh.vertices || axis < 0 || axis > 2) return 0;
        return mesh.source.positions[vertex * 3 + axis];
      },
    },
  };
}
