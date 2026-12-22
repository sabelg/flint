// Exercise storage that the screenshot checks cannot observe, in the exported viewer.
(() => {
  const check = (ok, message) => { if (!ok) throw Error(message); };
  const gl = document.createElement("canvas").getContext("webgl2");
  const source = {
    positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0),
    // Custom authored normals intentionally differ from the triangle's +Z face.
    normals: Float32Array.of(1, 0, 0, 1, 0, 0, 1, 0, 0),
    indices: null,
    uvs: Float32Array.of(0, 0, 1, 0, 0, 1),
    colors: Uint8Array.of(255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255),
  };
  const geometry = [{ vertices: 3, indices: 0, source }];
  const draws = [{ id: 0 }, { id: 0 }];
  const scene = window.FlintWebRuntime.makeFlintGeometry(gl, geometry, draws), api = scene.imports;
  function gpuValues(mesh, attribute, destination) {
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffers[attribute]);
    gl.getBufferSubData(gl.ARRAY_BUFFER, 0, destination);
    return Array.from(destination);
  }
  function readNormal(mesh) {
    return gpuValues(mesh, "normals", new Float32Array(3));
  }

  check(api.flint_set_vertex(0, 3, 0, 2, 1) === 0, "invalid vertex");
  check(api.flint_set_vertex(0, 2, 0, NaN, 0) === 0, "nonfinite position");
  check(api.flint_set_triangle(0, 0, 2, 1, -1) === 0, "invalid triangle");
  check(api.flint_set_vertex(0, 2, 0, 1, 0) === 1 && draws[0].id === 0, "unexpected private copy");
  check(!api.flint_set_uv(0, -1, 0, 0) && !api.flint_set_vertex_color(0, 2, NaN, 1, 1, 1),
        "invalid vertex attribute edit");
  check(api.flint_set_uv(0, 0, -0.5, 2) && api.flint_set_vertex_color(0, 1, 1.5, 0.5, -0.3, 0.25),
        "valid vertex attribute edits");
  scene.flush();
  const edited = geometry[draws[0].id];
  check(readNormal(edited).join() === "1,0,0", "attribute-only edit changed authored normals");
  check(gpuValues(edited, "uvs", new Float32Array(6)).join() === "-0.5,2,1,0,0,1", "GPU UVs");
  check(gpuValues(edited, "colors", new Uint8Array(12)).join() === "255,0,0,255,255,128,0,64,0,0,255,255",
        "GPU RGBA8 quantization or clamping");
  check(draws[1].id === 0 && source.uvs[0] === 0 && source.colors[4] === 0 && source.colors[5] === 255,
        "shared exported attributes changed");
  check(api.flint_set_vertex(0, 2, 0, 1, 1) === 1, "edit exported draw");
  check(api.flint_vertex_component(0, 2, 2) === 1 && api.flint_vertex_component(1, 2, 2) === 0,
        "editing one draw changed shared geometry");
  scene.flush();
  const copy = geometry[draws[0].id], vao = copy.vao;
  check(copy.indices === 3 && copy.vao && draws[1].id === 0, "non-indexed source copy");
  const [, y, z] = readNormal(copy);
  check(Math.abs(z - Math.SQRT1_2) < 1e-5 && Math.abs(y + z) < 1e-5, "deformation normals");
  gl.bindVertexArray(vao);
  check(gl.getVertexAttrib(2, gl.VERTEX_ATTRIB_ARRAY_ENABLED) && gl.getVertexAttrib(3, gl.VERTEX_ATTRIB_ARRAY_ENABLED),
        "copied mesh lost UVs or vertex colors");
  check(api.flint_set_triangle(0, 0, 0, 2, 1) === 1, "rewind triangle");
  scene.flush();
  check(copy.vao === vao && readNormal(copy)[2] < -0.70, "index update did not flip normals in place");

  check(api.flint_create_mesh(0, 1) === -1 && api.flint_create_mesh(3, 2147483647) === -1, "invalid sizes");
  const a = api.flint_create_mesh(3, 1), b = api.flint_create_mesh(3, 1);
  scene.flush();
  const aMesh = geometry[scene.draw(a).id];
  const aVao = aMesh.vao;
  check(api.flint_set_uv(a, 1, 0.25, 2) && api.flint_set_vertex_color(a, 2, 0.5, 0, 1, 1),
        "adding attributes to an uploaded mesh");
  scene.flush();
  check(aMesh.vao === aVao && !aMesh.buffers.normals, "attribute edit rebuilt shape");
  check(gpuValues(aMesh, "uvs", new Float32Array(6)).join() === "0,0,0.25,2,0,0", "default UVs");
  check(gpuValues(aMesh, "colors", new Uint8Array(12)).join() === "255,255,255,255,255,255,255,255,128,0,255,255",
        "default white RGBA8");
  gl.bindVertexArray(aVao);
  check(gl.getVertexAttrib(3, gl.VERTEX_ATTRIB_ARRAY_NORMALIZED), "RGBA8 upload must normalize");
  check(api.flint_remove_mesh(1) === 0 && api.flint_remove_mesh(a) === 1, "removal ownership");
  check(!gl.isVertexArray(aMesh.vao) && !Object.values(aMesh.buffers).some(buffer => gl.isBuffer(buffer)),
        "removed geometry kept GPU allocations");
  check(!scene.draw(a) && api.flint_mesh_vertex_count(a) === 0 && !api.flint_set_vertex(a, 0, 1, 2, 3),
        "removed handle still resolves");
  check(scene.draw(b) === draws[2] && api.flint_mesh_vertex_count(b) === 3, "compaction changed live handle");
  const highWater = geometry.length;
  for (let i = 0; i < 4200; i++) {
    const handle = api.flint_create_mesh(3, 1);
    check(handle > b && handle !== a && api.flint_remove_mesh(handle), "cannot recycle runtime geometry");
  }
  scene.flush();
  check(geometry.length === highWater && draws.length === 3 && !gl.getError(), "recycled storage grew or errored");

  const memory = new WebAssembly.Memory({initial: 1, maximum: 2});
  scene.setMemory(memory);
  const address = 512, originalId = draws[1].id;
  let xyz = new Float32Array(memory.buffer, address, 6);
  xyz.set([0, 0, 1, 1, 0, NaN]);
  check(!api.flint_set_positions(1, 0, address, 6) && draws[1].id === originalId,
        "invalid tail copied or changed captured geometry");
  check(!api.flint_set_positions(1, 0, 1, 3) && !api.flint_set_positions(1, 0, 65532, 3) &&
        !api.flint_set_positions(1, 2, address, 6) && !api.flint_set_positions(1, 0, address, 5) &&
        api.flint_set_positions(1, 3, 0, 0), "packed alignment, bounds, width or empty span");
  xyz[5] = 0;
  check(api.flint_set_positions(1, 0, address, 6), "valid position range");
  const bulk = geometry[draws[1].id], revision = bulk.positionRevision;
  check(bulk !== copy && bulk.source.positions[2] === 1 && source.positions[2] === 0, "bulk edit isolation");
  check(api.flint_set_positions(1, 0, address, 6) && bulk.positionRevision === revision, "no-op bulk revision");
  scene.flush();
  // Grow real Wasm memory. The original view detaches; upload from the new page.
  memory.grow(1);
  const grown = 65536;
  check(xyz.byteLength === 0, "expected detached Wasm view");
  xyz = new Float32Array(memory.buffer, grown, 6);
  xyz.set([0, 8, 0, 1, 0, 0]);
  check(api.flint_set_positions(1, 1, grown, 3) && api.flint_set_positions(1, 2, grown+12, 3),
        "range upload from grown memory");
  xyz.fill(77);
  check(bulk.positionRevision === revision + 2 && bulk.source.positions[4] === 8, "borrowed stack data retained");
  const indices = new Uint32Array(memory.buffer, address, 3);
  indices.set([2, 0, 9]);
  check(!api.flint_set_triangles(1, 0, address, 3) && bulk.source.indices.join() === "0,1,2",
        "out-of-range vertex partially changed topology");
  indices[2] = 1;
  check(api.flint_set_triangles(1, 0, address, 3), "valid triangle upload");
  const uploads = [], originalUpload = gl.bufferSubData.bind(gl);
  gl.bufferSubData = (target, dest, data, start, length) => {
    if (data === bulk.source.positions) uploads.push([dest, start, length]);
    return originalUpload(target, dest, data, start, length);
  };
  scene.flush();
  gl.bufferSubData = originalUpload;
  check(uploads.length === 1 && uploads[0].join() === "12,3,5", "coalesced GPU upload byte offset or range");
  check(gpuValues(bulk, "positions", new Float32Array(9)).join() === "0,0,1,0,8,0,1,0,0" &&
        !gl.getError(), "grown memory positions did not reach GPU");
  return true;
})()
