// Cached local-space bounds are shared by draw culling and picking.
const flintBoundsByMesh = new WeakMap();
function flintMeshBounds(mesh) {
  const cached = flintBoundsByMesh.get(mesh);
  if (cached && cached.positions === mesh.source.positions && cached.revision === mesh.positionRevision) return cached;
  const p = mesh.source.positions;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < p.length; i += 3) {
    for (let k = 0; k < 3; ++k) {
      lo[k] = Math.min(lo[k], p[i + k]);
      hi[k] = Math.max(hi[k], p[i + k]);
    }
  }
  const box = {
    center: lo.map((v, k) => (v + hi[k]) * 0.5),
    extent: lo.map((v, k) => (hi[k] - v) * 0.5),
    revision: mesh.positionRevision,
    positions: p,
  };
  flintBoundsByMesh.set(mesh, box);
  return box;
}

// Only static, densely tessellated shapes pay the first-pick build cost. A mesh
// shared by instance draws, camera picking and batch queries shares one tree.
const flintTriangleTrees = new WeakMap();
function flintTriangleTree(mesh, triangleCount) {
  if (mesh.mutable || triangleCount < 128) return null;
  const cached = flintTriangleTrees.get(mesh);
  if (cached && cached.position === mesh.positionRevision && cached.topology === mesh.topologyRevision)
    return cached;
  const order = new Uint32Array(triangleCount);
  const boxes = new Float64Array(triangleCount*6);
  const {positions, indices} = mesh.source;
  for (let triangle=0; triangle<triangleCount; triangle++) {
    order[triangle] = triangle;
    const offset = triangle*3, k = triangle*6;
    const a = indices?.length ? indices[offset]*3 : offset*3;
    const b = indices?.length ? indices[offset+1]*3 : (offset+1)*3;
    const c = indices?.length ? indices[offset+2]*3 : (offset+2)*3;
    for (let axis=0; axis<3; axis++) {
      boxes[k+axis] = Math.min(positions[a+axis], positions[b+axis], positions[c+axis]);
      boxes[k+3+axis] = Math.max(positions[a+axis], positions[b+axis], positions[c+axis]);
    }
  }
  function build(start,end,depth) {
    const lo = [Infinity,Infinity,Infinity], hi = [-Infinity,-Infinity,-Infinity];
    for (let i=start; i<end; i++) {
      const k = order[i]*6;
      for (let axis=0; axis<3; axis++) {
        lo[axis] = Math.min(lo[axis],boxes[k+axis]);
        hi[axis] = Math.max(hi[axis],boxes[k+3+axis]);
      }
    }
    const center = lo.map((v,axis) => (v+hi[axis])/2), extent = lo.map((v,axis) => (hi[axis]-v)/2);
    const node = {center,extent,start,end,left:null,right:null};
    if (end-start <= 12 || depth >= 32) return node;
    const axis = extent.indexOf(Math.max(...extent)), split = center[axis]*2;
    let pivot = start;
    for (let i=start; i<end; i++) {
      const id = order[i], k = id*6+axis;
      if (boxes[k]+boxes[k+3] < split) {
        order[i] = order[pivot];
        order[pivot++] = id;
      }
    }
    // Coincident triangle centers also have a bounded leaf size.
    if (pivot === start || pivot === end) pivot = (start+end) >>> 1;
    node.left = build(start,pivot,depth+1);
    node.right = build(pivot,end,depth+1);
    return node;
  }
  const tree = {order, root:build(0,triangleCount,0), position:mesh.positionRevision, topology:mesh.topologyRevision};
  flintTriangleTrees.set(mesh,tree);
  return tree;
}

// Geometry picking uses the renderer's current draw matrices and raw mesh data.
function createFlintPicker(geometry, draws, resolve) {
  let memory;

  // Express local positions in a basis perpendicular to and along the ray.
  // This also supports flattened meshes: a model matrix need not be invertible.
  function row(axis, matrix, ox, oy, oz) {
    const [x, y, z] = axis;
    return [
      x * matrix[0] + y * matrix[1] + z * matrix[2],
      x * matrix[4] + y * matrix[5] + z * matrix[6],
      x * matrix[8] + y * matrix[9] + z * matrix[10],
      x * (matrix[12] - ox) + y * (matrix[13] - oy) + z * (matrix[14] - oz),
    ];
  }
  function component(r, p, i) {
    return r[0] * p[i] + r[1] * p[i + 1] + r[2] * p[i + 2] + r[3];
  }
  function outside(r, box, min, max) {
    const center = component(r, box.center, 0);
    const radius = Math.abs(r[0]) * box.extent[0] + Math.abs(r[1]) * box.extent[1] +
      Math.abs(r[2]) * box.extent[2];
    // Round conservatively when the ray grazes a box edge.
    const pad = 8 * Number.EPSILON * (1 + Math.abs(center) + radius + Math.abs(r[3]));
    return center + radius + pad < min || center - radius - pad > max;
  }

  function pickRay(ox, oy, oz, dx, dy, dz, idsPtr, valuesPtr) {
    if (!memory || ![ox, oy, oz, dx, dy, dz].every(Number.isFinite)) return 0;
    const idsOffset = idsPtr >>> 0, valuesOffset = valuesPtr >>> 0;
    if (!idsOffset || !valuesOffset || idsOffset % 4 || valuesOffset % 4 ||
        idsOffset + 12 > memory.buffer.byteLength || valuesOffset + 24 > memory.buffer.byteLength) return 0;
    const hit = intersect(ox, oy, oz, dx, dy, dz, resolve);
    if (!hit) return 0;
    new Int32Array(memory.buffer, idsOffset, 3).set(hit.ids);
    new Float32Array(memory.buffer, valuesOffset, 6).set(hit.values);
    return 1;
  }

  function intersect(ox, oy, oz, dx, dy, dz, resolveDraw) {
    const length = Math.hypot(dx, dy, dz);
    if (!length) return 0;
    dx /= length; dy /= length; dz /= length;
    const forward = [dx, dy, dz];
    const across = Math.abs(dz) < 0.9 ? [dy, -dx, 0] : [-dz, 0, dx];
    const up = [dy * across[2] - dz * across[1], dz * across[0] - dx * across[2],
      dx * across[1] - dy * across[0]];
    let best = Infinity, hitSlot = -1, hitDraw, hitTriangle, hasUV, hitU = 0, hitV = 0;
    for (let slot = 0; slot < draws.length; ++slot) {
      const authored = draws[slot], handle = authored.handle ?? slot;
      const mesh = geometry[authored.id];
      if (!mesh?.source?.positions.length) continue;
      const resolved = resolveDraw(authored, handle);
      if (!resolved) continue;
      const matrix = resolved.matrix;
      const box = flintMeshBounds(mesh);
      const x = row(across, matrix, ox, oy, oz), y = row(up, matrix, ox, oy, oz);
      if (outside(x, box, 0, 0) || outside(y, box, 0, 0)) continue;
      const z = row(forward, matrix, ox, oy, oz);
      if (outside(z, box, 0, best)) continue;
      const { positions: p, indices } = mesh.source;
      const uvs = (resolved.uvMask & 1) ? mesh.source.uvs1 : mesh.source.uvs;
      const indexed = Boolean(indices?.length);
      const count = indexed ? indices.length : mesh.vertices;
      function testTriangles(start,end,order) {
        for (let j=start; j<end; j++) {
          const triangle = order ? order[j] : j, i = triangle*3;
          const a = indexed ? indices[i] : i;
          const b = indexed ? indices[i + 1] : i + 1;
          const c = indexed ? indices[i + 2] : i + 2;
          const ax = component(x, p, 3*a), ay = component(y, p, 3*a);
          const bx = component(x, p, 3*b), by = component(y, p, 3*b);
          const cx = component(x, p, 3*c), cy = component(y, p, 3*c);
          // Signed subtriangle areas at (0,0) give the barycentric weights.
          const wa = bx*cy - by*cx, wb = cx*ay - cy*ax, wc = ax*by - ay*bx;
          if ((wa < 0 || wb < 0 || wc < 0) && (wa > 0 || wb > 0 || wc > 0)) continue;
          const area = wa + wb + wc;
          if (!area) continue;
          const t = (wa*component(z, p, 3*a) + wb*component(z, p, 3*b) + wc*component(z, p, 3*c)) / area;
          // Reordered leaves must still choose the earliest authored triangle on an exact tie.
          if (!(t >= 0) || t > best || !Number.isFinite(Math.fround(t))) continue;
          if (t === best && (hitSlot !== slot || triangle >= hitTriangle)) continue;
          best = t; hitSlot = slot; hitDraw = handle; hitTriangle = triangle;
          hasUV = uvs?.length === mesh.vertices * 2;
          hitU = hasUV ? (wa*uvs[2*a] + wb*uvs[2*b] + wc*uvs[2*c]) / area : 0;
          hitV = hasUV ? (wa*uvs[2*a+1] + wb*uvs[2*b+1] + wc*uvs[2*c+1]) / area : 0;
        }
      }
      const triangles = Math.floor(count/3);
      const tree = flintTriangleTree(mesh,triangles);
      if (!tree) testTriangles(0,triangles,null);
      else {
        function visit(node) {
          if (outside(x,node,0,0) || outside(y,node,0,0) || outside(z,node,0,best)) return;
          if (!node.left) return testTriangles(node.start,node.end,tree.order);
          const nearLeft = component(z,node.left.center,0) <= component(z,node.right.center,0);
          visit(nearLeft ? node.left : node.right);
          visit(nearLeft ? node.right : node.left);
        }
        visit(tree.root);
      }
    }
    if (hitDraw === undefined) return null;
    return {ids: [hitDraw, hitTriangle, Number(hasUV)],
            values: [ox+best*dx, oy+best*dy, oz+best*dz, best, hitU, hitV]};
  }

  function parts() {
    return draws.map((draw, index) => {
      const box = flintMeshBounds(geometry[draw.id]), m = draw.matrix;
      const center = [0,1,2].map(row => m[12+row] + box.center.reduce((sum,c,k) => sum+c*m[4*k+row],0));
      const extent = [0,1,2].map(row => box.extent.reduce((sum,r,k) => sum+r*Math.abs(m[4*k+row]),0));
      return {handle: draw.handle ?? index, names: draw.names || [], center, extent};
    });
  }
  return { parts, intersect, imports: { flint_pick_ray: pickRay }, setMemory(value) { memory = value; } };
}
