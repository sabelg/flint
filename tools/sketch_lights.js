// Four RGBA texels per light, shared with Flint's captured cluster-light layout.
function createFlintLights(authored, maxTextureHeight) {
  const stride = 16;
  const captured = Math.min(authored.length / stride, maxTextureHeight);
  const capacity = Math.min(captured + 256, maxTextureHeight);
  let count = captured;
  let nextHandle = captured;
  let spotRevision = 0;
  const rows = new Float32Array(capacity * stride);
  if (count) rows.set(authored.subarray(0, count * stride));
  const rowsByHandle = new Map();
  const handlesByRow = new Int32Array(capacity - captured);
  let firstDirty = 0;
  let endDirty = count;
  let uploadedCount = -1;

  function write(index, x, y, z, r, g, b, intensity, radius) {
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) ||
        !Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b) ||
        !Number.isFinite(intensity) || !Number.isFinite(radius)) return false;
    intensity = Math.max(0, intensity);
    radius = Math.max(Math.fround(0.1), radius);
    r = Math.fround(Math.max(r, 0) * intensity);
    g = Math.fround(Math.max(g, 0) * intensity);
    b = Math.fround(Math.max(b, 0) * intensity);
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) return false;
    const p = index * stride;
    if (rows[p] === x && rows[p + 1] === y && rows[p + 2] === z && rows[p + 3] === radius &&
        rows[p + 4] === r && rows[p + 5] === g && rows[p + 6] === b) return true;
    rows[p] = x;
    rows[p + 1] = y;
    rows[p + 2] = z;
    rows[p + 3] = radius;
    rows[p + 4] = r;
    rows[p + 5] = g;
    rows[p + 6] = b;
    firstDirty = Math.min(firstDirty, index);
    endDirty = Math.max(endDirty, index + 1);
    return true;
  }

  const imports = {
    flint_set_spot_radiance(handle, r, g, b, intensity) {
      if (handle < 0 || handle >= captured || rows[handle*stride+7] !== 1) return 0;
      const p = handle*stride;
      return Number(write(handle, rows[p], rows[p+1], rows[p+2], r, g, b, intensity, rows[p+3]));
    },
    flint_set_spot_pose(handle,x,y,z,tx,ty,tz) {
      if(handle<0 || handle>=captured || ![x,y,z,tx,ty,tz].every(Number.isFinite))return 0;
      const p=handle*stride, length=Math.hypot(tx-x,ty-y,tz-z);
      if(rows[p+7]!==1 || length<1e-6)return 0;
      const axis = [(tx-x)/length,(ty-y)/length,(tz-z)/length].map(Math.fround);
      if (rows[p] === x && rows[p+1] === y && rows[p+2] === z &&
          axis.every((v,i) => rows[p+8+i] === v)) return 1;
      rows.set([x,y,z],p);
      rows.set(axis,p+8);
      spotRevision++;
      firstDirty=Math.min(firstDirty,handle);
      endDirty=Math.max(endDirty,handle+1);
      return 1;
    },
    flint_add_point_light(x, y, z, r, g, b, intensity, radius) {
      if (count === capacity || nextHandle > 0x7fffffff ||
          !write(count, x, y, z, r, g, b, intensity, radius)) return -1;
      const handle = nextHandle++;
      // This row can still contain an edit removed before the last upload.
      // A newly active light must publish even when its CPU values match.
      firstDirty = Math.min(firstDirty, count);
      endDirty = Math.max(endDirty, count + 1);
      rowsByHandle.set(handle, count);
      handlesByRow[count - captured] = handle;
      count++;
      return handle;
    },
    flint_set_point_light(handle, x, y, z, r, g, b, intensity, radius) {
      const row = handle >= 0 && handle < captured ? handle : rowsByHandle.get(handle);
      if (row === undefined || rows[row * stride + 7] !== 0) return 0;
      return Number(write(row, x, y, z, r, g, b, intensity, radius));
    },
    flint_remove_point_light(handle) {
      const row = rowsByHandle.get(handle);
      if (row === undefined) return 0;
      rowsByHandle.delete(handle);
      count--;
      if (row < count) {
        // Fill the removed GPU row with the last live light, preserving its public handle.
        rows.copyWithin(row * stride, count * stride, (count + 1) * stride);
        const moved = handlesByRow[count - captured];
        handlesByRow[row - captured] = moved;
        rowsByHandle.set(moved, row);
        firstDirty = Math.min(firstDirty, row);
        endDirty = Math.max(endDirty, row + 1);
      }
      endDirty = Math.min(endDirty, count);
      return 1;
    },
  };

  function upload(gl, texture, countUniform) {
    if (uploadedCount === count && firstDirty >= endDirty) return;
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    if (uploadedCount < 0) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4, Math.max(1, capacity), 0, gl.RGBA, gl.FLOAT, null);
    }
    if (endDirty > firstDirty) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, firstDirty, 4, endDirty - firstDirty,
        gl.RGBA, gl.FLOAT, rows.subarray(firstDirty * stride, endDirty * stride));
      firstDirty = capacity;
      endDirty = 0;
    }
    if (uploadedCount !== count) gl.uniform1i(countUniform, count);
    uploadedCount = count;
  }

  return { imports, rows, get activeRows() { return rows.subarray(0, count * stride); }, upload, get spotRevision() { return spotRevision; }, restore() { uploadedCount = -1; firstDirty = 0; endDirty = count; } };
}
