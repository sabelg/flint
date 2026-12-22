// Editable albedo maps have stable public handles and reusable renderer slots.
function createFlintTextures(gl, textures, captured, draws, geometry, webgpu=null) {
  const maxSide = gl ? Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE)) : 4096;
  const maxPixels = 16 * 1024 * 1024;
  const owned = new Map(), bySlot = new Map(), freeSlots = [], pending = new Set();
  let pixelsUsed = 0, nextHandle = 1, memory;
  const littleEndian = new Uint8Array(Uint32Array.of(1).buffer)[0] === 1;

  function rgbaWord(argb) {
    // Store bytes in GL's R,G,B,A order regardless of the JS platform's endianness.
    if (littleEndian)
      return ((argb & 0xff00ff00) | ((argb & 255) << 16) | ((argb >>> 16) & 255)) >>> 0;
    return ((argb << 8) | (argb >>> 24)) >>> 0;
  }

  function create(w, h, argb, original) {
    if (w < 1 || h < 1 || w > maxSide || h > maxSide || w * h > maxPixels - pixelsUsed ||
        owned.size >= 256 || nextHandle > 0x7fffffff) return -1;
    const rgba = original ? original.slice() : new Uint8Array(w * h * 4);
    const words = new Uint32Array(rgba.buffer, rgba.byteOffset, w * h);
    if (!original) words.fill(rgbaWord(argb));
    const gpu = gl ? gl.createTexture() : null;
    if (!gpu && !webgpu) return -1;
    const handle = nextHandle++, slot = freeSlots.pop() ?? textures.length;
    const image = { w, h, rgba, words, slot, gpu, uploaded: false, dirty: null };
    textures[slot] = gpu;
    owned.set(handle, image);
    bySlot.set(slot, image);
    pending.add(image);
    pixelsUsed += w * h;
    return handle;
  }

  function clone(drawId) {
    const draw = geometry.draw(drawId);
    if (!draw) return -1;
    const slot = draw.maps[0];
    const source = bySlot.get(slot) ?? captured[slot];
    if (!source) return -1;
    const handle = create(source.w, source.h, 0, source.rgba);
    if (handle > 0) draw.maps[0] = owned.get(handle).slot;
    return handle;
  }

  function bind(drawId, handle) {
    const draw = geometry.draw(drawId), image = owned.get(handle);
    if (!draw || (handle !== 0 && !image)) return 0;
    draw.maps[0] = image?.slot ?? 0;
    return 1;
  }

  function remove(handle) {
    const image = owned.get(handle);
    if (!image) return 0;
    for (const draw of draws)
      if (draw.maps[0] === image.slot) draw.maps[0] = 0;
    pixelsUsed -= image.w * image.h;
    pending.delete(image);
    if (gl) gl.deleteTexture(image.gpu);
    else webgpu.removeTexture(image.slot);
    textures[image.slot] = null;
    freeSlots.push(image.slot);
    bySlot.delete(image.slot);
    owned.delete(handle);
    return 1;
  }

  function fits(image, x, y, w, h) {
    return image && x >= 0 && y >= 0 && w > 0 && h > 0 && x + w <= image.w && y + h <= image.h;
  }

  function changed(image, x, y, w, h) {
    if (image.dirty) {
      const d = image.dirty;
      d.left = Math.min(d.left, x);
      d.top = Math.min(d.top, y);
      d.right = Math.max(d.right, x + w);
      d.bottom = Math.max(d.bottom, y + h);
    } else {
      image.dirty = { left: x, top: y, right: x + w, bottom: y + h };
    }
    pending.add(image);
  }

  function fill(handle, x, y, w, h, argb) {
    const image = owned.get(handle);
    if (!fits(image, x, y, w, h)) return 0;
    const word = rgbaWord(argb);
    if (w === 1 && h === 1 && image.words[y * image.w + x] === word) return 1;
    for (let row = y; row < y + h; row++) {
      const start = row * image.w + x;
      image.words.fill(word, start, start + w);
    }
    changed(image, x, y, w, h);
    return 1;
  }

  function write(handle, x, y, w, h, address, count) {
    const image = owned.get(handle), offset = address >>> 0;
    if (!fits(image, x, y, w, h) || !memory || count !== w * h || !offset ||
        offset % 4 || offset + 4 * count > memory.buffer.byteLength) return 0;
    // Wasm's packed integers are little-endian, including on a big-endian JS host.
    const values = new DataView(memory.buffer, offset, count * 4);
    for (let row = 0; row < h; row++) {
      const start = (y + row) * image.w + x;
      for (let col = 0; col < w; col++)
        image.words[start + col] = rgbaWord(values.getUint32(4 * (row * w + col), true));
    }
    changed(image, x, y, w, h);
    return 1;
  }

  function flush() {
    if (!pending.size) return;
    if (!gl) {
      for (const image of pending) {
        const { slot, w, h, rgba, dirty } = image;
        if (image.uploaded && dirty && typeof webgpu.uploadTextureSubRect === "function") {
          const sw = dirty.right - dirty.left;
          const sh = dirty.bottom - dirty.top;
          if (sw > 0 && sh > 0 && webgpu.uploadTextureSubRect(slot, dirty.left, dirty.top, sw, sh, w, rgba)) {
            image.dirty = null;
            continue;
          }
        }
        image.gpu = textures[slot] = webgpu.uploadTexture(slot, w, h, rgba, { dynamic: true, mipmaps: false });
        image.uploaded = true;
        image.dirty = null;
      }
      pending.clear();
      return;
    }
    // The light atlas stays bound to its dedicated unit throughout the frame.
    gl.activeTexture(gl.TEXTURE0);
    for (const image of pending) {
      gl.bindTexture(gl.TEXTURE_2D, image.gpu);
      if (!image.uploaded) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, image.w, image.h, 0,
                      gl.RGBA, gl.UNSIGNED_BYTE, image.rgba);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, image.sampler?.minFilter ?? gl.LINEAR_MIPMAP_LINEAR);
        if (image.sampler) {
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, image.sampler.magFilter);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, image.sampler.wrapS);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, image.sampler.wrapT);
        }
        image.uploaded = true;
      } else {
        const { left, top, right, bottom } = image.dirty;
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, image.w);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, left, top, right - left, bottom - top,
                         gl.RGBA, gl.UNSIGNED_BYTE, image.rgba, 4 * (top * image.w + left));
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
      }
      gl.generateMipmap(gl.TEXTURE_2D);
      image.dirty = null;
    }
    pending.clear();
  }

  return {
    resources:()=>({editableTextures:owned.size,editableTexturePixels:pixelsUsed}),
    importImage(w,h,rgba,sampler={}) {
      const enums = gl || WebGL2RenderingContext;
      const settings = {magFilter:sampler.magFilter ?? enums.LINEAR, minFilter:sampler.minFilter ?? enums.LINEAR_MIPMAP_LINEAR,
        wrapS:sampler.wrapS ?? enums.REPEAT, wrapT:sampler.wrapT ?? enums.REPEAT};
      const wraps = [enums.REPEAT,enums.CLAMP_TO_EDGE,enums.MIRRORED_REPEAT];
      const filters = [enums.NEAREST,enums.LINEAR,enums.NEAREST_MIPMAP_NEAREST,enums.LINEAR_MIPMAP_NEAREST,enums.NEAREST_MIPMAP_LINEAR,enums.LINEAR_MIPMAP_LINEAR];
      if (!wraps.includes(settings.wrapS) || !wraps.includes(settings.wrapT) ||
          !filters.includes(settings.minFilter) || ![enums.NEAREST,enums.LINEAR].includes(settings.magFilter))
        throw Error("Invalid GLB texture sampler");
      const handle=create(w,h,0,rgba);
      if(handle<0)throw Error("The model exceeds the viewer texture budget");
      const image=owned.get(handle);
      image.sampler=settings;
      return {slot:image.slot,remove:()=>remove(handle)};
    },
    imports: {
      flint_create_texture: (w, h, argb) => create(w, h, argb, null),
      flint_clone_albedo_texture: clone,
      flint_set_albedo_texture: bind,
      flint_texture_extent(handle, axis) {
        const image = handle === 0 ? captured[0] : owned.get(handle);
        return image ? (axis === 0 ? image.w : image.h) : 0;
      },
      flint_fill_texture_rect: fill,
      flint_write_texture_region: write,
      flint_remove_texture: remove,
    },
    // Read the current editable albedo before falling back to the baked map.
    imageAt(slot) { return bySlot.get(slot) ?? captured[slot]; },
    setMemory(value) { memory = value; },
    restore(context=gl) {
      gl=context;
      if (gl) webgpu=null;
      for (const image of owned.values()) {
        image.gpu = gl ? gl.createTexture() : null;
        textures[image.slot] = image.gpu;
        image.uploaded = false;
        pending.add(image);
      }
      flush();
    },
    flush,
  };
}
