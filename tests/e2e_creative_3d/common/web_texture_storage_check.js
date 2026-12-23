// Check sampler binding, dirty rectangles, ARGB ordering, and GPU cleanup.
(() => {
  const gl = document.createElement("canvas").getContext("webgl2");
  const uploads = [], white = gl.createTexture();
  const subImage = gl.texSubImage2D.bind(gl), mipmap = gl.generateMipmap.bind(gl);
  let mips = 0;
  gl.texSubImage2D = (...args) => { uploads.push(args.slice(2, 6)); subImage(...args); };
  gl.generateMipmap = (...args) => { mips++; return mipmap(...args); };
  const textures = [white], draws = [{ maps: [0, 0, 0, 0] }];
  const store = window.FlintWebRuntime.createFlintTextures(gl, textures, [{w:1,h:1,rgba:Uint8Array.of(255,255,255,255)}],
    draws, {draw: i => draws[i]});
  const api = store.imports, memory = new WebAssembly.Memory({initial: 1});
  store.setMemory(memory);
  function check(value, message) { if (!value) throw Error(message); }
  const tex = api.flint_create_texture(6, 6, 0xff102030);
  check(tex > 0 && api.flint_set_albedo_texture(0, tex), "create and bind");
  const slot = draws[0].maps[0], light = gl.createTexture();
  gl.activeTexture(gl.TEXTURE4);
  gl.bindTexture(gl.TEXTURE_2D, light);
  store.flush();
  check(api.flint_fill_texture_rect(tex, 2, 2, 1, 1, 0x7f11bb33), "pixel fill");
  check(api.flint_fill_texture_rect(tex, 4, 3, 1, 1, 0xff112233), "second dirty pixel");
  check(!api.flint_fill_texture_rect(tex, 5, 4, 2, 1, 0), "rectangle out of bounds");
  const data = new DataView(memory.buffer);
  data.setUint32(8, 0xcc553344, true);
  check(!api.flint_write_texture_region(tex, 3, 3, 2, 1, 8, 1), "short patch");
  check(!api.flint_write_texture_region(tex, 3, 3, 2, 1, 65532, 2), "memory end");
  check(api.flint_write_texture_region(tex, 3, 3, 1, 1, 8, 1), "patch");
  store.flush();
  store.flush();
  check(mips === 2 && JSON.stringify(uploads) === "[[2,2,3,2]]", "one upload and mip chain per dirty texture");
  check(gl.getParameter(gl.UNPACK_ROW_LENGTH) === 0, "restored unpack state");
  gl.activeTexture(gl.TEXTURE4);
  check(gl.getParameter(gl.TEXTURE_BINDING_2D) === light, "light atlas binding preserved");
  const gpu = textures[slot], fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, gpu, 0);
  function pixel(x, y) {
    const out = new Uint8Array(4);
    gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, out);
    return Array.from(out).join(",");
  }
  check(pixel(2,2) === "17,187,51,127" && pixel(3,3) === "85,51,68,204", "RGBA upload");
  check(pixel(4,3) === "17,34,51,255" && pixel(5,4) === "16,32,48,255", "untouched neighbor");
  check(api.flint_remove_texture(tex) && !gl.isTexture(gpu) && !draws[0].maps[0], "dispose");
  for (let i = 0; i < 300; i++) {
    const replacement = api.flint_create_texture(1, 1, 0);
    check(replacement > tex && api.flint_remove_texture(replacement), "texture capacity reuse");
  }
  check(api.flint_create_texture(0, 2, 0) === -1, "invalid size");
  check(textures.length === 2 && !api.flint_set_albedo_texture(0, tex) && !api.flint_remove_texture(tex), "stale handle");
  check(gl.getError() === gl.NO_ERROR, "texture GL operation");
  return true;
})()
