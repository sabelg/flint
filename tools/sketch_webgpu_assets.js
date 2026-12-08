// Dynamic GLB texture contract for Flint's WebGPU renderer. The browser decodes
// source images once; the renderer owns the uploaded GPU texture lifetime.
function createFlintWebGPUTextures(renderer, textures, firstSlot = textures.length) {
  let nextSlot = firstSlot;
  const owned = new Set();
  return {
    imports: {},
    flush() {},
    restore() {},
    setMemory() {},
    resources: () => ({ importedTextures: owned.size }),
    importImage(width, height, rgba) {
      if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
          width > 4096 || height > 4096 || rgba.length !== width * height * 4)
        throw Error("Invalid GLB texture dimensions");
      const slot = nextSlot++;
      textures[slot] = renderer.uploadTexture(slot, width, height, rgba);
      owned.add(slot);
      return { slot, remove() {
        if (!owned.delete(slot)) return;
        renderer.removeTexture(slot);
        textures[slot] = null;
      }};
    },
  };
}
