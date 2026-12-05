// Browser imports for the freestanding Mojo sketch callback.
async function loadFlintRuntime(moduleSource, canvas, {scene, clips, geometry, lights, camera, pick, paint, shadows, spotShadow, ghost, audioWorklet}) {
  const edits = new Map();
  const keys = new Set();
  let pointerX = -1,
    pointerY = -1,
    pressed = false;
  function setter(field) {
    return (index, x, y, z) => {
      if (
        !geometry.draw(index) ||
        !Number.isFinite(x) ||
        !Number.isFinite(y) ||
        !Number.isFinite(z)
      )
        return;
      let edit = edits.get(index);
      if (!edit) {
        edit = { matrix: new Float32Array(16) };
        edits.set(index, edit);
      }
      let values = edit[field];
      if (values && values[0] === x && values[1] === y && values[2] === z)
        return;
      if (!values) values = edit[field] = new Float32Array(3);
      values[0] = x;
      values[1] = y;
      values[2] = z;
      if (field === "rotation" || field === "scale") edit.dirty = true;
    };
  }

  const utf8 = new TextDecoder();
  function stringAt(address, length) {
    const start = address >>> 0, buffer = instance.exports.memory.buffer;
    if (length < 0 || start + length > buffer.byteLength) return null;
    return utf8.decode(new Uint8Array(buffer, start, length));
  }

  const env = {
    ...geometry.imports,
    ...lights.imports,
    ...camera.imports,
    ...pick.imports,
    ...paint.imports,
    ...shadows.imports,
    flint_set_spot_shadow: (index,value) => lights.rows[index*16+7]===1
      ? spotShadow.selectSpot(index,value) : 0,
    flint_set_clip_rate: (draw, rate) => Number(clips?.setRate(draw,rate) || false),
    flint_crossfade_clip: (draw, address, length, seconds, loop) =>
      Number(clips?.play(draw, stringAt(address, length), seconds, Boolean(loop)) || false),
    flint_find_draw: (address, length, index) => scene.find(stringAt(address, length), index),
    flint_orbit_controls: () => {
      scene.orbitPrimary = true;
      document.querySelector("footer span").textContent = "Drag to orbit · Pinch or scroll to zoom";
    },
    flint_group_control: (address, length, labelAddress, labelLength, fade) => {
      const name = stringAt(address, length), label = stringAt(labelAddress, labelLength);
      return Number(name !== null && label !== null && scene.addControl(name, label, Boolean(fade)));
    },
    flint_set_controls: (address, length) => {
      const hint = stringAt(address, length);
      if (hint === null) return;
      document.querySelector("footer span").textContent =
        (hint ? hint + " · " : "") + "Right-drag to orbit · Scroll to zoom";
    },
    flint_remove_mesh: (index) => {
      const removed = geometry.imports.flint_remove_mesh(index);
      if (removed) edits.delete(index);
      return removed;
    },
    flint_set_rotation: setter("rotation"),
    flint_set_position: setter("position"),
    flint_set_scale: setter("scale"),
    flint_set_color: setter("color"),
    flint_set_emission: setter("emission"),
    flint_copy_material: (index, sourceIndex) => {
      const draw = geometry.draw(index), source = geometry.draw(sourceIndex);
      if (!draw || !source) return 0;
      if (index === sourceIndex) return 1;
      const active = edits.get(sourceIndex);
      draw.color = (active?.color || source.color).slice();
      draw.emission = (active?.emission || source.emission).slice();
      draw.surface = source.surface.slice();
      draw.uvScale = source.uvScale.slice();
      draw.coat = source.coat.slice();
      draw.specular = source.specular;
      draw.sheen = source.sheen?.slice();
      draw.blend = source.blend;
      draw.maps = source.maps.slice();
      const edit = edits.get(index);
      if (edit) {
        delete edit.color;
        delete edit.emission;
      }
      return 1;
    },
    flint_set_surface: (index, roughness, metallic) => {
      const draw = geometry.draw(index);
      if (!draw || !Number.isFinite(roughness) || !Number.isFinite(metallic)) return;
      draw.surface[0] = Math.max(0, Math.min(1, roughness));
      draw.surface[1] = Math.max(0, Math.min(1, metallic));
    },
    flint_key_down: (code) => Number(keys.has(code)),
    flint_pointer_down: () => Number(pressed),
    flint_pointer_x: () => pointerX,
    flint_pointer_y: () => pointerY,
    flint_ghost_record: (t, x, y, z, yaw) => {
      const controller = ghost || globalThis.flintGhost;
      if (
        !controller ||
        typeof controller.recordSample !== "function" ||
        ![t, x, y, z, yaw].every(Number.isFinite)
      ) {
        return 0;
      }
      controller.recordSample(t, x, y, z, yaw);
      return 1;
    },
    flint_ghost_sample: (t, outPtr) => {
      const controller = ghost || globalThis.flintGhost;
      if (!controller || typeof controller.sampleAt !== "function" || !Number.isFinite(t)) {
        return 0;
      }
      const pose = controller.sampleAt(t);
      if (!pose) return 0;
      const addr = outPtr >>> 0;
      const buffer = instance.exports.memory.buffer;
      if (addr === 0 || (addr & 3) !== 0 || addr + 20 > buffer.byteLength) return 0;
      const out = new Float32Array(buffer, addr, 5);
      out[0] = pose.x;
      out[1] = pose.y;
      out[2] = pose.z;
      out[3] = pose.yaw;
      out[4] = pose.deltaSec;
      return 1;
    },
    flint_audio_note_on: (voiceKind, midiOrHz, velocity, pan, durationSec) => {
      const worklet = audioWorklet || globalThis.flintAudioWorklet;
      if (!worklet || typeof worklet.noteOn !== "function") return 0;
      worklet.noteOn(voiceKind | 0, midiOrHz, velocity, pan, durationSec);
      return 1;
    },
    flint_audio_set_param: (paramId, value) => {
      const worklet = audioWorklet || globalThis.flintAudioWorklet;
      if (!worklet || typeof worklet.setParam !== "function") return 0;
      worklet.setParam(paramId | 0, value);
      return 1;
    },
  };
  // LLVM emits these scalar libc symbols for Mojo's math functions on wasm32.
  // WebAssembly performs f32 parameter and result conversion at the import boundary.
  const math = {
    sin: Math.sin,
    cos: Math.cos,
    tan: Math.tan,
    asin: Math.asin,
    acos: Math.acos,
    atan: Math.atan,
    atan2: Math.atan2,
    pow: Math.pow,
    exp: Math.exp,
    exp2: (x) => 2 ** x,
    expm1: Math.expm1,
    log: Math.log,
    log2: Math.log2,
    log10: Math.log10,
    log1p: Math.log1p,
    fmod: (x, y) => x % y,
    fmin: (x, y) =>
      Number.isNaN(x) ? y : Number.isNaN(y) ? x : Math.min(x, y),
    fmax: (x, y) =>
      Number.isNaN(x) ? y : Number.isNaN(y) ? x : Math.max(x, y),
    hypot: Math.hypot,
    fma: (a, b, c) => a * b + c,
  };
  for (const [name, operation] of Object.entries(math)) {
    env[name] = env[name + "f"] = operation;
  }
  const bytes = Uint8Array.from(atob(moduleSource.textContent), (c) =>
    c.charCodeAt(0),
  );
  const { instance } = await WebAssembly.instantiate(bytes, { env });
  for (const bridge of [camera, geometry, paint, pick]) bridge.setMemory(instance.exports.memory);
  if (typeof instance.exports.flint_frame !== "function") {
    throw Error("The sketch module must export flint_frame(dt, time).");
  }

  const keyCodes = {
    Space: 32,
    Quote: 39,
    Comma: 44,
    Minus: 45,
    Period: 46,
    Slash: 47,
    Semicolon: 59,
    Equal: 61,
    BracketLeft: 91,
    Backslash: 92,
    BracketRight: 93,
    Backquote: 96,
    Escape: 256,
    Enter: 257,
    Tab: 258,
    Backspace: 259,
    Insert: 260,
    Delete: 261,
    ArrowRight: 262,
    ArrowLeft: 263,
    ArrowDown: 264,
    ArrowUp: 265,
    PageUp: 266,
    PageDown: 267,
    Home: 268,
    End: 269,
    CapsLock: 280,
    ScrollLock: 281,
    NumLock: 282,
    PrintScreen: 283,
    Pause: 284,
    ShiftLeft: 340,
    ControlLeft: 341,
    AltLeft: 342,
    MetaLeft: 343,
    ShiftRight: 344,
    ControlRight: 345,
    AltRight: 346,
    MetaRight: 347,
    ContextMenu: 348,
  };
  function keyCode(code) {
    if (/^Key[A-Z]$|^Digit[0-9]$/.test(code)) return code.at(-1).charCodeAt(0);
    if (/^F([1-9]|1[0-9]|2[0-5])$/.test(code))
      return 289 + Number(code.slice(1));
    return keyCodes[code];
  }
  function release() {
    pressed = false;
    pointerX = pointerY = -1;
    keys.clear();
  }
  function locate(event) {
    if (!event.isPrimary) return;
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    if (x >= 0 && x <= 1 && y >= 0 && y <= 1) {
      pointerX = x;
      pointerY = y;
    } else {
      pointerX = pointerY = -1;
    }
  }
  for (const type of [
    "pointerenter",
    "pointermove",
    "pointerdown",
    "pointerup",
  ]) {
    canvas.addEventListener(type, (event) => {
      locate(event);
      if (event.isPrimary && event.button === 0) {
        if (type === "pointerdown") pressed = true;
        if (type === "pointerup") pressed = false;
      }
    });
  }
  canvas.addEventListener("pointerleave", (e) => {
    if (e.isPrimary) pointerX = pointerY = -1;
  });
  canvas.addEventListener("lostpointercapture", (e) => {
    if (e.isPrimary) pressed = false;
  });
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("blur", release);
  window.addEventListener("blur", release);
  window.addEventListener("keydown", (event) => {
    if (
      document.activeElement !== canvas &&
      document.activeElement !== document.body
    )
      return;
    const code = keyCode(event.code);
    if (code === undefined) return;
    keys.add(code);
    if (
      document.activeElement === canvas &&
      (event.code === "Space" || event.code.startsWith("Arrow"))
    ) {
      event.preventDefault();
    }
  });
  window.addEventListener("keyup", (e) => keys.delete(keyCode(e.code)));

  // Stage3D uses intrinsic YXZ Euler angles. Store the local rotation and scale
  // in column-major order to multiply authored matrices without decomposing them.
  function updateLocal(edit) {
    const [x, y, z] = edit.rotation || [0, 0, 0];
    const [kx, ky, kz] = edit.scale || [1, 1, 1];
    const rad = Math.PI / 180;
    const cx = Math.cos(x * rad),
      sx = Math.sin(x * rad),
      cy = Math.cos(y * rad),
      sy = Math.sin(y * rad);
    const cz = Math.cos(z * rad),
      sz = Math.sin(z * rad);
    const local = (edit.local ??= new Float32Array(9));
    local.set([
      (cy * cz + sy * sx * sz) * kx,
      cx * sz * kx,
      (-sy * cz + cy * sx * sz) * kx,
      (-cy * sz + sy * sx * cz) * ky,
      cx * cz * ky,
      (sy * sz + cy * sx * cz) * ky,
      sy * cx * kz,
      -sx * kz,
      cy * cx * kz,
    ]);
    edit.dirty = false;
  }
  return {
    frame: instance.exports.flint_frame,
    control: instance.exports.flint_control,
    read: instance.exports.flint_read,
    resolve(draw, index) {
      const edit = edits.get(index);
      if (!edit) return draw;
      const matrix = edit.matrix,
        authored = draw.matrix;
      matrix.set(authored);
      if (edit.dirty) updateLocal(edit);
      if (edit.local) {
        for (let column = 0; column < 3; column++) {
          const j = column * 3;
          for (let row = 0; row < 3; row++) {
            matrix[column * 4 + row] =
              authored[row] * edit.local[j] +
              authored[4 + row] * edit.local[j + 1] +
              authored[8 + row] * edit.local[j + 2];
          }
        }
      }
      if (edit.position) matrix.set(edit.position, 12);
      return { ...draw, matrix, color: edit.color || draw.color,
        emission: edit.emission || draw.emission };
    },
  };
}
