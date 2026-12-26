// Browser imports for the freestanding Mojo sketch callback & 6-DOF WorldRuntime ABI.
function _flintWebSpeechSpeak(text, interrupt = 0, rate = 1.0) {
  if (!text || typeof window === "undefined" || !window.speechSynthesis || typeof SpeechSynthesisUtterance === "undefined") {
    return 0;
  }
  try {
    const synth = window.speechSynthesis;
    if (interrupt) synth.cancel();
    const utt = new SpeechSynthesisUtterance(String(text));
    if (Number.isFinite(rate) && rate > 0.1) {
      utt.rate = Math.max(0.5, Math.min(2.5, Number(rate)));
    }
    synth.speak(utt);
    return 1;
  } catch {
    return 0;
  }
}

function _flintWebSpeechCancel() {
  if (typeof window === "undefined" || !window.speechSynthesis) return 0;
  try {
    window.speechSynthesis.cancel();
    return 1;
  } catch {
    return 0;
  }
}

function _flintDispatchHapticRumble(low, high, durationMs, padIdx = 0) {
  const ms = Math.max(0, Math.min(2000, Number(durationMs) || 0));
  if (ms <= 0) return 0;
  const strong = Math.max(0, Math.min(1, Number(low) || 0));
  const weak = Math.max(0, Math.min(1, Number(high) || 0));
  let fired = 0;
  const pads = typeof navigator !== "undefined" && typeof navigator.getGamepads === "function" ? navigator.getGamepads() : null;
  const pad = pads && padIdx >= 0 && padIdx < pads.length ? pads[padIdx] : null;
  const act = pad?.vibrationActuator;
  if (act && typeof act.playEffect === "function") {
    try {
      act.playEffect("dual-rumble", {
        duration: ms,
        weakMagnitude: weak,
        strongMagnitude: strong,
      }).catch?.(() => {});
      fired = 1;
    } catch {}
  }
  if (!fired && typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
    try {
      if (navigator.vibrate(Math.max(1, Math.min(500, Math.round(ms))))) fired = 1;
    } catch {}
  }
  return fired;
}

async function loadFlintRuntime(moduleSource, canvas, {scene, clips, geometry, lights, camera, pick, paint, shadows, spotShadow, ghost, audioWorklet, roomClient, webgpu}) {
  const edits = new Map();
  const keys = new Set();
  const activeTouches = new Map(); // pointerId -> { id, x, y }
  const virtualStick = { lx: 0, ly: 0, rx: 0, ry: 0, enabled: false, root: null };
  const gyroQuat = new Float32Array([0, 0, 0, 1]);
  let gyroListening = false;
  let pointerX = -1,
    pointerY = -1,
    pressed = false,
    pointerDeltaX = 0,
    pointerDeltaY = 0,
    wheelDeltaX = 0,
    wheelDeltaY = 0;
  const pointerButtons = new Set();

  function ensureGyroListener() {
    if (gyroListening || typeof window === "undefined") return;
    gyroListening = true;
    window.addEventListener("deviceorientation", (ev) => {
      if (!Number.isFinite(ev.alpha) && !Number.isFinite(ev.beta) && !Number.isFinite(ev.gamma)) return;
      const rad = Math.PI / 180;
      const a = (ev.alpha || 0) * rad * 0.5;
      const b = (ev.beta || 0) * rad * 0.5;
      const g = (ev.gamma || 0) * rad * 0.5;
      const ca = Math.cos(a), sa = Math.sin(a);
      const cb = Math.cos(b), sb = Math.sin(b);
      const cg = Math.cos(g), sg = Math.sin(g);
      gyroQuat[0] = sb * cg * ca - cb * sg * sa;
      gyroQuat[1] = cb * sg * ca + sb * cg * sa;
      gyroQuat[2] = cb * cg * sa + sb * sg * ca;
      gyroQuat[3] = cb * cg * ca - sb * sg * sa;
    }, { passive: true });
  }

  function mountVirtualControls(layout = 1) {
    if (virtualStick.enabled || typeof document === "undefined") return;
    virtualStick.enabled = true;
    if (layout <= 0) return;
    const container = document.createElement("div");
    container.className = "flint-virtual-controls";
    container.style.cssText = "position:fixed;inset:0;pointer-events:none;z-index:20;user-select:none;";

    function makeStick(side, onAxis) {
      const pad = document.createElement("div");
      pad.className = `flint-virtual-stick flint-virtual-stick-${side}`;
      const posCss = side === "left" ? "left:16px;bottom:52px;" : "right:16px;bottom:52px;";
      pad.style.cssText = `position:fixed;${posCss}width:112px;height:112px;border-radius:50%;border:1px solid rgba(255,255,255,0.28);background:rgba(12,23,27,0.45);touch-action:none;pointer-events:auto;`;
      const knob = document.createElement("div");
      knob.style.cssText = `position:absolute;left:36px;top:36px;width:40px;height:40px;border-radius:50%;background:${side === "left" ? "rgba(255,156,74,0.82)" : "rgba(104,196,255,0.82)"};pointer-events:none;`;
      pad.appendChild(knob);
      let stickPid = null;
      const updateStick = (ev) => {
        const r = pad.getBoundingClientRect();
        const dx = (ev.clientX - (r.left + r.width * 0.5)) / (r.width * 0.5);
        const dy = (ev.clientY - (r.top + r.height * 0.5)) / (r.height * 0.5);
        const mag = Math.hypot(dx, dy);
        const scale = mag > 1 ? 1 / mag : 1;
        const ax = dx * scale;
        const ay = -dy * scale;
        onAxis(ax, ay);
        knob.style.transform = `translate(${(ax * 34).toFixed(1)}px, ${(-ay * 34).toFixed(1)}px)`;
      };
      pad.addEventListener("pointerdown", (ev) => { stickPid = ev.pointerId; pad.setPointerCapture?.(ev.pointerId); updateStick(ev); });
      pad.addEventListener("pointermove", (ev) => { if (ev.pointerId === stickPid) updateStick(ev); });
      const resetStick = (ev) => {
        if (ev.pointerId !== stickPid) return;
        stickPid = null;
        onAxis(0, 0);
        knob.style.transform = "translate(0px, 0px)";
      };
      pad.addEventListener("pointerup", resetStick);
      pad.addEventListener("pointercancel", resetStick);
      return pad;
    }

    const leftPad = makeStick("left", (ax, ay) => { virtualStick.lx = ax; virtualStick.ly = ay; });
    const rightPad = makeStick("right", (ax, ay) => { virtualStick.rx = ax; virtualStick.ry = ay; });
    container.appendChild(leftPad);
    container.appendChild(rightPad);

    // Compact action buttons (Jump / Action) for mobile twin-stick play
    const makeBtn = (label, rightPx, bottomPx, code) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = label;
      btn.style.cssText = `position:fixed;right:${rightPx}px;bottom:${bottomPx}px;width:44px;height:44px;border-radius:50%;border:1px solid rgba(255,255,255,0.34);background:rgba(12,23,27,0.58);color:#fff;font:600 13px/1 system-ui,sans-serif;touch-action:none;pointer-events:auto;`;
      btn.addEventListener("pointerdown", (ev) => { ev.preventDefault(); keys.add(code); navigator.vibrate?.(12); });
      const up = () => keys.delete(code);
      btn.addEventListener("pointerup", up);
      btn.addEventListener("pointercancel", up);
      return btn;
    };
    container.appendChild(makeBtn("A", 142, 62, 32)); // Space / Jump
    container.appendChild(makeBtn("B", 142, 116, 69)); // E / Interact

    document.body?.appendChild(container);
    virtualStick.root = container;
  }

  function pollGamepad(idx) {
    const pads = typeof navigator !== "undefined" && typeof navigator.getGamepads === "function" ? navigator.getGamepads() : null;
    return pads && idx >= 0 && idx < pads.length ? pads[idx] : null;
  }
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
    flint_seek_clip: (draw, seconds) => Number(clips?.seek(draw,seconds) || false),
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
    flint_pointer_button_down: (button) => Number(pointerButtons.has(button | 0)),
    flint_pointer_x: () => pointerX,
    flint_pointer_y: () => pointerY,
    flint_pointer_delta_x: () => pointerDeltaX,
    flint_pointer_delta_y: () => pointerDeltaY,
    flint_wheel_x: () => wheelDeltaX,
    flint_wheel_y: () => wheelDeltaY,
    flint_request_pointer_lock: () => {
      try {
        canvas?.requestPointerLock?.();
      } catch {}
    },
    flint_exit_pointer_lock: () => {
      try {
        if (typeof document !== "undefined") document.exitPointerLock?.();
      } catch {}
    },
    flint_pointer_locked: () => Number(typeof document !== "undefined" && document.pointerLockElement === canvas),
    flint_viewport_width: () => {
      const w = canvas?.clientWidth || canvas?.getBoundingClientRect?.().width || (typeof window !== "undefined" ? window.innerWidth : 1) || 1;
      return Math.max(1, Math.round(w)) | 0;
    },
    flint_viewport_height: () => {
      const h = canvas?.clientHeight || canvas?.getBoundingClientRect?.().height || (typeof window !== "undefined" ? window.innerHeight : 1) || 1;
      return Math.max(1, Math.round(h)) | 0;
    },
    flint_device_pixel_ratio: () => {
      const dpr = typeof window !== "undefined" ? Number(window.devicePixelRatio) : 1;
      return Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
    },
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
    // Unified Web Gamepad API ABI (standard W3C layout aligned with Linux evdev)
    flint_gamepad_connected: (idx) => Number(Boolean(pollGamepad(idx | 0)?.connected)),
    flint_gamepad_axis: (idx, axis) => {
      const pad = pollGamepad(idx | 0);
      const a = axis | 0;
      if (!pad || !pad.axes || a < 0 || a >= pad.axes.length) return 0;
      const v = Number(pad.axes[a]);
      return Math.abs(v) < 0.08 ? 0 : v;
    },
    flint_gamepad_button: (idx, btn) => {
      const pad = pollGamepad(idx | 0);
      const b = btn | 0;
      if (!pad || !pad.buttons || b < 0 || b >= pad.buttons.length) return 0;
      return pad.buttons[b]?.value ?? (pad.buttons[b]?.pressed ? 1 : 0);
    },
    flint_gamepad_rumble: (idx, low, high, ms) => {
      const pad = pollGamepad(idx | 0);
      const act = pad?.vibrationActuator;
      if (!act || typeof act.playEffect !== "function") return 0;
      try {
        act.playEffect("dual-rumble", {
          duration: Math.max(0, Math.min(2000, Number(ms) || 0)),
          weakMagnitude: Math.max(0, Math.min(1, Number(high) || 0)),
          strongMagnitude: Math.max(0, Math.min(1, Number(low) || 0)),
        }).catch?.(() => {});
        return 1;
      } catch { return 0; }
    },
    // Multi-Touch, Virtual Dual-Thumbstick, Gyro & Haptics ABI
    flint_touch_count: () => activeTouches.size,
    flint_touch_x: (slot) => {
      const list = Array.from(activeTouches.values());
      return slot >= 0 && slot < list.length ? list[slot].x : -1;
    },
    flint_touch_y: (slot) => {
      const list = Array.from(activeTouches.values());
      return slot >= 0 && slot < list.length ? list[slot].y : -1;
    },
    flint_touch_id: (slot) => {
      const list = Array.from(activeTouches.values());
      return slot >= 0 && slot < list.length ? list[slot].id : -1;
    },
    flint_virtual_stick_x: (stickIdx) => ((stickIdx | 0) === 1 ? virtualStick.rx : virtualStick.lx),
    flint_virtual_stick_y: (stickIdx) => ((stickIdx | 0) === 1 ? virtualStick.ry : virtualStick.ly),
    flint_enable_virtual_controls: (layout) => {
      const coarse = typeof matchMedia === "function" && matchMedia("(pointer: coarse)").matches;
      if ((layout | 0) >= 2 || coarse) mountVirtualControls(layout | 0);
      return Number(virtualStick.enabled);
    },
    flint_gyro_quat: (outPtr) => {
      ensureGyroListener();
      const addr = outPtr >>> 0;
      const buffer = instance.exports.memory.buffer;
      if (addr === 0 || (addr & 3) !== 0 || addr + 16 > buffer.byteLength) return 0;
      new Float32Array(buffer, addr, 4).set(gyroQuat);
      return 1;
    },
    flint_haptic_pulse: (ms) => {
      if (typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
        try { return Number(navigator.vibrate(Math.max(1, Math.min(500, ms | 0)))); } catch {}
      }
      return 0;
    },
    // Crossplay Room Networking ABI (RFC 6455 WebSocket + RTCDataChannel)
    flint_net_join_room: (codePtr, codeLen, relayPtr, relayLen) => {
      const client = roomClient || globalThis.flintRoomClient;
      if (!client || typeof client.join !== "function") return 0;
      const code = stringAt(codePtr, codeLen);
      const relay = relayLen > 0 ? stringAt(relayPtr, relayLen) : "";
      if (!code) return 0;
      client.join(code, relay || undefined);
      return 1;
    },
    flint_net_poll: () => {
      const client = roomClient || globalThis.flintRoomClient;
      return client && typeof client.poll === "function" ? (client.poll() | 0) : 0;
    },
    flint_net_send: (ptr, length) => {
      const client = roomClient || globalThis.flintRoomClient;
      if (!client || typeof client.sendBinary !== "function" || length <= 0) return 0;
      const start = ptr >>> 0, buffer = instance.exports.memory.buffer;
      if (start + length > buffer.byteLength) return 0;
      return Number(client.sendBinary(new Uint8Array(buffer, start, length).slice()));
    },
    flint_net_recv: (outPtr, maxBytes) => {
      const client = roomClient || globalThis.flintRoomClient;
      if (!client || typeof client.recvBinary !== "function" || maxBytes <= 0) return 0;
      const pkt = client.recvBinary();
      if (!pkt || pkt.byteLength === 0) return 0;
      const start = outPtr >>> 0, buffer = instance.exports.memory.buffer;
      const n = Math.min(maxBytes | 0, pkt.byteLength);
      if (start + n > buffer.byteLength) return 0;
      new Uint8Array(buffer, start, n).set(pkt.subarray(0, n));
      return n;
    },
    flint_net_peer_id: () => {
      const client = roomClient || globalThis.flintRoomClient;
      return client ? (client.getState?.().peerId ?? -1) : -1;
    },
    flint_net_state: () => {
      const client = roomClient || globalThis.flintRoomClient;
      if (!client || typeof client.getState !== "function") return 0;
      const st = client.getState();
      return st.connected ? (st.rtcActive ? 3 : 2) : (st.connecting ? 1 : 0);
    },
    flint_speech_speak: (ptr, length, interrupt = 0, rate = 1.0) => {
      if (length <= 0) return 0;
      return _flintWebSpeechSpeak(stringAt(ptr, length), interrupt, rate);
    },
    flint_speech_cancel: () => _flintWebSpeechCancel(),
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
  const bytes = moduleSource.flintModule || Uint8Array.from(atob(moduleSource.textContent), (c) =>
    c.charCodeAt(0),
  );
  const loaded = await WebAssembly.instantiate(bytes, { env });
  const instance = loaded.instance || loaded;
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
    pointerButtons.clear();
    pointerX = pointerY = -1;
    pointerDeltaX = pointerDeltaY = 0;
    wheelDeltaX = wheelDeltaY = 0;
    keys.clear();
    activeTouches.clear();
  }
  function locate(event) {
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    if (event.pointerType === "touch") {
      if (x >= 0 && x <= 1 && y >= 0 && y <= 1) {
        activeTouches.set(event.pointerId, { id: event.pointerId | 0, x, y });
      }
    }
    if (!event.isPrimary) return;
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
      if (type === "pointermove") {
        if (Number.isFinite(event.movementX)) pointerDeltaX += event.movementX;
        if (Number.isFinite(event.movementY)) pointerDeltaY += event.movementY;
      }
      if (type === "pointerdown") {
        pointerButtons.add(event.button | 0);
      }
      if (type === "pointerup") {
        pointerButtons.delete(event.button | 0);
      }
      if (type === "pointerup" && event.pointerType === "touch") {
        activeTouches.delete(event.pointerId);
      }
      if (event.isPrimary && event.button === 0) {
        if (type === "pointerdown") pressed = true;
        if (type === "pointerup") pressed = false;
      }
    });
  }
  canvas.addEventListener("wheel", (event) => {
    if (Number.isFinite(event.deltaX)) wheelDeltaX += event.deltaX;
    if (Number.isFinite(event.deltaY)) wheelDeltaY += event.deltaY;
  }, { passive: true });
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
  function syncTransformSlab() {
    const ex = instance.exports;
    if (typeof ex.flint_sync_transforms_ptr !== "function" || typeof ex.flint_sync_transform_count !== "function") {
      return 0;
    }
    const ptr = ex.flint_sync_transforms_ptr() >>> 0;
    const count = ex.flint_sync_transform_count() | 0;
    if (!ptr || count <= 0) return 0;
    if (webgpu && typeof webgpu.syncTransformsFromWasm === "function") {
      webgpu.syncTransformsFromWasm(ex);
    }
    const slab = new Float32Array(ex.memory.buffer, ptr, count * 12);
    for (let i = 0; i < count; i++) {
      const base = i * 12;
      const drawIdx = slab[base] | 0;
      if (!geometry.draw(drawIdx)) continue;
      let edit = edits.get(drawIdx);
      if (!edit) {
        edit = { matrix: new Float32Array(16) };
        edits.set(drawIdx, edit);
      }
      const px = slab[base + 2], py = slab[base + 3], pz = slab[base + 4];
      const qx = slab[base + 5], qy = slab[base + 6], qz = slab[base + 7], qw = slab[base + 8];
      const sx = slab[base + 9], sy = slab[base + 10], sz = slab[base + 11];
      const xx = qx * qx, yy = qy * qy, zz = qz * qz;
      const xy = qx * qy, xz = qx * qz, yz = qy * qz;
      const wx = qw * qx, wy = qw * qy, wz = qw * qz;
      const m = edit.matrix;
      m[0] = (1 - 2 * (yy + zz)) * sx; m[1] = 2 * (xy + wz) * sx; m[2] = 2 * (xz - wy) * sx; m[3] = 0;
      m[4] = 2 * (xy - wz) * sy; m[5] = (1 - 2 * (xx + zz)) * sy; m[6] = 2 * (yz + wx) * sy; m[7] = 0;
      m[8] = 2 * (xz + wy) * sz; m[9] = 2 * (yz - wx) * sz; m[10] = (1 - 2 * (xx + yy)) * sz; m[11] = 0;
      m[12] = px; m[13] = py; m[14] = pz; m[15] = 1;
      edit.slabDirect = true;
    }
    return count;
  }

  return {
    exports: instance.exports,
    frame(dt, time) {
      instance.exports.flint_frame(dt, time);
      pointerDeltaX = 0;
      pointerDeltaY = 0;
      wheelDeltaX = 0;
      wheelDeltaY = 0;
      syncTransformSlab();
    },
    syncTransformSlab,
    control: instance.exports.flint_control,
    read: instance.exports.flint_read,
    resolve(draw, index) {
      const edit = edits.get(index);
      if (!edit) return draw;
      if (edit.slabDirect) {
        return { ...draw, matrix: edit.matrix, color: edit.color || draw.color,
          emission: edit.emission || draw.emission };
      }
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

/**
 * Auto-instantiates `#flint-world-wasm` (`src/flint/wasm/world_runtime.mojo`) above `__heap_base`,
 * feeds Gamepad + Twin-Stick Virtual Controls + Multi-Touch + Gyro + RoomClient `flint_net_*` ABI,
 * steps deterministic 6-DOF physics, and syncs the zero-copy linear-memory transform slab.
 */
async function loadFlintWorldRuntime(worldWasmSource, canvas, { geometry, roomClient, webgpu } = {}) {
  const rawB64 = typeof worldWasmSource === "string"
    ? worldWasmSource.trim()
    : (worldWasmSource?.textContent || "").trim();
  if (!rawB64 && !worldWasmSource?.flintModule) return null;

  const bytes = worldWasmSource?.flintModule || Uint8Array.from(atob(rawB64), (c) => c.charCodeAt(0));
  const utf8 = new TextDecoder();
  let instance = null;

  const mathOps = {
    sin: Math.sin, cos: Math.cos, tan: Math.tan,
    asin: Math.asin, acos: Math.acos, atan: Math.atan, atan2: Math.atan2,
    pow: Math.pow, exp: Math.exp, exp2: (x) => 2 ** x, expm1: Math.expm1,
    log: Math.log, log2: Math.log2, log10: Math.log10, log1p: Math.log1p,
    sqrt: Math.sqrt, floor: Math.floor, ceil: Math.ceil, fabs: Math.abs,
    fmod: (a, b) => a % b, hypot: Math.hypot,
    fmin: (x, y) => (Number.isNaN(x) ? y : Number.isNaN(y) ? x : Math.min(x, y)),
    fmax: (x, y) => (Number.isNaN(x) ? y : Number.isNaN(y) ? x : Math.max(x, y)),
    copysign: (x, y) => (y < 0 || (y === 0 && 1 / y < 0) ? -Math.abs(x) : Math.abs(x)),
    fma: (a, b, c) => a * b + c,
    trunc: Math.trunc, round: Math.round, rint: Math.round,
  };
  const env = {};
  for (const [k, fn] of Object.entries(mathOps)) env[k] = env[k + "f"] = fn;

  const readStr = (ptr, len) => {
    const start = ptr >>> 0;
    const buf = instance?.exports?.memory?.buffer;
    if (!buf || len < 0 || start + len > buf.byteLength) return "";
    return utf8.decode(new Uint8Array(buf, start, len));
  };
  env.flint_net_join_room = (codePtr, codeLen, relayPtr, relayLen) => {
    const client = roomClient || globalThis.flintRoomClient;
    if (!client || typeof client.join !== "function") return 0;
    const code = readStr(codePtr, codeLen);
    const relay = relayLen > 0 ? readStr(relayPtr, relayLen) : "";
    if (!code) return 0;
    client.join(code, relay || undefined);
    return 1;
  };
  env.flint_net_poll = () => {
    const client = roomClient || globalThis.flintRoomClient;
    return client && typeof client.poll === "function" ? (client.poll() | 0) : 0;
  };
  env.flint_net_send = (ptr, len) => {
    const client = roomClient || globalThis.flintRoomClient;
    const buf = instance?.exports?.memory?.buffer;
    if (!client || !buf || len <= 0) return 0;
    const start = ptr >>> 0;
    if (start + len > buf.byteLength) return 0;
    return Number(client.sendBinary(new Uint8Array(buf, start, len).slice()));
  };
  env.flint_net_recv = (outPtr, maxBytes) => {
    const client = roomClient || globalThis.flintRoomClient;
    const buf = instance?.exports?.memory?.buffer;
    if (!client || !buf || maxBytes <= 0) return 0;
    const pkt = client.recvBinary();
    if (!pkt || pkt.byteLength === 0) return 0;
    const start = outPtr >>> 0;
    const n = Math.min(maxBytes | 0, pkt.byteLength);
    if (start + n > buf.byteLength) return 0;
    new Uint8Array(buf, start, n).set(pkt.subarray(0, n));
    return n;
  };
  env.flint_net_peer_id = () => {
    const client = roomClient || globalThis.flintRoomClient;
    return client ? (client.getState?.().peerId ?? -1) : -1;
  };
  env.flint_net_state = () => {
    const client = roomClient || globalThis.flintRoomClient;
    if (!client || typeof client.getState !== "function") return 0;
    const st = client.getState();
    return st.connected ? (st.rtcActive ? 3 : 2) : (st.connecting ? 1 : 0);
  };
  env.flint_speech_speak = (ptr, len, interrupt = 0, rate = 1.0) => {
    if (len <= 0) return 0;
    return _flintWebSpeechSpeak(readStr(ptr, len), interrupt, rate);
  };
  env.flint_speech_cancel = () => _flintWebSpeechCancel();

  const instantiated = await WebAssembly.instantiate(bytes, { env });
  instance = instantiated.instance || instantiated;
  const ex = instance.exports;
  if (typeof ex.flint_world_size !== "function" || typeof ex.flint_world_init !== "function" || typeof ex.flint_world_step !== "function") {
    throw Error("World runtime WASM missing required flint_world_* exports.");
  }

  const worldBytes = ex.flint_world_size() | 0;
  const rawHeap = ex.__heap_base !== undefined && ex.__heap_base !== null
    ? (typeof ex.__heap_base === "number" ? ex.__heap_base : Number(ex.__heap_base.value))
    : 65536;
  const worldPtr = (Math.max(65536, Number.isFinite(rawHeap) ? (rawHeap | 0) : 65536) + 63) & ~63;
  const needed = worldPtr + worldBytes + 4096;
  if (needed > ex.memory.buffer.byteLength) {
    ex.memory.grow(Math.ceil((needed - ex.memory.buffer.byteLength) / 65536));
  }
  const rc = ex.flint_world_init(worldPtr, -9.81);
  if (rc !== 0) throw Error("flint_world_init failed: " + rc);
  const scratchPtr = (worldPtr + worldBytes + 15) & ~15;

  const edits = new Map();
  const touches = new Map();
  const vstick = { lx: 0, ly: 0, rx: 0, ry: 0 };
  const gyro = new Float32Array([0, 0, 0, 1]);

  if (canvas && typeof canvas.addEventListener === "function") {
    const updateTouch = (ev, active) => {
      if (ev.pointerType !== "touch") return;
      if (!active) { touches.delete(ev.pointerId); return; }
      const r = canvas.getBoundingClientRect();
      const x = Math.max(0, Math.min(1, (ev.clientX - r.left) / Math.max(1, r.width)));
      const y = Math.max(0, Math.min(1, (ev.clientY - r.top) / Math.max(1, r.height)));
      touches.set(ev.pointerId, { x, y });
    };
    canvas.addEventListener("pointerdown", (e) => updateTouch(e, true));
    canvas.addEventListener("pointermove", (e) => { if (touches.has(e.pointerId)) updateTouch(e, true); });
    canvas.addEventListener("pointerup", (e) => updateTouch(e, false));
    canvas.addEventListener("pointercancel", (e) => updateTouch(e, false));
  }

  function syncSlab() {
    if (typeof ex.flint_world_sync_transforms_ptr !== "function" || typeof ex.flint_world_sync_transform_count !== "function") {
      return 0;
    }
    const ptr = ex.flint_world_sync_transforms_ptr(worldPtr) >>> 0;
    const count = ex.flint_world_sync_transform_count(worldPtr) | 0;
    if (!ptr || count <= 0) return 0;
    if (webgpu && typeof webgpu.syncTransformsFromWasm === "function") {
      webgpu.syncTransformsFromWasm(ex, worldPtr);
    }
    const slab = new Float32Array(ex.memory.buffer, ptr, count * 12);
    for (let i = 0; i < count; i++) {
      const base = i * 12;
      const drawIdx = slab[base] | 0;
      if (geometry && typeof geometry.draw === "function" && !geometry.draw(drawIdx)) continue;
      let edit = edits.get(drawIdx);
      if (!edit) {
        edit = { matrix: new Float32Array(16) };
        edits.set(drawIdx, edit);
      }
      const px = slab[base + 2], py = slab[base + 3], pz = slab[base + 4];
      const qx = slab[base + 5], qy = slab[base + 6], qz = slab[base + 7], qw = slab[base + 8];
      const sx = slab[base + 9], sy = slab[base + 10], sz = slab[base + 11];
      const xx = qx * qx, yy = qy * qy, zz = qz * qz;
      const xy = qx * qy, xz = qx * qz, yz = qy * qz;
      const wx = qw * qx, wy = qw * qy, wz = qw * qz;
      const m = edit.matrix;
      m[0] = (1 - 2 * (yy + zz)) * sx; m[1] = 2 * (xy + wz) * sx; m[2] = 2 * (xz - wy) * sx; m[3] = 0;
      m[4] = 2 * (xy - wz) * sy; m[5] = (1 - 2 * (xx + zz)) * sy; m[6] = 2 * (yz + wx) * sy; m[7] = 0;
      m[8] = 2 * (xz + wy) * sz; m[9] = 2 * (yz - wx) * sz; m[10] = (1 - 2 * (xx + yy)) * sz; m[11] = 0;
      m[12] = px; m[13] = py; m[14] = pz; m[15] = 1;
    }
    return count;
  }

  function drainHapticsAndSpeech() {
    let haptic = null;
    let speech = null;
    if (typeof ex.flint_world_consume_haptic_rumble === "function") {
      if ((ex.flint_world_consume_haptic_rumble(worldPtr, scratchPtr) | 0) > 0) {
        const hv = new Float32Array(ex.memory.buffer, scratchPtr, 3);
        if (hv[2] > 0) {
          haptic = { low: hv[0], high: hv[1], durationMs: hv[2] };
          _flintDispatchHapticRumble(hv[0], hv[1], hv[2], 0);
        }
      }
    }
    if (typeof ex.flint_speech_poll === "function") {
      const spPtr = scratchPtr + 16;
      const spRate = typeof ex.flint_speech_rate === "function" ? Number(ex.flint_speech_rate(worldPtr)) : 1.0;
      const spInt = typeof ex.flint_speech_interrupt_flag === "function" ? (ex.flint_speech_interrupt_flag(worldPtr) | 0) : 0;
      const spLen = ex.flint_speech_poll(worldPtr, spPtr, 512) | 0;
      if (spLen > 0) {
        const text = readStr(spPtr, spLen);
        if (text) {
          speech = { text, interrupt: spInt, rate: spRate };
          _flintWebSpeechSpeak(text, spInt, spRate);
        }
      }
    }
    return { haptic, speech };
  }

  function step(dt) {
    const pads = typeof navigator !== "undefined" && typeof navigator.getGamepads === "function" ? navigator.getGamepads() : null;
    const pad = pads && pads[0] ? pads[0] : null;
    if (typeof ex.flint_world_set_input === "function") {
      const lx = pad?.axes?.[0] || 0;
      const ly = pad?.axes?.[1] || 0;
      const rx = pad?.axes?.[2] || 0;
      const ry = pad?.axes?.[3] || 0;
      let btns = 0;
      if (pad?.buttons) {
        for (let b = 0; b < Math.min(16, pad.buttons.length); b++) {
          if (pad.buttons[b]?.pressed) btns |= (1 << b);
        }
      }
      ex.flint_world_set_input(worldPtr, lx, ly, rx, ry, btns, gyro[0], gyro[1], gyro[2], gyro[3]);
    }
    if (typeof ex.flint_world_set_virtual_stick === "function") {
      ex.flint_world_set_virtual_stick(worldPtr, vstick.lx, vstick.ly, vstick.rx, vstick.ry);
    }
    if (typeof ex.flint_world_set_touch === "function") {
      const tlist = Array.from(touches.values());
      for (let f = 0; f < 4; f++) {
        if (f < tlist.length) ex.flint_world_set_touch(worldPtr, f, 1, tlist[f].x, tlist[f].y);
        else ex.flint_world_set_touch(worldPtr, f, 0, 0, 0);
      }
    }
    ex.flint_world_step(worldPtr, dt);
    drainHapticsAndSpeech();
    return syncSlab();
  }

  return {
    exports: ex,
    worldPtr,
    step,
    syncSlab,
    drainHapticsAndSpeech,
    setVirtualStick(lx, ly, rx, ry) {
      vstick.lx = lx; vstick.ly = ly; vstick.rx = rx; vstick.ry = ry;
    },
    resolve(draw, index) {
      const edit = edits.get(index);
      return edit ? { ...draw, matrix: edit.matrix } : draw;
    },
    getStateHash: () => (typeof ex.flint_world_state_hash === "function" ? ex.flint_world_state_hash(worldPtr) : 0n),
    getAliveCount: () => (typeof ex.flint_world_alive_count === "function" ? (ex.flint_world_alive_count(worldPtr) | 0) : 0),
  };
}

function _decodeFlintWasmBase64(source) {
  const rawB64 = typeof source === "string"
    ? source.trim()
    : (source?.textContent || "").trim();
  if (!rawB64) return null;
  const bin = atob(rawB64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

/**
 * Decodes `#flint-world-wasm` and optional `#flint-pcg-wasm` into `createFlintUnifiedWasmWorker`
 * off the main thread (using `flint_arena_init`/`flint_arena_alloc` over shared linear memory),
 * reading back the double-buffered transform slab for WebGPU/WebGL2 rendering without blocking UI frames.
 */
async function loadFlintWorldWorkerRuntime(worldWasmSource, pcgWasmSource, canvas, { geometry, webgpu, gravityY = -9.81, seed = 1337, maxEntities = 256 } = {}) {
  if (typeof createFlintUnifiedWasmWorker !== "function") return null;
  const worldBytes = worldWasmSource?.flintModule || _decodeFlintWasmBase64(worldWasmSource);
  const pcgBytes = pcgWasmSource?.flintModule || _decodeFlintWasmBase64(pcgWasmSource);
  if (!worldBytes && !pcgBytes) return null;

  const workerHost = createFlintUnifiedWasmWorker({ worker: true, maxEntities });
  if (!workerHost || !workerHost.workerEnabled) return null;
  const ready = await workerHost.start({
    worldBytes: worldBytes?.buffer || worldBytes,
    pcgBytes: pcgBytes?.buffer || pcgBytes,
    gravityY,
    seed,
  });
  if (!ready || (!ready.hasWorld && !ready.hasPcg)) {
    workerHost.terminate?.();
    return null;
  }

  const edits = new Map();
  const vstick = { lx: 0, ly: 0, rx: 0, ry: 0 };
  const gyro = new Float32Array([0, 0, 0, 1]);
  let inFlight = false;
  let lastHash = 0n;
  let lastCount = 0;

  function applySlab(slab, count) {
    if (!slab || count <= 0) return 0;
    const n = Math.min(count | 0, Math.floor(slab.length / 12));
    if (n <= 0) return 0;
    lastCount = n;
    if (webgpu && typeof webgpu.syncTransformsFromSlab === "function") {
      webgpu.syncTransformsFromSlab(slab, n);
    }
    for (let i = 0; i < n; i++) {
      const base = i * 12;
      const drawIdx = slab[base] | 0;
      if (geometry && typeof geometry.draw === "function" && !geometry.draw(drawIdx)) continue;
      let edit = edits.get(drawIdx);
      if (!edit) {
        edit = { matrix: new Float32Array(16) };
        edits.set(drawIdx, edit);
      }
      const px = slab[base + 2], py = slab[base + 3], pz = slab[base + 4];
      const qx = slab[base + 5], qy = slab[base + 6], qz = slab[base + 7], qw = slab[base + 8];
      const sx = slab[base + 9], sy = slab[base + 10], sz = slab[base + 11];
      const xx = qx * qx, yy = qy * qy, zz = qz * qz;
      const xy = qx * qy, xz = qx * qz, yz = qy * qz;
      const wx = qw * qx, wy = qw * qy, wz = qw * qz;
      const m = edit.matrix;
      m[0] = (1 - 2 * (yy + zz)) * sx; m[1] = 2 * (xy + wz) * sx; m[2] = 2 * (xz - wy) * sx; m[3] = 0;
      m[4] = 2 * (xy - wz) * sy; m[5] = (1 - 2 * (xx + zz)) * sy; m[6] = 2 * (yz + wx) * sy; m[7] = 0;
      m[8] = 2 * (xz + wy) * sz; m[9] = 2 * (yz - wx) * sz; m[10] = (1 - 2 * (xx + yy)) * sz; m[11] = 0;
      m[12] = px; m[13] = py; m[14] = pz; m[15] = 1;
    }
    return n;
  }

  function syncSlab() {
    const latest = workerHost.readLatestSlab();
    return applySlab(latest?.slab, latest?.count || 0);
  }

  function step(dt) {
    const synced = syncSlab();
    if (!inFlight && ready.hasWorld) {
      const pads = typeof navigator !== "undefined" && typeof navigator.getGamepads === "function" ? navigator.getGamepads() : null;
      const pad = pads && pads[0] ? pads[0] : null;
      let btns = 0;
      if (pad?.buttons) {
        for (let b = 0; b < Math.min(16, pad.buttons.length); b++) {
          if (pad.buttons[b]?.pressed) btns |= (1 << b);
        }
      }
      const input = {
        lx: pad?.axes?.[0] || vstick.lx || 0,
        ly: pad?.axes?.[1] || vstick.ly || 0,
        rx: pad?.axes?.[2] || vstick.rx || 0,
        ry: pad?.axes?.[3] || vstick.ry || 0,
        buttons: btns,
        gx: gyro[0], gy: gyro[1], gz: gyro[2], gw: gyro[3],
      };
      inFlight = true;
      workerHost.step(dt, input).then((res) => {
        inFlight = false;
        if (res && res.hash !== undefined) {
          try { lastHash = BigInt("0x" + String(res.hash).replace(/^0x/i, "")); } catch {}
        }
        if (res?.haptic && res.haptic.durationMs > 0) {
          _flintDispatchHapticRumble(res.haptic.low, res.haptic.high, res.haptic.durationMs, 0);
        }
        if (res?.speech && res.speech.text) {
          _flintWebSpeechSpeak(res.speech.text, res.speech.interrupt || 0, res.speech.rate || 1.0);
        }
        syncSlab();
      }).catch(() => { inFlight = false; });
    }
    return synced;
  }

  return {
    isWorker: true,
    workerHost,
    ready,
    worldPtr: ready.worldPtr || 0,
    pcgPtr: ready.pcgPtr || 0,
    arenaPtr: ready.arenaPtr || 0,
    arenaAllocated: Boolean(ready.arenaAllocated),
    sharedWasmMemory: Boolean(ready.sharedWasmMemory),
    pcgAttached: Boolean(ready.pcgAttached),
    step,
    syncSlab,
    cookPcg: (params = {}) => workerHost.cookPcg(params),
    attachPcg: () => workerHost.attachPcg(),
    setVirtualStick(lx, ly, rx, ry) {
      vstick.lx = lx; vstick.ly = ly; vstick.rx = rx; vstick.ry = ry;
    },
    resolve(draw, index) {
      const edit = edits.get(index);
      return edit ? { ...draw, matrix: edit.matrix } : draw;
    },
    getStateHash: () => lastHash,
    getAliveCount: () => lastCount,
    terminate: () => workerHost.terminate(),
  };
}

/**
 * Instantiates `#flint-pcg-wasm` (`src/flint/wasm/pcg_runtime.mojo`) directly on the main thread
 * (or when Dedicated Workers are disabled), cooks deterministic terrain/rock/arch meshes & scatter
 * instances, and unpacks interleaved 12-float PCG vertices (`px,py,pz, nx,ny,nz, u,v, r,g,b, ao`)
 * into renderer-ready Flint mesh buffers (`positions`, `normals`, `uvs`, `colors`, `indices`).
 */
async function loadFlintPcgWasm(pcgWasmSource, { seed = 1337, params = null, memory = null } = {}) {
  const bytes = _decodeFlintWasmBase64(pcgWasmSource);
  if (!bytes || bytes.byteLength === 0) return null;

  const m = Math;
  const mathOps = {
    sin: m.sin, cos: m.cos, tan: m.tan,
    asin: m.asin, acos: m.acos, atan: m.atan, atan2: m.atan2,
    pow: m.pow, exp: m.exp, exp2: (x) => 2 ** x, expm1: m.expm1,
    log: m.log, log2: m.log2, log10: m.log10, log1p: m.log1p,
    sqrt: m.sqrt, floor: m.floor, ceil: m.ceil, fabs: m.abs,
    fmod: (a, b) => a % b, hypot: m.hypot,
    fmin: (x, y) => (Number.isNaN(x) ? y : Number.isNaN(y) ? x : Math.min(x, y)),
    fmax: (x, y) => (Number.isNaN(x) ? y : Number.isNaN(y) ? x : Math.max(x, y)),
    copysign: (x, y) => (y < 0 || (y === 0 && 1 / y < 0) ? -Math.abs(x) : Math.abs(x)),
    fma: (a, b, c) => a * b + c,
    trunc: m.trunc, round: m.round, rint: m.round,
  };
  const env = {};
  for (const [k, fn] of Object.entries(mathOps)) env[k] = env[k + "f"] = fn;

  const mod = await WebAssembly.compile(bytes);
  let importsMem = false;
  try {
    importsMem = WebAssembly.Module.imports(mod).some((imp) => imp.kind === "memory");
  } catch (_) {}

  let activeMem = memory || null;
  if (importsMem) {
    if (!activeMem) activeMem = new WebAssembly.Memory({ initial: 256, maximum: 2048 });
    env.memory = activeMem;
  }

  const inst = await WebAssembly.instantiate(mod, { env });
  const ex = inst.exports;
  if (
    typeof ex.flint_pcg_world_size !== "function" ||
    typeof ex.flint_pcg_init !== "function" ||
    typeof ex.flint_pcg_cook !== "function"
  ) {
    throw Error("PCG WASM module missing required flint_pcg_* exports.");
  }

  const mem = activeMem || ex.memory;
  const pcgBytes = ex.flint_pcg_world_size() | 0;
  const rawHeap = ex.__heap_base !== undefined && ex.__heap_base !== null
    ? (typeof ex.__heap_base === "number" ? ex.__heap_base : Number(ex.__heap_base.value))
    : 131072;
  const pcgPtr = (Math.max(131072, Number.isFinite(rawHeap) ? (rawHeap | 0) : 131072) + 63) & ~63;
  const needed = pcgPtr + pcgBytes + 4096;
  if (needed > mem.buffer.byteLength) {
    mem.grow(Math.ceil((needed - mem.buffer.byteLength) / 65536));
  }

  const initRc = ex.flint_pcg_init(pcgPtr, (seed >>> 0));
  if (initRc !== 0) throw Error("flint_pcg_init failed: " + initRc);

  function unpackMeshData(cooked) {
    const vCount = (cooked?.vertexCount ?? 0) | 0;
    const iCount = (cooked?.indexCount ?? 0) | 0;
    const interleaved = cooked?.vertices instanceof Float32Array
      ? cooked.vertices
      : (cooked?.vertices ? new Float32Array(cooked.vertices) : new Float32Array(0));
    const idxArr = cooked?.indices instanceof Uint32Array
      ? cooked.indices
      : (cooked?.indices ? new Uint32Array(cooked.indices) : new Uint32Array(0));
    const nVerts = Math.min(vCount, Math.floor(interleaved.length / 12));
    const positions = new Float32Array(nVerts * 3);
    const normals = new Float32Array(nVerts * 3);
    const uvs = new Float32Array(nVerts * 2);
    const colors = new Uint8Array(nVerts * 4);
    for (let i = 0; i < nVerts; i++) {
      const b = i * 12;
      positions[i * 3 + 0] = interleaved[b + 0];
      positions[i * 3 + 1] = interleaved[b + 1];
      positions[i * 3 + 2] = interleaved[b + 2];
      normals[i * 3 + 0] = interleaved[b + 3];
      normals[i * 3 + 1] = interleaved[b + 4];
      normals[i * 3 + 2] = interleaved[b + 5];
      uvs[i * 2 + 0] = interleaved[b + 6];
      uvs[i * 2 + 1] = interleaved[b + 7];
      const ao = Number.isFinite(interleaved[b + 11]) ? Math.max(0.25, Math.min(1, interleaved[b + 11])) : 1;
      colors[i * 4 + 0] = Math.max(0, Math.min(255, Math.round(interleaved[b + 8] * ao * 255)));
      colors[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(interleaved[b + 9] * ao * 255)));
      colors[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(interleaved[b + 10] * ao * 255)));
      colors[i * 4 + 3] = 255;
    }
    const indices = idxArr.length === iCount ? idxArr : idxArr.subarray(0, Math.min(iCount, idxArr.length));
    return {
      vertices: nVerts,
      indices: indices.length,
      source: { positions, normals, uvs, colors, indices },
      gpuBuffers: [],
      vao: null,
    };
  }

  function cookPcg(overrideParams = null) {
    const merged = overrideParams && typeof overrideParams === "object" ? overrideParams : params;
    if (merged && typeof merged === "object" && typeof ex.flint_pcg_set_param === "function") {
      for (const [pid, val] of Object.entries(merged)) {
        ex.flint_pcg_set_param(pcgPtr, Number(pid) | 0, Number(val));
      }
    }
    const triCount = ex.flint_pcg_cook(pcgPtr) | 0;
    const vCount = ex.flint_pcg_vertex_count(pcgPtr) | 0;
    const iCount = ex.flint_pcg_index_count(pcgPtr) | 0;
    const instCount = typeof ex.flint_pcg_instance_count === "function" ? (ex.flint_pcg_instance_count(pcgPtr) | 0) : 0;
    const vPtr = ex.flint_pcg_vertex_ptr(pcgPtr) >>> 0;
    const iPtr = ex.flint_pcg_index_ptr(pcgPtr) >>> 0;
    const instPtr = typeof ex.flint_pcg_instance_ptr === "function" ? (ex.flint_pcg_instance_ptr(pcgPtr) >>> 0) : 0;
    const vertices = vCount > 0 ? new Float32Array(mem.buffer, vPtr, vCount * 12).slice() : new Float32Array(0);
    const indices = iCount > 0 ? new Uint32Array(mem.buffer, iPtr, iCount).slice() : new Uint32Array(0);
    const instances = instCount > 0 && instPtr ? new Float32Array(mem.buffer, instPtr, instCount * 12).slice() : new Float32Array(0);
    const hashRaw = typeof ex.flint_pcg_world_hash === "function" ? ex.flint_pcg_world_hash(pcgPtr) : 0;
    const worldHash = typeof hashRaw === "bigint" ? hashRaw.toString(16) : String(hashRaw >>> 0);
    return {
      triCount,
      vertexCount: vCount,
      indexCount: iCount,
      instanceCount: instCount,
      worldHash,
      vertices,
      indices,
      instances,
    };
  }

  return {
    exports: ex,
    memory: mem,
    pcgPtr,
    cookPcg,
    unpackMeshData,
    sampleHeight: (x, z) => (typeof ex.flint_pcg_sample_height === "function" ? ex.flint_pcg_sample_height(pcgPtr, Number(x) || 0, Number(z) || 0) : 0),
    evalSdf: (x, y, z) => (typeof ex.flint_pcg_eval_sdf === "function" ? ex.flint_pcg_eval_sdf(pcgPtr, Number(x) || 0, Number(y) || 0, Number(z) || 0) : 1e6),
    getWorldHash: () => {
      const h = typeof ex.flint_pcg_world_hash === "function" ? ex.flint_pcg_world_hash(pcgPtr) : 0;
      return typeof h === "bigint" ? h.toString(16) : String(h >>> 0);
    },
  };
}
