// Automotive controller. The Studio host owns the WebGL context and orbit rig.
import * as T from "three";
const V = T.Vector3,
  clamp = T.MathUtils.clamp;
export function control({
  vehicle,
  canvas,
  camera,
  orbit,
  draw,
  renderScene,
  views,
  change,
  dispose: release,
}) {
  const { root, parts } = vehicle,
    events = new AbortController(),
    ray = new T.Raycaster(),
    keys = new Set(),
    moves = new Map();
  const state = {
    camera: "Exterior",
    selected: null,
    lights: false,
    layer: "Immersive",
  };
  let flight,
    request = 0,
    last = 0,
    drag,
    inside = false,
    disposed = false,
    capture = null;
  function on(target, event, fn, options = {}) {
    target.addEventListener(event, fn, { ...options, signal: events.signal });
  }
  function wake() {
    if (!request && !disposed) request = requestAnimationFrame(tick);
  }
  function tick(t) {
    request = 0;
    const dt = Math.min(0.05, (t - last) / 1000);
    last = t;
    for (const [part, m] of moves) {
      const u = clamp((t - m.time) / 590, 0, 1);
      part.rotation[m.axis] = T.MathUtils.lerp(
        m.from,
        m.to,
        u * u * (3 - 2 * u),
      );
      if (u === 1) moves.delete(part);
    }
    if (flight) {
      const f = flight,
        u = clamp((t - f.start) / 780, 0, 1),
        k = u * u * (3 - 2 * u);
      camera.position.lerpVectors(f.eye, f.to, k);
      camera.quaternion.slerpQuaternions(f.q, f.dest, k);
      camera.fov = T.MathUtils.lerp(f.fov, f.angle, k);
      camera.updateProjectionMatrix();
      if (u === 1) {
        orbit.target.copy(f.target);
        orbit.enabled = !inside;
        if (orbit.enabled) orbit.update();
        flight = null;
      }
    } else if (inside && keys.size) {
      const p = camera.position,
        free = ["Walk", "Fly"].includes(state.camera),
        s = dt * (free ? (state.speed ?? 2.4) : 0.55),
        before = p.clone();
      camera.translateZ(s * (+keys.has("s") - keys.has("w")));
      camera.translateX(s * (+keys.has("d") - keys.has("a")));
      if (free) {
        if (state.camera === "Walk") {
          p.y = 1.57;
          if (state.obstacles) {
            p.x = clamp(p.x, -11.68, 11.68);
            p.z = clamp(p.z, -9.18, 9.66);
          }
          const walls = [
            [-1.225, 1.225, -2.94, 2.94],
            ...(state.obstacles || []),
          ];
          for (const [l, r, back, front] of walls) {
            if (p.x > l && p.x < r && p.z > back && p.z < front) {
              if (before.x <= l || before.x >= r) p.x = before.x;
              else p.z = before.z;
            }
          }
        } else
          p.y = clamp(
            p.y + dt * 1.7 * (+keys.has("e") - keys.has("q")),
            -3,
            15,
          );
        p.x = clamp(p.x, -18, 18);
        p.z = clamp(p.z, -18, 18);
      } else {
        p.x = clamp(p.x, -0.672, 0.672);
        p.y = clamp(p.y, 1.16, 1.71);
        const rear = state.camera.startsWith("Rear");
        p.z = clamp(p.z, rear ? -0.615 : 0.094, rear ? -0.249 : 0.638);
        if (!rear && p.x > 0.16 && p.y < 1.405) p.z = Math.min(0.416, p.z);
      }
    }
    if (moves.size || state.moving) renderScene();
    else draw();
    state.moving = moves.size > 0;
    if (moves.size || flight || (inside && keys.size)) wake();
  }
  function articulate(name, value) {
    const p = parts.get(name);
    if (!p?.userData.motion || (capture && state.layer !== "Reference"))
      return false;
    const [axis, limit] = p.userData.motion,
      from = p.rotation[axis],
      end = moves.get(p)?.to ?? from;
    const to =
      limit *
      clamp(
        value ?? (end ? 0 : 1),
        name.endsWith("hub") || name === "Steering wheel" ? -1 : 0,
        1,
      );
    moves.set(p, { axis, from, to, time: performance.now() });
    wake();
    return true;
  }
  function lights(on = !state.lights) {
    state.lights = on;
    root.traverse((o) => {
      if (o.material?.name === "Projector")
        o.material.emissiveIntensity = on ? 5 : 0.24;
      if (o.material?.name === "Tail lens")
        o.material.emissiveIntensity = on ? 2 : 0.14;
    });
    change(state);
    draw();
  }
  function select(name, activate = false) {
    const g = parts.get(name);
    if (!g) return;
    state.selected = name;
    if (activate) {
      if (["Headlights", "Tail lights"].includes(name)) lights();
      else
        for (let p = g; p && p !== root; p = p.parent)
          if (articulate(p.name)) break;
    }
    change(state);
    return g;
  }
  function view(name, instant = false) {
    if (name !== "Underbody" && state.lift) {
      root.position.y = 0;
      state.lift = 0;
      renderScene();
    }
    const v = views[name];
    if (!v) throw Error("Unknown inspection camera");
    state.camera = name;
    inside = !!v[3];
    canvas.focus();
    keys.clear();
    orbit.enabled = false;
    if (name === "Engine") articulate("Hood", 1);
    const to = new V(...v[0]),
      target = new V(...v[1]);
    if (name === "Underbody" && state.lift) {
      to.set(3.3, 0.47, 2.96);
      target.y += state.lift;
    }
    // Keep the eye inside the showroom on portrait displays. Increase the
    // vertical field of view instead of moving through the glazing.
    const aspectFloor = v[4]
      ? 1.51
      : name === "Underbody"
        ? 1.23
        : name === "Engine" || name === "Bed"
          ? 1.12
          : 0;
    const fit =
      aspectFloor > camera.aspect
        ? 2 *
          T.MathUtils.radToDeg(
            Math.atan(
              (Math.tan(T.MathUtils.degToRad(v[2] * 0.5)) * aspectFloor) /
                camera.aspect,
            ),
          )
        : v[2];
    state.presetFov = Math.min(98, fit);
    const dest = new T.Quaternion().setFromRotationMatrix(
      new T.Matrix4().lookAt(to, target, camera.up),
    );
    flight = {
      eye: camera.position.clone(),
      q: camera.quaternion.clone(),
      fov: camera.fov,
      to,
      target,
      dest,
      angle: state.presetFov,
      start: performance.now() - (instant ? 800 : 0),
    };
    orbit.maxPolarAngle = name === "Underbody" ? Math.PI : Math.PI * 0.534;
    change(state);
    wake();
  }
  function layer(mode) {
    if (capture && mode !== "Reference") {
      moves.clear();
      for (const p of parts.values())
        if (p.userData.motion) p.rotation[p.userData.motion[0]] = 0;
    }
    if (!["Reference", "Reality", "Immersive"].includes(mode))
      throw Error("Unknown vehicle layer");
    state.layer = mode;
    state.hasCapture = !!capture;
    root.visible = mode !== "Reality";
    if (capture) capture.visible = mode !== "Reference";
    for (const p of parts.values())
      p.visible =
        !(
          ["Performance", "Preview"].includes(state.quality) &&
          p.name.endsWith("tread")
        ) &&
        !(mode === "Reference" && p.userData.source === "Inferred") &&
        !(mode === "Immersive" && capture?.userData.replaces.includes(p.name));
    change(state);
    renderScene();
  }
  function attachReality(object, regions) {
    // Suppress a whole component wherever a reviewed capture has coverage.
    if (
      !Array.isArray(regions) ||
      !regions.length ||
      regions.some((n) => !parts.has(n))
    )
      throw Error("Map all observed regions before combining layers");
    if (object === root || object.parent || !object.isObject3D)
      throw Error("Expected a detached, pre-aligned capture");
    root.position.y = 0;
    state.lift = 0;
    moves.clear();
    for (const p of parts.values())
      if (p.userData.motion) p.rotation[p.userData.motion[0]] = 0;
    if (capture) {
      capture.removeFromParent();
      if (capture.userData.evidence) release(capture);
    }
    capture = object;
    object.userData.replaces = [...regions];
    root.parent.add(object);
    layer("Reality");
  }
  on(canvas, "pointerdown", (e) => {
    if (!e.isPrimary) {
      drag = null;
      return;
    }
    drag = { x: e.clientX, y: e.clientY, px: e.clientX, py: e.clientY };
    canvas.focus();
    canvas.setPointerCapture(e.pointerId);
  });
  on(canvas, "pointermove", (e) => {
    if (!drag || !inside || !e.buttons || flight) return;
    const a = new T.Euler().setFromQuaternion(camera.quaternion, "YXZ");
    a.y -= (e.clientX - drag.px) * 0.004;
    a.x = clamp(a.x - (e.clientY - drag.py) * 0.004, -1.46, 1.46);
    drag.px = e.clientX;
    drag.py = e.clientY;
    camera.quaternion.setFromEuler(a);
    draw();
  });
  on(canvas, "pointercancel", () => (drag = null));
  on(canvas, "pointerup", (e) => {
    const d = drag;
    drag = null;
    if (
      !d ||
      e.button ||
      Math.hypot(e.clientX - d.x, e.clientY - d.y) > 5 ||
      flight ||
      !root.visible
    )
      return;
    const r = canvas.getBoundingClientRect();
    ray.setFromCamera(
      {
        x: (2 * (e.clientX - r.left)) / r.width - 1,
        y: 1 - (2 * (e.clientY - r.top)) / r.height,
      },
      camera,
    );
    for (const hit of ray.intersectObject(root)) {
      let p = hit.object;
      while (p && !p.userData.component) p = p.parent;
      let hidden = false;
      for (let a = p; a; a = a.parent) if (!a.visible) hidden = true;
      if (!p || hidden) continue;
      if (inside && hit.object.material.transparent) continue;
      select(p.name, true);
      break;
    }
  });
  on(
    canvas,
    "wheel",
    (e) => {
      if (inside) {
        e.preventDefault();
        fov(camera.fov + e.deltaY * 0.04);
      }
    },
    { passive: false },
  );
  function lift() {
    if (capture) return;
    state.lift = state.lift ? 0 : 1.55;
    root.position.y = state.lift;
    view("Underbody");
    renderScene();
  }
  function fov(angle) {
    camera.fov = clamp(angle, 20, 98);
    camera.updateProjectionMatrix();
    draw();
  }
  on(window, "keydown", (e) => {
    if (e.key === "Escape") {
      document.exitPointerLock?.();
      if (inside) view("Exterior");
    }
    if (
      inside &&
      e.target === canvas &&
      (state.camera === "Fly" ? "wasdqe" : "wasd").includes(e.key.toLowerCase())
    ) {
      keys.add(e.key.toLowerCase());
      wake();
    }
  });
  on(window, "keyup", (e) => keys.delete(e.key.toLowerCase()));
  on(window, "blur", () => keys.clear());
  return {
    state,
    parts,
    lift,
    select,
    articulate,
    view,
    lights,
    layer,
    attachReality,
    fov,
    dispose() {
      disposed = true;
      events.abort();
      cancelAnimationFrame(request);
      if (capture) {
        capture.removeFromParent();
        if (capture.userData.evidence) release(capture);
      }
      root.visible = true;
      for (const p of parts.values()) p.visible = true;
      orbit.enabled = true;
      orbit.maxPolarAngle = Math.PI;
    },
  };
}
